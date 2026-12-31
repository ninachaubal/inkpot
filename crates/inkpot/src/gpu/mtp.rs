//! Bundled MTP drafter (`mtp.safetensors`) on Apple Silicon Metal.
//!
//! Architecture splits shared weights & scratch (`MtpModel`, allocated once per server) from
//! per-slot context stores & checkpoint bookkeeping (`MtpSlotState`, lazy-allocated per active
//! slot). Layers 0 and 2 attend the newest 1,024 committed positions via sliding rings; layer 1
//! attends every committed position via a linear store.
//!
//! Supports both:
//! - Greedy drafting (`DraftMode::Greedy`, `temperature == 0.0`): fused argmax + softmax `q`.
//! - Sampled Gumbel-Max drafting (`DraftMode::Sampled`, `temperature > 0.0`): 23-bit SplitMix64
//!   Gumbel-Max fused into the fold/pick pass, writing softcapped logits to unified memory for
//!   zero-copy Leviathan exact rejection sampling on CPU.
//!
//! `MtpModel::load_gpu` computes `fold = lm_head @ hidden_out` directly on the GPU against
//! `eng.w.unembed` (packed or raw), avoiding raw BF16 page faults under `--pack` and eliminating
//! temporary CPU copies.

use std::cell::RefCell;
use std::path::Path;
use std::time::Instant;

use objc2_metal::{MTLBuffer, MTLMathMode};

use super::engine::{Engine, Group, RPG, Rec, TPG};
use crate::formats::{bf16_to_f32, f32_to_bf16};
use crate::metal::{self, Buffer, Pipeline};
use crate::reference::draft::{DraftConfig, Drafter};
use crate::safetensors::{Dtype, SafeTensors};
use crate::serve::spec::{DraftMode, MtpBookkeeping, MtpStoreOps};
use crate::serve::state::Resume;

/// `impl Proposer` adapter wrapping `(MtpModel, MtpSlotState)` for standalone `inkpot run`.
#[path = "../spec/mtp.rs"]
pub mod proposer;

pub(crate) const D2_SOURCE: &str = include_str!("../shaders/dflash2.metal");
pub(crate) const MTP_SOURCE: &str = include_str!("../shaders/mtp.metal");

/// Block rows (1 anchor + 7 mask rows) and GEMV row limit.
const NR: usize = 8;
/// GEMV column tile width.
const KT: usize = 256;
/// Floats per attention split partial (max, sum, 2 pad, 128 acc).
const PART: usize = 132;
/// Maximum attention splits and target keys per split.
const NSMAX: usize = 128;
const KEYS_PER: usize = 128;
/// Fold rows per threadgroup (`MTP_FR` in `shaders/mtp.metal`).
pub(crate) const FR: usize = 256;
/// Default standalone staging capacity (`2048 + 8` rows).
pub const PUSH_MAX: usize = 2048 + 8;
const NONE: u32 = u32::MAX;

/// Context K/V store element format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Store {
    F32,
    Half,
}

/// Markov fold matrix element format on GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fold {
    F32,
    Bf16,
}

impl Store {
    pub fn parse(s: &str) -> Result<Store, String> {
        match s {
            "f32" => Ok(Store::F32),
            "half" => Ok(Store::Half),
            _ => Err(format!("--kv-store takes f32 or half, not {s:?}")),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Store::F32 => "f32",
            Store::Half => "half",
        }
    }
    pub fn bytes(self) -> usize {
        match self {
            Store::F32 => 4,
            Store::Half => 2,
        }
    }
}

impl Fold {
    pub fn parse(s: &str) -> Result<Fold, String> {
        match s {
            "f32" => Ok(Fold::F32),
            "bf16" => Ok(Fold::Bf16),
            _ => Err(format!("--fold takes f32 or bf16, not {s:?}")),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Fold::F32 => "f32",
            Fold::Bf16 => "bf16",
        }
    }
    pub fn bytes(self) -> usize {
        match self {
            Fold::F32 => 4,
            Fold::Bf16 => 2,
        }
    }
}

/// Configuration options for `MtpModel` and its per-slot stores.
#[derive(Clone, Debug)]
pub struct Opts {
    pub store: Store,
    pub fold: Fold,
    /// Per layer: attend the newest `w` committed positions, or (`None`) every position.
    pub windows: Vec<Option<usize>>,
    /// Sliding ring capacity (`>=` every layer window; typically `1024`).
    pub cap: usize,
    /// Maximum context positions held by linear layers (e.g. layer 1).
    pub max_ctx: usize,
    /// Maximum taps rows staged in one GPU push buffer (`chunk.max(8) + 8` for server; `PUSH_MAX` standalone).
    pub push_max: usize,
}

impl Opts {
    /// Config's literal window rule: `local_layer_ids` attend `sliding_window`, others attend all.
    pub fn literal(cfg: &DraftConfig, store: Store, fold: Fold, max_ctx: usize) -> Opts {
        let windows = (0..cfg.layers)
            .map(|l| cfg.local_layer_ids.contains(&l).then_some(cfg.sliding_window))
            .collect();
        Opts { store, fold, windows, cap: cfg.sliding_window, max_ctx, push_max: PUSH_MAX }
    }

    /// Server-tuned options with a compact `push_max` matching prefill `--chunk`.
    pub fn for_server(cfg: &DraftConfig, store: Store, fold: Fold, max_ctx: usize, chunk: usize) -> Opts {
        let mut o = Self::literal(cfg, store, fold, max_ctx);
        o.push_max = chunk.max(NR) + NR;
        o
    }

    pub fn rule(&self) -> String {
        self.windows
            .iter()
            .map(|w| w.map_or("all".to_string(), |w| w.to_string()))
            .collect::<Vec<_>>()
            .join(",")
    }
}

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
struct EmbedP {
    d: u32,
    tok: u32,
    out: u32,
    eps: f32,
}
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
#[repr(C)]
#[derive(Clone, Copy)]
struct MixP {
    d: u32,
    src: u32,
    ss: u32,
    dst: u32,
    ds: u32,
    eps: f32,
    a: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct StoreP {
    k: u32,
    v: u32,
    cs: u32,
    kc: u32,
    vc: u32,
    cap: u32,
    pos0: u32,
    eps: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct AddP {
    n: u32,
    a: u32,
    b: u32,
    y: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct AttnP {
    pub m: u32,
    pub lo: u32,
    pub c: u32,
    pub cap: u32,
    pub q: u32,
    pub k: u32,
    pub v: u32,
    pub kc: u32,
    pub vc: u32,
    pub part: u32,
    pub nsplit: u32,
    pub kp: u32,
    pub out: u32,
    pub scale: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct ChainInP {
    inp: u32,
    prev: u32,
    row: u32,
    frnn: u32,
    first: u32,
    r: u32,
    d: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct GatesP {
    proj: u32,
    inp: u32,
    lat: u32,
    r: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct FoldP {
    pub n: u32,
    pub lat: u32,
    pub base: u32,
    pub part: u32,
    pub dbg: u32,
    pub cap: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct FoldSampledP {
    pub n: u32,
    pub lat: u32,
    pub base: u32,
    pub part: u32,
    pub out_lg: u32,
    pub cap: f32,
    pub inv_t: f32,
    pub seed_lo: u32,
    pub seed_hi: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PickP {
    pub part: u32,
    pub npart: u32,
    pub out: u32,
    pub prev: u32,
    pub qout: u32,
    pub s: u32,
}

struct Kernels {
    gemv: Pipeline,
    glu: Pipeline,
    rms: Pipeline,
    qk: Pipeline,
    embed: Pipeline,
    embed_px: Pipeline,
    head_p: Pipeline,
    mix: Pipeline,
    store: Pipeline,
    add: Pipeline,
    attn: Pipeline,
    merge: Pipeline,
    chain_in: Pipeline,
    gates: Pipeline,
    fold: Pipeline,
    fold_sampled: Pipeline,
    pick: Pipeline,
    pick_sampled: Pipeline,
}

struct Layer {
    input_norm: usize,
    post_norm: usize,
    dflare_norm: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    k_ctx: usize,
    v_ctx: usize,
    q_norm: usize,
    k_norm: usize,
    k_norm_ctx: usize,
    gate: usize,
    up: usize,
    down: usize,
}

struct Plan {
    cs: u32,
    cs_push: u32,
    x0: u32,
    h: u32,
    n: u32,
    q: u32,
    k: u32,
    v: u32,
    qn: u32,
    kn: u32,
    att: u32,
    o: u32,
    n2: u32,
    act: u32,
    f: u32,
    part: u32,
    hb: u32,
    hblk: usize,
    mixed: u32,
    pk: u32,
    pv: u32,
    frnn: u32,
    inp: u32,
    proj: u32,
    lat: u32,
    fpart: u32,
    nfold: usize,
    qout: u32,
    /// `(NR - 1) * lg_stride` floats for sampled softcapped logits (step 0 also reused for `dbg`).
    sampled_lg: u32,
    lg_stride: usize,
    floats: usize,
    tok: u32,
    prev: u32,
    ids: u32,
    ints: usize,
}

/// Performance stats for one `propose_slot` cycle.
#[derive(Clone, Debug, Default)]
pub struct CycleStats {
    pub gpu_s: f64,
    pub wall_s: f64,
    pub push_rows: usize,
    pub ctx_keys: Vec<usize>,
    pub dispatches: usize,
    pub bytes: usize,
    pub groups: Vec<(Group, f64)>,
    pub kernels: Vec<(&'static str, f64, usize)>,
}

/// One proposal: up to 7 draft ids, each draft's probability `q`, and optional step-0 logits.
#[derive(Clone, Debug)]
pub struct Out {
    pub ids: Vec<u32>,
    pub q: Vec<f32>,
    pub step1: Option<Vec<f32>>,
}

/// Open `mtp.safetensors` and parse `mtp_config` from `config.json`.
pub fn open(path: &Path, config: Option<&Path>) -> Result<(SafeTensors, DraftConfig), String> {
    let dst = SafeTensors::open(path).map_err(|e| e.to_string())?;
    let cp = config
        .map(|c| c.to_path_buf())
        .unwrap_or_else(|| path.parent().unwrap_or(Path::new(".")).join("config.json"));
    let cfg = DraftConfig::from_json(
        &std::fs::read_to_string(&cp).map_err(|e| format!("{}: {e}", cp.display()))?,
    )?;
    Ok((dst, cfg))
}

pub(crate) fn round_up(n: usize, m: usize) -> usize {
    n.div_ceil(m) * m
}

fn read_bf16<'a>(dst: &'a SafeTensors, name: &str, expected: &[usize]) -> Result<&'a [u16], String> {
    let t = dst.header.get(name).ok_or_else(|| format!("mtp: missing tensor {name}"))?;
    let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
    if t.dtype != Dtype::BF16 || shape != expected {
        return Err(format!("mtp: {name}: {} {:?}, expected BF16 {expected:?}", t.dtype, t.shape));
    }
    // SAFETY: every u16 bit pattern is valid; prefix/suffix check rejects unaligned slices.
    let (pre, data, post) = unsafe { dst.bytes(t).align_to::<u16>() };
    if !pre.is_empty() || !post.is_empty() {
        return Err(format!("mtp: {name}: not 2-byte aligned"));
    }
    Ok(data)
}

fn compute_alpha(dst: &SafeTensors, cfg: &DraftConfig) -> Result<Vec<Vec<f32>>, String> {
    let nt = cfg.target_layer_ids.len();
    let fw = read_bf16(dst, "fuse_weight", &[cfg.layers + 1, nt])?;
    Ok(fw
        .chunks_exact(nt)
        .map(|row| {
            let x: Vec<f32> = row.iter().map(|&b| bf16_to_f32(b)).collect();
            let mx = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = x.iter().map(|v| (v - mx).exp()).collect();
            let s: f32 = e.iter().sum();
            e.iter().map(|v| bf16_to_f32(f32_to_bf16(v / s))).collect()
        })
        .collect())
}

// -------------------------------------------------------------------------------------------------
// Per-slot context store & checkpoint bookkeeping (`MtpSlotState`)

/// View over `MtpSlotState`'s Metal buffer implementing `MtpStoreOps` for `MtpBookkeeping`.
struct MetalStoreView<'a> {
    store: &'a Buffer,
    store_at: &'a [(usize, usize, usize)],
    windows: &'a [Option<usize>],
    kvd: usize,
    el_bytes: usize,
}

impl MtpStoreOps for MetalStoreView<'_> {
    fn read_ring_slot(&self, slot: usize) -> Vec<u8> {
        let row_bytes = self.kvd * self.el_bytes;
        let n_win = self.windows.iter().filter(|w| w.is_some()).count();
        let mut out = Vec::with_capacity(n_win * 2 * row_bytes);
        let buf = metal::buffer_slice::<u8>(self.store, self.store.length());
        for (l, w) in self.windows.iter().enumerate() {
            if w.is_none() {
                continue;
            }
            let (kc, vc, _cap) = self.store_at[l];
            let ko = (kc + slot * self.kvd) * self.el_bytes;
            let vo = (vc + slot * self.kvd) * self.el_bytes;
            out.extend_from_slice(&buf[ko..ko + row_bytes]);
            out.extend_from_slice(&buf[vo..vo + row_bytes]);
        }
        out
    }

    fn write_ring_slot(&mut self, slot: usize, bytes: &[u8]) {
        let row_bytes = self.kvd * self.el_bytes;
        let buf = metal::buffer_slice_mut::<u8>(self.store, self.store.length());
        let mut off = 0usize;
        for (l, w) in self.windows.iter().enumerate() {
            if w.is_none() {
                continue;
            }
            let (kc, vc, _cap) = self.store_at[l];
            let ko = (kc + slot * self.kvd) * self.el_bytes;
            let vo = (vc + slot * self.kvd) * self.el_bytes;
            buf[ko..ko + row_bytes].copy_from_slice(&bytes[off..off + row_bytes]);
            off += row_bytes;
            buf[vo..vo + row_bytes].copy_from_slice(&bytes[off..off + row_bytes]);
            off += row_bytes;
        }
    }
}

/// Per-slot MTP context K/V stores and checkpoint/undo state.
/// Survives `--idle-release` (holds only its Metal `Buffer` and CPU bookkeeping, no `&Engine`).
pub struct MtpSlotState {
    pub store: Buffer,
    pub store_at: Vec<(usize, usize, usize)>,
    pub windows: Vec<Option<usize>>,
    pub store_fmt: Store,
    pub kvd: usize,
    pub bk: MtpBookkeeping,
}

impl MtpSlotState {
    pub fn hi(&self) -> usize {
        self.bk.hi()
    }

    pub fn ctx_hi(&self) -> usize {
        self.bk.ctx_hi
    }

    pub fn reset(&mut self) {
        self.bk.reset();
    }

    pub fn stage(&mut self, first: usize, taps: &[f32]) -> Result<(), String> {
        self.bk.stage(first, taps)
    }

    pub fn set_checkpoint(&mut self, pos: usize) -> Result<(), String> {
        self.bk.set_checkpoint(pos)
    }

    pub fn sync_resume(&mut self, at: usize, how: Resume) -> bool {
        let mut view = MetalStoreView {
            store: &self.store,
            store_at: &self.store_at,
            windows: &self.windows,
            kvd: self.kvd,
            el_bytes: self.store_fmt.bytes(),
        };
        self.bk.sync_resume(&mut view, at, how)
    }

    pub fn buffer_bytes(&self) -> usize {
        self.store.length()
    }

    /// Ring bytes and linear store bytes allocated for this slot.
    pub fn store_bytes(&self) -> (usize, usize) {
        let el = self.store_fmt.bytes();
        let (mut ring, mut lin) = (0, 0);
        for (l, w) in self.windows.iter().enumerate() {
            let b = 2 * self.store_at[l].2 * self.kvd * el;
            if w.is_some() {
                ring += b;
            } else {
                lin += b;
            }
        }
        (ring, lin)
    }

    /// Count non-finite keys/values in this slot's store.
    pub fn nonfinite(&self) -> usize {
        let n: usize = self.store_at.iter().map(|x| 2 * x.2 * self.kvd).sum();
        match self.store_fmt {
            Store::F32 => metal::buffer_slice::<f32>(&self.store, n).iter().filter(|x| !x.is_finite()).count(),
            Store::Half => metal::buffer_slice::<u16>(&self.store, n).iter().filter(|&&h| h & 0x7c00 == 0x7c00).count(),
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Shared `MtpModel` (weights, GPU-computed fold, pipelines, shared scratch arena)

pub struct MtpModel {
    pub cfg: DraftConfig,
    pub opts: Opts,
    wbuf: Buffer,
    layers: Vec<Layer>,
    norm: usize,
    w1: usize,
    rnn: usize,
    rnn_bias: usize,
    markov_norm: usize,
    alpha: Vec<Vec<f32>>,
    fold: Buffer,
    fold_bias: Buffer,
    k: Kernels,
    p: Plan,
    arena: Buffer,
    ints: Buffer,
    taps: Buffer,
    store_layout: Vec<(usize, usize, usize)>,
    store_elems: usize,
    pub valid: usize,
    pub last: CycleStats,
    pub msl_compile_s: f64,
    pub fold_s: f64,
    pub profile: bool,
    labels: RefCell<Vec<(&'static str, usize)>>,
}

impl MtpModel {
    /// Load `MtpModel` directly on the GPU, computing `fold = lm_head @ hidden_out` against
    /// `eng.w.unembed` (packed or raw) with zero raw BF16 page faults under `--pack` and zero
    /// temporary 636 MB CPU copies.
    pub fn load_gpu(eng: &Engine, dst: &SafeTensors, cfg: DraftConfig, opts: Opts) -> Result<MtpModel, String> {
        let alpha = compute_alpha(dst, &cfg)?;
        let d = cfg.hidden;
        let r = cfg.rank;
        let ho_w = read_bf16(dst, "markov_head.hidden_out.weight", &[d, r])?;
        let ho_b = read_bf16(dst, "markov_head.hidden_out.bias", &[d])?;
        let mut model = Self::init_common(eng, dst, cfg, opts, alpha)?;

        // Compute fold ([valid, r]) and fold_bias ([valid]) on GPU via eng.w.unembed in batches of NR - 1 = 7.
        let t_fold = Instant::now();
        let valid = model.valid;
        let hy = round_up(d, 4) as u32;
        let total_cols = r + 1;
        let mut fold_bias_vec = vec![0.0f32; valid];
        let mut fold_f32_vec = if model.opts.fold == Fold::F32 { vec![0.0f32; valid * r] } else { Vec::new() };
        let mut fold_u16_vec = if model.opts.fold == Fold::Bf16 { vec![0u16; valid * r] } else { Vec::new() };

        for c0 in (0..total_cols).step_by(NR - 1) {
            let nb = (NR - 1).min(total_cols - c0);
            {
                let a = metal::buffer_slice_mut::<f32>(&model.arena, model.p.floats);
                for k in 0..nb {
                    let col = c0 + k;
                    let dst_x = &mut a[model.p.hb as usize + k * model.p.hblk..][..d];
                    if col < r {
                        for h in 0..d {
                            dst_x[h] = bf16_to_f32(ho_w[h * r + col]);
                        }
                    } else {
                        for h in 0..d {
                            dst_x[h] = bf16_to_f32(ho_b[h]);
                        }
                    }
                }
            }
            let mut rec = Rec::new(&eng.gpu.queue, false);
            let mut dummy_bytes = 0usize;
            model.encode_unembed_rows(eng, &mut rec, nb, &mut dummy_bytes)?;
            model.labels.borrow_mut().clear();
            rec.finish()?;

            let a = metal::buffer_slice::<f32>(&model.arena, model.p.floats);
            let col_slices: Vec<&[f32]> = (0..nb)
                .map(|k| &a[model.p.hb as usize + k * model.p.hblk + hy as usize..][..valid])
                .collect();

            // Check if bias column (`col == r`) is the last column in this batch.
            let n_weight_cols = nb.min(r.saturating_sub(c0));
            if n_weight_cols > 0 {
                match model.opts.fold {
                    Fold::Bf16 => {
                        for v in 0..valid {
                            let row = &mut fold_u16_vec[v * r + c0..v * r + c0 + n_weight_cols];
                            for k in 0..n_weight_cols {
                                row[k] = f32_to_bf16(col_slices[k][v]);
                            }
                        }
                    }
                    Fold::F32 => {
                        for v in 0..valid {
                            let row = &mut fold_f32_vec[v * r + c0..v * r + c0 + n_weight_cols];
                            for k in 0..n_weight_cols {
                                row[k] = col_slices[k][v];
                            }
                        }
                    }
                }
            }
            if c0 + nb == total_cols {
                fold_bias_vec.copy_from_slice(col_slices[nb - 1]);
            }
        }

        match model.opts.fold {
            Fold::Bf16 => {
                metal::buffer_slice_mut::<u16>(&model.fold, valid * r).copy_from_slice(&fold_u16_vec);
            }
            Fold::F32 => {
                metal::buffer_slice_mut::<f32>(&model.fold, valid * r).copy_from_slice(&fold_f32_vec);
            }
        }
        metal::buffer_slice_mut::<f32>(&model.fold_bias, valid).copy_from_slice(&fold_bias_vec);
        model.fold_s = t_fold.elapsed().as_secs_f64();
        Ok(model)
    }

    /// Construct `MtpModel` using a precomputed CPU `Drafter`'s fold (useful for exactness tests).
    pub fn from_cpu(eng: &Engine, dst: &SafeTensors, cpu: &Drafter, opts: Opts) -> Result<MtpModel, String> {
        let valid = eng.cfg.unpadded_vocab;
        if cpu.vocab != valid {
            return Err(format!("reference fold covers {} ids, target head covers {valid}", cpu.vocab));
        }
        let model = Self::init_common(eng, dst, cpu.cfg.clone(), opts, cpu.alpha.clone())?;
        let (fd, fb) = cpu.fold();
        match model.opts.fold {
            Fold::F32 => {
                metal::buffer_slice_mut::<f32>(&model.fold, fd.len()).copy_from_slice(fd);
            }
            Fold::Bf16 => {
                let s = metal::buffer_slice_mut::<u16>(&model.fold, fd.len());
                for (o, &x) in s.iter_mut().zip(fd) {
                    *o = f32_to_bf16(x);
                }
            }
        }
        metal::buffer_slice_mut::<f32>(&model.fold_bias, fb.len()).copy_from_slice(fb);
        Ok(model)
    }

    fn init_common(
        eng: &Engine,
        dst: &SafeTensors,
        cfg: DraftConfig,
        opts: Opts,
        alpha: Vec<Vec<f32>>,
    ) -> Result<MtpModel, String> {
        let c = &eng.cfg;
        let d = cfg.hidden;
        let nv = eng.plan.visits.len();
        let ids = &cfg.target_layer_ids;
        if d != c.hidden || ids.len() != 4 || ids[3] != nv || ids[..3] != crate::reference::taps::INKLING2_TAP_VISITS {
            return Err(format!(
                "drafter target_layer_ids {ids:?} / hidden {d}: this target has {nv} visits, hidden {}",
                c.hidden
            ));
        }
        if cfg.block != NR
            || cfg.head_dim != 128
            || cfg.heads != 3 * cfg.kv_heads
            || cfg.kv_heads * cfg.head_dim != 1024
            || cfg.rank != 256
        {
            return Err(format!(
                "kernels assume block 8, head_dim 128, 3 query heads per KV head, KV width 1024, rank 256; got {cfg:?}"
            ));
        }
        if d % KT != 0 || cfg.inter % KT != 0 || (cfg.heads * cfg.head_dim) % KT != 0 || (2 * cfg.rank + 2 * d) % KT != 0 {
            return Err("GEMV tile requires widths that are multiples of 256".into());
        }
        if opts.windows.len() != cfg.layers
            || opts.windows.iter().any(|w| w.is_some_and(|w| w == 0 || w > opts.cap))
            || opts.cap < NR
            || opts.push_max < NR
        {
            return Err(format!(
                "invalid MTP opts: windows {:?}, cap {}, push_max {} ({} layers)",
                opts.windows, opts.cap, opts.push_max, cfg.layers
            ));
        }
        let valid = c.unpadded_vocab;
        let gpu = &eng.gpu;

        // 16-byte aligned copy of tensor payload (mtp.safetensors header places tensors at 8 mod 16).
        let t0 = dst.header.tensors.first().ok_or("mtp: no tensors")?;
        let shift = (dst.bytes(t0).as_ptr() as usize - dst.map.as_ptr() as usize) % 16;
        let len = dst.map.len() - shift;
        let wbuf = gpu.buffer(round_up(len, 16))?;
        metal::buffer_slice_mut::<u8>(&wbuf, len).copy_from_slice(&dst.map[shift..]);

        let off = |n: &str| -> Result<usize, String> {
            let t = dst.header.get(n).ok_or_else(|| format!("mtp: missing {n}"))?;
            let o = dst.bytes(t).as_ptr() as usize - dst.map.as_ptr() as usize - shift;
            if o % 16 != 0 {
                return Err(format!("mtp: {n} is not 16-byte aligned after header shift"));
            }
            Ok(o)
        };
        let layers = (0..cfg.layers)
            .map(|l| {
                let p = |n: &str| off(&format!("layers.{l}.{n}"));
                Ok(Layer {
                    input_norm: p("input_layernorm.weight")?,
                    post_norm: p("post_attention_layernorm.weight")?,
                    dflare_norm: p("dflare_norm.weight")?,
                    wq: p("self_attn.q_proj.weight")?,
                    wk: p("self_attn.k_proj.weight")?,
                    wv: p("self_attn.v_proj.weight")?,
                    wo: p("self_attn.o_proj.weight")?,
                    k_ctx: p("self_attn.k_proj_ctx.weight")?,
                    v_ctx: p("self_attn.v_proj_ctx.weight")?,
                    q_norm: p("self_attn.q_norm.weight")?,
                    k_norm: p("self_attn.k_norm.weight")?,
                    k_norm_ctx: p("self_attn.k_norm_ctx.weight")?,
                    gate: p("mlp.gate_proj.weight")?,
                    up: p("mlp.up_proj.weight")?,
                    down: p("mlp.down_proj.weight")?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;

        let t_compile = Instant::now();
        let mode = if eng.math_fast { MTLMathMode::Fast } else { MTLMathMode::Safe };
        let lib = gpu.library_with(&format!("{}{D2_SOURCE}{MTP_SOURCE}", super::engine::SOURCE), mode)?;
        let msl_compile_s = t_compile.elapsed().as_secs_f64();
        let pl = |n: &str| gpu.pipeline(&lib, n);
        let half = opts.store == Store::Half;
        let k = Kernels {
            gemv: pl("d2_gemv")?,
            glu: pl("d2_glu")?,
            rms: pl("d2_rms")?,
            qk: pl("d2_qk")?,
            embed: pl("embed")?,
            embed_px: pl("embed_px")?,
            head_p: pl("gemv_px_rowsp8")?,
            mix: pl("mtp_mix")?,
            store: pl(if half { "mtp_store_half" } else { "mtp_store_f32" })?,
            add: pl("mtp_add")?,
            attn: pl(if half { "mtp_attn_half" } else { "mtp_attn_f32" })?,
            merge: pl("mtp_attn_merge")?,
            chain_in: pl("mtp_chain_in")?,
            gates: pl("mtp_gates")?,
            fold: pl(if opts.fold == Fold::F32 { "mtp_fold_f32" } else { "mtp_fold_bf16" })?,
            fold_sampled: pl(if opts.fold == Fold::F32 {
                "mtp_fold_sampled_f32"
            } else {
                "mtp_fold_sampled_bf16"
            })?,
            pick: pl("mtp_pick")?,
            pick_sampled: pl("mtp_pick_sampled")?,
        };

        let (inter, qd, kvd, r) = (cfg.inter, cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim, cfg.rank);
        let mut at = 0usize;
        let mut take = |n: usize| -> u32 {
            let o = at;
            at += round_up(n, 4);
            o as u32
        };
        let hblk = round_up(d, 4) + round_up(valid, 4);
        let nfold = valid.div_ceil(FR);
        let lg_stride = round_up(valid, 4);
        let mut p = Plan {
            cs: take(NR * 128),
            cs_push: take(opts.push_max * 128),
            x0: take(NR * d),
            h: take(NR * d),
            n: take(NR * d),
            q: take(NR * qd),
            k: take(NR * kvd),
            v: take(NR * kvd),
            qn: take(NR * qd),
            kn: take(NR * kvd),
            att: take(NR * qd),
            o: take(NR * d),
            n2: take(NR * d),
            act: take(NR * inter),
            f: take(NR * d),
            part: take(cfg.heads * NR * NSMAX * PART),
            hb: take((NR - 1) * hblk),
            hblk,
            mixed: take(NR * d),
            pk: take(NR * kvd),
            pv: take(NR * kvd),
            frnn: take(d),
            inp: take(2 * r + 2 * d),
            proj: take(3 * r),
            lat: take(r),
            fpart: take(5 * nfold),
            nfold,
            qout: take(NR),
            sampled_lg: take((NR - 1) * lg_stride),
            lg_stride,
            floats: 0,
            tok: 0,
            prev: 1,
            ids: 2,
            ints: 2 + NR,
        };
        p.floats = at;
        u32::try_from(p.floats).map_err(|_| "MTP arena outgrew u32 offsets")?;

        let arena = gpu.buffer(p.floats * 4)?;
        metal::buffer_slice_mut::<f32>(&arena, p.floats).fill(0.0);
        let ints = gpu.buffer(p.ints * 4)?;
        let taps = gpu.buffer(opts.push_max * 4 * d * 4)?;

        let mut store_layout = Vec::new();
        let mut el = 0usize;
        for w in &opts.windows {
            let slots = if w.is_some() { opts.cap } else { opts.max_ctx };
            store_layout.push((el, el + slots * kvd, slots));
            el += 2 * slots * kvd;
        }
        u32::try_from(el).map_err(|_| "MTP context stores outgrew u32 offsets")?;

        let fold_bytes = valid * r * opts.fold.bytes();
        let fold = gpu.buffer(fold_bytes)?;
        let fold_bias = gpu.buffer(valid * 4)?;

        let me_off = off("mask_embed")?;
        let mask: Vec<f32> = metal::buffer_slice::<u16>(&wbuf, (me_off + 2 * d) / 2)[me_off / 2..]
            .iter()
            .map(|&b| bf16_to_f32(b))
            .collect();
        {
            let a = metal::buffer_slice_mut::<f32>(&arena, p.floats);
            for row in 1..NR {
                a[p.x0 as usize + row * d..][..d].copy_from_slice(&mask);
            }
        }

        Ok(MtpModel {
            wbuf,
            norm: off("norm.weight")?,
            w1: off("markov_head.markov_w1.weight")?,
            rnn: off("markov_head.rnn_proj.weight")?,
            rnn_bias: off("markov_head.rnn_proj.bias")?,
            markov_norm: off("markov_head.dflare_norm.weight")?,
            alpha,
            layers,
            fold,
            fold_bias,
            k,
            p,
            arena,
            ints,
            taps,
            store_layout,
            store_elems: el,
            valid,
            last: CycleStats::default(),
            msl_compile_s,
            fold_s: 0.0,
            profile: false,
            labels: RefCell::new(Vec::new()),
            cfg,
            opts,
        })
    }

    /// Allocate a fresh per-slot `MtpSlotState` (lazy-called when a server slot is allocated).
    pub fn alloc_slot(&self, eng: &Engine) -> Result<MtpSlotState, String> {
        let kvd = self.cfg.kv_heads * self.cfg.head_dim;
        let bytes = (self.store_elems * self.opts.store.bytes()).max(16);
        let store = eng.gpu.buffer(bytes)?;
        Ok(MtpSlotState {
            store,
            store_at: self.store_layout.clone(),
            windows: self.opts.windows.clone(),
            store_fmt: self.opts.store,
            kvd,
            bk: MtpBookkeeping::new(self.cfg.hidden, self.opts.cap, self.opts.max_ctx),
        })
    }

    /// Per-slot store byte footprint (`alloc_slot` size).
    pub fn slot_bytes(&self) -> usize {
        (self.store_elems * self.opts.store.bytes()).max(16)
    }

    /// Shared model GPU buffer footprint (weights + fold + fold_bias + arena + ints + taps stage).
    pub fn model_bytes(&self) -> usize {
        [&self.wbuf, &self.fold, &self.fold_bias, &self.arena, &self.ints, &self.taps]
            .iter()
            .map(|b| b.length())
            .sum()
    }

    /// Zero-copy unified-memory slice of step `s`'s softcapped draft logits (`valid` f32s)
    /// written during the last sampled `propose_slot`.
    pub fn sampled_logits(&self, step: usize) -> &[f32] {
        debug_assert!(step < NR - 1);
        let off = self.p.sampled_lg as usize + step * self.p.lg_stride;
        &metal::buffer_slice::<f32>(&self.arena, self.p.floats)[off..off + self.valid]
    }

    /// Read back the GPU-computed fold & fold_bias (for tests comparing `load_gpu` vs CPU `Drafter::load`).
    #[cfg(test)]
    pub(crate) fn read_fold_for_test(&self) -> (Vec<f32>, Vec<f32>) {
        let n = self.valid * self.cfg.rank;
        let fd = match self.opts.fold {
            Fold::F32 => metal::buffer_slice::<f32>(&self.fold, n).to_vec(),
            Fold::Bf16 => metal::buffer_slice::<u16>(&self.fold, n)
                .iter()
                .map(|&b| bf16_to_f32(b))
                .collect(),
        };
        let fb = metal::buffer_slice::<f32>(&self.fold_bias, self.valid).to_vec();
        (fd, fb)
    }

    #[allow(clippy::too_many_arguments)]
    fn go<P: Copy>(
        &self,
        rec: &mut Rec,
        lab: &'static str,
        g: Group,
        pl: &Pipeline,
        p: &P,
        binds: &[(usize, &Buffer, usize)],
        groups: (usize, usize),
        threads: usize,
        bytes: usize,
    ) -> Result<(), String> {
        self.labels.borrow_mut().push((lab, bytes));
        rec.go2(g, pl, p, binds, groups, threads, bytes)
    }

    fn embed(&self, eng: &Engine, rec: &mut Rec) -> Result<(), String> {
        let (pl, row_bytes) = eng.embed_kernel(&self.k.embed, &self.k.embed_px)?;
        let (eb, eo) = eng.wb(&eng.w.embed);
        let (nb, no) = eng.wb(&eng.w.embed_norm);
        let p = EmbedP { d: eng.cfg.hidden as u32, tok: self.p.tok, out: self.p.x0, eps: eng.cfg.eps };
        self.go(
            rec,
            "embed",
            Group::Other,
            pl,
            &p,
            &[(1, &self.arena, 0), (2, eb, eo), (3, nb, no), (8, &self.ints, 0)],
            (1, 1),
            TPG,
            row_bytes + eng.cfg.hidden * 2,
        )
    }

    fn encode_unembed_rows(&self, eng: &Engine, rec: &mut Rec, np: usize, bytes: &mut usize) -> Result<(), String> {
        let d = self.cfg.hidden;
        let pp = &self.p;
        let a = &self.arena;
        let unembed = &eng.w.unembed;
        let (ub, uo) = eng.wb(unembed);
        let hy = round_up(d, 4) as u32;
        match unembed.px {
            Some(px) if px.cols == d && px.seg == d && px.rows >= self.valid => {
                let mut base = [0u32; 8];
                for (kk, b) in base.iter_mut().enumerate().take(np) {
                    *b = pp.hb + (kk * pp.hblk) as u32;
                }
                let p = GemvRowsP {
                    rows: self.valid as u32,
                    cols: d as u32,
                    x: 0,
                    y: hy,
                    cap: 0.0,
                    nr: np as u32,
                    base,
                };
                let hbytes = (px.payload as f64 * self.valid as f64 / px.rows as f64) as usize;
                self.labels.borrow_mut().push(("head", hbytes));
                rec.go(Group::Head, &self.k.head_p, &p, &[(1, a, 0), (2, ub, uo)], self.valid.div_ceil(2 * RPG), TPG, hbytes)?;
                *bytes += hbytes;
            }
            Some(px) => return Err(format!("coded head {}x{} in segments of {}", px.rows, px.cols, px.seg)),
            None => {
                self.gemv(rec, "head", (a, pp.hb, pp.hblk), ub, &[(uo, self.valid, pp.hb + hy, pp.hblk)], d, np)?;
                *bytes += self.valid * d * 2;
            }
        }
        Ok(())
    }

    fn rope_table(&self, at: u32, pos: usize, n: usize) {
        let (hd, half) = (self.cfg.head_dim, self.cfg.head_dim / 2);
        let a = metal::buffer_slice_mut::<f32>(&self.arena, self.p.floats);
        for r in 0..n {
            let row = &mut a[at as usize + r * 128..at as usize + (r + 1) * 128];
            for i in 0..half {
                let ang = (pos + r) as f64 * self.cfg.theta.powf(-(2.0 * i as f64) / hd as f64);
                row[i] = ang.cos() as f32;
                row[half + i] = ang.sin() as f32;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv(
        &self,
        rec: &mut Rec,
        lab: &'static str,
        (xb, x, xs): (&Buffer, u32, usize),
        wb: &Buffer,
        jobs: &[(usize, usize, u32, usize)],
        k: usize,
        nr: usize,
    ) -> Result<(), String> {
        assert!(k % KT == 0 && (1..=NR).contains(&nr) && x % 4 == 0 && xs % 4 == 0 && (1..=3).contains(&jobs.len()));
        let mut p = GemvP {
            n: 0,
            k: k as u32,
            nr: nr as u32,
            x,
            xs: xs as u32,
            ring: 0,
            pos0: 0,
            s1: 0,
            s2: 0,
            rmask: 0,
            y: [0; 3],
            ys: [0; 3],
        };
        let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, xb, 0), (3, &self.arena, 0)];
        let mut n = 0usize;
        for (j, &(wo, rows, y, ys)) in jobs.iter().enumerate() {
            assert!(j + 1 == jobs.len() || rows % 2 == 0, "multi-job GEMV rows must be even");
            if j == 1 {
                p.s1 = n as u32;
            }
            if j == 2 {
                p.s2 = n as u32;
            }
            (p.y[j], p.ys[j]) = (y, ys as u32);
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
        self.go(rec, lab, Group::AttnWeights, &self.k.gemv, &p, &binds, (n.div_ceil(2 * RPG), 1), TPG, n * k * 2)
    }

    #[allow(clippy::too_many_arguments)]
    fn rms(
        &self,
        rec: &mut Rec,
        lab: &'static str,
        src: u32,
        ss: usize,
        dst: u32,
        ds: usize,
        wo: usize,
        nvec: usize,
    ) -> Result<(), String> {
        let w = self.cfg.hidden;
        let p = RmsP { w: w as u32, src, ss: ss as u32, dst, ds: ds as u32, eps: self.cfg.eps };
        self.go(
            rec,
            lab,
            Group::Other,
            &self.k.rms,
            &p,
            &[(1, &self.arena, 0), (2, &self.wbuf, wo), (3, &self.arena, 0)],
            (nvec, 1),
            TPG,
            w * 2,
        )
    }

    fn add(&self, rec: &mut Rec, a: u32, b: u32, y: u32, n: usize) -> Result<(), String> {
        let p = AddP { n: n as u32, a, b, y };
        self.go(rec, "add", Group::Other, &self.k.add, &p, &[(1, &self.arena, 0)], (n.div_ceil(TPG), 1), TPG, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn mix(
        &self,
        rec: &mut Rec,
        lab: &'static str,
        r0: usize,
        nr: usize,
        alpha: &[f32],
        wo: usize,
        dst: u32,
    ) -> Result<(), String> {
        let d = self.cfg.hidden;
        let p = MixP {
            d: d as u32,
            src: (r0 * 4 * d) as u32,
            ss: (4 * d) as u32,
            dst,
            ds: d as u32,
            eps: self.cfg.eps,
            a: [alpha[0], alpha[1], alpha[2], alpha[3]],
        };
        self.go(
            rec,
            lab,
            Group::Other,
            &self.k.mix,
            &p,
            &[(1, &self.arena, 0), (2, &self.wbuf, wo), (3, &self.taps, 0)],
            (nr, 1),
            TPG,
            0,
        )
    }

    /// Encode pushing `n` rows (already copied into `self.taps[0..n]`) for positions `first..first + n`
    /// into `slot.store`, computing `arena[p.frnn]` for position `first + n - 1`.
    fn encode_push_chunk(
        &self,
        rec: &mut Rec,
        slot: &MtpSlotState,
        first: usize,
        n: usize,
        bytes: &mut usize,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let (d, kvd) = (c.hidden, c.kv_heads * c.head_dim);
        self.rope_table(self.p.cs_push, first, n);
        let a = &self.arena;
        let end = first + n;
        for b0 in (0..n).step_by(NR) {
            let nr = NR.min(n - b0);
            let pos0 = first + b0;
            for (l, ly) in self.layers.iter().enumerate() {
                let (kc, vc, cap) = slot.store_at[l];
                if pos0 + nr + cap <= end {
                    continue;
                }
                self.mix(rec, "push.mix", b0, nr, &self.alpha[l], ly.dflare_norm, self.p.mixed)?;
                self.gemv(
                    rec,
                    "push.kv",
                    (a, self.p.mixed, d),
                    &self.wbuf,
                    &[(ly.k_ctx, kvd, self.p.pk, kvd), (ly.v_ctx, kvd, self.p.pv, kvd)],
                    d,
                    nr,
                )?;
                let p = StoreP {
                    k: self.p.pk,
                    v: self.p.pv,
                    cs: self.p.cs_push + (b0 * 128) as u32,
                    kc: kc as u32,
                    vc: vc as u32,
                    cap: cap as u32,
                    pos0: pos0 as u32,
                    eps: c.eps,
                };
                self.go(
                    rec,
                    "push.store",
                    Group::Other,
                    &self.k.store,
                    &p,
                    &[(1, a, 0), (2, &self.wbuf, ly.k_norm_ctx), (3, &slot.store, 0)],
                    (c.kv_heads, nr),
                    64,
                    0,
                )?;
                *bytes += 2 * kvd * d * 2;
            }
        }
        self.mix(rec, "push.frnn", n - 1, 1, &self.alpha[c.layers], self.markov_norm, self.p.frnn)?;
        Ok(())
    }

    /// Flush all pending staged taps of `slot` into `slot.store` (in chunks of at most `opts.push_max`),
    /// updating `slot.bk.ctx_hi`, `slot.bk.frnn`, checkpoint backups, and `last_undo`.
    pub fn flush_slot(&mut self, eng: &Engine, slot: &mut MtpSlotState) -> Result<f64, String> {
        let Some((mut first, data)) = slot.bk.pending.take() else {
            return Ok(0.0);
        };
        let w = 4 * self.cfg.hidden;
        let total_rows = data.len() / w;
        let mut gpu_s = 0.0;
        let mut done = 0usize;
        while done < total_rows {
            let take = self.opts.push_max.min(total_rows - done);
            {
                let view = MetalStoreView {
                    store: &slot.store,
                    store_at: &slot.store_at,
                    windows: &slot.windows,
                    kvd: slot.kvd,
                    el_bytes: slot.store_fmt.bytes(),
                };
                slot.bk.before_push(&view, first, take);
            }
            {
                let t = metal::buffer_slice_mut::<f32>(&self.taps, self.opts.push_max * w);
                t[..take * w].copy_from_slice(&data[done * w..(done + take) * w]);
            }
            let mut rec = Rec::new(&eng.gpu.queue, false);
            let mut bytes = 0usize;
            self.encode_push_chunk(&mut rec, slot, first, take, &mut bytes)?;
            self.labels.borrow_mut().clear();
            let (times, ..) = rec.finish()?;
            gpu_s += times.iter().map(|t| t.1).sum::<f64>();
            let a = metal::buffer_slice::<f32>(&self.arena, self.p.floats);
            let frnn = &a[self.p.frnn as usize..self.p.frnn as usize + self.cfg.hidden];
            first += take;
            done += take;
            slot.bk.after_push(first, frnn);
        }
        Ok(gpu_s)
    }

    /// Run one drafter proposal for `slot` at anchor `(anchor, m)` with `steps in 1..=7`.
    /// - Piggybacks any pending taps (`<= push_max` rows) into the same command buffer.
    /// - In `DraftMode::Greedy`: runs `mtp_fold` + `mtp_pick`.
    /// - In `DraftMode::Sampled { inv_t, .. }`: runs `mtp_fold_sampled` + `mtp_pick_sampled` using
    ///   `seeds[0..steps]` and writes step `s` softcapped logits to `self.sampled_logits(s)`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_slot(
        &mut self,
        eng: &Engine,
        slot: &mut MtpSlotState,
        anchor: u32,
        m: usize,
        steps: usize,
        mode: DraftMode,
        seeds: &[u64],
        dbg_step0: bool,
    ) -> Result<Out, String> {
        let t0 = Instant::now();
        let hi = slot.bk.hi();
        if hi != m {
            return Err(format!("anchor at {m} needs context 0..{m}; slot holds 0..{hi}"));
        }
        if anchor as usize >= self.valid {
            return Err(format!("anchor {anchor} is outside vocabulary {}", self.valid));
        }
        if !(1..=self.cfg.k()).contains(&steps) {
            return Err(format!("steps {steps} outside 1..={}", self.cfg.k()));
        }
        if matches!(mode, DraftMode::Sampled { .. }) && seeds.len() < steps {
            return Err(format!("sampled propose needs {steps} seeds, got {}", seeds.len()));
        }

        // If pending exceeds one push_max chunk, flush leading chunks first so the final <= push_max
        // rows piggyback into this propose command buffer.
        let w = 4 * self.cfg.hidden;
        let pending_tail = if let Some((first, mut data)) = slot.bk.pending.take() {
            let total_rows = data.len() / w;
            if total_rows > self.opts.push_max {
                let rem = total_rows % self.opts.push_max;
                let keep = if rem == 0 { self.opts.push_max } else { rem };
                let flush_n = total_rows - keep;
                let tail = data.split_off(flush_n * w);
                slot.bk.pending = Some((first, data));
                self.flush_slot(eng, slot)?;
                Some((first + flush_n, tail))
            } else {
                Some((first, data))
            }
        } else {
            None
        };

        self.labels.borrow_mut().clear();
        let c = self.cfg.clone();
        let (d, qd, kvd, r) = (c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim, c.rank);
        let mut rec = Rec::new(&eng.gpu.queue, self.profile);
        let mut bytes = 0usize;

        let push_info = if let Some((first, data)) = pending_tail {
            let n = data.len() / w;
            {
                let view = MetalStoreView {
                    store: &slot.store,
                    store_at: &slot.store_at,
                    windows: &slot.windows,
                    kvd: slot.kvd,
                    el_bytes: slot.store_fmt.bytes(),
                };
                slot.bk.before_push(&view, first, n);
            }
            {
                let t = metal::buffer_slice_mut::<f32>(&self.taps, self.opts.push_max * w);
                t[..n * w].copy_from_slice(&data);
            }
            self.encode_push_chunk(&mut rec, slot, first, n, &mut bytes)?;
            Some((first + n, n))
        } else {
            // No push this cycle: load this slot's saved `frnn` into the shared arena!
            if m > 0 {
                let a = metal::buffer_slice_mut::<f32>(&self.arena, self.p.floats);
                a[self.p.frnn as usize..self.p.frnn as usize + d].copy_from_slice(&slot.bk.frnn);
            }
            None
        };
        let push_rows = push_info.map_or(0, |x| x.1);

        {
            let ints = metal::buffer_slice_mut::<u32>(&self.ints, self.p.ints);
            ints[self.p.tok as usize] = anchor;
            ints[self.p.prev as usize] = anchor;
        }
        self.rope_table(self.p.cs, m, NR);
        let (pp, a) = (&self.p, &self.arena);
        let el = self.opts.store.bytes();
        self.embed(eng, &mut rec)?;

        let mut ctx_keys = Vec::new();
        for (l, ly) in self.layers.iter().enumerate() {
            let xin = if l == 0 { pp.x0 } else { pp.h };
            self.rms(&mut rec, "rms", xin, d, pp.n, d, ly.input_norm, NR)?;
            self.gemv(
                &mut rec,
                "qkv",
                (a, pp.n, d),
                &self.wbuf,
                &[(ly.wq, qd, pp.q, qd), (ly.wk, kvd, pp.k, kvd), (ly.wv, kvd, pp.v, kvd)],
                d,
                NR,
            )?;
            let qp = QkP { src: pp.q, ss: qd as u32, dst: pp.qn, ds: qd as u32, ring: 0, pos0: 0, cs: pp.cs, eps: c.eps };
            self.go(&mut rec, "qk", Group::Other, &self.k.qk, &qp, &[(1, a, 0), (2, &self.wbuf, ly.q_norm), (3, a, 0)], (c.heads, NR), 64, 0)?;
            let kp_qk = QkP { src: pp.k, ss: kvd as u32, dst: pp.kn, ds: kvd as u32, ring: 0, pos0: 0, cs: pp.cs, eps: c.eps };
            self.go(&mut rec, "qk", Group::Other, &self.k.qk, &kp_qk, &[(1, a, 0), (2, &self.wbuf, ly.k_norm), (3, a, 0)], (c.kv_heads, NR), 64, 0)?;
            let lo = self.opts.windows[l].map_or(0, |win| m.saturating_sub(win));
            let (kc, vc, cap) = slot.store_at[l];
            let ck = m - lo;
            ctx_keys.push(ck);
            let total = ck + NR;
            let nsplit = total.div_ceil(KEYS_PER).clamp(1, NSMAX);
            let kp = total.div_ceil(nsplit);
            let ap = AttnP {
                m: m as u32,
                lo: lo as u32,
                c: ck as u32,
                cap: cap as u32,
                q: pp.qn,
                k: pp.kn,
                v: pp.v,
                kc: kc as u32,
                vc: vc as u32,
                part: pp.part,
                nsplit: nsplit as u32,
                kp: kp as u32,
                out: pp.att,
                scale: (c.head_dim as f32).powf(-0.5),
            };
            let alab = ["attn.l0", "attn.l1", "attn.l2"].get(l).copied().unwrap_or("attn");
            self.go(&mut rec, alab, Group::AttnCore, &self.k.attn, &ap, &[(1, a, 0), (4, &slot.store, 0)], (c.kv_heads, nsplit), TPG, 2 * ck * kvd * el)?;
            self.go(&mut rec, "merge", Group::AttnCore, &self.k.merge, &ap, &[(1, a, 0)], (c.heads, NR), 32, 0)?;
            self.gemv(&mut rec, "o", (a, pp.att, qd), &self.wbuf, &[(ly.wo, d, pp.o, d)], qd, NR)?;
            self.add(&mut rec, xin, pp.o, pp.h, NR * d)?;
            self.rms(&mut rec, "rms", pp.h, d, pp.n2, d, ly.post_norm, NR)?;
            let ni = c.inter as u32;
            let gp = GemvP {
                n: ni,
                k: d as u32,
                nr: NR as u32,
                x: pp.n2,
                xs: d as u32,
                ring: 0,
                pos0: 0,
                s1: ni,
                s2: ni,
                rmask: 0,
                y: [pp.act, 0, 0],
                ys: [ni, 0, 0],
            };
            self.go(&mut rec, "glu", Group::AttnWeights, &self.k.glu, &gp, &[(1, a, 0), (2, &self.wbuf, ly.gate), (3, a, 0), (4, &self.wbuf, ly.up)], (c.inter.div_ceil(RPG), 1), TPG, 2 * c.inter * d * 2)?;
            self.gemv(&mut rec, "down", (a, pp.act, c.inter), &self.wbuf, &[(ly.down, d, pp.f, d)], c.inter, NR)?;
            self.add(&mut rec, pp.h, pp.f, pp.h, NR * d)?;
            bytes += 2 * (qd * d + 2 * kvd * d + d * qd + 3 * c.inter * d) + 2 * ck * kvd * el;
        }

        // Final norm and raw LM head over the `steps` proposal rows (saves work when steps < 7).
        self.rms(&mut rec, "norm", pp.h + d as u32, d, pp.hb, pp.hblk, self.norm, steps)?;
        self.encode_unembed_rows(eng, &mut rec, steps, &mut bytes)?;

        // Markov chain (`steps` steps).
        let hy = round_up(d, 4) as u32;
        let w5 = 2 * r + 2 * d;
        let fel = self.opts.fold.bytes();
        let softcap = eng.cfg.final_softcap;
        for s in 0..steps {
            let cp = ChainInP {
                inp: pp.inp,
                prev: pp.prev,
                row: pp.hb + (s * pp.hblk) as u32,
                frnn: if m > 0 { pp.frnn } else { NONE },
                first: (s == 0) as u32,
                r: r as u32,
                d: d as u32,
            };
            self.go(&mut rec, "chain.in", Group::Other, &self.k.chain_in, &cp, &[(1, a, 0), (2, &self.wbuf, self.w1), (8, &self.ints, 0)], (1, 1), TPG, r * 2)?;
            self.gemv(&mut rec, "rnn_proj", (a, pp.inp, w5), &self.wbuf, &[(self.rnn, 3 * r, pp.proj, 3 * r)], w5, 1)?;
            let gp = GatesP { proj: pp.proj, inp: pp.inp, lat: pp.lat, r: r as u32 };
            self.go(&mut rec, "gates", Group::Other, &self.k.gates, &gp, &[(1, a, 0), (2, &self.wbuf, self.rnn_bias)], (1, 1), r.max(32), 0)?;
            let fbytes = self.valid * r * fel + self.valid * 8;
            let pick_p = PickP { part: pp.fpart, npart: pp.nfold as u32, out: pp.ids, prev: pp.prev, qout: pp.qout, s: s as u32 };
            match mode {
                DraftMode::Greedy => {
                    let fp = FoldP {
                        n: self.valid as u32,
                        lat: pp.lat,
                        base: pp.hb + (s * pp.hblk) as u32 + hy,
                        part: pp.fpart,
                        dbg: if dbg_step0 && s == 0 { pp.sampled_lg } else { NONE },
                        cap: softcap,
                    };
                    self.go(&mut rec, "fold", Group::Experts, &self.k.fold, &fp, &[(1, a, 0), (2, &self.fold, 0), (3, &self.fold_bias, 0)], (pp.nfold, 1), TPG, fbytes)?;
                    self.go(&mut rec, "pick", Group::Experts, &self.k.pick, &pick_p, &[(1, a, 0), (8, &self.ints, 0)], (1, 1), TPG, 0)?;
                }
                DraftMode::Sampled { inv_t, .. } => {
                    let seed = seeds[s];
                    let fp = FoldSampledP {
                        n: self.valid as u32,
                        lat: pp.lat,
                        base: pp.hb + (s * pp.hblk) as u32 + hy,
                        part: pp.fpart,
                        out_lg: pp.sampled_lg + (s * pp.lg_stride) as u32,
                        cap: softcap,
                        inv_t,
                        seed_lo: seed as u32,
                        seed_hi: (seed >> 32) as u32,
                    };
                    self.go(&mut rec, "fold.sampled", Group::Experts, &self.k.fold_sampled, &fp, &[(1, a, 0), (2, &self.fold, 0), (3, &self.fold_bias, 0)], (pp.nfold, 1), TPG, fbytes)?;
                    self.go(&mut rec, "pick.sampled", Group::Experts, &self.k.pick_sampled, &pick_p, &[(1, a, 0), (8, &self.ints, 0)], (1, 1), TPG, 0)?;
                }
            }
            bytes += 3 * r * w5 * 2 + fbytes + r * 2;
        }

        let dispatches = rec.dispatched();
        let nk = rec.take_kernels().len();
        let (times, ..) = rec.finish()?;
        let labels = std::mem::take(&mut *self.labels.borrow_mut());
        let kernels: Vec<(&'static str, f64, usize)> = if nk == times.len() && labels.len() == times.len() {
            labels.iter().zip(&times).map(|(l, t)| (l.0, t.1, l.1)).collect()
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

        let arena = metal::buffer_slice::<f32>(&self.arena, self.p.floats);
        if let Some((new_hi, _)) = push_info {
            let frnn = &arena[self.p.frnn as usize..self.p.frnn as usize + d];
            slot.bk.after_push(new_hi, frnn);
        }
        let ids = metal::buffer_slice::<u32>(&self.ints, self.p.ints)[self.p.ids as usize..][..steps].to_vec();
        let q = arena[self.p.qout as usize..][..steps].to_vec();
        if let Some(&bad) = ids.iter().find(|&&x| x as usize >= self.valid) {
            return Err(format!("MTP chain returned id {bad} outside vocabulary {}", self.valid));
        }
        let step1 = dbg_step0.then(|| arena[self.p.sampled_lg as usize..][..self.valid].to_vec());
        self.last = CycleStats { gpu_s, wall_s: t0.elapsed().as_secs_f64(), push_rows, ctx_keys, dispatches, bytes, groups, kernels };
        Ok(Out { ids, q, step1 })
    }
}

// -------------------------------------------------------------------------------------------------
// Single-stream convenience wrapper (`Mtp<'e>` for `spec::mtp::MtpMetal`)

pub struct Mtp<'e> {
    pub eng: &'e Engine<'e>,
    pub model: MtpModel,
    pub slot: MtpSlotState,
    pub steps: usize,
    pub dbg: bool,
}

impl<'e> Mtp<'e> {
    pub fn load_gpu(eng: &'e Engine<'e>, dst: &SafeTensors, cfg: DraftConfig, opts: Opts) -> Result<Mtp<'e>, String> {
        let steps = cfg.k();
        let model = MtpModel::load_gpu(eng, dst, cfg, opts)?;
        let slot = model.alloc_slot(eng)?;
        Ok(Mtp { eng, model, slot, steps, dbg: false })
    }

    pub fn from_cpu(eng: &'e Engine<'e>, dst: &SafeTensors, cpu: &Drafter, opts: Opts) -> Result<Mtp<'e>, String> {
        let steps = cpu.cfg.k();
        let model = MtpModel::from_cpu(eng, dst, cpu, opts)?;
        let slot = model.alloc_slot(eng)?;
        Ok(Mtp { eng, model, slot, steps, dbg: false })
    }

    pub fn reset(&mut self) {
        self.slot.reset();
    }

    pub fn stage(&mut self, first: usize, taps: &[f32]) -> Result<(), String> {
        self.slot.stage(first, taps)
    }

    pub fn flush(&mut self) -> Result<f64, String> {
        self.model.flush_slot(self.eng, &mut self.slot)
    }

    pub fn propose(&mut self, anchor: u32, m: usize) -> Result<Out, String> {
        self.model.propose_slot(self.eng, &mut self.slot, anchor, m, self.steps, DraftMode::Greedy, &[], self.dbg)
    }
}
