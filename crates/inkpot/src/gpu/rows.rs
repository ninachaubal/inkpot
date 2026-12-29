//! Multi-row twins of the decode kernels (`shaders/rows.metal`), and the benchmark probe that
//! times them on real weights. A B-row
//! kernel takes up to 8 rows in one dispatch, each row's activations in its own arena block (`base[k]`
//! floats into the arena); each row's arithmetic is the one-row kernel's, so its bits are too (the tests
//! in `tests_b1` check this on the device).

use std::collections::BTreeMap;
use std::time::Instant;

use objc2::rc::Retained;
use serde_json::{Value, json};

use super::engine::{Dispatch, Engine, Group, NONE, RPG, Rec, Session, StepStats, TPG};
use super::weights::{Conv, T};
use crate::metal::{self, Buffer, Gpu, Library, Pipeline};

/// The B-row kernels at NR = 2, 4, 8 rows, and the one-row kernels they twin (the same library's
/// functions, for the tests and the probe).
pub(crate) struct RowKernels {
    gemv_px: [Pipeline; 3],
    /// C1: the three dense twins with two weight rows a simdgroup, from `dq` rows up (INKPOT_C1_DQ, default 3:
    /// at B = 2 one row a simdgroup was faster; 1 takes them at every B, 9 never).
    gemv_pxq: [Pipeline; 3],
    /// C2: the head's two-row twin with its capped epilogues side by side (INKPOT_C2_HEAD: par, the default; serial).
    gemv_pxp: [Pipeline; 3],
    pub(crate) head_par: bool,
    /// C2: the router's GEMV for B > 4 rows as two dispatches of up to 4 rows (twice the threadgroups of its 128
    /// weight rows; INKPOT_C2_ROUTER: split, one).
    pub(crate) router_split: bool,
    multi_preq: [Pipeline; 3],
    gemv_conv_pxq: [Pipeline; 3],
    /// C2 N1d: gemv_conv_pxq with its epilogues side by side (lane 2k + h: row k, weight row r + h), for rows of
    /// separate sessions; `conv_par` (INKPOT_C2_CONV: par, the default; serial) picks it. Rows of one session need serial.
    gemv_conv_pxp: [Pipeline; 3],
    pub(crate) conv_par: bool,
    dq: usize,
    /// Attempt 5: gemv_multi in two passes (the rows' normed inputs, then a plain GEMV).
    multi_norm: Pipeline,
    multi_pre: [Pipeline; 3],
    gemv_conv_px: [Pipeline; 3],
    gemv_px1: Pipeline,
    gemv_conv_px1: Pipeline,
    gemv_multi_px1: Pipeline,
    /// C2 item 3: attn_rows for the rows of separate sessions in one dispatch, and the one-row kernel (tests).
    attn_rows_rows: Pipeline,
    attn_rows1: Pipeline,
    /// C1: the grouped expert kernels and route_topk's row twin (`gpu::grouped`).
    pub(crate) grouped: super::grouped::GroupKernels,
    /// S1a: the verify's kernels (`gpu::verify`): the attention core and merge for the rows of one session (Z2's
    /// R3b; `_d128` the head size fixed at 128), and the conv snapshot and commit.
    pub(crate) attn_vrows: Pipeline,
    pub(crate) attn_vrows_d128: Pipeline,
    pub(crate) merge_vrows: Pipeline,
    pub(crate) conv_snap: Pipeline,
    pub(crate) conv_commit: Pipeline,
    /// Each pipeline's kernel name, for the per-kernel profile.
    pub(crate) names: Vec<(usize, &'static str)>,
}

/// S1a: how `replay_rows_as` takes the rows of ONE session (the verify's N consecutive positions): what writes
/// the conv state walks the rows in order (the serial gemv_conv_px epilogue, experts_w2_combine_serial), attn_rows
/// runs row by row (never attn_rows_rows), and `core` (A2) takes the rows' attention cores and merges as one dispatch
/// each (attention_gqa_vrows, `d128` its head-size-128 form); without it (A1) each row runs its own, in row order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OneSession {
    pub(crate) core: bool,
    pub(crate) d128: bool,
}

impl RowKernels {
    /// gemv_conv_px's twin for b rows of a `rows`-row matrix, and its threadgroups.
    /// The head's two-row twin for b rows (its epilogues side by side or serial).
    fn head_q(&self, b: usize, par: bool) -> &Pipeline {
        if par { &self.gemv_pxp[nr_index(b)] } else { &self.gemv_pxq[nr_index(b)] }
    }

    fn conv_kernel(&self, b: usize, rows: usize) -> (&Pipeline, usize) {
        self.conv_kernel_as(b, rows, self.conv_par)
    }

    /// conv_kernel with the two-row form's epilogues side by side (`par`) or serial.
    fn conv_kernel_as(&self, b: usize, rows: usize, par: bool) -> (&Pipeline, usize) {
        if b >= self.dq {
            (if par { &self.gemv_conv_pxp[nr_index(b)] } else { &self.gemv_conv_pxq[nr_index(b)] }, rows.div_ceil(2 * RPG))
        } else {
            (&self.gemv_conv_px[nr_index(b)], rows.div_ceil(RPG))
        }
    }

    pub(crate) fn new(gpu: &Gpu, lib: &Library) -> Result<RowKernels, String> {
        let mut names = Vec::new();
        let mut p = |n: &'static str| -> Result<Pipeline, String> {
            let pl = gpu.pipeline(lib, n)?;
            names.push((Retained::as_ptr(&pl) as *const () as usize, n));
            Ok(pl)
        };
        Ok(RowKernels {
            gemv_px: [p("gemv_px_rows2")?, p("gemv_px_rows4")?, p("gemv_px_rows8")?],
            gemv_pxq: [p("gemv_px_rowsq2")?, p("gemv_px_rowsq4")?, p("gemv_px_rowsq8")?],
            gemv_pxp: [p("gemv_px_rowsp2")?, p("gemv_px_rowsp4")?, p("gemv_px_rowsp8")?],
            router_split: match std::env::var("INKPOT_C2_ROUTER").as_deref() {
                Err(_) | Ok("one") => false,
                Ok("split") => true,
                Ok(v) => return Err(format!("INKPOT_C2_ROUTER takes split or one, not {v:?}")),
            },
            head_par: match std::env::var("INKPOT_C2_HEAD").as_deref() {
                Err(_) | Ok("par") => true,
                Ok("serial") => false,
                Ok(v) => return Err(format!("INKPOT_C2_HEAD takes par or serial, not {v:?}")),
            },
            multi_preq: [p("gemv_multi_pre_rowsq2")?, p("gemv_multi_pre_rowsq4")?, p("gemv_multi_pre_rowsq8")?],
            gemv_conv_pxq: [p("gemv_conv_px_rowsq2")?, p("gemv_conv_px_rowsq4")?, p("gemv_conv_px_rowsq8")?],
            gemv_conv_pxp: [p("gemv_conv_px_rowsp2")?, p("gemv_conv_px_rowsp4")?, p("gemv_conv_px_rowsp8")?],
            // C2's default: N1d, for rows of separate sessions (S1's rows of one session need serial).
            conv_par: match std::env::var("INKPOT_C2_CONV").as_deref() {
                Ok("serial") => false,
                Err(_) | Ok("par") => true,
                Ok(v) => return Err(format!("INKPOT_C2_CONV takes par or serial, not {v:?}")),
            },
            dq: match std::env::var("INKPOT_C1_DQ") {
                Err(_) => 3,
                Ok(v) => match v.parse::<usize>() {
                    Ok(x) if (1..=9).contains(&x) => x,
                    _ => return Err(format!("INKPOT_C1_DQ takes the smallest B for the two-row form, 1 to 9, not {v:?}")),
                },
            },
            multi_norm: p("gemv_multi_norm_rows")?,
            multi_pre: [p("gemv_multi_pre_rows2")?, p("gemv_multi_pre_rows4")?, p("gemv_multi_pre_rows8")?],
            gemv_conv_px: [p("gemv_conv_px_rows2")?, p("gemv_conv_px_rows4")?, p("gemv_conv_px_rows8")?],
            gemv_conv_px1: p("gemv_conv_px")?,
            gemv_px1: p("gemv_px")?,
            gemv_multi_px1: p("gemv_multi_px")?,
            attn_rows_rows: p("attn_rows_rows")?,
            attn_rows1: p("attn_rows")?,
            grouped: super::grouped::GroupKernels::new(&mut p)?,
            attn_vrows: p("attention_gqa_vrows")?,
            attn_vrows_d128: p("attention_gqa_vrows_d128")?,
            merge_vrows: p("attention_merge_vrows")?,
            conv_snap: p("vr_conv_snap")?,
            conv_commit: p("vr_conv_commit")?,
            names,
        })
    }
}

/// The arena and integer buffers of a B-row step: one block of each per row, in the decode arena's
/// layout (so a row's one-row dispatches run unchanged, their arena bound at the row's block).
pub struct Rows {
    pub arena: Buffer,
    pub ints: Buffer,
    pub bmax: usize,
    /// A row's block, in floats (arena) and u32s (ints).
    pub block: usize,
    pub ints_block: usize,
}

impl Rows {
    /// Row k's softcapped logits (unpadded) after a step with the head.
    pub fn logits<'r>(&'r self, eng: &Engine, k: usize) -> &'r [f32] {
        let o = k * self.block + eng.plan.head.logits as usize;
        &metal::buffer_slice::<f32>(&self.arena, self.block * self.bmax)[o..o + eng.cfg.unpadded_vocab]
    }

    /// The experts row k chose at visit `vi` in the last step, in rank order.
    pub fn chosen(&self, eng: &Engine, k: usize, vi: usize) -> Vec<usize> {
        let o = k * self.ints_block + eng.plan.visits[vi].ids as usize;
        metal::buffer_slice::<u32>(&self.ints, self.ints_block * self.bmax)[o..o + eng.cfg.top_k].iter().map(|&e| e as usize).collect()
    }
}

/// Which captured dispatches have a B-row twin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Twin {
    Head,
    Multi,
    /// gemv_conv_px: the rows' parameters differ in s_in and s_out (their parities), and each row's conv
    /// buffer is its session's.
    Conv,
    /// C1: norm_gemv_px (the MLP norm and the router), in two passes as gemv_multi.
    Router,
    /// C1: route_topk and the experts' w13 and w2, grouped (`gpu::grouped`).
    Grouped(super::grouped::Kind),
    /// A row grid of a small kernel (GroupKernels::grid's index).
    Grid(usize),
    /// C2 item 3: attn_rows of separate sessions (each row its parameters, conv state and KV cache).
    AttnRows,
    /// S1a A2: attention_gqa (and its merge) of the rows of one session, one dispatch each.
    Core,
}

/// gemv_conv_px's parameters (GemvConvP: 11 words, s_in and s_out at 5 and 6) and the rows'.
#[repr(C)]
#[derive(Clone, Copy)]
struct GemvConvRowsP {
    rows: u32,
    cols: u32,
    x: u32,
    y: u32,
    yc: u32,
    s_in0: u32,
    s_out0: u32,
    resid: u32,
    sum: u32,
    has_resid: u32,
    div: f32,
    nr: u32,
    base: [u32; 8],
    s_in: [u32; 8],
    s_out: [u32; 8],
}

/// The kernel instance (NR = 2, 4 or 8) for `n` rows.
fn nr_index(n: usize) -> usize {
    assert!((1..=8).contains(&n), "a B-row kernel takes 1 to 8 rows, not {n}");
    match n {
        1..=2 => 0,
        3..=4 => 1,
        _ => 2,
    }
}

/// `gemv_px`'s parameters (`GemvP`) and the rows'.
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

/// `gemv_multi_px`'s parameters (`GemvMPx`: the one-row kernel reads this prefix) and the rows'.
#[repr(C)]
#[derive(Clone, Copy)]
struct GemvMRows {
    cols: u32,
    n: u32,
    start: [u32; 9],
    rows: [u32; 8],
    src: [u32; 8],
    x: [u32; 8],
    y: [u32; 8],
    wsel: [u32; 8],
    eps: f32,
    packed: u32,
    nr: u32,
    base: [u32; 8],
}

/// The normed-input pass's parameters: each distinct (source, norm weight, x) of the jobs (at most the 8
/// jobs'; a visit has 1 or 3), and the rows'.
#[repr(C)]
#[derive(Clone, Copy)]
struct NormRowsP {
    cols: u32,
    n: u32,
    src: [u32; 8],
    wsel: [u32; 8],
    x: [u32; 8],
    eps: f32,
    nr: u32,
    base: [u32; 8],
}

/// One gemv_multi job: (matrix, rows, the norm's input, its weight (of the norms), x, y), as `Engine::gemv_multi`.
pub(crate) type MultiJob<'w> = (&'w T, usize, u32, usize, u32, u32);

impl Engine<'_> {
    /// Buffers for B-row steps of up to `bmax` rows.
    pub fn rows(&self, bmax: usize) -> Result<Rows, String> {
        assert!((1..=8).contains(&bmax));
        let block = self.plan.arena_floats.div_ceil(64) * 64;
        let ints_block = self.plan.ints.div_ceil(64) * 64;
        Ok(Rows { arena: self.gpu.buffer(4 * block * bmax)?, ints: self.gpu.buffer(4 * ints_block * bmax)?, bmax, block, ints_block })
    }

    /// One decode step of several sessions together (B1 stage B), each at its own position with its
    /// own token: every row's one-row dispatches, in one command buffer, with its arena and integers
    /// in its own block, except where a B-row twin takes all the rows in one dispatch (the head and the
    /// attention projections, packed; only when B ≥ 2). Each row's results are what `step` gives that
    /// session alone. Returns the step's stats and each row's argmax (when `head`).
    pub fn step_rows(&self, rows: &Rows, ss: &mut [&mut Session], toks: &[u32], head: bool, profile: bool) -> Result<(StepStats, Vec<Option<(u32, f32)>>), String> {
        self.step_rows_with_adapter(rows, ss, toks, head, profile, None)
    }

    /// As `step_rows`, with an optional active low-rank adapter shared by all rows in this batch.
    pub fn step_rows_with_adapter(
        &self,
        rows: &Rows,
        ss: &mut [&mut Session],
        toks: &[u32],
        head: bool,
        profile: bool,
        adapter: Option<&super::cartridge::GpuActiveAdapter>,
    ) -> Result<(StepStats, Vec<Option<(u32, f32)>>), String> {
        let b = ss.len();
        if b == 0 || b > rows.bmax || toks.len() != b {
            return Err(format!("{b} rows for buffers of {} and {} tokens", rows.bmax, toks.len()));
        }
        let t0 = Instant::now();
        let all = metal::buffer_slice_mut::<u32>(&rows.ints, rows.ints_block * rows.bmax);
        for (k, s) in ss.iter().enumerate() {
            if s.pos >= s.max_ctx {
                return Err(format!("row {k}: position {} is past the session's {} positions", s.pos, s.max_ctx));
            }
            if toks[k] as usize >= self.cfg.vocab {
                return Err(format!("row {k}: token {} is outside the vocabulary", toks[k]));
            }
            let ints = &mut all[k * rows.ints_block..(k + 1) * rows.ints_block];
            ints[self.plan.token as usize] = toks[k];
            for (vi, vs) in self.plan.visits.iter().enumerate() {
                let f = vs.forced as usize;
                match s.forced.get(&(vi, s.pos)) {
                    Some(e) => {
                        if e.len() != self.cfg.top_k || e.iter().any(|&x| x >= self.cfg.n_experts) {
                            return Err(format!("row {k}: forced routes at visit {vi}, position {}: {e:?}", s.pos));
                        }
                        for (j, &x) in e.iter().enumerate() {
                            ints[f + j] = x as u32;
                        }
                    }
                    None => ints[f] = NONE,
                }
            }
        }
        let mut lists = Vec::with_capacity(b);
        for s in ss.iter() {
            let mut cap = Rec::new(&self.gpu.queue, false);
            cap.capture = Some(Vec::new());
            self.encode_with_adapter(&mut cap, s, head, adapter)?;
            lists.push(cap.capture.take().unwrap());
        }
        let mut rec = Rec::new(&self.gpu.queue, profile);
        self.replay_rows(&mut rec, rows, &lists, b >= 2)?;
        let encode_s = t0.elapsed().as_secs_f64();
        let kernels = rec.take_kernels();
        let (times, cbs, dispatches, mut bytes, dcount) = rec.finish()?;
        if b >= 2 {
            // C1: the grouped experts' reads, from the experts the rows chose.
            *bytes.entry(Group::Experts).or_default() += self.grouped_bytes(rows, b);
        }
        let mut kernel_gpu_s: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        if kernels.len() == times.len() {
            for (k, t) in kernels.iter().zip(&times) {
                let name = self.kernel_names.iter().chain(&self.k.rows.names).find(|x| x.0 == *k).map_or("?", |x| x.1);
                let e = kernel_gpu_s.entry(name.to_string()).or_default();
                e.0 += t.1;
                e.1 += 1;
            }
        }
        let mut st = StepStats {
            wall_s: t0.elapsed().as_secs_f64(),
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
        let mut am = vec![None; b];
        if head {
            let ia = metal::buffer_slice::<u32>(&rows.ints, rows.ints_block * rows.bmax);
            let fa = metal::buffer_slice::<f32>(&rows.arena, rows.block * rows.bmax);
            for (k, a) in am.iter_mut().enumerate() {
                *a = Some((ia[k * rows.ints_block + self.plan.head.argmax as usize], fa[k * rows.block + self.plan.head.argmax_v as usize]));
            }
        }
        for s in ss.iter_mut() {
            s.pos += 1;
        }
        Ok((st, am))
    }

    fn twin_of(&self, d: &Dispatch, one: Option<OneSession>) -> Option<Twin> {
        let ptr = Retained::as_ptr(&d.pl) as *const () as usize;
        match self.kernel_names.iter().find(|x| x.0 == ptr).map(|x| x.1) {
            // One session: attn_rows row by row (its own runs), the core a twin only with A2.
            Some("attn_rows") if one.is_some() => None,
            Some("attention_gqa") if one.is_some_and(|o| o.core) => Some(Twin::Core),
            Some("gemv_px") if d.g == Group::Head || d.g == Group::AttnWeights => Some(Twin::Head),
            Some("gemv_multi_px") => Some(Twin::Multi),
            Some("gemv_conv_px") => Some(Twin::Conv),
            Some("norm_gemv_px") if self.k.rows.grouped.on("router") => Some(Twin::Router),
            Some("attn_rows") if self.k.rows.grouped.c2_small => Some(Twin::AttnRows),
            Some(n) if d.groups.1 == 1 && self.grid_of(n).is_some() => self.grid_of(n).map(Twin::Grid),
            Some(n) => super::grouped::Kind::of(n).filter(|&k| self.k.rows.grouped.kind_on(k)).map(Twin::Grouped),
            _ => None,
        }
    }

    /// The rows' captured dispatches into `rec`: each row's run of one-row dispatches up to the next
    /// dispatch with a twin, with the arena and integers bound at its block; then (`twins`) the twin over
    /// all rows, or else each row's own. A row's dispatches stay in its order; rows touch disjoint state.
    fn replay_rows(&self, rec: &mut Rec, rows: &Rows, lists: &[Vec<Dispatch>], twins: bool) -> Result<(), String> {
        self.replay_rows_as(rec, rows, lists, twins, None)
    }

    /// replay_rows; `one`: the rows are N consecutive positions of ONE session (S1a's verify; `OneSession`). With A2
    /// (`core`) the lists must not hold the merges after the cores (the core twin runs them).
    pub(crate) fn replay_rows_as(&self, rec: &mut Rec, rows: &Rows, lists: &[Vec<Dispatch>], twins: bool, one: Option<OneSession>) -> Result<(), String> {
        let b = lists.len();
        let same = |x: &Buffer, y: &Buffer| Retained::as_ptr(x) == Retained::as_ptr(y);
        let emit = |rec: &mut Rec, d: &Dispatch, k: usize| -> Result<(), String> {
            let binds: Vec<(usize, &Buffer, usize)> = d
                .binds
                .iter()
                .map(|(i, buf, off)| {
                    if same(buf, &self.arena) {
                        (*i, &rows.arena, off + 4 * k * rows.block)
                    } else if same(buf, &self.ints) {
                        (*i, &rows.ints, off + 4 * k * rows.ints_block)
                    } else {
                        (*i, buf, *off)
                    }
                })
                .collect();
            rec.go_raw(d.g, &d.pl, &d.p, &binds, d.groups, d.threads, d.bytes)
        };
        let cuts: Vec<Vec<usize>> = lists.iter().map(|l| (0..l.len()).filter(|&i| twins && self.twin_of(&l[i], one).is_some()).collect()).collect();
        let n = cuts[0].len();
        for (k, c) in cuts.iter().enumerate() {
            let kinds = |r: usize| cuts[r].iter().map(|&i| self.twin_of(&lists[r][i], one)).collect::<Vec<_>>();
            if c.len() != n || kinds(k) != kinds(0) {
                return Err(format!("row {k}'s step has other twin dispatches than row 0's"));
            }
        }
        let mut start = vec![0usize; b];
        for ci in 0..=n {
            for k in 0..b {
                let end = if ci < n { cuts[k][ci] } else { lists[k].len() };
                for d in &lists[k][start[k]..end] {
                    emit(rec, d, k)?;
                }
                start[k] = end + 1;
            }
            if ci == n {
                break;
            }
            let d0 = &lists[0][cuts[0][ci]];
            let kind = self.twin_of(d0, one).expect("a cut is a twin");
            if kind == Twin::Core {
                let ds: Vec<&Dispatch> = (0..b).map(|k| &lists[k][cuts[k][ci]]).collect();
                self.emit_core_rows(rec, rows, &ds, one.is_some_and(|o| o.d128))?;
                continue;
            }
            if kind == Twin::AttnRows {
                let ds: Vec<&Dispatch> = (0..b).map(|k| &lists[k][cuts[k][ci]]).collect();
                if !self.emit_attn_rows(rec, rows, &ds)? {
                    for k in 0..b {
                        emit(rec, &lists[k][cuts[k][ci]], k)?;
                    }
                }
                continue;
            }
            // The twin takes row 0's parameters (every row's are the same: the plan's offsets; gemv_conv_px's
            // but for the rows' parities) and the rows' bases; if any row's differ, each row runs its own.
            let vary = match kind {
                Twin::Conv => 20..28,
                Twin::Grouped(g) => g.varies(),
                _ => 0..0,
            };
            let differs = |k: usize| {
                let q = &lists[k][cuts[k][ci]].p;
                q.len() != d0.p.len() || q[..vary.start] != d0.p[..vary.start] || q[vary.end..] != d0.p[vary.end..]
            };
            if (1..b).any(differs) {
                for k in 0..b {
                    emit(rec, &lists[k][cuts[k][ci]], k)?;
                }
                continue;
            }
            if let Twin::Grouped(g) = kind {
                let ds: Vec<&Dispatch> = (0..b).map(|k| &lists[k][cuts[k][ci]]).collect();
                self.emit_grouped_as(rec, rows, g, &ds, one.is_some())?;
                continue;
            }
            if kind == Twin::Router {
                self.emit_router_rows(rec, rows, d0, b)?;
                continue;
            }
            if let Twin::Grid(gi) = kind {
                let binds: Vec<(usize, &Buffer, usize)> = d0.binds.iter().map(|(i, buf, off)| if same(buf, &self.arena) { (*i, &rows.arena, *off) } else { (*i, buf, *off) }).collect();
                let bases: Vec<u32> = (0..b).map(|k| (k * rows.block) as u32).collect();
                self.go_grid_rows(rec, d0.g, gi, &d0.p, &binds, d0.groups.0, d0.threads, &bases, d0.bytes, self.ctl_way())?;
                continue;
            }
            let mut p = d0.p.clone();
            p.extend_from_slice(&(b as u32).to_ne_bytes());
            for k in 0..8 {
                p.extend_from_slice(&(if k < b { (k * rows.block) as u32 } else { 0 }).to_ne_bytes());
            }
            if kind == Twin::Conv {
                assert_eq!(d0.p.len(), 44, "gemv_conv_px's parameters are GemvConvP");
                for k in 0..8 {
                    let q = &lists[k.min(b - 1)][cuts[k.min(b - 1)][ci]].p;
                    p.extend_from_slice(&q[20..24]);
                }
                for k in 0..8 {
                    let q = &lists[k.min(b - 1)][cuts[k.min(b - 1)][ci]].p;
                    p.extend_from_slice(&q[24..28]);
                }
                let conv_of = |k: usize| -> (&Buffer, usize) {
                    let d = &lists[k][cuts[k][ci]];
                    d.binds.iter().find(|x| x.0 == 9).map(|x| (&x.1, x.2)).expect("gemv_conv_px binds the conv state at 9")
                };
                let mut binds: Vec<(usize, &Buffer, usize)> =
                    d0.binds.iter().filter(|x| x.0 != 9).map(|(i, buf, off)| if same(buf, &self.arena) { (*i, &rows.arena, *off) } else { (*i, buf, *off) }).collect();
                for k in 0..8 {
                    let (buf, off) = conv_of(k.min(b - 1));
                    binds.push((16 + k, buf, off));
                }
                // One session: the serial epilogue (row k + 1 reads the state row k wrote, in lane 0's order).
                let nrow = u32::from_ne_bytes([d0.p[0], d0.p[1], d0.p[2], d0.p[3]]) as usize;
                let (pl, groups) = if one.is_some() { self.k.rows.conv_kernel_as(b, nrow, false) } else { self.k.rows.conv_kernel(b, nrow) };
                rec.go_raw(d0.g, pl, &p, &binds, (groups, 1), d0.threads, d0.bytes)?;
                continue;
            }
            let binds: Vec<(usize, &Buffer, usize)> = d0.binds.iter().map(|(i, buf, off)| if same(buf, &self.arena) { (*i, &rows.arena, *off) } else { (*i, buf, *off) }).collect();
            match kind {
                Twin::Head => {
                    assert_eq!(d0.p.len(), 20, "gemv_px's parameters are GemvP");
                    let rk = &self.k.rows;
                    if b >= rk.dq {
                        let rows = u32::from_ne_bytes([d0.p[0], d0.p[1], d0.p[2], d0.p[3]]) as usize;
                        rec.go_raw(d0.g, rk.head_q(b, rk.head_par), &p, &binds, (rows.div_ceil(2 * RPG), 1), d0.threads, d0.bytes)?;
                    } else {
                        rec.go_raw(d0.g, &rk.gemv_px[nr_index(b)], &p, &binds, d0.groups, d0.threads, d0.bytes)?;
                    }
                }
                Twin::Multi => {
                    assert_eq!(d0.p.len(), 212, "gemv_multi_px's parameters are GemvMPx");
                    assert_eq!(p.len(), std::mem::size_of::<GemvMRows>());
                    // SAFETY: the bytes are GemvMPx's then nr and base[8], GemvMRows' layout (all u32 / f32).
                    let q: GemvMRows = unsafe { std::ptr::read_unaligned(p.as_ptr() as *const GemvMRows) };
                    self.emit_multi_rows(rec, &q, &binds, d0.groups, d0.bytes)?;
                }
                Twin::Conv | Twin::Router | Twin::Grouped(_) | Twin::Grid(_) | Twin::AttnRows | Twin::Core => unreachable!(),
            }
        }
        Ok(())
    }

    /// The B-row gemv_multi (attempt 5): the rows' normed inputs (one threadgroup a distinct input and
    /// row), then the plain GEMV over them. `binds`: the arena at 1, the matrices at 2..9, the norms at 10..12.
    fn emit_multi_rows(&self, rec: &mut Rec, p: &GemvMRows, binds: &[(usize, &Buffer, usize)], groups: (usize, usize), bytes: usize) -> Result<(), String> {
        let mut q = NormRowsP { cols: p.cols, n: 0, src: [0; 8], wsel: [0; 8], x: [0; 8], eps: p.eps, nr: p.nr, base: p.base };
        for j in 0..p.n as usize {
            let key = (p.src[j], p.wsel[j], p.x[j]);
            let n = q.n as usize;
            if !(0..n).any(|d| (q.src[d], q.wsel[d], q.x[d]) == key) {
                (q.src[n], q.wsel[n], q.x[n]) = key;
                q.n += 1;
            }
        }
        let rk = &self.k.rows;
        let nb: Vec<(usize, &Buffer, usize)> = binds.iter().filter(|b| b.0 == 1 || b.0 >= 10).copied().collect();
        rec.go(Group::AttnWeights, &rk.multi_norm, &q, &nb, q.n as usize * p.nr as usize, TPG, 0)?;
        let wb: Vec<(usize, &Buffer, usize)> = binds.iter().filter(|b| b.0 < 10).copied().collect();
        if p.nr as usize >= rk.dq {
            // Two rows a simdgroup: half the padded row space's simdgroups.
            let tgs = (p.start[p.n as usize] as usize / 2).div_ceil(RPG);
            return rec.go2(Group::AttnWeights, &rk.multi_preq[nr_index(p.nr as usize)], p, &wb, (tgs, 1), TPG, bytes);
        }
        rec.go2(Group::AttnWeights, &rk.multi_pre[nr_index(p.nr as usize)], p, &wb, groups, TPG, bytes)
    }

    /// C1: norm_gemv_px (the MLP norm and the router) for the rows, in two passes as gemv_multi's twin: each
    /// row's normed input (gemv_multi_norm_rows: the one-row kernel's norm, threadgroup and x), then
    /// gemv_px_rows over them (the one-row kernel's dot on the x it forms on the fly, without a cap).
    pub(crate) fn emit_router_rows(&self, rec: &mut Rec, rows: &Rows, d0: &Dispatch, b: usize) -> Result<(), String> {
        assert_eq!(d0.p.len(), 24, "norm_gemv_px's parameters are NormGemvP");
        let w: Vec<u32> = d0.p.chunks_exact(4).map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect();
        let (d, nrow, src, x, y) = (w[0], w[1], w[2], w[3], w[4]);
        let bases: Vec<u32> = (0..b).map(|k| (k * rows.block) as u32).collect();
        let base = Self::rows_base(&bases);
        let bind = |i: usize| d0.binds.iter().find(|x| x.0 == i).map(|x| (&x.1, x.2)).expect("norm_gemv_px binds the router at 2 and the norm at 3");
        let ((rb, ro), (nb, no)) = (bind(2), bind(3));
        let q = NormRowsP { cols: d, n: 1, src: [src, 0, 0, 0, 0, 0, 0, 0], wsel: [0; 8], x: [x, 0, 0, 0, 0, 0, 0, 0], eps: f32::from_bits(w[5]), nr: b as u32, base };
        let rk = &self.k.rows;
        rec.go(Group::Experts, &rk.multi_norm, &q, &[(1, &rows.arena, 0), (10, nb, no), (11, nb, no), (12, nb, no)], b, TPG, 0)?;
        if rk.router_split && b > 4 {
            // Rows 0..4 and 4..b, each the same kernel's rows (each (weight row, row)'s dot unchanged).
            for (lo, hi) in [(0usize, 4usize), (4, b)] {
                let p = GemvRowsP { rows: nrow, cols: d, x, y, cap: 0.0, nr: (hi - lo) as u32, base: Self::rows_base(&bases[lo..hi]) };
                rec.go(Group::Experts, &rk.gemv_px[nr_index(hi - lo)], &p, &[(1, &rows.arena, 0), (2, rb, ro)], (nrow as usize).div_ceil(RPG), TPG, if lo == 0 { d0.bytes } else { 0 })?;
            }
            return Ok(());
        }
        let p = GemvRowsP { rows: nrow, cols: d, x, y, cap: 0.0, nr: b as u32, base };
        rec.go(Group::Experts, &rk.gemv_px[nr_index(b)], &p, &[(1, &rows.arena, 0), (2, rb, ro)], (nrow as usize).div_ceil(RPG), TPG, d0.bytes)
    }

    /// C2 item 3: the rows' attn_rows dispatches `ds` as one attn_rows_rows dispatch (each row's parameters, its
    /// arena block, its conv state at 6 + k and its KV cache at 14 + k). False (nothing emitted) when the rows'
    /// dispatches are not the same layer's (other weights, sizes or groups): then each row runs its own.
    fn emit_attn_rows(&self, rec: &mut Rec, rows: &Rows, ds: &[&Dispatch]) -> Result<bool, String> {
        let (b, d0) = (ds.len(), ds[0]);
        let same = |x: &Buffer, y: &Buffer| Retained::as_ptr(x) == Retained::as_ptr(y);
        let bind = |d: &Dispatch, i: usize| d.binds.iter().find(|x| x.0 == i).map(|x| (x.1.clone(), x.2));
        let alike = ds.iter().all(|d| {
            d.p.len() == 112
                && d.groups == d0.groups
                && d.threads == d0.threads
                && d.p[..24] == d0.p[..24]
                && (1..=5).all(|i| match (bind(d, i), bind(d0, i)) {
                    (Some((x, xo)), Some((y, yo))) => same(&x, &y) && xo == yo,
                    _ => false,
                })
                && bind(d, 9).is_some()
                && bind(d, 10).is_some()
        });
        if !alike || d0.groups.1 != 1 {
            return Ok(false);
        }
        let mut p: Vec<u8> = Vec::with_capacity(8 * 112 + 40);
        for k in 0..8 {
            p.extend_from_slice(&ds[k.min(b - 1)].p);
        }
        p.extend_from_slice(&(b as u32).to_ne_bytes());
        p.extend_from_slice(&(d0.groups.0 as u32).to_ne_bytes());
        for k in 0..8 {
            p.extend_from_slice(&(if k < b { (k * rows.block) as u32 } else { 0 }).to_ne_bytes());
        }
        let mut binds: Vec<(usize, &Buffer, usize)> = d0
            .binds
            .iter()
            .filter(|x| x.0 <= 5)
            .map(|(i, buf, off)| if same(buf, &self.arena) { (*i, &rows.arena, *off) } else { (*i, buf, *off) })
            .collect();
        for k in 0..8 {
            let d = ds[k.min(b - 1)];
            let (s, so) = d.binds.iter().find(|x| x.0 == 9).map(|x| (&x.1, x.2)).expect("attn_rows binds the conv state at 9");
            let (kv, ko) = d.binds.iter().find(|x| x.0 == 10).map(|x| (&x.1, x.2)).expect("attn_rows binds the KV cache at 10");
            binds.push((6 + k, s, so));
            binds.push((14 + k, kv, ko));
        }
        rec.go_raw(d0.g, &self.k.rows.attn_rows_rows, &p, &binds, (d0.groups.0 * b, 1), d0.threads, d0.bytes)?;
        Ok(true)
    }

    /// Tests (no model): attn_rows for B rows, each with its parameters (AttnRowsP's 28 words, offsets into its own
    /// arena block, conv state and KV cache), arena block, conv state and KV cache (f32): each row's one-row
    /// dispatch, or one attn_rows_rows dispatch (`twin`). Each row's arena block, conv state and cache after.
    #[allow(clippy::type_complexity)]
    pub fn attn_rows_on_gpu(&self, words: &[Vec<u32>], blocks: &[Vec<f32>], states: &[Vec<f32>], kvs: &[Vec<f32>], taps: (&[u16], &[u16]), scales: (&[u16], &[u16]), twin: bool) -> Result<Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>, String> {
        let b = words.len();
        let n = blocks[0].len();
        let block = n.div_ceil(64) * 64;
        let arena = self.gpu.buffer(4 * block * b)?;
        let a = metal::buffer_slice_mut::<f32>(&arena, block * b);
        for (k, x) in blocks.iter().enumerate() {
            a[k * block..k * block + n].copy_from_slice(x);
        }
        let f32buf = |v: &[f32]| -> Result<Buffer, String> {
            let x = self.gpu.buffer(4 * v.len())?;
            metal::buffer_slice_mut::<f32>(&x, v.len()).copy_from_slice(v);
            Ok(x)
        };
        let u16buf = |v: &[u16]| -> Result<Buffer, String> {
            let x = self.gpu.buffer(2 * v.len())?;
            metal::buffer_slice_mut::<u16>(&x, v.len()).copy_from_slice(v);
            Ok(x)
        };
        let ss: Vec<Buffer> = states.iter().map(|v| f32buf(v)).collect::<Result<_, _>>()?;
        let kb: Vec<Buffer> = kvs.iter().map(|v| f32buf(v)).collect::<Result<_, _>>()?;
        let (kt, vt, qs, rs) = (u16buf(taps.0)?, u16buf(taps.1)?, u16buf(scales.0)?, u16buf(scales.1)?);
        let (hq, hkv) = (words[0][0] as usize, words[0][1] as usize);
        let groups = (2 * hkv + 2 * hq).div_ceil(RPG);
        let bytes = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|x| x.to_ne_bytes()).collect() };
        let rk = &self.k.rows;
        let mut rec = Rec::new(&self.gpu.queue, false);
        if twin {
            let ds: Vec<Dispatch> = (0..b)
                .map(|k| Dispatch {
                    g: Group::Other,
                    pl: rk.attn_rows1.clone(),
                    p: bytes(&words[k]),
                    binds: vec![(1, self.arena.clone(), 0), (2, kt.clone(), 0), (3, vt.clone(), 0), (4, qs.clone(), 0), (5, rs.clone(), 0), (9, ss[k].clone(), 0), (10, kb[k].clone(), 0)],
                    groups: (groups, 1),
                    threads: TPG,
                    bytes: 0,
                })
                .collect();
            let refs: Vec<&Dispatch> = ds.iter().collect();
            let rws = Rows { arena: arena.clone(), ints: self.gpu.buffer(64)?, bmax: b, block, ints_block: 0 };
            if !self.emit_attn_rows(&mut rec, &rws, &refs)? {
                return Err("attn_rows_rows refused the rows".into());
            }
        } else {
            for k in 0..b {
                let binds = [(1, &arena, 4 * k * block), (2, &kt, 0), (3, &vt, 0), (4, &qs, 0), (5, &rs, 0), (9, &ss[k], 0), (10, &kb[k], 0)];
                rec.go_raw(Group::Other, &rk.attn_rows1, &bytes(&words[k]), &binds, (groups, 1), TPG, 0)?;
            }
        }
        rec.finish()?;
        let a = metal::buffer_slice::<f32>(&arena, block * b);
        Ok((0..b)
            .map(|k| (a[k * block..k * block + n].to_vec(), metal::buffer_slice::<f32>(&ss[k], states[k].len()).to_vec(), metal::buffer_slice::<f32>(&kb[k], kvs[k].len()).to_vec()))
            .collect())
    }

    fn rows_base(bases: &[u32]) -> [u32; 8] {
        let mut b = [0u32; 8];
        b[..bases.len()].copy_from_slice(bases);
        b
    }

    /// The head GEMV (`gemv_px` on a coded matrix) for the rows whose arena blocks start at `bases`:
    /// one B-row dispatch (`rows_kernel`), or one `gemv_px` dispatch a row.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_px_rows(&self, rec: &mut Rec, arena: &Buffer, w: (&Buffer, usize), rows: usize, cols: usize, x: u32, y: u32, cap: f32, bases: &[u32], rows_kernel: bool) -> Result<(), String> {
        self.gemv_px_rows_as(rec, arena, w, rows, cols, x, y, cap, bases, rows_kernel, self.k.rows.head_par)
    }

    /// gemv_px_rows with the two-row twin's epilogues side by side (`par`) or serial.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_px_rows_as(&self, rec: &mut Rec, arena: &Buffer, w: (&Buffer, usize), rows: usize, cols: usize, x: u32, y: u32, cap: f32, bases: &[u32], rows_kernel: bool, par: bool) -> Result<(), String> {
        let rk = &self.k.rows;
        let binds = [(1, arena, 0), (2, w.0, w.1)];
        if rows_kernel {
            let p = GemvRowsP { rows: rows as u32, cols: cols as u32, x, y, cap, nr: bases.len() as u32, base: Self::rows_base(bases) };
            if bases.len() >= rk.dq {
                return rec.go(Group::Head, rk.head_q(bases.len(), par), &p, &binds, rows.div_ceil(2 * RPG), TPG, 0);
            }
            return rec.go(Group::Head, &rk.gemv_px[nr_index(bases.len())], &p, &binds, rows.div_ceil(RPG), TPG, 0);
        }
        for &b in bases {
            let p = GemvRowsP { rows: rows as u32, cols: cols as u32, x: b + x, y: b + y, cap, nr: 1, base: [0; 8] };
            rec.go(Group::Head, &rk.gemv_px1, &p, &binds, rows.div_ceil(RPG), TPG, 0)?;
        }
        Ok(())
    }

    /// `gemv_multi` (packed jobs; raw ones as `gemv_multi_px` takes them) for the rows at `bases`: one
    /// B-row dispatch, or one `gemv_multi_px` dispatch a row. `norms`: up to three norm weights.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_multi_px_rows(&self, rec: &mut Rec, arena: &Buffer, jobs: &[MultiJob], norms: &[(&Buffer, usize)], cols: usize, bases: &[u32], rows_kernel: bool) -> Result<(), String> {
        let ws: Vec<(&Buffer, usize)> = jobs.iter().map(|j| self.wb(j.0)).collect();
        self.gemv_multi_px_rows_with(rec, arena, jobs, &ws, norms, cols, bases, rows_kernel)
    }

    /// Visit `vi`'s attention projections as `encode_visit` dispatches them: its gemv_multi jobs and norms.
    fn attn_jobs(&self, vi: usize) -> (Vec<MultiJob<'_>>, Vec<(&Buffer, usize)>) {
        let c = &self.cfg;
        let vs = &self.plan.visits[vi];
        let l = &self.w.layers[vs.layer];
        let (hq, hkv, hd) = c.attn_dims(vs.layer);
        let kvd = hkv * hd;
        let (ws, nk, nv) = if vs.sliding { (vec![&l.input_norms[0]], 0, 0) } else { (vec![&l.input_norms[0], &l.input_norms[1], &l.input_norms[2]], 1, 2) };
        let mut jobs: Vec<MultiJob> = vec![
            (&l.wq, hq * hd, vs.s[0], 0, vs.xq, vs.q),
            (&l.wr, hq * c.d_rel, vs.s[0], 0, vs.xq, vs.r),
            (&l.wgate, hq * hd, vs.s[0], 0, vs.xq, vs.gate),
            (&l.wsink, hq, vs.s[0], 0, vs.xq, vs.sinks),
            (&l.wk, kvd, vs.s[1], nk, vs.xk, vs.k),
            (&l.wv, kvd, vs.s[2], nv, vs.xv, vs.v),
        ];
        for (conv, src, wsel, x, dynw) in [(&l.k_conv, vs.s[1], nk, vs.xk, vs.dynk), (&l.v_conv, vs.s[2], nv, vs.xv, vs.dynv)] {
            if let Conv::Dynamic { proj, .. } = conv {
                jobs.push((proj, hkv * c.conv_k, src, wsel, x, dynw));
            }
        }
        (jobs, ws.iter().map(|w| self.wb(w)).collect())
    }

    /// P0 on the loaded (packed) weights: the head GEMV and every visit's gemv_multi, at B = 1, 2, 4 (and
    /// 8), as one B-row dispatch and as B one-row dispatches, `reps` command buffers each (median GPU
    /// time). The arena holds B blocks of the decode arena's size, filled with small values. Checks the
    /// B-row outputs equal the one-row ones, bit for bit, on these weights.
    pub fn p0_probe(&self, reps: usize, bs: &[usize]) -> Result<Value, String> {
        let c = &self.cfg;
        let w = &self.w;
        if w.unembed.px.is_none() {
            return Err("P0 times the packed kernels: run with --pack".into());
        }
        let block = self.plan.arena_floats.div_ceil(64) * 64;
        let bmax = bs.iter().copied().max().unwrap_or(1);
        let arena = self.gpu.buffer(4 * block * bmax)?;
        let fill = |seed: u32| {
            let a = metal::buffer_slice_mut::<f32>(&arena, block * bmax);
            let mut z = seed.wrapping_mul(2654435761) | 1;
            for v in a.iter_mut() {
                z ^= z << 13;
                z ^= z >> 17;
                z ^= z << 5;
                *v = ((z >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.25;
            }
        };
        let median = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let h = &self.plan.head;
        let d = c.hidden;
        let ub = self.wb(&w.unembed);
        let gpu_s = |rec: Rec| -> Result<f64, String> { Ok(rec.finish()?.0.iter().map(|t| t.1).sum()) };
        let visits = self.plan.visits.len();
        let mut out = json!({"reps": reps, "visits": visits, "head": [], "gemv_multi": [], "bit_for_bit": []});
        // Outputs of both ways, compared bit for bit: the head's logits and every visit's y of the jobs.
        let snapshot = |bases: &[u32], spans: &[(u32, usize)]| -> Vec<u32> {
            let a = metal::buffer_slice::<f32>(&arena, block * bmax);
            let mut v = Vec::new();
            for &b in bases {
                for &(o, n) in spans {
                    v.extend(a[(b + o) as usize..(b + o) as usize + n].iter().map(|x| x.to_bits()));
                }
            }
            v
        };
        for &b in bs {
            let bases: Vec<u32> = (0..b).map(|k| (k * block) as u32).collect();
            // The head: 8 dispatches a command buffer (both ways), so its overhead is small.
            let per = 8;
            let mut t1 = Vec::new();
            let mut tb = Vec::new();
            for r in 0..reps {
                for rows_kernel in [false, true] {
                    let mut rec = Rec::new(&self.gpu.queue, false);
                    for _ in 0..per {
                        self.gemv_px_rows(&mut rec, &arena, ub, c.unpadded_vocab, d, h.y, h.logits, c.final_softcap, &bases, rows_kernel)?;
                    }
                    let t = gpu_s(rec)? / per as f64;
                    if r > 0 {
                        (if rows_kernel { &mut tb } else { &mut t1 }).push(t);
                    }
                }
            }
            out["head"].as_array_mut().unwrap().push(json!({"b": b, "one_row_x_b_us": median(t1) * 1e6, "b_row_us": median(tb) * 1e6}));
            // Every visit's gemv_multi in one command buffer (the decode step's chain; no visit's weights
            // are read twice in a row, so nothing stays in the cache).
            let mut t1 = Vec::new();
            let mut tb = Vec::new();
            for r in 0..reps {
                for rows_kernel in [false, true] {
                    let mut rec = Rec::new(&self.gpu.queue, false);
                    for vi in 0..visits {
                        let (jobs, norms) = self.attn_jobs(vi);
                        self.gemv_multi_px_rows(&mut rec, &arena, &jobs, &norms, d, &bases, rows_kernel)?;
                    }
                    let t = gpu_s(rec)? / visits as f64;
                    if r > 0 {
                        (if rows_kernel { &mut tb } else { &mut t1 }).push(t);
                    }
                }
            }
            out["gemv_multi"].as_array_mut().unwrap().push(json!({"b": b, "one_row_x_b_us": median(t1) * 1e6, "b_row_us": median(tb) * 1e6}));
            // Bit for bit on the real weights: fresh inputs, one way, its outputs; the same inputs, the
            // other way.
            let t0 = Instant::now();
            let mut spans: Vec<(u32, usize)> = vec![(h.logits, c.unpadded_vocab)];
            for vi in 0..visits {
                let (jobs, _) = self.attn_jobs(vi);
                for &(_, rows, _, _, x, y) in &jobs {
                    spans.push((y, rows));
                    spans.push((x, d));
                }
            }
            let mut got = Vec::new();
            for rows_kernel in [false, true] {
                fill(b as u32 + 1);
                let mut rec = Rec::new(&self.gpu.queue, false);
                self.gemv_px_rows(&mut rec, &arena, ub, c.unpadded_vocab, d, h.y, h.logits, c.final_softcap, &bases, rows_kernel)?;
                for vi in 0..visits {
                    let (jobs, norms) = self.attn_jobs(vi);
                    self.gemv_multi_px_rows(&mut rec, &arena, &jobs, &norms, d, &bases, rows_kernel)?;
                }
                rec.finish()?;
                got.push(snapshot(&bases, &spans));
            }
            let differ = got[0].iter().zip(&got[1]).filter(|(x, y)| x != y).count();
            out["bit_for_bit"].as_array_mut().unwrap().push(json!({"b": b, "values": got[0].len(), "differ": differ, "s": t0.elapsed().as_secs_f64()}));
            eprintln!("p0: B = {b}: head {}, gemv_multi {}, bits {}", out["head"][out["head"].as_array().unwrap().len() - 1],
                out["gemv_multi"][out["gemv_multi"].as_array().unwrap().len() - 1], out["bit_for_bit"][out["bit_for_bit"].as_array().unwrap().len() - 1]);
        }
        // Ratios to B = 1's one-row dispatch.
        for g in ["head", "gemv_multi"] {
            let base = out[g].as_array().unwrap().iter().find(|e| e["b"] == 1).map(|e| e["one_row_x_b_us"].as_f64().unwrap());
            if let Some(t) = base {
                for e in out[g].as_array_mut().unwrap() {
                    let r = e["b_row_us"].as_f64().unwrap() / t;
                    e["b_row_over_1"] = json!((r * 1000.0).round() / 1000.0);
                    let r = e["one_row_x_b_us"].as_f64().unwrap() / t;
                    e["one_row_x_b_over_1"] = json!((r * 1000.0).round() / 1000.0);
                }
            }
        }
        Ok(out)
    }

    /// Tests (no model): `gemv_px` on a coded region for each x in `xs` (B one-row dispatches, or one
    /// B-row dispatch): each row's y.
    pub fn gemv_px_rows_on_gpu(&self, region: &[u32], rows: usize, cols: usize, xs: &[Vec<f32>], cap: f32, rows_kernel: bool) -> Result<Vec<Vec<f32>>, String> {
        self.gemv_px_rows_on_gpu_as(region, rows, cols, xs, cap, rows_kernel, self.k.rows.head_par)
    }

    /// gemv_px_rows_on_gpu with the two-row twin's epilogues side by side (`par`, C2) or serial.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_px_rows_on_gpu_as(&self, region: &[u32], rows: usize, cols: usize, xs: &[Vec<f32>], cap: f32, rows_kernel: bool, par: bool) -> Result<Vec<Vec<f32>>, String> {
        let wb = self.gpu.buffer(region.len() * 4)?;
        metal::buffer_slice_mut::<u32>(&wb, region.len()).copy_from_slice(region);
        let yo = cols.div_ceil(4) * 4;
        let block = (yo + rows + 4).div_ceil(4) * 4;
        let arena = self.gpu.buffer(4 * block * xs.len())?;
        let a = metal::buffer_slice_mut::<f32>(&arena, block * xs.len());
        for (k, x) in xs.iter().enumerate() {
            a[k * block..k * block + cols].copy_from_slice(x);
        }
        let bases: Vec<u32> = (0..xs.len()).map(|k| (k * block) as u32).collect();
        let mut rec = Rec::new(&self.gpu.queue, false);
        self.gemv_px_rows_as(&mut rec, &arena, (&wb, 0), rows, cols, 0, yo as u32, cap, &bases, rows_kernel, par)?;
        rec.finish()?;
        let a = metal::buffer_slice::<f32>(&arena, block * xs.len());
        Ok((0..xs.len()).map(|k| a[k * block + yo..k * block + yo + rows].to_vec()).collect())
    }

    /// Tests (no model): `gemv_multi_px` with every job's matrix coded (`regions`, rows each, `cols`
    /// columns) and the norm weights `norms` (BF16 bits), on each row's inputs `srcs` (one per distinct
    /// source of the jobs, `src_of[j]` the job's): B one-row dispatches, or one B-row dispatch. Each row's
    /// outputs: every job's x (the normed input) then its y.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_multi_px_rows_on_gpu(&self, regions: &[(Vec<u32>, usize)], cols: usize, norms: &[Vec<u16>], src_of: &[usize], wsel: &[usize], srcs: &[Vec<Vec<f32>>], rows_kernel: bool) -> Result<Vec<Vec<f32>>, String> {
        use super::weights::Px;
        let mut bufs: Vec<Buffer> = Vec::new();
        for (r, _) in regions {
            let b = self.gpu.buffer(r.len() * 4)?;
            metal::buffer_slice_mut::<u32>(&b, r.len()).copy_from_slice(r);
            bufs.push(b);
        }
        let mut nb: Vec<Buffer> = Vec::new();
        for n in norms {
            let b = self.gpu.buffer(n.len() * 2)?;
            metal::buffer_slice_mut::<u16>(&b, n.len()).copy_from_slice(n);
            nb.push(b);
        }
        // The arena block: the sources, then each job's x and y.
        let nsrc = srcs[0].len();
        let c4 = cols.div_ceil(4) * 4;
        let mut at = nsrc * c4;
        let mut xy = Vec::new();
        for (_, rows) in regions {
            xy.push((at, at + c4));
            at += c4 + rows.div_ceil(4) * 4;
        }
        let block = at.div_ceil(64) * 64;
        let arena = self.gpu.buffer(4 * block * srcs.len())?;
        let a = metal::buffer_slice_mut::<f32>(&arena, block * srcs.len());
        for (k, row) in srcs.iter().enumerate() {
            for (i, s) in row.iter().enumerate() {
                a[k * block + i * c4..k * block + i * c4 + cols].copy_from_slice(s);
            }
        }
        // The matrices are bound from the test's own buffers (`ws`); a T only says each is coded.
        let ts: Vec<T> = regions.iter().map(|(r, rows)| T { buf: 0, off: 0, bytes: r.len() * 4, px: Some(Px { rows: *rows, cols, seg: cols, payload: r.len() * 4 }) }).collect();
        let mut jobs: Vec<MultiJob> = Vec::new();
        for (j, (_, rows)) in regions.iter().enumerate() {
            jobs.push((&ts[j], *rows, (src_of[j] * c4) as u32, wsel[j], xy[j].0 as u32, xy[j].1 as u32));
        }
        let bases: Vec<u32> = (0..srcs.len()).map(|k| (k * block) as u32).collect();
        let norms_b: Vec<(&Buffer, usize)> = nb.iter().map(|b| (b, 0)).collect();
        let mut rec = Rec::new(&self.gpu.queue, false);
        let ws: Vec<(&Buffer, usize)> = bufs.iter().map(|b| (b, 0)).collect();
        self.gemv_multi_px_rows_with(&mut rec, &arena, &jobs, &ws, &norms_b, cols, &bases, rows_kernel)?;
        rec.finish()?;
        let a = metal::buffer_slice::<f32>(&arena, block * srcs.len());
        Ok((0..srcs.len())
            .map(|k| {
                let mut v = Vec::new();
                for (j, (_, rows)) in regions.iter().enumerate() {
                    v.extend_from_slice(&a[k * block + xy[j].0..k * block + xy[j].0 + cols]);
                    v.extend_from_slice(&a[k * block + xy[j].1..k * block + xy[j].1 + rows]);
                }
                v
            })
            .collect())
    }

    /// `gemv_multi_px_rows` with the jobs' matrices bound at `ws` (buffer, byte offset).
    #[allow(clippy::too_many_arguments)]
    fn gemv_multi_px_rows_with(&self, rec: &mut Rec, arena: &Buffer, jobs: &[MultiJob], ws: &[(&Buffer, usize)], norms: &[(&Buffer, usize)], cols: usize, bases: &[u32], rows_kernel: bool) -> Result<(), String> {
        assert!(!jobs.is_empty() && jobs.len() <= 8 && !norms.is_empty() && norms.len() <= 3 && ws.len() == jobs.len());
        let mut p = GemvMRows {
            cols: cols as u32,
            n: jobs.len() as u32,
            start: [0; 9],
            rows: [0; 8],
            src: [0; 8],
            x: [0; 8],
            y: [0; 8],
            wsel: [0; 8],
            eps: self.cfg.eps,
            packed: 0,
            nr: bases.len() as u32,
            base: Self::rows_base(bases),
        };
        let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, arena, 0)];
        let mut at = 0usize;
        for (j, &(w, rows, src, wsel, x, y)) in jobs.iter().enumerate() {
            if let Some(px) = w.px {
                assert!(px.cols == cols && px.seg == cols && rows == px.rows, "gemv {rows} × {cols} on a coded {}×{}", px.rows, px.cols);
                p.packed |= 1 << j;
            }
            (p.start[j], p.rows[j], p.src[j], p.wsel[j], p.x[j], p.y[j]) = (at as u32, rows as u32, src, wsel as u32, x, y);
            at += rows.div_ceil(RPG) * RPG;
            binds.push((2 + j, ws[j].0, ws[j].1));
        }
        for j in jobs.len()..8 {
            binds.push((2 + j, &self.dummy, 0));
        }
        for j in jobs.len()..9 {
            p.start[j] = at as u32;
        }
        for k in 0..3 {
            let (b, o) = norms[k.min(norms.len() - 1)];
            binds.push((10 + k, b, o));
        }
        let rk = &self.k.rows;
        if rows_kernel {
            return self.emit_multi_rows(rec, &p, &binds, (at / RPG, 1), 0);
        }
        for &b in bases {
            let mut q = p;
            q.nr = 1;
            for j in 0..jobs.len() {
                q.src[j] += b;
                q.x[j] += b;
                q.y[j] += b;
            }
            rec.go(Group::AttnWeights, &rk.gemv_multi_px1, &q, &binds, at / RPG, TPG, 0)?;
        }
        Ok(())
    }
}

impl Engine<'_> {
    /// Tests (no model): `gemv_conv_px` on a coded region for B rows, each with its own x, conv state
    /// (`states[k]`: two parities of 3 × rows values, in its own buffer), parity (`par[k]`: it reads that
    /// one and writes the other) and residual input. B one-row dispatches, or one B-row dispatch. Each row's
    /// y, yc and sum, then its conv state after.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_conv_px_rows_on_gpu(&self, region: &[u32], taps: &[u16], rows: usize, cols: usize, xs: &[Vec<f32>], resid: &[Vec<f32>], states: &[Vec<f32>], par: &[usize], has_resid: bool, rows_kernel: bool) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        self.gemv_conv_px_rows_on_gpu_as(region, taps, rows, cols, xs, resid, states, par, has_resid, rows_kernel, self.k.rows.conv_par)
    }

    /// gemv_conv_px_rows_on_gpu with the two-row form's epilogues side by side (`epi_par`, C2's N1d) or serial.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_conv_px_rows_on_gpu_as(&self, region: &[u32], taps: &[u16], rows: usize, cols: usize, xs: &[Vec<f32>], resid: &[Vec<f32>], states: &[Vec<f32>], par: &[usize], has_resid: bool, rows_kernel: bool, epi_par: bool) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        self.gemv_conv_px_rows_impl(region, taps, rows, cols, xs, resid, states, par, has_resid, rows_kernel, epi_par, false)
    }

    /// S1a's tests: gemv_conv_px for rows that are consecutive positions of ONE session: every row's conv state is
    /// `state` (one buffer), row k at parity `par[k]`; B one-row dispatches in row order, or the serial B-row twin (the
    /// verify's). Each row's y, yc and sum; the state after (in every row's entry).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_conv_px_one_session_on_gpu(&self, region: &[u32], taps: &[u16], rows: usize, cols: usize, xs: &[Vec<f32>], resid: &[Vec<f32>], state: &[f32], par: &[usize], has_resid: bool, rows_kernel: bool) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        self.gemv_conv_px_rows_impl(region, taps, rows, cols, xs, resid, &[state.to_vec()], par, has_resid, rows_kernel, false, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_conv_px_rows_impl(&self, region: &[u32], taps: &[u16], rows: usize, cols: usize, xs: &[Vec<f32>], resid: &[Vec<f32>], states: &[Vec<f32>], par: &[usize], has_resid: bool, rows_kernel: bool, epi_par: bool, one: bool) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        let b = xs.len();
        let st = |k: usize| if one { 0 } else { k };
        let wb = self.gpu.buffer(region.len() * 4)?;
        metal::buffer_slice_mut::<u32>(&wb, region.len()).copy_from_slice(region);
        let tb = self.gpu.buffer(taps.len() * 2)?;
        metal::buffer_slice_mut::<u16>(&tb, taps.len()).copy_from_slice(taps);
        let c4 = cols.div_ceil(4) * 4;
        let r4 = rows.div_ceil(4) * 4;
        let (xo, yo, yco, ro, so) = (0, c4, c4 + r4, c4 + 2 * r4, c4 + 3 * r4);
        let block = (c4 + 4 * r4).div_ceil(64) * 64;
        let arena = self.gpu.buffer(4 * block * b)?;
        let a = metal::buffer_slice_mut::<f32>(&arena, block * b);
        for k in 0..b {
            a[k * block + xo..k * block + xo + cols].copy_from_slice(&xs[k]);
            a[k * block + ro..k * block + ro + rows].copy_from_slice(&resid[k]);
        }
        let mut sb: Vec<Buffer> = Vec::new();
        for st in states {
            let buf = self.gpu.buffer(st.len() * 4)?;
            metal::buffer_slice_mut::<f32>(&buf, st.len()).copy_from_slice(st);
            sb.push(buf);
        }
        let io = |k: usize| -> (u32, u32) { let (rd, wr) = (par[k] * 3 * rows, (1 - par[k]) * 3 * rows); (rd as u32, wr as u32) };
        let div = super::engine::rsqrt_div(self.cfg.conv_k + 1);
        let mut rec = Rec::new(&self.gpu.queue, false);
        let rk = &self.k.rows;
        if rows_kernel {
            let mut p = GemvConvRowsP { rows: rows as u32, cols: cols as u32, x: xo as u32, y: yo as u32, yc: yco as u32, s_in0: 0, s_out0: 0, resid: ro as u32,
                sum: so as u32, has_resid: has_resid as u32, div, nr: b as u32, base: [0; 8], s_in: [0; 8], s_out: [0; 8] };
            for k in 0..b {
                p.base[k] = (k * block) as u32;
                (p.s_in[k], p.s_out[k]) = io(k);
            }
            let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &arena, 0), (2, &wb, 0), (3, &tb, 0)];
            for k in 0..8 {
                binds.push((16 + k, &sb[st(k.min(b - 1))], 0));
            }
            let (pl, groups) = rk.conv_kernel_as(b, rows, epi_par);
            rec.go(Group::AttnWeights, pl, &p, &binds, groups, TPG, 0)?;
        } else {
            for k in 0..b {
                let base = (k * block) as u32;
                let (si, so_) = io(k);
                // GemvConvP's eleven words: GemvConvRowsP's prefix.
                let p = GemvConvRowsP { rows: rows as u32, cols: cols as u32, x: base + xo as u32, y: base + yo as u32, yc: base + yco as u32, s_in0: si, s_out0: so_,
                    resid: base + ro as u32, sum: base + so as u32, has_resid: has_resid as u32, div, nr: 1, base: [0; 8], s_in: [0; 8], s_out: [0; 8] };
                rec.go(Group::AttnWeights, &rk.gemv_conv_px1, &p, &[(1, &arena, 0), (2, &wb, 0), (3, &tb, 0), (9, &sb[st(k)], 0)], rows.div_ceil(RPG), TPG, 0)?;
            }
        }
        rec.finish()?;
        let a = metal::buffer_slice::<f32>(&arena, block * b);
        Ok((0..b)
            .map(|k| {
                let mut v = a[k * block + yo..k * block + yo + rows].to_vec();
                v.extend_from_slice(&a[k * block + yco..k * block + yco + rows]);
                if has_resid {
                    v.extend_from_slice(&a[k * block + so..k * block + so + rows]);
                }
                (v, metal::buffer_slice::<f32>(&sb[st(k)], states[st(k)].len()).to_vec())
            })
            .collect())
    }
}
