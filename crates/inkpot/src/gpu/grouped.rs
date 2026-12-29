//! Experts grouped across active rows and multi-row routing. The host side
//! of `shaders/rows.metal`'s grouped expert kernels (w13 and w2 in NVFP4 and MXFP8, the w2 combination) and of
//! route_topk's row twin, which `Engine::step_rows` dispatches in place of every row's own
//! (`gpu::rows::replay_rows`); the probe that times one of them on the real weights before the rest is used;
//! and the tests' entry points (`tests_c1`). A grouped kernel reads each distinct expert of a visit once for
//! every (row, slot) that chose it, and every (row, slot)'s arithmetic is the one-row kernel's.

use std::time::Instant;

use objc2::rc::Retained;
use serde_json::{Value, json};

use super::engine::{Dispatch, Engine, Group, RPG, Rec, TPG};
use super::rows::Rows;
use crate::metal::{self, Buffer, Pipeline};
use crate::reference::weights::ExpertFormat;

/// A dispatch with a grouped twin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Route,
    W13Nv,
    W13Mx,
    W2Nv,
    W2Mx,
}

impl Kind {
    pub(crate) fn of(name: &str) -> Option<Kind> {
        match name {
            "route_topk" => Some(Kind::Route),
            "experts_w13_nvfp4" => Some(Kind::W13Nv),
            "experts_w13_mxfp8" => Some(Kind::W13Mx),
            "experts_w2_nvfp4" => Some(Kind::W2Nv),
            "experts_w2_mxfp8" => Some(Kind::W2Mx),
            _ => None,
        }
    }

    /// The bytes of the one-row parameters that may differ between rows: w2's s_in and s_out (W2P words 10
    /// and 11, the conv parity); everything else is the plan's offsets.
    pub(crate) fn varies(self) -> std::ops::Range<usize> {
        match self {
            Kind::W2Nv | Kind::W2Mx => 40..48,
            _ => 0..0,
        }
    }

    /// Its name in INKPOT_C1_OFF.
    fn switch(self) -> &'static str {
        match self {
            Kind::Route => "route",
            Kind::W13Nv | Kind::W13Mx => "w13",
            Kind::W2Nv | Kind::W2Mx => "w2",
        }
    }
}

/// The grouped kernels at NR = 2, 4, 8 (the longest run one simdgroup takes), the one-row kernels they twin
/// (for the tests and the probe), and the switches.
pub(crate) struct GroupKernels {
    w13_nv: [Pipeline; 3],
    w13_mx: [Pipeline; 3],
    w2_nv: [Pipeline; 3],
    w2_mx: [Pipeline; 3],
    /// Attempt 2 (w13 NVFP4): two neighbouring quads a simdgroup, each holder's x loaded once for both.
    w13_nvq: [Pipeline; 3],
    /// C2 E1a (w13 NVFP4): attempt 2 with each holder's x staged in threadgroup memory a pass window at a time.
    w13_nvs: [Pipeline; 3],
    /// C2 E1e (w13 NVFP4): attempt 2 register-light; E1c: four quads a simdgroup, register-light.
    w13_nvl: [Pipeline; 3],
    w13_nvh: [Pipeline; 3],
    /// C2 E2 (w2 NVFP4): a threadgroup per (run owner, 64 output rows), the holders' act staged (NR 2, 4).
    w2_nvg: [Pipeline; 2],
    /// E2 with E1e's register-light decode (NVFP4).
    w2_nvgl: [Pipeline; 2],
    /// C2 E3: the MXFP8 twins of E1a and E2.
    w13_mxs: [Pipeline; 3],
    w2_mxg: [Pipeline; 2],
    /// The w2 form (INKPOT_C2_W2: rows, C1's: 1; staged, E2 and E3, the default: 2; light, E2 with E1e's decode for
    /// NVFP4: 3). The staged forms take runs
    /// of at most 4: at cap 8 C1's form runs. The w2 run cap's default follows the form (4 staged, 2 rows).
    pub(crate) w2_form: u8,
    /// Whether w13 MXFP8 takes E3's staged form (INKPOT_C2_W13MX: staged; unset or rows: C1's).
    pub(crate) w13_mx_staged: bool,
    combine: Pipeline,
    /// S1a: the combination for the rows of one session, walking them in order.
    combine_serial: Pipeline,
    route: Pipeline,
    w13_nv1: Pipeline,
    w13_mx1: Pipeline,
    w2_nv1: Pipeline,
    w2_mx1: Pipeline,
    route1: Pipeline,
    pub(crate) norm_gemv_px1: Pipeline,
    /// Row grids for small kernels: (the one-row kernel's name, its row-grid twin, the one-row kernel for the tests).
    pub(crate) grid: Vec<(&'static str, Pipeline, Pipeline)>,
    /// The controllers' twins that read the weights once for every row (NR = 2, 4, 8), by grid's index; used in
    /// place of the row grid unless INKPOT_C1_CTL=grid.
    shared: Vec<Option<[Pipeline; 3]>>,
    ctl_shared: bool,
    /// ctl_down in two passes (its rows' cat, then the GEMV over it) in place of ctl_down_px_w (INKPOT_C1_CTL=
    /// two, the default; shared: one pass).
    ctl_two: bool,
    ctl_down_norm: Pipeline,
    ctl_down_pre: [Pipeline; 3],
    /// The longest run a w13 / w2 simdgroup takes (INKPOT_C1_RUN13, INKPOT_C1_RUN2: 2, 4 or 8).
    pub(crate) run13: usize,
    pub(crate) run2: usize,
    /// The w13 NVFP4 form (INKPOT_C1_Q: 1, attempt 1; 2, attempt 2; INKPOT_C2_W13: q, C1's; staged 3, C2's E1a;
    /// light 4, E1e, the default; quad4 5, E1c).
    pub(crate) q: usize,
    /// What step_rows leaves to each row's own dispatches (INKPOT_C1_OFF, a comma list of route, w13, w2,
    /// router, grid; "all" for every C1 twin).
    off: Vec<String>,
    /// C2 item 3: bias_table's row grid and attn_rows' twin (INKPOT_C2_SMALL: rows, the default; off).
    pub(crate) c2_small: bool,
}

impl GroupKernels {
    pub(crate) fn new(p: &mut dyn FnMut(&'static str) -> Result<Pipeline, String>) -> Result<GroupKernels, String> {
        let env = |n: &str, d: usize| -> Result<usize, String> {
            match std::env::var(n) {
                Err(_) => Ok(d),
                Ok(v) => match v.parse::<usize>() {
                    Ok(x) if [2, 4, 8].contains(&x) => Ok(x),
                    _ => Err(format!("{n} takes 2, 4 or 8, not {v:?}")),
                },
            }
        };
        Ok(GroupKernels {
            w13_nv: [p("experts_w13_nvfp4_rows2")?, p("experts_w13_nvfp4_rows4")?, p("experts_w13_nvfp4_rows8")?],
            w13_mx: [p("experts_w13_mxfp8_rows2")?, p("experts_w13_mxfp8_rows4")?, p("experts_w13_mxfp8_rows8")?],
            w2_nv: [p("experts_w2_nvfp4_rows2")?, p("experts_w2_nvfp4_rows4")?, p("experts_w2_nvfp4_rows8")?],
            w2_mx: [p("experts_w2_mxfp8_rows2")?, p("experts_w2_mxfp8_rows4")?, p("experts_w2_mxfp8_rows8")?],
            w13_nvq: [p("experts_w13_nvfp4_rowsq2")?, p("experts_w13_nvfp4_rowsq4")?, p("experts_w13_nvfp4_rowsq8")?],
            w13_nvs: [p("experts_w13_nvfp4_rowss2")?, p("experts_w13_nvfp4_rowss4")?, p("experts_w13_nvfp4_rowss8")?],
            w13_nvl: [p("experts_w13_nvfp4_rowsl2")?, p("experts_w13_nvfp4_rowsl4")?, p("experts_w13_nvfp4_rowsl8")?],
            w13_nvh: [p("experts_w13_nvfp4_rowsh2")?, p("experts_w13_nvfp4_rowsh4")?, p("experts_w13_nvfp4_rowsh8")?],
            w2_nvg: [p("experts_w2_nvfp4_rowsg2")?, p("experts_w2_nvfp4_rowsg4")?],
            w2_nvgl: [p("experts_w2_nvfp4_rowsgl2")?, p("experts_w2_nvfp4_rowsgl4")?],
            w13_mxs: [p("experts_w13_mxfp8_rowss2")?, p("experts_w13_mxfp8_rowss4")?, p("experts_w13_mxfp8_rowss8")?],
            w2_mxg: [p("experts_w2_mxfp8_rowsg2")?, p("experts_w2_mxfp8_rowsg4")?],
            w13_mx_staged: match std::env::var("INKPOT_C2_W13MX").as_deref() {
                Err(_) | Ok("rows") => false,
                Ok("staged") => true,
                Ok(v) => return Err(format!("INKPOT_C2_W13MX takes rows or staged, not {v:?}")),
            },
            // Default staged w2 kernel (and its MXFP8 twin), measured on consecutive and independent rows.
            w2_form: match std::env::var("INKPOT_C2_W2").as_deref() {
                Ok("rows") => 1,
                Err(_) | Ok("staged") => 2,
                Ok("light") => 3,
                Ok(v) => return Err(format!("INKPOT_C2_W2 takes rows, staged or light, not {v:?}")),
            },
            combine: p("experts_w2_combine_rows")?,
            combine_serial: p("experts_w2_combine_serial")?,
            route: p("route_topk_rows")?,
            w13_nv1: p("experts_w13_nvfp4")?,
            w13_mx1: p("experts_w13_mxfp8")?,
            w2_nv1: p("experts_w2_nvfp4")?,
            w2_mx1: p("experts_w2_mxfp8")?,
            route1: p("route_topk")?,
            norm_gemv_px1: p("norm_gemv_px")?,
            grid: vec![
                ("depth_mix_n", p("depth_mix_n_rows")?, p("depth_mix_n")?),
                ("depth_mix", p("depth_mix_rows")?, p("depth_mix")?),
                ("ctl_down_px", p("ctl_down_px_rows")?, p("ctl_down_px")?),
                ("ctl_out_px", p("ctl_out_px_rows")?, p("ctl_out_px")?),
                // C2 item 3.
                ("bias_table", p("bias_table_rows")?, p("bias_table")?),
                ("pf_bias16", p("pf_bias16_rows")?, p("pf_bias16")?),
            ],
            shared: vec![
                None,
                None,
                Some([p("ctl_down_px_w2")?, p("ctl_down_px_w4")?, p("ctl_down_px_w8")?]),
                Some([p("ctl_out_px_w2")?, p("ctl_out_px_w4")?, p("ctl_out_px_w8")?]),
                None,
                None,
            ],
            c2_small: match std::env::var("INKPOT_C2_SMALL").as_deref() {
                Err(_) | Ok("rows") => true,
                Ok("off") => false,
                Ok(v) => return Err(format!("INKPOT_C2_SMALL takes rows or off, not {v:?}")),
            },
            ctl_shared: !matches!(std::env::var("INKPOT_C1_CTL").as_deref(), Ok("grid")),
            ctl_two: match std::env::var("INKPOT_C1_CTL").as_deref() {
                Err(_) | Ok("two") => true,
                Ok("shared") | Ok("grid") => false,
                Ok(v) => return Err(format!("INKPOT_C1_CTL takes two, shared or grid, not {v:?}")),
            },
            ctl_down_norm: p("ctl_down_norm_rows")?,
            ctl_down_pre: [p("ctl_down_pre_rows2")?, p("ctl_down_pre_rows4")?, p("ctl_down_pre_rows8")?],
            run13: env("INKPOT_C1_RUN13", 4)?,
            // Staged w2 runs best at cap 4, ungrouped w2 form at 2.
            run2: env("INKPOT_C1_RUN2", if matches!(std::env::var("INKPOT_C2_W2").as_deref(), Ok("rows")) { 2 } else { 4 })?,
            q: {
                let c1 = match std::env::var("INKPOT_C1_Q").as_deref() {
                    Err(_) => 2,
                    Ok("1") => 1,
                    Ok("2") => 2,
                    Ok(v) => return Err(format!("INKPOT_C1_Q takes 1 or 2, not {v:?}")),
                };
                // C2's default: E1e (INKPOT_C2_W13=q, or INKPOT_C1_Q, takes C1's forms).
                match (std::env::var("INKPOT_C2_W13").as_deref(), std::env::var("INKPOT_C1_Q").is_ok()) {
                    (Err(_), true) | (Ok("q"), _) => c1,
                    (Err(_), false) | (Ok("light"), _) => 4,
                    (Ok("staged"), _) => 3,
                    (Ok("quad4"), _) => 5,
                    (Ok(v), _) => return Err(format!("INKPOT_C2_W13 takes q, staged, light or quad4, not {v:?}")),
                }
            },
            off: std::env::var("INKPOT_C1_OFF").map(|v| v.split(',').map(|s| s.trim().to_string()).collect()).unwrap_or_default(),
        })
    }

    /// Whether step_rows takes `what` (route, w13, w2, router) for all its rows at once.
    pub(crate) fn on(&self, what: &str) -> bool {
        !self.off.iter().any(|o| o == what || o == "all")
    }

    pub(crate) fn kind_on(&self, k: Kind) -> bool {
        self.on(k.switch())
    }
}

/// The parameter bytes of the one-row kernels with a row grid (MixNP, MixP, CtlDownPx, CtlOutPx).
fn grid_param_len(name: &str) -> usize {
    match name {
        "depth_mix_n" => 60,
        "depth_mix" => 48,
        "ctl_down_px" => 68,
        "ctl_out_px" => 92,
        "bias_table" | "pf_bias16" => 20,
        _ => unreachable!("{name} has no row grid"),
    }
}

/// The kernel instance whose NR is the run cap for `b` rows (runs never exceed b).
fn inst(b: usize, cap: usize) -> usize {
    match b.min(cap) {
        0..=2 => 0,
        3..=4 => 1,
        _ => 2,
    }
}

fn words(p: &[u8]) -> Vec<u32> {
    p.chunks_exact(4).map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// A one-row kernel's parameters, then the rows': nr, base[8], ibase[8], and any further per-row words.
fn rows_params(one: &[u8], bases: &[u32], ibases: &[u32], extra: &[&[u32]]) -> Vec<u8> {
    assert!(!bases.is_empty() && bases.len() <= 8 && ibases.len() == bases.len());
    let mut p = one.to_vec();
    p.extend_from_slice(&(bases.len() as u32).to_ne_bytes());
    for v in [bases, ibases].iter().chain(extra) {
        for k in 0..8 {
            p.extend_from_slice(&v.get(k).copied().unwrap_or(0).to_ne_bytes());
        }
    }
    p
}

impl Engine<'_> {
    /// The grouped w13 (`mx`: MXFP8) for the rows whose arena blocks start at `bases` (floats) and integer
    /// blocks at `ibases` (u32s): `p13` the one-row parameters (W13P), `binds` the arena at 1 and the
    /// integers at 8 (each bound at its buffer's start) and the expert weights at 2..4. `cap`: the run cap; `q`:
    /// the work items a simdgroup takes (NVFP4: 1 or 2; 3: two, with the holders' x staged, C2's E1a; 4: two,
    /// register-light, E1e; 5: four, register-light, E1c; MXFP8: 3 takes E3's staged form, anything else C1's).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn go_w13_rows(&self, rec: &mut Rec, mx: bool, p13: &[u8], binds: &[(usize, &Buffer, usize)], bases: &[u32], ibases: &[u32], cap: usize, q: usize, bytes: usize) -> Result<(), String> {
        assert_eq!(p13.len(), 40, "experts_w13's parameters are W13P");
        let w = words(p13);
        let (inter, k) = (w[2] as usize, w[3] as usize);
        assert!(bases.len() * k <= 64, "expert_run takes at most 64 (row, slot) pairs (two ballots)");
        let q = if mx && q != 3 { 1 } else { q };
        assert!(q == 1 || inter % 4 == 0, "two quads a simdgroup need half of inter even");
        // E1a's and E3's barriers need a threadgroup's simdgroups all in one slot.
        assert!(q != 3 || (if mx { inter } else { inter / 4 }) % RPG == 0, "the staged w13 needs a slot's work items in whole threadgroups");
        assert!(q != 5 || inter % 8 == 0, "four quads a simdgroup need a quarter of half of inter whole");
        let per_row = if mx {
            k * inter
        } else if q == 5 {
            k * inter / 8
        } else {
            k * inter / 2 / q.min(2)
        };
        let gk = &self.k.rows.grouped;
        let pl = if mx && q == 3 {
            &gk.w13_mxs[inst(bases.len(), cap)]
        } else if mx {
            &gk.w13_mx[inst(bases.len(), cap)]
        } else if q == 3 {
            &gk.w13_nvs[inst(bases.len(), cap)]
        } else if q == 4 {
            &gk.w13_nvl[inst(bases.len(), cap)]
        } else if q == 5 {
            &gk.w13_nvh[inst(bases.len(), cap)]
        } else if q == 2 {
            &gk.w13_nvq[inst(bases.len(), cap)]
        } else {
            &gk.w13_nv[inst(bases.len(), cap)]
        };
        let p = rows_params(p13, bases, ibases, &[]);
        rec.go_raw(Group::Experts, pl, &p, binds, ((bases.len() * per_row).div_ceil(RPG), 1), TPG, bytes)
    }

    /// The grouped w2 (`mx`: MXFP8) and the rows' combinations: `p2` row 0's one-row parameters (W2P), `io`
    /// every row's (s_in, s_out), `binds` as go_w13_rows' with the conv taps at 5, `convs` every row's conv
    /// state buffer (its session's).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn go_w2_rows(&self, rec: &mut Rec, mx: bool, p2: &[u8], io: &[(u32, u32)], binds: &[(usize, &Buffer, usize)], convs: &[(&Buffer, usize)], bases: &[u32], ibases: &[u32], cap: usize, bytes: usize) -> Result<(), String> {
        self.go_w2_rows_as(rec, mx, p2, io, binds, convs, bases, ibases, cap, bytes, self.k.rows.grouped.w2_form)
    }

    /// go_w2_rows in the w2 NVFP4 form `form` (GroupKernels::w2_form's values; MXFP8 always runs C1's).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn go_w2_rows_as(&self, rec: &mut Rec, mx: bool, p2: &[u8], io: &[(u32, u32)], binds: &[(usize, &Buffer, usize)], convs: &[(&Buffer, usize)], bases: &[u32], ibases: &[u32], cap: usize, bytes: usize, form: u8) -> Result<(), String> {
        self.go_w2_rows_ex(rec, mx, p2, io, binds, convs, bases, ibases, cap, bytes, form, false)
    }

    /// go_w2_rows_as; `serial`: the rows are consecutive positions of ONE session (S1a's verify), so the combination
    /// walks them in order (experts_w2_combine_serial, every row's conv state the one at `convs[0]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn go_w2_rows_ex(&self, rec: &mut Rec, mx: bool, p2: &[u8], io: &[(u32, u32)], binds: &[(usize, &Buffer, usize)], convs: &[(&Buffer, usize)], bases: &[u32], ibases: &[u32], cap: usize, bytes: usize, form: u8, serial: bool) -> Result<(), String> {
        assert_eq!(p2.len(), 60, "experts_w2's parameters are W2P");
        let b = bases.len();
        assert!(io.len() == b && convs.len() == b);
        let w = words(p2);
        let (rows, k) = (w[0] as usize, w[2] as usize);
        assert!(b * k <= 64, "expert_run takes at most 64 (row, slot) pairs (two ballots)");
        let s_in: Vec<u32> = io.iter().map(|x| x.0).collect();
        let s_out: Vec<u32> = io.iter().map(|x| x.1).collect();
        let p = rows_params(p2, bases, ibases, &[&s_in, &s_out]);
        let gk = &self.k.rows.grouped;
        let b1: Vec<(usize, &Buffer, usize)> = binds.iter().filter(|x| x.0 != 5).copied().collect();
        let cols = w[1] as usize;
        if form >= 2 && b.min(cap) <= 4 && cols <= 1152 && cols % 32 == 0 {
            let i = if b.min(cap) <= 2 { 0 } else { 1 };
            let pl = if mx {
                &gk.w2_mxg[i]
            } else if form == 3 {
                &gk.w2_nvgl[i]
            } else {
                &gk.w2_nvg[i]
            };
            rec.go_raw(Group::Experts, pl, &p, &b1, (b * k * rows.div_ceil(64), 1), TPG, bytes)?;
        } else {
            let pl = if mx { &gk.w2_mx[inst(b, cap)] } else { &gk.w2_nv[inst(b, cap)] };
            rec.go_raw(Group::Experts, pl, &p, &b1, (b * rows.div_ceil(8), 1), 32 * k, bytes)?;
        }
        let mut b2: Vec<(usize, &Buffer, usize)> = binds.iter().filter(|x| x.0 == 1 || x.0 == 5).copied().collect();
        if serial {
            let one = |x: &(&Buffer, usize)| (Retained::as_ptr(x.0), x.1);
            if convs.iter().any(|c| one(c) != one(&convs[0])) {
                return Err("experts_w2_combine_serial: the rows' conv states are not one session's".into());
            }
            b2.push((16, convs[0].0, convs[0].1));
            return rec.go_raw(Group::Experts, &gk.combine_serial, &p, &b2, (rows.div_ceil(TPG), 1), TPG, 0);
        }
        for j in 0..8 {
            let (buf, off) = convs[j.min(b - 1)];
            b2.push((16 + j, buf, off));
        }
        rec.go_raw(Group::Experts, &gk.combine, &p, &b2, (rows.div_ceil(TPG), b), TPG, 0)
    }

    /// route_topk for the rows: `pr` the one-row parameters (RouteP), `binds` the arena at 1, the bias at 2,
    /// the integers at 8.
    pub(crate) fn go_route_rows(&self, rec: &mut Rec, pr: &[u8], binds: &[(usize, &Buffer, usize)], bases: &[u32], ibases: &[u32], bytes: usize) -> Result<(), String> {
        assert_eq!(pr.len(), 28, "route_topk's parameters are RouteP");
        let p = rows_params(pr, bases, ibases, &[]);
        rec.go_raw(Group::Experts, &self.k.rows.grouped.route, &p, binds, (bases.len(), 1), 32, bytes)
    }

    /// The row twin of the one-row kernel `gi` (of GroupKernels::grid) for b rows whose arena blocks start at
    /// `bases`: the controllers' weight-sharing twin (`shared`, where it has one) or the row grid. `p` the one-row
    /// parameters (the same for every row), `binds` the arena at 1 (at its buffer's start) and the weights,
    /// `groups` the one-row kernel's threadgroups.
    #[allow(clippy::too_many_arguments)]
    /// `way`: 1 the row grid, 2 the weight-sharing twin in one pass, 3 with ctl_down in two passes (2 and 3 where
    /// the kernel has a weight-sharing twin; else the row grid).
    pub(crate) fn go_grid_rows(&self, rec: &mut Rec, g: Group, gi: usize, p: &[u8], binds: &[(usize, &Buffer, usize)], groups: usize, threads: usize, bases: &[u32], bytes: usize, way: u8) -> Result<(), String> {
        let gk = &self.k.rows.grouped;
        let (name, pl, _) = &gk.grid[gi];
        assert_eq!(p.len(), grid_param_len(name), "{name}'s parameters");
        let mut q = p.to_vec();
        q.extend_from_slice(&(bases.len() as u32).to_ne_bytes());
        if let (true, Some(sp)) = (way >= 2, &gk.shared[gi]) {
            for k in 0..8 {
                q.extend_from_slice(&bases.get(k).copied().unwrap_or(0).to_ne_bytes());
            }
            let i = match bases.len() {
                0..=2 => 0,
                3..=4 => 1,
                _ => 2,
            };
            if *name == "ctl_down_px" && way == 3 {
                // The rows' cat (a threadgroup a job and row), then the GEMV over it.
                let jobs = u32::from_ne_bytes([p[8], p[9], p[10], p[11]]) as usize;
                let nb: Vec<(usize, &Buffer, usize)> = binds.iter().filter(|x| x.0 == 1).copied().collect();
                rec.go_raw(g, &gk.ctl_down_norm, &q, &nb, (jobs * bases.len(), 1), threads, 0)?;
                return rec.go_raw(g, &gk.ctl_down_pre[i], &q, binds, (groups, 1), threads, bytes);
            }
            return rec.go_raw(g, &sp[i], &q, binds, (groups, 1), threads, bytes);
        }
        q.extend_from_slice(&(groups as u32).to_ne_bytes());
        for k in 0..8 {
            q.extend_from_slice(&bases.get(k).copied().unwrap_or(0).to_ne_bytes());
        }
        rec.go_raw(g, pl, &q, binds, (groups * bases.len(), 1), threads, bytes)
    }

    /// The controllers' twins step_rows takes (go_grid_rows' `way`: INKPOT_C1_CTL grid 1, shared 2, two 3).
    pub(crate) fn ctl_way(&self) -> u8 {
        let gk = &self.k.rows.grouped;
        if !gk.ctl_shared { 1 } else if gk.ctl_two { 3 } else { 2 }
    }

    /// Which row grid twins the one-row kernel `name`, if step_rows takes it.
    pub(crate) fn grid_of(&self, name: &str) -> Option<usize> {
        let gk = &self.k.rows.grouped;
        if !gk.on("grid") || (matches!(name, "bias_table" | "pf_bias16") && !gk.c2_small) {
            return None;
        }
        gk.grid.iter().position(|x| x.0 == name)
    }

    /// Tests (no model): the one-row kernel `name` (of the row grids) with parameters `p` and the weights
    /// `wbinds`, for every row's arena block in `blocks`: each row's one-row dispatch (its block bound at its
    /// offset, `twin` 0), or go_grid_rows' `way` `twin` (1 the row grid; 2, 3 the controllers' weight-sharing
    /// twin, ctl_down in one pass or two). Each row's block after.
    #[allow(clippy::too_many_arguments)]
    pub fn grid_rows_on_gpu(&self, name: &str, p: &[u8], wbinds: &[(usize, &Buffer, usize)], blocks: &[Vec<f32>], groups: usize, twin: u8) -> Result<Vec<Vec<f32>>, String> {
        let gi = self.k.rows.grouped.grid.iter().position(|x| x.0 == name).ok_or(format!("no row grid for {name}"))?;
        let n = blocks[0].len();
        let block = n.div_ceil(64) * 64;
        let b = blocks.len();
        let arena = self.gpu.buffer(4 * block * b)?;
        let a = metal::buffer_slice_mut::<f32>(&arena, block * b);
        for (k, x) in blocks.iter().enumerate() {
            a[k * block..k * block + n].copy_from_slice(x);
        }
        let mut rec = Rec::new(&self.gpu.queue, false);
        if twin > 0 {
            if twin >= 2 && self.k.rows.grouped.shared[gi].is_none() {
                return Err(format!("{name} has no weight-sharing twin"));
            }
            let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &arena, 0)];
            binds.extend_from_slice(wbinds);
            let bases: Vec<u32> = (0..b).map(|k| (k * block) as u32).collect();
            self.go_grid_rows(&mut rec, Group::Other, gi, p, &binds, groups, TPG, &bases, 0, twin)?;
        } else {
            for k in 0..b {
                let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &arena, 4 * k * block)];
                binds.extend_from_slice(wbinds);
                rec.go_raw(Group::Other, &self.k.rows.grouped.grid[gi].2, p, &binds, (groups, 1), TPG, 0)?;
            }
        }
        rec.finish()?;
        let a = metal::buffer_slice::<f32>(&arena, block * b);
        Ok((0..b).map(|k| a[k * block..k * block + n].to_vec()).collect())
    }

    /// The grouped twin of the rows' captured dispatches `ds` (row k's at its block of `rows`), into `rec`.
    /// The expert reads are counted by `grouped_bytes`, after the step.
    /// `one`: the rows are consecutive positions of ONE session (S1a's verify: w2's combination serial).
    pub(crate) fn emit_grouped_as(&self, rec: &mut Rec, rows: &Rows, kind: Kind, ds: &[&Dispatch], one: bool) -> Result<(), String> {
        let b = ds.len();
        let d0 = ds[0];
        let same = |x: &Buffer, y: &Buffer| Retained::as_ptr(x) == Retained::as_ptr(y);
        let bases: Vec<u32> = (0..b).map(|k| (k * rows.block) as u32).collect();
        let ibases: Vec<u32> = (0..b).map(|k| (k * rows.ints_block) as u32).collect();
        let binds: Vec<(usize, &Buffer, usize)> = d0
            .binds
            .iter()
            .filter(|x| x.0 != 9)
            .map(|(i, buf, off)| {
                if same(buf, &self.arena) {
                    (*i, &rows.arena, *off)
                } else if same(buf, &self.ints) {
                    (*i, &rows.ints, *off)
                } else {
                    (*i, buf, *off)
                }
            })
            .collect();
        let gk = &self.k.rows.grouped;
        match kind {
            Kind::Route => self.go_route_rows(rec, &d0.p, &binds, &bases, &ibases, d0.bytes),
            Kind::W13Nv => self.go_w13_rows(rec, false, &d0.p, &binds, &bases, &ibases, gk.run13, gk.q, 0),
            Kind::W13Mx => self.go_w13_rows(rec, true, &d0.p, &binds, &bases, &ibases, gk.run13, if gk.w13_mx_staged { 3 } else { 1 }, 0),
            Kind::W2Nv | Kind::W2Mx => {
                let io: Vec<(u32, u32)> = ds.iter().map(|d| (words(&d.p)[10], words(&d.p)[11])).collect();
                let convs: Vec<(&Buffer, usize)> = ds.iter().map(|d| d.binds.iter().find(|x| x.0 == 9).map(|x| (&x.1, x.2)).expect("experts_w2 binds the conv state at 9")).collect();
                self.go_w2_rows_ex(rec, kind == Kind::W2Mx, &d0.p, &io, &binds, &convs, &bases, &ibases, gk.run2, 0, gk.w2_form, one)
            }
        }
    }

    /// The bytes the grouped w13 and w2 of a step of `b` rows read (each visit's distinct experts once, and
    /// w2's conv taps), from the experts the rows chose (`rows.ints`, after the step).
    pub(crate) fn grouped_bytes(&self, rows: &Rows, b: usize) -> u64 {
        let gk = &self.k.rows.grouped;
        let (w13, w2) = (gk.on("w13"), gk.on("w2"));
        let mut n = 0u64;
        for vi in 0..self.plan.visits.len() {
            let l = &self.w.layers[self.plan.visits[vi].layer];
            let mut es: Vec<usize> = (0..b).flat_map(|k| rows.chosen(self, k, vi)).collect();
            es.sort_unstable();
            es.dedup();
            let u = es.len() as u64;
            if w13 {
                n += u * l.w13.expert_bytes as u64;
            }
            if w2 {
                n += u * l.w2.expert_bytes as u64 + l.mlp_post_conv.bytes as u64;
            }
        }
        n
    }
}

/// One row of the tests' expert set-up: its MoE input (d), its experts and weights in rank order (k), its
/// conv state (two parities of 3 × d) with the parity it reads, and its residual input (d).
#[derive(Clone)]
pub struct ExpertRow {
    pub x: Vec<f32>,
    pub ids: Vec<u32>,
    pub wts: Vec<f32>,
    pub state: Vec<f32>,
    pub par: usize,
    pub resid: Vec<f32>,
}

/// Synthetic experts for the tests: `ne` experts of w13 (2·inter × d) and w2 (d × inter), as the file holds
/// them; NVFP4's gs one per expert and matrix.
pub struct ExpertSet {
    pub mx: bool,
    pub ne: usize,
    pub d: usize,
    pub inter: usize,
    pub w13: (Vec<u8>, Vec<u8>),
    pub w2: (Vec<u8>, Vec<u8>),
    pub gs13: Vec<f32>,
    pub gs2: Vec<f32>,
    pub taps: Vec<u16>,
}

impl Engine<'_> {
    /// Tests (no model): w13, then w2 with its combination, conv and residual, for every row of `rws` on the
    /// experts of `set`: each row's one-row dispatches (its arena and integers bound at its own block, as
    /// step_rows replays them), or the grouped twins over all rows (`cap`: the run cap). Each row's gu, act,
    /// down, moe, y and sum (one vector, in that order), and its conv state after.
    pub fn experts_rows_on_gpu(&self, set: &ExpertSet, rws: &[ExpertRow], grouped: bool, cap: usize, q: usize) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        self.experts_rows_on_gpu_as(set, rws, grouped, cap, q, self.k.rows.grouped.w2_form)
    }

    /// experts_rows_on_gpu with w2 in the NVFP4 form `w2` (GroupKernels::w2_form's values; C2's tests).
    pub fn experts_rows_on_gpu_as(&self, set: &ExpertSet, rws: &[ExpertRow], grouped: bool, cap: usize, q: usize, w2: u8) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        self.experts_rows_impl(set, rws, grouped, cap, q, w2, false)
    }

    /// S1a's tests: the experts for rows that are consecutive positions of ONE session: every row's conv state is row
    /// 0's `state` (one buffer), row j at its own `par`; each row's one-row dispatches in row order, or the grouped twins
    /// with the combination serial (experts_w2_combine_serial, the verify's). As experts_rows_on_gpu (the state after
    /// in every row's entry).
    pub fn experts_one_session_on_gpu(&self, set: &ExpertSet, rws: &[ExpertRow], grouped: bool, cap: usize, q: usize) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        self.experts_rows_impl(set, rws, grouped, cap, q, self.k.rows.grouped.w2_form, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn experts_rows_impl(&self, set: &ExpertSet, rws: &[ExpertRow], grouped: bool, cap: usize, q: usize, w2: u8, one: bool) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        let (d, inter, k) = (set.d, set.inter, rws[0].ids.len());
        let st = |j: usize| if one { 0 } else { j };
        let b = rws.len();
        let buf = |v: &[u8]| -> Result<Buffer, String> {
            let x = self.gpu.buffer(v.len())?;
            metal::buffer_slice_mut::<u8>(&x, v.len()).copy_from_slice(v);
            Ok(x)
        };
        let (c13, s13, c2, s2) = (buf(&set.w13.0)?, buf(&set.w13.1)?, buf(&set.w2.0)?, buf(&set.w2.1)?);
        let gsb = self.gpu.buffer(4 * 2 * set.ne)?;
        let g = metal::buffer_slice_mut::<f32>(&gsb, 2 * set.ne);
        g[..set.ne].copy_from_slice(&set.gs13);
        g[set.ne..].copy_from_slice(&set.gs2);
        let tb = self.gpu.buffer(2 * set.taps.len())?;
        metal::buffer_slice_mut::<u16>(&tb, set.taps.len()).copy_from_slice(&set.taps);
        // A row's block: x, gu, act, down, wts, moe, y, resid, sum; its integers: the experts.
        let r4 = |n: usize| n.div_ceil(4) * 4;
        let (xo, guo) = (0, r4(d));
        let acto = guo + r4(k * 2 * inter);
        let downo = acto + r4(k * inter);
        let wo = downo + r4(k * d);
        let moeo = wo + r4(k);
        let (yo, ro, so) = (moeo + r4(d), moeo + 2 * r4(d), moeo + 3 * r4(d));
        let block = (so + r4(d)).div_ceil(64) * 64;
        let iblock = 64;
        let arena = self.gpu.buffer(4 * block * b)?;
        let ints = self.gpu.buffer(4 * iblock * b)?;
        let a = metal::buffer_slice_mut::<f32>(&arena, block * b);
        let ia = metal::buffer_slice_mut::<u32>(&ints, iblock * b);
        let mut states = Vec::new();
        for (j, r) in rws.iter().enumerate() {
            a[j * block + xo..j * block + xo + d].copy_from_slice(&r.x);
            a[j * block + wo..j * block + wo + k].copy_from_slice(&r.wts);
            a[j * block + ro..j * block + ro + d].copy_from_slice(&r.resid);
            ia[j * iblock..j * iblock + k].copy_from_slice(&r.ids);
            let s = self.gpu.buffer(4 * r.state.len())?;
            metal::buffer_slice_mut::<f32>(&s, r.state.len()).copy_from_slice(&r.state);
            states.push(s);
        }
        let io = |r: &ExpertRow| -> (u32, u32) { ((r.par * 3 * d) as u32, ((1 - r.par) * 3 * d) as u32) };
        let w13p = |base: u32, ib: u32| -> Vec<u32> {
            let gc = 4.0f32;
            let uc = 25.0f32;
            vec![(2 * inter) as u32, d as u32, inter as u32, k as u32, base + xo as u32, base + guo as u32, base + acto as u32, ib, gc.to_bits(), uc.to_bits()]
        };
        let w2p = |base: u32, ib: u32, (si, so_): (u32, u32)| -> Vec<u32> {
            vec![d as u32, inter as u32, k as u32, base + acto as u32, base + downo as u32, base + moeo as u32, ib, base + wo as u32, 1, base + yo as u32, si, so_,
                 base + ro as u32, base + so as u32, super::engine::rsqrt_div(5).to_bits()]
        };
        let bytes = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|x| x.to_ne_bytes()).collect() };
        let gk = &self.k.rows.grouped;
        let mut rec = Rec::new(&self.gpu.queue, false);
        let gs2_off = 4 * set.ne;
        if grouped {
            let bases: Vec<u32> = (0..b).map(|j| (j * block) as u32).collect();
            let ibases: Vec<u32> = (0..b).map(|j| (j * iblock) as u32).collect();
            let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &arena, 0), (2, &c13, 0), (3, &s13, 0), (8, &ints, 0)];
            if !set.mx {
                binds.push((4, &gsb, 0));
            }
            self.go_w13_rows(&mut rec, set.mx, &bytes(&w13p(0, 0)), &binds, &bases, &ibases, cap, q, 0)?;
            let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &arena, 0), (2, &c2, 0), (3, &s2, 0), (5, &tb, 0), (8, &ints, 0)];
            if !set.mx {
                binds.push((4, &gsb, gs2_off));
            }
            let ios: Vec<(u32, u32)> = rws.iter().map(io).collect();
            let convs: Vec<(&Buffer, usize)> = (0..b).map(|j| (&states[st(j)], 0)).collect();
            self.go_w2_rows_ex(&mut rec, set.mx, &bytes(&w2p(0, 0, (0, 0))), &ios, &binds, &convs, &bases, &ibases, cap, 0, w2, one)?;
        } else {
            for (j, r) in rws.iter().enumerate() {
                let (ao, io_) = (4 * j * block, 4 * j * iblock);
                let groups = if set.mx { (k * inter).div_ceil(RPG) } else { (k * inter / 2).div_ceil(RPG) };
                let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &arena, ao), (2, &c13, 0), (3, &s13, 0), (8, &ints, io_)];
                if !set.mx {
                    binds.push((4, &gsb, 0));
                }
                let pl = if set.mx { &gk.w13_mx1 } else { &gk.w13_nv1 };
                rec.go_raw(Group::Experts, pl, &bytes(&w13p(0, 0)), &binds, (groups, 1), TPG, 0)?;
                let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &arena, ao), (2, &c2, 0), (3, &s2, 0), (5, &tb, 0), (8, &ints, io_), (9, &states[st(j)], 0)];
                if !set.mx {
                    binds.push((4, &gsb, gs2_off));
                }
                let pl = if set.mx { &gk.w2_mx1 } else { &gk.w2_nv1 };
                rec.go_raw(Group::Experts, pl, &bytes(&w2p(0, 0, io(r))), &binds, (d.div_ceil(8), 1), 32 * k, 0)?;
            }
        }
        rec.finish()?;
        let a = metal::buffer_slice::<f32>(&arena, block * b);
        Ok((0..b)
            .map(|j| {
                let o = j * block;
                let mut v = a[o + guo..o + guo + k * 2 * inter].to_vec();
                v.extend_from_slice(&a[o + acto..o + acto + k * inter]);
                v.extend_from_slice(&a[o + downo..o + downo + k * d]);
                for off in [moeo, yo, so] {
                    v.extend_from_slice(&a[o + off..o + off + d]);
                }
                (v, metal::buffer_slice::<f32>(&states[st(j)], rws[st(j)].state.len()).to_vec())
            })
            .collect())
    }

    /// Tests (no model): route_topk for each row's logits (ne each) with the bias, `forced[j]` that row's
    /// forced experts or none: each row's one-row dispatch (at its block), or route_topk_rows over all rows.
    /// Each row's experts and the bits of its weights.
    pub fn route_rows_on_gpu(&self, logits: &[Vec<f32>], bias: &[f32], k: usize, forced: &[Option<Vec<u32>>], route_scale: f32, grouped: bool) -> Result<Vec<(Vec<u32>, Vec<u32>)>, String> {
        let (b, ne) = (logits.len(), bias.len());
        let block = (ne + 8 + 64).div_ceil(64) * 64;
        let iblock = 64;
        let arena = self.gpu.buffer(4 * block * b)?;
        let ints = self.gpu.buffer(4 * iblock * b)?;
        let bb = self.gpu.buffer(4 * ne)?;
        metal::buffer_slice_mut::<f32>(&bb, ne).copy_from_slice(bias);
        let a = metal::buffer_slice_mut::<f32>(&arena, block * b);
        let ia = metal::buffer_slice_mut::<u32>(&ints, iblock * b);
        let (lo, wo, ido, fo) = (0usize, ne.div_ceil(4) * 4, 0usize, 16usize);
        for j in 0..b {
            a[j * block + lo..j * block + lo + ne].copy_from_slice(&logits[j]);
            match &forced[j] {
                Some(f) => ia[j * iblock + fo..j * iblock + fo + k].copy_from_slice(f),
                None => ia[j * iblock + fo] = super::engine::NONE,
            }
        }
        let pr: Vec<u8> = [ne as u32, k as u32, lo as u32, wo as u32, ido as u32, fo as u32, route_scale.to_bits()].iter().flat_map(|x| x.to_ne_bytes()).collect();
        let mut rec = Rec::new(&self.gpu.queue, false);
        if grouped {
            let bases: Vec<u32> = (0..b).map(|j| (j * block) as u32).collect();
            let ibases: Vec<u32> = (0..b).map(|j| (j * iblock) as u32).collect();
            self.go_route_rows(&mut rec, &pr, &[(1, &arena, 0), (2, &bb, 0), (8, &ints, 0)], &bases, &ibases, 0)?;
        } else {
            for j in 0..b {
                rec.go_raw(Group::Experts, &self.k.rows.grouped.route1, &pr, &[(1, &arena, 4 * j * block), (2, &bb, 0), (8, &ints, 4 * j * iblock)], (1, 1), 32, 0)?;
            }
        }
        rec.finish()?;
        let a = metal::buffer_slice::<f32>(&arena, block * b);
        let ia = metal::buffer_slice::<u32>(&ints, iblock * b);
        Ok((0..b).map(|j| (ia[j * iblock + ido..j * iblock + ido + k].to_vec(), a[j * block + wo..j * block + wo + k].iter().map(|x| x.to_bits()).collect())).collect())
    }

    /// Tests (no model): norm_gemv_px (the MLP norm and the router) on a coded region (`nrow` × `d`, whole-row
    /// segments) with the norm weight `norm` (BF16 bits), for each row's input in `srcs`: each row's one-row
    /// dispatch (at its block), or the replay's two-pass twin over all rows. Each row's x, then its logits.
    pub fn router_rows_on_gpu(&self, region: &[u32], d: usize, nrow: usize, norm: &[u16], srcs: &[Vec<f32>], grouped: bool) -> Result<Vec<Vec<f32>>, String> {
        let b = srcs.len();
        let wb = self.gpu.buffer(region.len() * 4)?;
        metal::buffer_slice_mut::<u32>(&wb, region.len()).copy_from_slice(region);
        let nb = self.gpu.buffer(norm.len() * 2)?;
        metal::buffer_slice_mut::<u16>(&nb, norm.len()).copy_from_slice(norm);
        let d4 = d.div_ceil(4) * 4;
        let block = (2 * d4 + nrow).div_ceil(64) * 64;
        let rows = Rows { arena: self.gpu.buffer(4 * block * b)?, ints: self.gpu.buffer(4 * 64 * b)?, bmax: b, block, ints_block: 64 };
        let a = metal::buffer_slice_mut::<f32>(&rows.arena, block * b);
        for (j, s) in srcs.iter().enumerate() {
            a[j * block..j * block + d].copy_from_slice(s);
        }
        let p: Vec<u8> = [d as u32, nrow as u32, 0, d4 as u32, (2 * d4) as u32, self.cfg.eps.to_bits()].iter().flat_map(|x| x.to_ne_bytes()).collect();
        let pl = &self.k.rows.grouped.norm_gemv_px1;
        let mut rec = Rec::new(&self.gpu.queue, false);
        if grouped {
            let d0 = Dispatch { g: Group::Experts, pl: pl.clone(), p, binds: vec![(1, rows.arena.clone(), 0), (2, wb.clone(), 0), (3, nb.clone(), 0)], groups: (nrow.div_ceil(RPG), 1), threads: TPG, bytes: 0 };
            self.emit_router_rows(&mut rec, &rows, &d0, b)?;
        } else {
            for j in 0..b {
                rec.go_raw(Group::Experts, pl, &p, &[(1, &rows.arena, 4 * j * block), (2, &wb, 0), (3, &nb, 0)], (nrow.div_ceil(RPG), 1), TPG, 0)?;
            }
        }
        rec.finish()?;
        let a = metal::buffer_slice::<f32>(&rows.arena, block * b);
        Ok((0..b)
            .map(|j| {
                let mut v = a[j * block + d4..j * block + d4 + d].to_vec();
                v.extend_from_slice(&a[j * block + 2 * d4..j * block + 2 * d4 + nrow]);
                v
            })
            .collect())
    }

    /// C1's probe, before the grouped kernels are used: on the loaded weights, every NVFP4 visit's w13 (and w2
    /// with its combination; and the MXFP8 visits') for B rows, as one grouped dispatch and as B one-row
    /// dispatches, `reps` command buffers each (median GPU µs a visit). `shared`: every row chose the same 8
    /// experts at a visit (each grouped run holds all B rows); `distinct`: no two rows share one. The arena
    /// holds B decode blocks filled with small values. The grouped outputs are checked against the one-row
    /// ones bit for bit (gu, act, down, moe, y, sum and the conv states).
    pub fn c1_probe(&self, reps: usize, bs: &[usize], caps: &[usize], qs: &[usize]) -> Result<Value, String> {
        let c = &self.cfg;
        let bmax = bs.iter().copied().max().unwrap_or(1);
        let rows = self.rows(bmax)?;
        let d = c.hidden;
        let k = c.top_k;
        let conv_len = 6 * d;
        let convs: Vec<Buffer> = (0..bmax).map(|_| self.gpu.buffer(4 * conv_len)).collect::<Result<_, _>>()?;
        let fill = |seed: u32| {
            let a = metal::buffer_slice_mut::<f32>(&rows.arena, rows.block * rows.bmax);
            let mut z = seed.wrapping_mul(2654435761) | 1;
            for v in a.iter_mut() {
                z ^= z << 13;
                z ^= z >> 17;
                z ^= z << 5;
                *v = ((z >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.25;
            }
            for (j, s) in convs.iter().enumerate() {
                let v = metal::buffer_slice_mut::<f32>(s, conv_len);
                for (i, x) in v.iter_mut().enumerate() {
                    *x = (((i * 7 + j * 3) % 23) as f32 - 11.0) * 0.01;
                }
            }
        };
        let route = |b: usize, shared: bool| {
            let ia = metal::buffer_slice_mut::<u32>(&rows.ints, rows.ints_block * rows.bmax);
            for (vi, vs) in self.plan.visits.iter().enumerate() {
                for j in 0..b {
                    for s in 0..k {
                        let e = if shared { vi * 37 + s * 13 } else { vi * 37 + 8 * j + s };
                        ia[j * rows.ints_block + vs.ids as usize + s] = (e % c.n_experts) as u32;
                    }
                }
            }
            let a = metal::buffer_slice_mut::<f32>(&rows.arena, rows.block * rows.bmax);
            for vs in &self.plan.visits {
                for j in 0..b {
                    for s in 0..k {
                        a[j * rows.block + vs.wts as usize + s] = 0.125 + 0.01 * s as f32;
                    }
                }
            }
        };
        let median = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let fmt_visits = |f: ExpertFormat| -> Vec<usize> { (0..self.plan.visits.len()).filter(|&vi| self.w.layers[self.plan.visits[vi].layer].w13.format == f).collect() };
        // One visit's w13 (`w2`: its w2 and combination), for b rows: grouped, or b one-row dispatches.
        let encode = |rec: &mut Rec, vi: usize, b: usize, w2: bool, grouped: bool, cap: usize, q: usize| -> Result<(), String> {
            let vs = &self.plan.visits[vi];
            let l = &self.w.layers[vs.layer];
            let mx = l.w13.format == ExpertFormat::Mxfp8;
            let inter = c.intermediate;
            let bases: Vec<u32> = (0..b).map(|j| (j * rows.block) as u32).collect();
            let ibases: Vec<u32> = (0..b).map(|j| (j * rows.ints_block) as u32).collect();
            let bytes = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|x| x.to_ne_bytes()).collect() };
            let gk = &self.k.rows.grouped;
            if !w2 {
                let p = bytes(&[(2 * inter) as u32, d as u32, inter as u32, k as u32, vs.x, vs.gu, vs.act, vs.ids, c.gate_softcap.to_bits(), c.up_softcap.to_bits()]);
                let (db, dof) = self.wb(&l.w13.data);
                let (sb, sof) = self.wb(&l.w13.scales);
                let gsb = (4, &self.w.gs, l.w13.gs as usize * 4);
                if grouped {
                    let mut binds = vec![(1, &rows.arena, 0), (2, db, dof), (3, sb, sof), (8, &rows.ints, 0)];
                    if !mx {
                        binds.push(gsb);
                    }
                    return self.go_w13_rows(rec, mx, &p, &binds, &bases, &ibases, cap, q, 0);
                }
                let groups = if mx { (k * inter).div_ceil(RPG) } else { (k * inter / 2).div_ceil(RPG) };
                for j in 0..b {
                    let mut binds = vec![(1, &rows.arena, 4 * j * rows.block), (2, db, dof), (3, sb, sof), (8, &rows.ints, 4 * j * rows.ints_block)];
                    if !mx {
                        binds.push(gsb);
                    }
                    rec.go_raw(Group::Experts, if mx { &gk.w13_mx1 } else { &gk.w13_nv1 }, &p, &binds, (groups, 1), TPG, 0)?;
                }
                return Ok(());
            }
            let p = bytes(&[d as u32, inter as u32, k as u32, vs.act, vs.down, vs.moe, vs.ids, vs.wts, 1, vs.y, 0, (3 * d) as u32, vs.resid, vs.out, super::engine::rsqrt_div(c.conv_k + 1).to_bits()]);
            let (db, dof) = self.wb(&l.w2.data);
            let (sb, sof) = self.wb(&l.w2.scales);
            let (tb, to) = self.wb(&l.mlp_post_conv);
            let gsb = (4, &self.w.gs, l.w2.gs as usize * 4);
            if grouped {
                let mut binds = vec![(1, &rows.arena, 0), (2, db, dof), (3, sb, sof), (5, tb, to), (8, &rows.ints, 0)];
                if !mx {
                    binds.push(gsb);
                }
                let io = vec![(0u32, (3 * d) as u32); b];
                let cv: Vec<(&Buffer, usize)> = convs[..b].iter().map(|s| (s, 0)).collect();
                return self.go_w2_rows(rec, mx, &p, &io, &binds, &cv, &bases, &ibases, cap, 0);
            }
            for j in 0..b {
                let mut binds = vec![(1, &rows.arena, 4 * j * rows.block), (2, db, dof), (3, sb, sof), (5, tb, to), (8, &rows.ints, 4 * j * rows.ints_block), (9, &convs[j], 0)];
                if !mx {
                    binds.push(gsb);
                }
                rec.go_raw(Group::Experts, if mx { &gk.w2_mx1 } else { &gk.w2_nv1 }, &p, &binds, (d.div_ceil(8), 1), 32 * k, 0)?;
            }
            Ok(())
        };
        let gpu_s = |rec: Rec| -> Result<f64, String> { Ok(rec.finish()?.0.iter().map(|t| t.1).sum()) };
        let mut out = json!({"reps": reps, "timings": [], "bit_for_bit": []});
        let cq: Vec<(usize, usize)> = caps.iter().flat_map(|&c| qs.iter().map(move |&q| (c, q))).collect();
        for (fmt, fname) in [(ExpertFormat::Nvfp4, "nvfp4"), (ExpertFormat::Mxfp8, "mxfp8")] {
            let vis = fmt_visits(fmt);
            for (w2, kname) in [(false, "w13"), (true, "w2")] {
                for &b in bs {
                    for shared in [true, false] {
                        route(b, shared);
                        for &(cap, q) in &cq {
                            // Q is a w13 NVFP4 form (the bit checks run w2 at every Q all the same).
                            if (cap > 2 && cap / 2 >= b) || (q == 2 && (fmt == ExpertFormat::Mxfp8 || w2)) {
                                continue;
                            }
                            let mut t1 = Vec::new();
                            let mut tg = Vec::new();
                            for r in 0..reps {
                                for grouped in [false, true] {
                                    let mut rec = Rec::new(&self.gpu.queue, false);
                                    for &vi in &vis {
                                        encode(&mut rec, vi, b, w2, grouped, cap, q)?;
                                    }
                                    let t = gpu_s(rec)? / vis.len() as f64;
                                    if r > 0 {
                                        (if grouped { &mut tg } else { &mut t1 }).push(t);
                                    }
                                }
                            }
                            let e = json!({"kernel": format!("{kname}_{fname}"), "b": b, "shared": shared, "cap": cap, "q": q,
                                "one_row_x_b_us": median(t1) * 1e6, "grouped_us": median(tg) * 1e6});
                            eprintln!("c1 probe: {e}");
                            out["timings"].as_array_mut().unwrap().push(e);
                            // Bits: the same inputs both ways, w13 then w2, every visit of the format; the outputs.
                            if w2 {
                                continue;
                            }
                            let t0 = Instant::now();
                            let mut got: Vec<Vec<u32>> = Vec::new();
                            for grouped in [false, true] {
                                fill(b as u32 + 7);
                                route(b, shared);
                                let mut rec = Rec::new(&self.gpu.queue, false);
                                for &vi in &vis {
                                    encode(&mut rec, vi, b, false, grouped, cap, q)?;
                                    encode(&mut rec, vi, b, true, grouped, cap, q)?;
                                }
                                rec.finish()?;
                                let a = metal::buffer_slice::<f32>(&rows.arena, rows.block * rows.bmax);
                                let mut v = Vec::new();
                                for &vi in &vis {
                                    let vs = &self.plan.visits[vi];
                                    for j in 0..b {
                                        let o = j * rows.block;
                                        for (off, n) in [(vs.gu, k * 2 * c.intermediate), (vs.act, k * c.intermediate), (vs.down, k * d), (vs.moe, d), (vs.y, d), (vs.out, d)] {
                                            v.extend(a[o + off as usize..o + off as usize + n].iter().map(|x| x.to_bits()));
                                        }
                                    }
                                }
                                for s in &convs[..b] {
                                    v.extend(metal::buffer_slice::<f32>(s, conv_len).iter().map(|x| x.to_bits()));
                                }
                                got.push(v);
                            }
                            let differ = got[0].iter().zip(&got[1]).filter(|(x, y)| x != y).count();
                            let e = json!({"kernels": format!("w13 and w2 {fname}"), "b": b, "shared": shared, "cap": cap, "q": q, "values": got[0].len(), "differ": differ, "s": t0.elapsed().as_secs_f64()});
                            eprintln!("c1 probe bits: {e}");
                            out["bit_for_bit"].as_array_mut().unwrap().push(e);
                        }
                    }
                }
            }
        }
        // Ratios to the one-row dispatch at B = 1 of the same kernel.
        let arr = out["timings"].as_array().unwrap().clone();
        for e in out["timings"].as_array_mut().unwrap() {
            let base = arr.iter().find(|x| x["kernel"] == e["kernel"] && x["b"] == 1 && x["q"] == 1).map(|x| x["one_row_x_b_us"].as_f64().unwrap());
            if let Some(t) = base {
                let r = e["grouped_us"].as_f64().unwrap() / t;
                e["grouped_over_1"] = json!((r * 1000.0).round() / 1000.0);
                let r = e["one_row_x_b_us"].as_f64().unwrap() / t;
                e["one_row_x_b_over_1"] = json!((r * 1000.0).round() / 1000.0);
            }
        }
        Ok(out)
    }
}
