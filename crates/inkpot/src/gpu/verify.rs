//! Multi-row speculative verify: N consecutive positions p .. p + N - 1 of ONE session in one step,
//! teacher-forced on [anchor, d1 .. d(N-1)], each row's results the plain decode step's at its position, bit for bit.
//!
//! - Each row is the one-row `encode` at its own position (`Engine::encode_at`: its τ, KV slot, conv parity, lo and
//!   nsplit), replayed into ONE command buffer as `step_rows` replays rows of separate sessions, with the B-row twins
//!   that are exact for rows of one session (`gpu::rows::OneSession`): the conv epilogue in its serial form, the w2
//!   combination serial (experts_w2_combine_serial), attn_rows row by row, and with A2 the attention cores of all rows
//!   as one dispatch (Z2's R3b, attention_gqa_vrows) and their merges as another.
//! - The rows write the conv state in row order, as N plain steps would. Before row 0 the step copies the parity row
//!   0 reads (the snapshot); `commit_rows(a)` rebuilds both parities as plain decode leaves them after position p + a
//!   from the snapshot and the rows' own conv inputs (vs.k, vs.v, vs.o, vs.moe in each row's arena block: exactly the
//!   values the convolutions stored). With a = N - 1 the state written in order is already that.
//! - The KV: a verify session's sliding rings hold window + nmax - 1 positions (`Engine::session_verify`), so every
//!   row's KV can be written before any row's core reads (A2, and bias_table_rows between attn_rows and the cores in
//!   A1 as well) and a rejected row's write evicts nothing a later window needs. Rows past the accepted prefix sit
//!   past `pos` and the next cycle overwrites them; nothing is copied back.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::time::Instant;

use objc2::rc::Retained;
use objc2_metal::MTLBuffer;
use serde_json::{Value, json};

use super::engine::{Dispatch, Engine, Group, NONE, Rec, Session, StepStats};
use super::rows::{OneSession, Rows};
use crate::metal::{self, Buffer};
use crate::reference::cmd::top2;

/// One verify row's results: the GPU's argmax (ties to the lower id) and its logit; with `want_top2`, the top two
/// over the row's logits on the host (`reference::cmd::top2`, as `inkpot run` reports a position).
#[derive(Clone, Copy, Debug)]
pub struct RowOut {
    pub argmax: (u32, f32),
    pub top2: Option<[(u32, f32); 2]>,
}

/// The parameters of vr_conv_snap and vr_conv_commit (rows.metal).
#[repr(C)]
#[derive(Clone, Copy)]
struct VrConvP {
    q: u32,
    a: u32,
    block: u32,
}

/// The buffers of the verify for up to `nmax` rows: the rows' arena and integer blocks, the conv regions' table and
/// the snapshot. One verify is outstanding at a time (`commit_rows` closes it).
pub struct Verifier {
    pub rows: Rows,
    pub nmax: usize,
    pub(crate) one: OneSession,
    /// (base, C, the input's arena offset, the snapshot offset) per (visit, conv state), as uint4.
    regs: Buffer,
    nreg: usize,
    cmax: usize,
    snap: Buffer,
    /// The verify not yet committed: (p, N).
    last: Cell<Option<(usize, usize)>>,
}

impl Verifier {
    /// "a1" (each row's core, in row order) or "a2" (one dispatch; "a2-d128" its head-size-128 form).
    pub fn attn_name(&self) -> &'static str {
        match (self.one.core, self.one.d128) {
            (false, _) => "a1",
            (true, false) => "a2",
            (true, true) => "a2-d128",
        }
    }

    /// Zero-copy unified-memory slice of row `k`'s logits (`unpadded_vocab` f32s) after `verify_rows`.
    pub fn logits<'r>(&'r self, eng: &Engine, k: usize) -> &'r [f32] {
        self.rows.logits(eng, k)
    }

    /// Total GPU buffer bytes held by this verifier (rows + conv table + conv snapshot).
    pub fn bytes(&self) -> usize {
        self.rows.arena.length() + self.rows.ints.length() + self.regs.length() + self.snap.length()
    }

    /// Clear any outstanding uncommitted verify state (used if host-side verification aborts on error).
    pub fn abort(&self) {
        self.last.set(None);
    }
}

impl Engine<'_> {
    /// The verify's buffers for up to `nmax` (1..=8) rows. `attn`: "a1", "a2" or "a2-d128" (§5's two attention steps).
    pub fn verifier(&self, nmax: usize, attn: &str) -> Result<Verifier, String> {
        if !(1..=8).contains(&nmax) {
            return Err(format!("a verify takes 1 to 8 rows, not {nmax}"));
        }
        let one = match attn {
            "a1" => OneSession { core: false, d128: false },
            "a2" => OneSession { core: true, d128: false },
            "a2-d128" => OneSession { core: true, d128: true },
            _ => return Err(format!("the verify's attention is a1, a2 or a2-d128, not {attn:?}")),
        };
        let rows = self.rows(nmax)?;
        // The conv regions of a session's buffer (its layout depends on the plan only).
        let s = self.session(1)?;
        let mut regs: Vec<u32> = Vec::new();
        let mut at = 0usize;
        let mut cmax = 0usize;
        for (vi, vs) in self.plan.visits.iter().enumerate() {
            let ins = [vs.k, vs.v, vs.o, vs.moe];
            for (j, &input) in ins.iter().enumerate() {
                let c = s.conv_c[vi][j];
                regs.extend_from_slice(&[s.conv_at[vi][j], c as u32, input, at as u32]);
                at += 3 * c;
                cmax = cmax.max(c);
            }
        }
        let nreg = regs.len() / 4;
        let rb = self.gpu.buffer(4 * regs.len())?;
        metal::buffer_slice_mut::<u32>(&rb, regs.len()).copy_from_slice(&regs);
        let snap = self.gpu.buffer(4 * at)?;
        Ok(Verifier { rows, nmax, one, regs: rb, nreg, cmax, snap, last: Cell::new(None) })
    }

    /// The verify: rows j = 0 .. N - 1 (N = `toks.len()`) at positions s.pos + j, teacher-forced on `toks`, in one
    /// command buffer; KV and conv written in row order after the parity row 0 reads is copied. Does not move `s.pos`
    /// (`commit_rows` does). Each row's logits are then `v.rows.logits(eng, j)` and its experts `v.rows.chosen`.
    pub fn verify_rows(&self, v: &Verifier, s: &mut Session, toks: &[u32], want_top2: bool, profile: bool) -> Result<(StepStats, Vec<RowOut>), String> {
        self.verify_rows_with_adapter(v, s, toks, want_top2, profile, None)
    }

    /// Multi-row speculative verify with an optional active character cartridge/knob LoRA adapter.
    pub fn verify_rows_with_adapter(
        &self,
        v: &Verifier,
        s: &mut Session,
        toks: &[u32],
        want_top2: bool,
        profile: bool,
        adapter: Option<&super::cartridge::GpuActiveAdapter>,
    ) -> Result<(StepStats, Vec<RowOut>), String> {
        let n = toks.len();
        let p = s.pos;
        if n == 0 || n > v.nmax {
            return Err(format!("verify_rows: {n} rows for buffers of {}", v.nmax));
        }
        if v.last.get().is_some() {
            return Err("verify_rows: the last verify is not committed".into());
        }
        if p + n > s.max_ctx {
            return Err(format!("verify_rows: positions {p}..{} are past the session's {}", p + n, s.max_ctx));
        }
        for (vi, k) in s.kv_at.iter().enumerate() {
            if let Some(w) = k.window {
                if k.cap < (w + n - 1).min(s.max_ctx) {
                    return Err(format!("verify_rows: visit {vi}'s ring holds {} positions; {n} rows need {} (Engine::session_verify)", k.cap, w + n - 1));
                }
            }
        }
        let t0 = Instant::now();
        let rows = &v.rows;
        let all = metal::buffer_slice_mut::<u32>(&rows.ints, rows.ints_block * rows.bmax);
        for (j, &t) in toks.iter().enumerate() {
            if t as usize >= self.cfg.vocab {
                return Err(format!("verify_rows: row {j}: token {t} is outside the vocabulary"));
            }
            let ints = &mut all[j * rows.ints_block..(j + 1) * rows.ints_block];
            ints[self.plan.token as usize] = t;
            for (vi, vs) in self.plan.visits.iter().enumerate() {
                let f = vs.forced as usize;
                match s.forced.get(&(vi, p + j)) {
                    Some(e) => {
                        if e.len() != self.cfg.top_k || e.iter().any(|&x| x >= self.cfg.n_experts) {
                            return Err(format!("verify_rows: forced routes at visit {vi}, position {}: {e:?}", p + j));
                        }
                        for (i, &x) in e.iter().enumerate() {
                            ints[f + i] = x as u32;
                        }
                    }
                    None => ints[f] = NONE,
                }
            }
        }
        let name = |d: &Dispatch| -> Option<&'static str> {
            let ptr = Retained::as_ptr(&d.pl) as *const () as usize;
            self.kernel_names.iter().find(|x| x.0 == ptr).map(|x| x.1)
        };
        let mut lists = Vec::with_capacity(n);
        for j in 0..n {
            let mut cap = Rec::new(&self.gpu.queue, false);
            cap.capture = Some(Vec::new());
            self.encode_at_with_adapter(&mut cap, s, p + j, true, adapter)?;
            let l = cap.capture.take().unwrap();
            if v.one.core && n >= 2 {
                // A2: the core twin runs the merges; a merge follows its core directly (encode_visit).
                let mut keep = Vec::with_capacity(l.len());
                let mut after_core = false;
                for d in l {
                    let nm = name(&d);
                    if after_core && nm == Some("attention_merge") {
                        after_core = false;
                        continue;
                    }
                    after_core = nm == Some("attention_gqa");
                    keep.push(d);
                }
                lists.push(keep);
            } else {
                lists.push(l);
            }
        }
        let mut rec = Rec::new(&self.gpu.queue, profile);
        if n >= 2 {
            // The snapshot of parity p % 2 (row 1 overwrites it).
            let prm = VrConvP { q: (p % 2) as u32, a: 0, block: 0 };
            rec.go2(Group::Other, &self.k.rows.conv_snap, &prm, &[(2, &v.regs, 0), (3, &v.snap, 0), (9, &s.conv, 0)], ((3 * v.cmax).div_ceil(256), v.nreg), 256, 0)?;
        }
        self.replay_rows_as(&mut rec, rows, &lists, n >= 2, Some(v.one))?;
        let encode_s = t0.elapsed().as_secs_f64();
        let kernels = rec.take_kernels();
        let (times, cbs, dispatches, mut bytes, dcount) = rec.finish()?;
        if n >= 2 {
            *bytes.entry(Group::Experts).or_default() += self.grouped_bytes(rows, n);
        }
        let mut kernel_gpu_s: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        if kernels.len() == times.len() {
            for (k, t) in kernels.iter().zip(&times) {
                let nm = self.kernel_names.iter().chain(&self.k.rows.names).find(|x| x.0 == *k).map_or("?", |x| x.1);
                let e = kernel_gpu_s.entry(nm.to_string()).or_default();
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
        let ia = metal::buffer_slice::<u32>(&rows.ints, rows.ints_block * rows.bmax);
        let fa = metal::buffer_slice::<f32>(&rows.arena, rows.block * rows.bmax);
        let outs = (0..n)
            .map(|j| {
                let argmax = ia_argmax(ia, fa, rows, self, j);
                let top2 = want_top2.then(|| {
                    let ((i1, v1), (i2, v2)) = top2(rows.logits(self, j));
                    [(i1 as u32, v1), (i2 as u32, v2)]
                });
                RowOut { argmax, top2 }
            })
            .collect();
        st.argmax = Some(ia_argmax(ia, fa, rows, self, 0));
        v.last.set(Some((p, n)));
        Ok((st, outs))
    }

    /// The commit after `verify_rows` accepted `a` drafts (a < N): the conv state becomes plain decode's after position
    /// p + a (both parities; nothing to do when a = N - 1), then s.pos = p + a + 1. The stats of the commit's command
    /// buffer (none when there was nothing to do).
    pub fn commit_rows(&self, v: &Verifier, s: &mut Session, a: usize) -> Result<StepStats, String> {
        let (p, n) = v.last.get().ok_or("commit_rows: no verify to commit")?;
        if s.pos != p || a >= n {
            return Err(format!("commit_rows: a = {a} after a verify of {n} rows at {p}, the session at {}", s.pos));
        }
        let mut st = StepStats::default();
        if a + 1 < n {
            let t0 = Instant::now();
            let prm = VrConvP { q: ((p + a + 1) % 2) as u32, a: a as u32, block: v.rows.block as u32 };
            let mut rec = Rec::new(&self.gpu.queue, false);
            rec.go2(Group::Other, &self.k.rows.conv_commit, &prm, &[(1, &v.rows.arena, 0), (2, &v.regs, 0), (3, &v.snap, 0), (9, &s.conv, 0)], (v.cmax.div_ceil(256), v.nreg), 256, 0)?;
            let (times, cbs, dispatches, _, _) = rec.finish()?;
            st = StepStats { wall_s: t0.elapsed().as_secs_f64(), gpu_s: times.iter().map(|t| t.1).sum(), command_buffers: cbs, dispatches, syncs: 1, ..Default::default() };
        }
        s.pos = p + a + 1;
        v.last.set(None);
        Ok(st)
    }

    /// A2: the rows' attention_gqa dispatches `ds` (row k's at its block of `rows`) as one attention_gqa_vrows dispatch
    /// over (hkv, N · NS_max), then (if any row has more than one split) one attention_merge_vrows over (hq, N).
    pub(crate) fn emit_core_rows(&self, rec: &mut Rec, rows: &Rows, ds: &[&Dispatch], d128: bool) -> Result<(), String> {
        let b = ds.len();
        let d0 = ds[0];
        let w = |d: &Dispatch, i: usize| u32::from_ne_bytes([d.p[4 * i], d.p[4 * i + 1], d.p[4 * i + 2], d.p[4 * i + 3]]);
        let kv = |d: &Dispatch| d.binds.iter().find(|x| x.0 == 10).map(|x| (Retained::as_ptr(&x.1), x.2));
        for d in ds {
            if d.p.len() != 80 || d.groups.0 != d0.groups.0 || d.threads != d0.threads || (0..5).any(|i| w(d, i) != w(d0, i)) || kv(d) != kv(d0) || kv(d).is_none() {
                return Err("the verify's core twin: the rows are not one visit of one session".into());
            }
        }
        let ns = ds.iter().map(|d| w(d, 16)).max().unwrap() as usize;
        let mut p: Vec<u8> = Vec::with_capacity(40 + 8 * 80);
        p.extend_from_slice(&(b as u32).to_ne_bytes());
        p.extend_from_slice(&(ns as u32).to_ne_bytes());
        for k in 0..8 {
            p.extend_from_slice(&(if k < b { (k * rows.block) as u32 } else { 0 }).to_ne_bytes());
        }
        for k in 0..8 {
            p.extend_from_slice(&ds[k.min(b - 1)].p);
        }
        let (kvb, kvo) = d0.binds.iter().find(|x| x.0 == 10).map(|x| (&x.1, x.2)).unwrap();
        let rk = &self.k.rows;
        let pl = if d128 && w(d0, 2) == 128 { &rk.attn_vrows_d128 } else { &rk.attn_vrows };
        let bytes = ds.iter().map(|d| d.bytes).sum();
        rec.go_raw(Group::AttnCore, pl, &p, &[(1, &rows.arena, 0), (10, kvb, kvo)], (d0.groups.0, b * ns), d0.threads, bytes)?;
        if ns > 1 {
            rec.go_raw(Group::AttnCore, &rk.merge_vrows, &p, &[(1, &rows.arena, 0)], (w(d0, 0) as usize, b), 32, 0)?;
        }
        Ok(())
    }

    /// B-s: the state a session holds at `s.pos`, digested (FNV-1a 64 over the bits, in position order): per visit the
    /// keys and values a later query can still see (sliding visits: the last `window` positions, through the ring's
    /// map, so a 1,024-slot and a 1,031-slot ring compare; full visits: 0 .. pos), as f32 (half storage converted
    /// exactly), and the conv state's two parities. Equal digests: equal state, whatever the ring's size.
    pub fn state_digest(&self, s: &Session) -> Value {
        let fnv = |h: &mut u64, xs: &[f32]| {
            for x in xs {
                for b in x.to_bits().to_le_bytes() {
                    *h ^= b as u64;
                    *h = h.wrapping_mul(0x100_0000_01b3);
                }
            }
        };
        let mut visits = Vec::new();
        let mut all = 0xcbf2_9ce4_8422_2325u64;
        for (vi, k) in s.kv_at.iter().enumerate() {
            let lo = k.window.map_or(0, |w| s.pos.saturating_sub(w));
            let mut hk = 0xcbf2_9ce4_8422_2325u64;
            let mut hv = hk;
            for j in lo..s.pos {
                let (kr, vr) = s.kv_row(vi, j);
                fnv(&mut hk, &kr);
                fnv(&mut hv, &vr);
            }
            let mut hc = [0xcbf2_9ce4_8422_2325u64; 2];
            for (q, h) in hc.iter_mut().enumerate() {
                for j in 0..4 {
                    fnv(h, s.conv_state(vi, j, q));
                }
            }
            for x in [hk, hv, hc[0], hc[1]] {
                fnv(&mut all, &[f32::from_bits(x as u32), f32::from_bits((x >> 32) as u32)]);
            }
            visits.push(json!({"visit": vi, "positions": [lo, s.pos], "k": format!("{hk:016x}"), "v": format!("{hv:016x}"),
                "conv_parity0": format!("{:016x}", hc[0]), "conv_parity1": format!("{:016x}", hc[1])}));
        }
        json!({"format": "inkpot s1a state digest v1", "pos": s.pos, "all": format!("{all:016x}"), "visits": visits})
    }
}

/// A copy of a session's state (its KV and conv buffers, taps ring and position), so several arms of a proof run from
/// one prefill (`inkpot run --spec a+b --spec-rows 2,4,8`): restoring it gives the state the prefill left, byte for byte.
pub struct SessionCopy {
    pos: usize,
    kv: Vec<u8>,
    conv: Vec<u8>,
    taps: Option<Vec<u8>>,
}

impl Session {
    pub fn copy_state(&self) -> SessionCopy {
        let all = |b: &Buffer| metal::buffer_slice::<u8>(b, b.length()).to_vec();
        SessionCopy { pos: self.pos, kv: all(&self.kv), conv: all(&self.conv), taps: self.taps.as_ref().map(|t| all(&t.buf)) }
    }

    pub fn restore_state(&mut self, c: &SessionCopy) -> Result<(), String> {
        let put = |b: &Buffer, v: &[u8]| -> Result<(), String> {
            if b.length() != v.len() {
                return Err("restore_state: not this session's copy".into());
            }
            metal::buffer_slice_mut::<u8>(b, v.len()).copy_from_slice(v);
            Ok(())
        };
        put(&self.kv, &c.kv)?;
        put(&self.conv, &c.conv)?;
        match (&self.taps, &c.taps) {
            (Some(t), Some(v)) => put(&t.buf, v)?,
            (None, None) => {}
            _ => return Err("restore_state: the taps differ".into()),
        }
        self.pos = c.pos;
        Ok(())
    }
}

/// Row k's GPU argmax and its logit.
fn ia_argmax(ia: &[u32], fa: &[f32], rows: &Rows, eng: &Engine, k: usize) -> (u32, f32) {
    (ia[k * rows.ints_block + eng.plan.head.argmax as usize], fa[k * rows.block + eng.plan.head.argmax_v as usize])
}
