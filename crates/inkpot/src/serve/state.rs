//! Reusing the previous request's per-visit state (deliverable 4 of M4; re-derived at M5 for M2's
//! batched prefill).
//!
//! What a sequence leaves behind (`gpu::engine::Session`, docs/MODEL.md §8), per visit:
//! - KV rows: the 8 full-attention visits keep every position; the 40 sliding visits keep a ring of
//!   `cap` = 1,024 slots, position p in slot p % cap, so position p overwrites p − 1,024. A batched
//!   chunk of positions a..b writes the same slots as decode steps would (`pf_kv_commit`, after the
//!   chunk's attention, which reads the ring's earlier rows); a chunk is at most 512 < cap positions,
//!   so it never writes a slot twice;
//! - the four short convolutions' last three inputs, in two parities. A decode step at p reads parity
//!   p % 2 and writes the other, leaving p % 2 as it was. A batched chunk a..b reads parity a % 2 and
//!   writes parity b % 2 (the last three inputs before b); it leaves the other parity, (b − 1) % 2,
//!   holding whatever it held before, which is the state before b − 1 only when the chunk has one row.
//!
//! So after processing positions 0..pos, the live state can resume at `pos` (the new prompt extends
//! everything processed) for free, and at `pos − 1` for free only if position pos − 1 ran alone (a
//! decode step or a one-row chunk): then parity (pos − 1) % 2 still holds the state before pos − 1,
//! and the ring still holds pos − 1,024 .. pos − 1, a superset of what the query at pos − 1 sees.
//! `Store::back1` records which. Two positions back is impossible from the live state alone: the
//! convolution state before pos − 2 is gone (its inputs are not kept anywhere), and once pos > 1,024 so
//! are ring rows.
//!
//! The prefill (`prefill_ops`): positions at..X batched, in chunks that STOP at X = n − 1 (the
//! checkpoint position, the last prompt token), the checkpoint taken there, then X alone as a decode
//! step with the head (its logits choose the first generated token). Generated tokens run as decode
//! steps. So every request leaves the live state after a decode step, and back-one valid.
//!
//! The one checkpoint. At position X (see `Store::plan`), take the state before X: the convolutions'
//! parity X % 2 (19,968 floats a visit, 3.8 MB in all) and nothing else yet. From then on, before a
//! token at p overwrites ring slot p % cap, the row it overwrites (position q = p − cap, if q is one
//! the state at X holds, i.e. X − cap ≤ q < X, and if q has not been saved already) is copied out
//! first: 40 visits × K and V × 1,024 values = 320 KB a position with f32 KV (160 KB with half KV),
//! for at most the first 1,024 positions after X. A batched chunk saves the rows of all its positions
//! before it runs. Full visits need nothing: rows before X are never overwritten by later positions.
//! Restoring writes the parity and the saved rows back and sets pos = X; the checkpoint stays valid
//! for further restores (every overwrite of a row it needs is preceded by its save).
//!
//! Invariant used by `before_step`: if q is not saved, its slot still holds q. Processing after X is
//! sequential from a resume point ≥ X (decode steps, or chunks whose positions are all saved before
//! the chunk runs), so the first position to overwrite q's slot after X is q + cap, which saves it; a
//! resume below X drops the checkpoint (`Store::begin`).

use std::collections::BTreeMap;

use crate::cartridge::VariantId;

/// Where one visit's state lives in the session's two buffers: KV offsets in KV elements (`Layout::
/// kv_elem` bytes each), convolution offsets in floats.
#[derive(Clone, Debug)]
pub struct VisitLayout {
    pub k: usize,
    pub v: usize,
    /// Ring slots (sliding visits) or positions (full visits).
    pub cap: usize,
    pub sliding: bool,
    pub kvd: usize,
    /// Base of each convolution state; parity q of state j is at base + q · 3 · C_j.
    pub conv_at: [usize; 4],
    pub conv_c: [usize; 4],
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub visits: Vec<VisitLayout>,
    /// Bytes of one KV element: 4 (f32) or 2 (half, `--kv half`). The saved ring rows are kept in
    /// the KV's own format, bit for bit.
    pub kv_elem: usize,
}

impl Layout {
    fn conv_parity(&self, q: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.visits.iter().flat_map(move |v| (0..4).map(move |j| (v.conv_at[j] + q * 3 * v.conv_c[j], 3 * v.conv_c[j])))
    }

    /// The bytes of one position's rows over all sliding visits.
    fn ring_row_bytes(&self) -> usize {
        self.visits.iter().filter(|v| v.sliding).map(|v| 2 * v.kvd * self.kv_elem).sum()
    }

    fn ring_cap(&self) -> Option<usize> {
        self.visits.iter().find(|v| v.sliding).map(|v| v.cap)
    }
}

pub struct Checkpoint {
    /// The position it restores to: the state after `0..pos` (before `pos`).
    pub pos: usize,
    conv: Vec<f32>,
    /// position q → its K and V rows in every sliding visit (the KV's bytes), saved before they were
    /// overwritten.
    saved: BTreeMap<usize, Vec<u8>>,
    /// Softcapped logits and GPU argmax produced at `pos - 1`, so an exact retry of the same prompt
    /// of `pos` tokens needs zero GPU steps.
    pub logits: Vec<f32>,
    pub argmax: u32,
}

impl Checkpoint {
    /// Take the state before position `pos` from a live session at `pos`.
    pub fn take(l: &Layout, conv: &[f32], pos: usize) -> Checkpoint {
        Self::take_with_head(l, conv, pos, Vec::new(), 0)
    }

    /// Take the state before position `pos` from a live session at `pos`, with `pos - 1`'s head output.
    pub fn take_with_head(l: &Layout, conv: &[f32], pos: usize, logits: Vec<f32>, argmax: u32) -> Checkpoint {
        let mut c = Vec::new();
        for (o, n) in l.conv_parity(pos % 2) {
            c.extend_from_slice(&conv[o..o + n]);
        }
        Checkpoint { pos, conv: c, saved: BTreeMap::new(), logits, argmax }
    }

    /// Bytes held (the convolution parity, the cached logits, and the saved rows).
    pub fn bytes(&self) -> usize {
        4 * (self.conv.len() + self.logits.len()) + self.saved.values().map(Vec::len).sum::<usize>()
    }

    pub fn saved_rows(&self) -> usize {
        self.saved.len()
    }

    /// Call before the token at position `p` runs on the live session (for a batched chunk, for every
    /// position of the chunk before the chunk runs). `kv`: the session's KV buffer, as bytes.
    pub fn before_step(&mut self, l: &Layout, kv: &[u8], p: usize) {
        let Some(cap) = l.ring_cap() else { return };
        if p < cap || p < self.pos || p >= self.pos + cap {
            return;
        }
        let q = p - cap;
        if self.saved.contains_key(&q) {
            return;
        }
        let slot = q % cap;
        let e = l.kv_elem;
        let mut row = Vec::with_capacity(l.ring_row_bytes());
        for v in l.visits.iter().filter(|v| v.sliding) {
            row.extend_from_slice(&kv[(v.k + slot * v.kvd) * e..(v.k + (slot + 1) * v.kvd) * e]);
            row.extend_from_slice(&kv[(v.v + slot * v.kvd) * e..(v.v + (slot + 1) * v.kvd) * e]);
        }
        self.saved.insert(q, row);
    }

    /// Put the state before `self.pos` back into the live session (which then resumes there). `kv`:
    /// the session's KV buffer, as bytes.
    pub fn restore(&self, l: &Layout, kv: &mut [u8], conv: &mut [f32]) {
        let mut at = 0;
        for (o, n) in l.conv_parity(self.pos % 2) {
            conv[o..o + n].copy_from_slice(&self.conv[at..at + n]);
            at += n;
        }
        let e = l.kv_elem;
        for (&q, row) in &self.saved {
            let mut at = 0;
            for v in l.visits.iter().filter(|v| v.sliding) {
                let (slot, n) = (q % v.cap, v.kvd * e);
                kv[(v.k + slot * v.kvd) * e..][..n].copy_from_slice(&row[at..at + n]);
                at += n;
                kv[(v.v + slot * v.kvd) * e..][..n].copy_from_slice(&row[at..at + n]);
                at += n;
            }
        }
    }
}

/// How a request's prompt was started.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resume {
    /// From position 0.
    Cold,
    /// The live state, at the end of what was processed (the new prompt extends it).
    Extend,
    /// The live state, one position back (its other convolution parity; only after a position that
    /// ran alone, see `Store::back1`).
    Back1,
    /// The checkpoint at the previous prompt's last token.
    Checkpoint,
}

impl Resume {
    pub fn name(self) -> &'static str {
        match self {
            Resume::Cold => "cold",
            Resume::Extend => "extend",
            Resume::Back1 => "back1",
            Resume::Checkpoint => "checkpoint",
        }
    }
}

/// One operation of a prompt's prefill on the live session (`prefill_ops`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Positions a..b batched, as one engine chunk (`b == n` runs the head on row `b - 1`).
    Chunk(usize, usize),
    /// The session is at this position, the checkpoint's (`Store::wants_checkpoint`).
    Checkpoint(usize),
    /// Exact same-prompt retry at `pos == n`: logits & argmax come directly from `Checkpoint(n)`.
    Cached(usize),
}

/// The prefill of a prompt of `n` tokens on a session resumed at `at` (≤ n): positions at..n batched
/// in chunks of at most `chunk` (the last chunk evaluates the head on row `n − 1`) and the checkpoint
/// at `n`; or `Op::Cached(n)` when `at == n` (same-prompt retry from `Checkpoint(n)`).
pub fn prefill_ops(at: usize, n: usize, chunk: usize) -> Vec<Op> {
    assert!(n > 0 && at <= n && chunk > 0);
    if at == n {
        return vec![Op::Cached(n)];
    }
    let x = Store::plan(n);
    let mut ops: Vec<Op> = (at..x).step_by(chunk).map(|a| Op::Chunk(a, (a + chunk).min(x))).collect();
    ops.push(Op::Checkpoint(x));
    ops
}

/// The bookkeeping around one session: the tokens it holds, the weight variant hash they were
/// computed under, and the checkpoint.
#[derive(Default)]
pub struct Store {
    /// Tokens processed on the live session, in order (the session's pos is their count).
    pub tokens: Vec<u32>,
    /// P1: hash and full canonical identity of the active weight variant `(character_id, scale,
    /// nonzero_knobs)` that produced `tokens` and `ckpt` (`0` / `VariantId::base()` = unmodified base
    /// weights). Both the fast `u64` hash and full `VariantId` must match for KV or checkpoint reuse.
    pub variant_key: u64,
    pub variant_id: VariantId,
    pub ckpt: Option<Checkpoint>,
    pub reuse: bool,
    /// Whether the last position processed ran alone, so that the live state can go one position
    /// back (`Resume::Back1`): false after a batched chunk of two or more rows, after a back-one or
    /// checkpoint resume (the other parity is then stale) and on a fresh session.
    pub back1: bool,
    /// `--exact-resume`: never extend or go back one, only restore the checkpoint (or start cold), so
    /// every position a request reuses was computed as a cold run computes it (batched; the live
    /// state's decode-step positions are recomputed in chunks). A resumed request is then the same
    /// computation as a cold one, bit for bit, at the price of re-prefilling the previous generation.
    pub exact: bool,
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl Store {
    pub fn new(reuse: bool) -> Store {
        Store {
            tokens: vec![],
            variant_key: 0,
            variant_id: VariantId::base(),
            ckpt: None,
            reuse,
            back1: false,
            exact: false,
        }
    }

    /// Record positions that ran on the live session: `toks` from the session's previous position, as
    /// one decode step or one batched chunk.
    pub fn ran(&mut self, toks: &[u32]) {
        self.tokens.extend_from_slice(toks);
        self.back1 = toks.len() == 1;
    }

    /// The live state is unknown (a step or chunk failed): the next request starts cold.
    pub fn forget(&mut self) {
        self.tokens.clear();
        self.variant_key = 0;
        self.variant_id = VariantId::base();
        self.ckpt = None;
        self.back1 = false;
    }

    /// At `Op::Checkpoint(x)`: take a checkpoint there, unless one is already held at x (a retry of
    /// the same prompt resumes from it and keeps it) or reuse is off.
    pub fn wants_checkpoint(&self, x: usize) -> bool {
        self.reuse && self.ckpt.as_ref().is_none_or(|c| c.pos != x)
    }

    /// The checkpoint position for a prompt of n tokens: `n`, right after the prompt's last token.
    /// The chat template renders a conversation's prompt as an exact token prefix of the same
    /// conversation with the assistant's turn added, so a next request diverges at `n` or later
    /// whatever it does with the assistant's turn; and `Checkpoint(n)` caches `prompt[n - 1]`'s
    /// logits so resending the exact same prompt needs zero GPU steps.
    pub fn plan(n: usize) -> usize {
        n
    }

    /// `begin`'s choice without its side effects (B1: the slot choice compares every idle slot's).
    /// Requests with a different `(variant_key, variant_id)` NEVER reuse KV or checkpoint state (`Resume::Cold`).
    pub fn peek(&self, prompt: &[u32], variant_key: u64, variant_id: &VariantId) -> (usize, Resume) {
        if !self.reuse || self.variant_key != variant_key || &self.variant_id != variant_id {
            return (0, Resume::Cold);
        }
        let n = prompt.len();
        let common = common_prefix(prompt, &self.tokens);
        if common >= n && self.ckpt.as_ref().is_some_and(|c| c.pos == n) {
            return (n, Resume::Checkpoint);
        }
        // Otherwise at least the last prompt token runs: its logits choose the first generated token.
        let target = common.min(n.saturating_sub(1));
        let pos = self.tokens.len();
        if target > 0 && target == pos && !self.exact {
            (pos, Resume::Extend)
        } else if target > 0 && target + 1 == pos && self.back1 && !self.exact {
            (target, Resume::Back1)
        } else if let Some(c) = self.ckpt.as_ref().filter(|c| c.pos > 0 && c.pos <= target) {
            (c.pos, Resume::Checkpoint)
        } else {
            (0, Resume::Cold)
        }
    }

    /// Whether the store holds no state (nothing to resume from, nothing a choice would evict).
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty() && self.ckpt.is_none()
    }

    /// Choose where the prompt starts. Returns (resume point, how); the caller then brings the live
    /// session there: `Cold` zeroes the convolution state, `Checkpoint` restores `self.ckpt`, and
    /// every way sets the session's position to the resume point. The tokens past it are dropped,
    /// and so is a checkpoint past it (or from a different variant). Back-one is only taken
    /// when the last position ran alone.
    pub fn begin(&mut self, prompt: &[u32], variant_key: u64, variant_id: &VariantId) -> (usize, Resume) {
        let (at, how) = self.peek(prompt, variant_key, variant_id);
        if self.variant_key != variant_key || &self.variant_id != variant_id {
            self.ckpt = None;
            self.variant_key = variant_key;
            self.variant_id = variant_id.clone();
        } else if self.ckpt.as_ref().is_some_and(|c| c.pos > at) {
            self.ckpt = None;
        }
        self.tokens.truncate(at);
        if how != Resume::Extend {
            self.back1 = false;
        }
        (at, how)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake engine with the session's layout rules: 3 sliding visits (ring of `cap`) and 1 full
    /// one, kvd 2, conv channels 1, 2, 3, 4. Every value written at p is a hash of tokens 0..=p, so
    /// any row restored wrongly shows. Decode steps and batched chunks follow the engine's parity
    /// rules (a chunk a..b reads parity a % 2, writes parity b % 2 and leaves the other one stale).
    struct Fake {
        l: Layout,
        kv: Vec<f32>,
        conv: Vec<f32>,
        pos: usize,
        hist: Vec<u32>,
    }

    fn h(xs: &[u32], salt: usize) -> f32 {
        let mut z = 1469598103934665603u64 ^ salt as u64;
        for &x in xs {
            z = (z ^ x as u64).wrapping_mul(1099511628211);
        }
        (z % 1_000_003) as f32
    }

    fn bytes(v: &[f32]) -> &[u8] {
        // SAFETY: f32 has no padding; u8 has alignment 1.
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
    }

    fn bytes_mut(v: &mut [f32]) -> &mut [u8] {
        // SAFETY: as `bytes`; every bit pattern is an f32.
        unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
    }

    impl Fake {
        fn new(cap: usize, max_ctx: usize) -> Fake {
            let mut visits = Vec::new();
            let (mut kn, mut cn) = (0, 0);
            for i in 0..4 {
                let sliding = i != 2;
                let c = if sliding { cap } else { max_ctx };
                let kvd = 2;
                let (k, v) = (kn, kn + c * kvd);
                kn += 2 * c * kvd;
                let cc = [1, 2, 3, 4];
                let mut at = [0; 4];
                for j in 0..4 {
                    at[j] = cn;
                    cn += 2 * 3 * cc[j];
                }
                visits.push(VisitLayout { k, v, cap: c, sliding, kvd, conv_at: at, conv_c: cc });
            }
            Fake { l: Layout { visits, kv_elem: 4 }, kv: vec![0.0; kn], conv: vec![0.0; cn], pos: 0, hist: vec![] }
        }

        /// Positions pos..pos + toks.len() as one batched chunk (one token: as a decode step).
        fn run(&mut self, toks: &[u32]) {
            let (p0, t) = (self.pos, toks.len());
            self.hist.truncate(p0);
            self.hist.extend_from_slice(toks);
            for (vi, v) in self.l.visits.clone().iter().enumerate() {
                for p in p0..p0 + t {
                    let slot = p % v.cap;
                    for d in 0..v.kvd {
                        self.kv[v.k + slot * v.kvd + d] = h(&self.hist[..=p], vi * 10 + d);
                        self.kv[v.v + slot * v.kvd + d] = h(&self.hist[..=p], vi * 10 + d + 5);
                    }
                }
                for j in 0..4 {
                    let c = v.conv_c[j];
                    let (rd, wr) = (v.conv_at[j] + (p0 % 2) * 3 * c, v.conv_at[j] + ((p0 + t) % 2) * 3 * c);
                    // The window: the state's three rows, then this chunk's inputs (a hash of the
                    // history); the last three are the state the next position reads.
                    let mut win: Vec<f32> = self.conv[rd..rd + 3 * c].to_vec();
                    for p in p0..p0 + t {
                        win.extend((0..c).map(|ch| h(&self.hist[..=p], 100 + vi * 10 + j * 3 + ch)));
                    }
                    self.conv[wr..wr + 3 * c].copy_from_slice(&win[win.len() - 3 * c..]);
                }
            }
            self.pos += t;
        }

        /// What the next token at `pos` would read: the visible rows and the conv parity.
        fn visible(&self) -> Vec<f32> {
            let p = self.pos;
            let mut out = Vec::new();
            for v in &self.l.visits {
                let lo = if v.sliding { p.saturating_sub(v.cap - 1) } else { 0 };
                for j in lo..p {
                    let s = j % v.cap;
                    out.extend_from_slice(&self.kv[v.k + s * v.kvd..v.k + (s + 1) * v.kvd]);
                    out.extend_from_slice(&self.kv[v.v + s * v.kvd..v.v + (s + 1) * v.kvd]);
                }
                for j in 0..4 {
                    let c = v.conv_c[j];
                    let o = v.conv_at[j] + (p % 2) * 3 * c;
                    out.extend_from_slice(&self.conv[o..o + 3 * c]);
                }
            }
            out
        }
    }

    /// Positions on the live session as the server runs them: the checkpoint's saves for every
    /// position first, then the chunk (or step).
    fn run(f: &mut Fake, s: &mut Store, toks: &[u32]) {
        if let Some(c) = s.ckpt.as_mut() {
            for p in f.pos..f.pos + toks.len() {
                c.before_step(&f.l, bytes(&f.kv), p);
            }
        }
        f.run(toks);
        s.ran(toks);
    }

    /// Run one request as the server does: begin, the prefill's ops in chunks of `chunk` (stopping at
    /// the checkpoint, plan(n)), then `generated` tokens as steps (all but the last are processed).
    /// `cut`: stop the prefill after that many ops (a cancelled request).
    fn request_with(f: &mut Fake, s: &mut Store, prompt: &[u32], generated: &[u32], chunk: usize, cut: Option<usize>) -> (usize, Resume) {
        let base = VariantId::base();
        let (at, how) = s.begin(prompt, 0, &base);
        match how {
            Resume::Cold => f.conv.fill(0.0),
            Resume::Checkpoint => s.ckpt.as_ref().unwrap().restore(&f.l, bytes_mut(&mut f.kv), &mut f.conv),
            Resume::Extend | Resume::Back1 => {}
        }
        f.pos = at;
        let ops = prefill_ops(at, prompt.len(), chunk);
        for op in &ops[..cut.unwrap_or(ops.len()).min(ops.len())] {
            match *op {
                Op::Chunk(a, b) => run(f, s, &prompt[a..b]),
                Op::Checkpoint(x) => {
                    assert_eq!(f.pos, x);
                    if s.wants_checkpoint(x) {
                        s.ckpt = Some(Checkpoint::take_with_head(&f.l, &f.conv, x, vec![h(&f.hist[..x], 999)], 0));
                    }
                }
                Op::Cached(x) => {
                    assert_eq!(f.pos, x);
                    assert_eq!(s.ckpt.as_ref().unwrap().logits, vec![h(&prompt[..x], 999)]);
                }
            }
        }
        if cut.is_none() {
            for &t in &generated[..generated.len().saturating_sub(1)] {
                run(f, s, &[t]);
            }
        }
        (at, how)
    }

    fn request(f: &mut Fake, s: &mut Store, prompt: &[u32], generated: &[u32]) -> (usize, Resume) {
        request_with(f, s, prompt, generated, 5, None)
    }

    /// The state a cold run has after the prompt.
    fn cold_after(cap: usize, prompt: &[u32]) -> Vec<f32> {
        let mut f = Fake::new(cap, 4096);
        let mut s = Store::new(false);
        request(&mut f, &mut s, prompt, &[]);
        f.visible()
    }

    #[test]
    fn the_prefill_stops_its_chunks_at_the_checkpoint() {
        use Op::*;
        assert_eq!(prefill_ops(0, 1, 512), [Chunk(0, 1), Checkpoint(1)]);
        assert_eq!(prefill_ops(0, 12, 5), [Chunk(0, 5), Chunk(5, 10), Chunk(10, 12), Checkpoint(12)]);
        assert_eq!(prefill_ops(3, 11, 5), [Chunk(3, 8), Chunk(8, 11), Checkpoint(11)]);
        assert_eq!(prefill_ops(10, 11, 5), [Chunk(10, 11), Checkpoint(11)]);
        assert_eq!(prefill_ops(11, 11, 5), [Cached(11)]);
    }

    #[test]
    fn a_restored_checkpoint_equals_a_cold_run() {
        let cap = 8;
        let mut f = Fake::new(cap, 4096);
        let mut s = Store::new(true);
        let p1: Vec<u32> = (1..=20).collect();
        let g1: Vec<u32> = (100..130).collect(); // 30 generated: past the ring, and past X + cap
        assert_eq!(request(&mut f, &mut s, &p1, &g1).1, Resume::Cold);
        // Turn 2 diverges right after p1 (the assistant's turn re-rendered differently).
        let mut p2 = p1.clone();
        p2.extend([7, 7, 7, 200, 201]);
        let (at, how) = s.begin(&p2, 0, &VariantId::base());
        assert_eq!((at, how), (p1.len(), Resume::Checkpoint));
        s.ckpt.as_ref().unwrap().restore(&f.l, bytes_mut(&mut f.kv), &mut f.conv);
        f.pos = at;
        assert_eq!(f.visible(), cold_after(cap, &p1));
        assert_eq!(s.ckpt.as_ref().unwrap().saved_rows(), cap);
    }

    #[test]
    fn a_three_turn_conversation_every_path() {
        for cap in [4, 8, 64] {
            let mut f = Fake::new(cap, 4096);
            let mut s = Store::new(true);
            let p1: Vec<u32> = (1..=13).collect();
            let g1: Vec<u32> = (100..111).collect();
            assert_eq!(request(&mut f, &mut s, &p1, &g1).1, Resume::Cold);
            // Turn 2 extends everything processed (the turn re-rendered as generated, then more).
            let mut p2: Vec<u32> = p1.iter().chain(&g1).copied().collect();
            p2.extend([50, 51, 52]);
            let g2: Vec<u32> = (300..303).collect();
            let (at, how) = request(&mut f, &mut s, &p2, &g2);
            assert_eq!((at, how), (p1.len() + g1.len() - 1, Resume::Extend), "cap {cap}");
            let mut c = Fake::new(cap, 4096);
            let mut cs = Store::new(false);
            request(&mut c, &mut cs, &p2, &g2);
            assert_eq!(f.visible(), c.visible(), "cap {cap}: after turn 2");
            // Turn 3 diverges right after turn 2's prompt (the assistant's turn rendered without
            // what it generated): the checkpoint.
            let mut p3 = p2.clone();
            p3.extend([60, 61, 62, 63, 64, 65, 66, 67, 68, 69]);
            let g3: Vec<u32> = (400..420).collect();
            let (at, how) = request(&mut f, &mut s, &p3, &g3);
            assert_eq!((at, how), (p2.len(), Resume::Checkpoint), "cap {cap}");
            let mut c = Fake::new(cap, 4096);
            let mut cs = Store::new(false);
            request(&mut c, &mut cs, &p3, &g3);
            assert_eq!(f.visible(), c.visible(), "cap {cap}: after turn 3");
            // The same prompt again (a retry): the checkpoint at n, zero GPU steps (`Op::Cached`).
            let (at, how) = request(&mut f, &mut s, &p3, &g3[..5]);
            assert_eq!((at, how), (p3.len(), Resume::Checkpoint), "cap {cap}");
            let mut c = Fake::new(cap, 4096);
            let mut cs = Store::new(false);
            request(&mut c, &mut cs, &p3, &g3[..5]);
            assert_eq!(f.visible(), c.visible(), "cap {cap}: the retry");
            // A prompt that differs at the last processed token (the retry processed p3 and 4
            // generated tokens): one position back from the live state.
            let p4: Vec<u32> = p3.iter().chain(&g3[..3]).chain(&[77, 78]).copied().collect();
            let (at, how) = request(&mut f, &mut s, &p4, &[9]);
            assert_eq!((at, how), (p3.len() + 3, Resume::Back1), "cap {cap}");
            let mut c = Fake::new(cap, 4096);
            let mut cs = Store::new(false);
            request(&mut c, &mut cs, &p4, &[9]);
            assert_eq!(f.visible(), c.visible(), "cap {cap}: one back");
            // A divergence before the checkpoint: cold.
            let p5: Vec<u32> = [1, 2, 3, 99].to_vec();
            assert_eq!(request(&mut f, &mut s, &p5, &[5, 6]).1, Resume::Cold, "cap {cap}");
            let mut c = Fake::new(cap, 4096);
            let mut cs = Store::new(false);
            request(&mut c, &mut cs, &p5, &[5, 6]);
            assert_eq!(f.visible(), c.visible(), "cap {cap}: cold");
            assert!(s.ckpt.as_ref().unwrap().saved_rows() <= cap);
        }
    }

    #[test]
    fn exact_resume_only_restores_the_checkpoint() {
        let mut f = Fake::new(8, 4096);
        let mut s = Store::new(true);
        s.exact = true;
        let p1: Vec<u32> = (1..=20).collect();
        let g1: Vec<u32> = (100..110).collect();
        assert_eq!(request(&mut f, &mut s, &p1, &g1).1, Resume::Cold);
        // What would extend: the checkpoint after p1 instead, and the generation recomputed.
        let p2: Vec<u32> = p1.iter().chain(&g1[..9]).chain(&[5, 6]).copied().collect();
        assert_eq!(request(&mut f, &mut s, &p2, &[1, 2]), (p1.len(), Resume::Checkpoint));
        let mut c = Fake::new(8, 4096);
        request(&mut c, &mut Store::new(false), &p2, &[1, 2]);
        assert_eq!(f.visible(), c.visible());
    }

    /// Chunks of every size, against cold runs with other chunk sizes: the long turns (past the ring
    /// several times over) restore from the checkpoint with saved rows, and a prefill cut after a
    /// batched chunk never goes one position back (that chunk's other parity is stale).
    #[test]
    fn chunked_prefills_resume_as_cold_runs() {
        for (cap, chunk) in [(4, 1), (4, 3), (8, 2), (8, 5), (8, 8), (64, 7), (64, 64)] {
            let mut f = Fake::new(cap, 4096);
            let mut s = Store::new(true);
            let p1: Vec<u32> = (1..=40).collect();
            let g1: Vec<u32> = (100..117).collect();
            request_with(&mut f, &mut s, &p1, &g1, chunk, None);
            let mut p2 = p1.clone();
            p2.extend((500..530).collect::<Vec<u32>>());
            let g2: Vec<u32> = (200..213).collect();
            let (at, how) = request_with(&mut f, &mut s, &p2, &g2, chunk, None);
            assert_eq!((at, how), (p1.len(), Resume::Checkpoint), "cap {cap} chunk {chunk}");
            let mut c = Fake::new(cap, 4096);
            request_with(&mut c, &mut Store::new(false), &p2, &g2, chunk + 3, None);
            assert_eq!(f.visible(), c.visible(), "cap {cap} chunk {chunk}: checkpoint");
            // Extend, then a prefill cut right after its first chunk.
            let p3: Vec<u32> = p2.iter().chain(&g2[..12]).chain(&[61, 62, 63, 64, 65, 66, 67, 68, 69, 70]).copied().collect();
            let (at, how) = request_with(&mut f, &mut s, &p3, &[1], chunk, Some(1));
            assert_eq!((at, how), (p2.len() + 12, Resume::Extend), "cap {cap} chunk {chunk}");
            assert_eq!(s.back1, chunk == 1, "cap {cap} chunk {chunk}");
            // The same prompt but for the token the cut chunk ended with: back one only if that
            // position ran alone, else the checkpoint after p2.
            let held = s.tokens.len();
            let mut p4 = p3[..held].to_vec();
            *p4.last_mut().unwrap() = 999;
            p4.extend([3, 4, 5]);
            let (at, how) = request_with(&mut f, &mut s, &p4, &[8, 9], chunk, None);
            if chunk == 1 {
                assert_eq!((at, how), (held - 1, Resume::Back1), "cap {cap} chunk {chunk}");
            } else {
                assert_eq!((at, how), (p2.len(), Resume::Checkpoint), "cap {cap} chunk {chunk}");
            }
            let mut c = Fake::new(cap, 4096);
            request_with(&mut c, &mut Store::new(false), &p4, &[8, 9], 1, None);
            assert_eq!(f.visible(), c.visible(), "cap {cap} chunk {chunk}: after the cut");
        }
    }

    // ---- B1 stage A: N slots and the interleaving scheduler (serve::sched), on the fake engine.

    use super::super::sched::{self, Policy, Sched, SlotView, Tick};
    use std::collections::VecDeque;

    /// A request for the simulated server: its prompt, the tokens it generates (all but the last are
    /// processed, as in `request`), the tick it arrives at and the tick its client goes (a cancel).
    #[derive(Clone, Debug)]
    struct Req {
        prompt: Vec<u32>,
        generated: Vec<u32>,
        arrive: usize,
        cancel: Option<usize>,
    }

    struct SimSlot {
        f: Fake,
        s: Store,
        allocated: bool,
        busy: bool,
        used: u64,
    }

    #[derive(Clone, Debug)]
    struct Outcome {
        slot: usize,
        at: usize,
        how: Resume,
        cancelled: bool,
        /// What the next token would read when the stream finished (None if cancelled).
        visible: Option<Vec<f32>>,
        tokens: Vec<u32>,
    }

    #[derive(Clone, Copy, Debug)]
    struct Ev {
        tick: Tick,
        /// A chunk's rows (0 for the last prompt token's own step; for a decode tick, 1 if a newcomer's
        /// last prompt token joined it).
        rows: usize,
        wall: f64,
        decoding: usize,
    }

    /// Representative Apple Silicon Metal timings used to test the policy: a chunk ~0.25 s + 3 ms/row, a step ~35 ms.
    fn chunk_wall(rows: usize) -> f64 {
        0.25 + 0.003 * rows as f64
    }
    const STEP_S: f64 = 0.035;

    /// The worker loop of `server.rs` on fake sessions: queued requests admitted in arrival order to the
    /// slot `sched::choose` picks (at most `batch` streams at once), cancelled clients dropped at every
    /// tick, then one tick: a prefill op of the head-of-line newcomer or a decode step of every decoder.
    fn serve_sim(n_slots: usize, batch: usize, policy: Policy, cap: usize, reqs: &[Req]) -> (Vec<Option<Outcome>>, Vec<Ev>) {
        let mut slots: Vec<SimSlot> =
            (0..n_slots).map(|i| SimSlot { f: Fake::new(cap, 4096), s: Store::new(true), allocated: i == 0, busy: false, used: 0 }).collect();
        let mut sched = Sched::new(policy);
        let mut out: Vec<Option<Outcome>> = vec![None; reqs.len()];
        let mut pending: VecDeque<usize> = VecDeque::new();
        // (request, slot, tokens emitted: None while prefilling)
        let mut active: Vec<(usize, usize, Option<usize>)> = vec![];
        let (mut clock, mut tick, mut next) = (0u64, 0usize, 0usize);
        let mut evs = vec![];
        let mut order: Vec<usize> = (0..reqs.len()).collect();
        order.sort_by_key(|&r| reqs[r].arrive);
        loop {
            while next < order.len() && reqs[order[next]].arrive <= tick {
                pending.push_back(order[next]);
                next += 1;
            }
            pending.retain(|&r| reqs[r].cancel.is_none_or(|c| c > tick));
            while active.len() < batch {
                let Some(&r) = pending.front() else { break };
                let views: Vec<SlotView> = slots.iter().map(|s| SlotView { store: &s.s, allocated: s.allocated, busy: s.busy, last_used: s.used }).collect();
                let Some(i) = sched::choose(&views, &reqs[r].prompt, 0, &VariantId::base()) else { break };
                pending.pop_front();
                clock += 1;
                let sl = &mut slots[i];
                (sl.allocated, sl.busy, sl.used) = (true, true, clock);
                let (at, how) = sl.s.begin(&reqs[r].prompt, 0, &VariantId::base());
                match how {
                    Resume::Cold => sl.f.conv.fill(0.0),
                    Resume::Checkpoint => sl.s.ckpt.as_ref().unwrap().restore(&sl.f.l, bytes_mut(&mut sl.f.kv), &mut sl.f.conv),
                    Resume::Extend | Resume::Back1 => {}
                }
                sl.f.pos = at;
                out[r] = Some(Outcome { slot: i, at, how, cancelled: false, visible: None, tokens: vec![] });
                active.push((r, i, None));
            }
            active.retain(|&(r, i, _)| {
                if reqs[r].cancel.is_some_and(|c| c <= tick) {
                    slots[i].busy = false;
                    let o = out[r].as_mut().unwrap();
                    o.cancelled = true;
                    o.tokens = slots[i].s.tokens.clone();
                    return false;
                }
                true
            });
            if active.is_empty() && pending.is_empty() && next == order.len() {
                break;
            }
            tick += 1;
            assert!(tick < 1_000_000, "the simulated server does not finish");
            let decoding = active.iter().filter(|a| a.2.is_some()).count();
            let pf = active.iter().position(|a| a.2.is_none());
            let cached = pf.is_some_and(|k| slots[active[k].1].f.pos == reqs[active[k].0].prompt.len());
            match sched.tick(pf.is_some(), cached, decoding) {
                None => {}
                Some(Tick::Prefill) => {
                    let (r, i, e) = &mut active[pf.unwrap()];
                    let (p, sl) = (&reqs[*r].prompt, &mut slots[*i]);
                    match sched::next_op(sl.f.pos, p.len(), sched.cap(decoding)) {
                        Op::Chunk(a, b) => {
                            run(&mut sl.f, &mut sl.s, &p[a..b]);
                            let w = chunk_wall(b - a);
                            sched.ran_chunk(w, decoding);
                            evs.push(Ev { tick: Tick::Prefill, rows: b - a, wall: w, decoding });
                            if b == p.len() {
                                if sl.s.wants_checkpoint(b) {
                                    sl.s.ckpt = Some(Checkpoint::take_with_head(&sl.f.l, &sl.f.conv, b, vec![h(&sl.f.hist[..b], 999)], 0));
                                }
                                *e = Some(1);
                            }
                        }
                        Op::Cached(x) => {
                            assert_eq!(sl.f.pos, x);
                            assert_eq!(sl.s.ckpt.as_ref().unwrap().logits, vec![h(&p[..x], 999)]);
                            *e = Some(1);
                            evs.push(Ev { tick: Tick::Prefill, rows: 0, wall: 0.0, decoding });
                        }
                        Op::Checkpoint(_) => unreachable!(),
                    }
                }
                Some(Tick::Decode) => {
                    for (r, i, e) in active.iter_mut() {
                        let sl = &mut slots[*i];
                        if let Some(k) = e {
                            run(&mut sl.f, &mut sl.s, &[reqs[*r].generated[*k - 1]]);
                            *k += 1;
                        }
                    }
                    let w = STEP_S * decoding as f64;
                    sched.ran_decode(w);
                    evs.push(Ev { tick: Tick::Decode, rows: 0, wall: w, decoding });
                }
            }
            active.retain(|&(r, i, e)| {
                if e == Some(reqs[r].generated.len()) {
                    slots[i].busy = false;
                    let o = out[r].as_mut().unwrap();
                    o.visible = Some(slots[i].f.visible());
                    o.tokens = slots[i].s.tokens.clone();
                    return false;
                }
                true
            });
        }
        (out, evs)
    }

    /// What a stream's session holds after it ran alone and cold.
    fn solo(cap: usize, r: &Req) -> Vec<f32> {
        let mut f = Fake::new(cap, 4096);
        request(&mut f, &mut Store::new(false), &r.prompt, &r.generated);
        f.visible()
    }

    /// Every finished stream's state is what it would be alone and cold, and its store holds exactly
    /// what ran; every chunk respects the caps, and after a chunk beside decoders they get at least
    /// its wall × (1 − s)/s before the next chunk.
    fn check_sim(n_slots: usize, batch: usize, policy: Policy, cap: usize, reqs: &[Req]) -> Vec<Option<Outcome>> {
        check_sim_evs(n_slots, batch, policy, cap, reqs).0
    }

    fn check_sim_evs(n_slots: usize, batch: usize, policy: Policy, cap: usize, reqs: &[Req]) -> (Vec<Option<Outcome>>, Vec<Ev>) {
        let (out, evs) = serve_sim(n_slots, batch, policy, cap, reqs);
        let what = format!("slots {n_slots} batch {batch} {policy:?} cap {cap}");
        for (r, o) in reqs.iter().zip(&out) {
            let Some(o) = o else { continue };
            if o.cancelled {
                assert!(o.tokens.len() <= r.prompt.len() + r.generated.len(), "{what}");
                continue;
            }
            assert_eq!(o.visible.as_ref().unwrap(), &solo(cap, r), "{what}: {r:?} via {:?} at {}", o.how, o.at);
            let held: Vec<u32> = r.prompt.iter().chain(&r.generated[..r.generated.len() - 1]).copied().collect();
            assert_eq!(o.tokens, held, "{what}");
        }
        let k = (1.0 - policy.share) / policy.share;
        let mut since: Option<(f64, f64)> = None; // (the last chunk's wall, decode wall since)
        for e in &evs {
            match e.tick {
                Tick::Prefill if e.rows > 0 => {
                    let limit = if e.decoding > 0 { policy.chunk.min(policy.mix_chunk) } else { policy.chunk };
                    assert!(e.rows <= limit, "{what}: a chunk of {} beside {} decoders", e.rows, e.decoding);
                    if let (Some((w, d)), true) = (since, e.decoding > 0) {
                        assert!(d + 1e-9 >= w * k, "{what}: decoders got {d} s after a chunk of {w} s");
                    }
                    since = (e.decoding > 0).then_some((e.wall, 0.0));
                }
                Tick::Decode => {
                    if let Some((_, d)) = since.as_mut() {
                        *d += e.wall;
                    }
                }
                Tick::Prefill => {}
            }
        }
        (out, evs)
    }

    #[test]
    fn next_op_at_a_fixed_cap_is_prefill_ops() {
        for (at, n, chunk) in [(0, 1, 512), (0, 12, 5), (3, 11, 5), (10, 11, 5), (11, 11, 5), (0, 40, 1), (7, 300, 64)] {
            let mut ops = vec![];
            let mut pos = at;
            loop {
                match sched::next_op(pos, n, chunk) {
                    Op::Chunk(a, b) => {
                        ops.push(Op::Chunk(a, b));
                        pos = b;
                        if pos == n {
                            ops.push(Op::Checkpoint(n));
                            break;
                        }
                    }
                    Op::Cached(x) => {
                        ops.push(Op::Cached(x));
                        break;
                    }
                    Op::Checkpoint(_) => unreachable!(),
                }
            }
            assert_eq!(ops, prefill_ops(at, n, chunk), "at {at} n {n} chunk {chunk}");
        }
    }

    #[test]
    fn the_slot_choice() {
        let base = VariantId::base();
        let run_on = |s: &mut Store, toks: &[u32], ckpt: Option<usize>| {
            s.begin(toks, 0, &base);
            if let Some(x) = ckpt {
                s.ran(&toks[..x]);
                s.ckpt = Some(Checkpoint { pos: x, conv: vec![], saved: BTreeMap::new(), logits: vec![], argmax: 0 });
                if x < toks.len() {
                    s.ran(&toks[x..]);
                }
            } else {
                s.ran(toks);
            }
        };
        let a: Vec<u32> = (1..=20).collect();
        let b: Vec<u32> = (101..=130).collect();
        let (mut s0, mut s1, mut s2, s3) = (Store::new(true), Store::new(true), Store::new(true), Store::new(true));
        run_on(&mut s0, &a, Some(20));
        run_on(&mut s1, &b, Some(30));
        run_on(&mut s2, &a[..10], Some(10));
        let v = |st: &[&Store], alloc: &[bool], busy: &[bool], used: &[u64]| -> Vec<(bool, bool, u64)> {
            (0..st.len()).map(|i| (alloc[i], busy[i], used[i])).collect()
        };
        fn views<'a>(st: &[&'a Store], x: &[(bool, bool, u64)]) -> Vec<SlotView<'a>> {
            st.iter().zip(x).map(|(s, &(allocated, busy, last_used))| SlotView { store: s, allocated, busy, last_used }).collect()
        }
        let all = [&s0, &s1, &s2, &s3];
        let x = v(&all, &[true, true, true, false], &[false; 4], &[3, 2, 1, 0]);
        // a extended: slot 0 (resumes at 20; slot 2 only at 10).
        let a2: Vec<u32> = a.iter().copied().chain([7, 8]).collect();
        assert_eq!(sched::choose(&views(&all, &x), &a2, 0, &base), Some(0));
        // b's prompt again: slot 1, from its checkpoint.
        assert_eq!(sched::choose(&views(&all, &x), &b, 0, &base), Some(1));
        // a busy: slot 2 still holds a's first 10 tokens (extend).
        let x = v(&all, &[true, true, true, false], &[true, false, false, false], &[3, 2, 1, 0]);
        assert_eq!(sched::choose(&views(&all, &x), &a2, 0, &base), Some(2));
        // A new conversation: the unallocated slot 3, not an eviction.
        let c: Vec<u32> = (500..520).collect();
        assert_eq!(sched::choose(&views(&all, &x), &c, 0, &base), Some(3));
        // An allocated empty slot comes before an unallocated one.
        let all2 = [&s0, &s1, &s3, &s3];
        let x = v(&all2, &[true, true, true, false], &[false; 4], &[3, 2, 0, 0]);
        assert_eq!(sched::choose(&views(&all2, &x), &c, 0, &base), Some(2));
        // All allocated and holding state: the least recently used is evicted.
        let x = v(&all, &[true, true, true, true], &[false, false, false, true], &[3, 1, 2, 4]);
        assert_eq!(sched::choose(&views(&all, &x), &c, 0, &base), Some(1));
        // Equal resume points: the most recently used.
        let (mut t0, mut t1) = (Store::new(true), Store::new(true));
        run_on(&mut t0, &a, Some(20));
        run_on(&mut t1, &a, Some(20));
        let pair = [&t0, &t1];
        assert_eq!(sched::choose(&views(&pair, &v(&pair, &[true, true], &[false, false], &[5, 6])), &a2, 0, &base), Some(1));
        assert_eq!(sched::choose(&views(&pair, &v(&pair, &[true, true], &[false, false], &[6, 5])), &a2, 0, &base), Some(0));
        // None idle.
        assert_eq!(sched::choose(&views(&pair, &v(&pair, &[true, true], &[true, true], &[6, 5])), &a2, 0, &base), None);
    }

    /// P1 + M2: KV prefix cache & checkpoint isolation across weight variants (`variant_key` AND full `VariantId`),
    /// including under a forced 64-bit hash collision!
    #[test]
    fn variant_key_isolates_kv_and_checkpoint_reuse() {
        let p: Vec<u32> = (1..=20).collect();
        let p_ext: Vec<u32> = (1..=25).collect();
        let vid_a = VariantId {
            character_id: Some("maren".into()),
            base_scale_bits: 1.0f32.to_bits(),
            active_knobs: vec![("warmth".into(), 1.0f32.to_bits())],
        };
        let vid_b = VariantId {
            character_id: Some("maren".into()),
            base_scale_bits: 1.0f32.to_bits(),
            active_knobs: vec![("warmth".into(), (-1.0f32).to_bits())],
        };
        let vid_c = VariantId {
            character_id: Some("other".into()),
            base_scale_bits: 1.0f32.to_bits(),
            active_knobs: vec![],
        };
        let base = VariantId::base();

        let mut s = Store::new(true);
        // Turn 1 under variant A (0xAAAA)
        assert_eq!(s.begin(&p, 0xAAAA, &vid_a), (0, Resume::Cold));
        s.ran(&p);
        s.ckpt = Some(Checkpoint { pos: p.len(), conv: vec![], saved: BTreeMap::new(), logits: vec![1.0], argmax: 5 });
        // Same variant A: checkpoint hit on retry, extend on continuation
        assert_eq!(s.peek(&p, 0xAAAA, &vid_a), (20, Resume::Checkpoint));
        assert_eq!(s.peek(&p_ext, 0xAAAA, &vid_a), (20, Resume::Extend));
        // Different variant B (0xBBBB) or base (0): NEVER reuses KV or checkpoint!
        assert_eq!(s.peek(&p, 0xBBBB, &vid_b), (0, Resume::Cold));
        assert_eq!(s.peek(&p_ext, 0xBBBB, &vid_b), (0, Resume::Cold));
        assert_eq!(s.peek(&p, 0, &base), (0, Resume::Cold));
        // M2: Simulated 64-bit hash collision (SAME variant_key 0xAAAA, DIFFERENT VariantId vid_b):
        // MUST NOT reuse KV or checkpoint!
        assert_eq!(s.peek(&p, 0xAAAA, &vid_b), (0, Resume::Cold));
        assert_eq!(s.peek(&p_ext, 0xAAAA, &vid_b), (0, Resume::Cold));

        // Slot selection prefers the idle slot matching BOTH variant_key AND full VariantId
        let mut s_b = Store::new(true);
        s_b.begin(&p, 0xAAAA, &vid_b); // deliberately colliding hash with slot 0!
        s_b.ran(&p);
        s_b.ckpt = Some(Checkpoint { pos: p.len(), conv: vec![], saved: BTreeMap::new(), logits: vec![2.0], argmax: 6 });
        let views = vec![
            SlotView { store: &s, allocated: true, busy: false, last_used: 10 },
            SlotView { store: &s_b, allocated: true, busy: false, last_used: 5 },
        ];
        assert_eq!(sched::choose(&views, &p, 0xAAAA, &vid_a), Some(0));
        assert_eq!(sched::choose(&views, &p, 0xAAAA, &vid_b), Some(1));

        // Calling begin() with a new VariantId (even with same hash!) drops the old checkpoint and starts cold
        assert_eq!(s.begin(&p, 0xAAAA, &vid_c), (0, Resume::Cold));
        assert_eq!(s.variant_key, 0xAAAA);
        assert_eq!(s.variant_id, vid_c);
        assert!(s.ckpt.is_none());
        assert!(s.tokens.is_empty());
    }

    /// Two conversations at once: with two slots each keeps its own state, so its next turn resumes
    /// (extend and checkpoint); with one, each evicts the other and every turn is cold. Every stream
    /// computes what it would alone either way.
    #[test]
    fn two_conversations_keep_their_own_slots() {
        let policy = Policy { chunk: 8, mix_chunk: 3, share: 0.5 };
        let pa: Vec<u32> = (1..=30).collect();
        let ga: Vec<u32> = (100..112).collect();
        let pb: Vec<u32> = (201..=226).collect();
        let gb: Vec<u32> = (300..309).collect();
        // A's turn 2 extends everything A processed; B's diverges right after B's prompt.
        let pa2: Vec<u32> = pa.iter().chain(&ga[..11]).chain(&[40, 41, 42]).copied().collect();
        let pb2: Vec<u32> = pb.iter().chain(&[50, 51, 52, 53]).copied().collect();
        let reqs = vec![
            Req { prompt: pa.clone(), generated: ga.clone(), arrive: 0, cancel: None },
            Req { prompt: pb.clone(), generated: gb.clone(), arrive: 2, cancel: None },
            Req { prompt: pa2, generated: (600..620).collect(), arrive: 60, cancel: None },
            Req { prompt: pb2, generated: (700..715).collect(), arrive: 62, cancel: None },
        ];
        for cap in [4, 8, 64] {
            let out = check_sim(2, 2, policy, cap, &reqs);
            let o: Vec<&Outcome> = out.iter().map(|o| o.as_ref().unwrap()).collect();
            assert_eq!((o[0].how, o[1].how), (Resume::Cold, Resume::Cold));
            assert_ne!(o[0].slot, o[1].slot);
            assert_eq!((o[2].slot, o[2].how, o[2].at), (o[0].slot, Resume::Extend, pa.len() + 11), "cap {cap}");
            assert_eq!((o[3].slot, o[3].how, o[3].at), (o[1].slot, Resume::Checkpoint, pb.len()), "cap {cap}");
            let out = check_sim(1, 1, policy, cap, &reqs);
            assert!(out.iter().all(|o| o.as_ref().unwrap().how == Resume::Cold), "cap {cap}");
        }
    }

    /// Random arrivals, conversations that extend, rewind and diverge, cancels at any tick, every
    /// slot count, batch limit, chunking and share: each finished stream equals itself alone.
    #[test]
    fn interleaved_streams_compute_what_they_would_alone() {
        let mut seed = 0x2545F4914F6CDD1Du64;
        let mut rnd = |n: usize| -> usize {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let mut fresh = 1000u32;
        let mut runs = 0;
        let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
        for n_slots in 1..=4 {
            for &(chunk, mix) in &[(3, 1), (8, 2), (8, 8), (64, 5)] {
                for &share in &[0.25, 0.5, 1.0] {
                    for &cap in &[4, 8, 64] {
                        let batch = 1 + rnd(n_slots);
                        let mut reqs: Vec<Req> = vec![];
                        let mut t = 0;
                        for _ in 0..12 {
                            let conv = rnd(3);
                            let prev = reqs.iter().rev().find(|r| r.prompt[0] == conv as u32 + 1).cloned();
                            let prompt: Vec<u32> = match prev {
                                Some(p) if rnd(8) == 0 => p.prompt.clone(),
                                // Build on that conversation's last request: everything it processed, or less.
                                Some(p) if rnd(3) > 0 => {
                                    let keep = p.prompt.len() - rnd(3).min(p.prompt.len() - 1);
                                    let g = if keep == p.prompt.len() { rnd(p.generated.len()) } else { 0 };
                                    let mut pr: Vec<u32> = p.prompt[..keep].iter().chain(&p.generated[..g]).copied().collect();
                                    for _ in 0..1 + rnd(40) {
                                        pr.push(fresh);
                                        fresh += 1;
                                    }
                                    pr
                                }
                                _ => {
                                    let mut pr = vec![conv as u32 + 1];
                                    for _ in 0..1 + rnd(40) {
                                        pr.push(fresh);
                                        fresh += 1;
                                    }
                                    pr
                                }
                            };
                            let generated: Vec<u32> = (0..1 + rnd(12)).map(|_| {
                                fresh += 1;
                                fresh
                            }).collect();
                            t += rnd(15);
                            let cancel = (rnd(7) == 0).then(|| t + rnd(30));
                            reqs.push(Req { prompt, generated, arrive: t, cancel });
                        }
                        let (out, evs) = check_sim_evs(n_slots, batch, Policy { chunk, mix_chunk: mix, share }, cap, &reqs);
                        for o in out.iter().flatten() {
                            *seen.entry(if o.cancelled { "cancelled" } else { o.how.name() }).or_insert(0) += 1;
                        }
                        for e in &evs {
                            if e.tick == Tick::Prefill && e.rows > 0 && e.decoding > 0 {
                                *seen.entry("chunk beside decoders").or_insert(0) += 1;
                            }
                            if e.tick == Tick::Prefill && e.rows == 0 {
                                *seen.entry("cached same-prompt hit").or_insert(0) += 1;
                            }
                            if e.tick == Tick::Decode && e.decoding > 1 {
                                *seen.entry("decode tick of 2+").or_insert(0) += 1;
                            }
                        }
                        runs += 1;
                    }
                }
            }
        }
        assert_eq!(runs, 4 * 4 * 3 * 3);
        for k in ["cold", "extend", "back1", "checkpoint", "cancelled", "chunk beside decoders", "decode tick of 2+", "cached same-prompt hit"] {
            assert!(seen.get(k).copied().unwrap_or(0) > 0, "never saw {k}: {seen:?}");
        }
        eprintln!("interleaving: {seen:?}");
    }
}
