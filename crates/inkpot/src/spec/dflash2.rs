//! DFlash2 draft on the GPU as speculative proposer (`impl Proposer`). Declared from
//! `gpu::dflash2` (macOS only), so `spec/mod.rs` stays S1a's.
//!
//! - `commit(first_pos, toks, taps)`: positions first_pos .. first_pos + toks.len() are committed; their taps rows are
//!   queued for the context (pushed at the next `propose`, in its command buffer). Only committed rows come here, so a
//!   rejected row never reaches the ring. `taps.rows` may be fewer than `toks.len()`: they are then the LAST rows
//!   (after a long prefill the taps ring holds the last 2,056 positions, and the draft needs only the last 2,047).
//! - `propose(anchor, anchor_pos, max)`: the chain of 7 for the anchor at anchor_pos, cut to `max`; q is Splash's
//!   (the softmax over the 16 candidates' capped scores at the chosen one).

use super::Dflash2;
use crate::spec::{Proposal, Proposer, TapsRows};

pub struct Dflash2Metal<'e> {
    pub d: Dflash2<'e>,
    /// Every propose's cost, in order (the C3 ruler reads them).
    pub cycles: Vec<super::CycleStats>,
}

impl<'e> Dflash2Metal<'e> {
    pub fn new(d: Dflash2<'e>) -> Dflash2Metal<'e> {
        Dflash2Metal { d, cycles: Vec::new() }
    }
}

impl Proposer for Dflash2Metal<'_> {
    fn commit(&mut self, first_pos: usize, toks: &[u32], taps: Option<TapsRows>) -> Result<(), String> {
        let t = taps.ok_or("the DFlash2 draft reads the taps: commit without them")?;
        let w = 4 * self.d.cfg.hidden;
        if t.data.len() != t.rows * w || t.rows > toks.len() {
            return Err(format!("{} taps rows ({} floats) for {} committed positions", t.rows, t.data.len(), toks.len()));
        }
        if first_pos == 0 {
            self.d.reset();
        }
        self.d.stage(first_pos + toks.len() - t.rows, t.data)
    }

    fn propose(&mut self, anchor: u32, anchor_pos: usize, max: usize) -> Result<Proposal, String> {
        if max == 0 {
            return Ok(Proposal { ids: Vec::new(), q: Vec::new() });
        }
        let p = self.d.propose(anchor, anchor_pos)?;
        self.cycles.push(self.d.last.clone());
        let n = max.min(p.ids.len());
        Ok(Proposal { ids: p.ids[..n].to_vec(), q: p.q[..n].to_vec() })
    }

    fn wants_taps(&self) -> bool {
        true
    }
}
