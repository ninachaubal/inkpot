//! Bundled MTP drafter on Metal as a `spec::Proposer` implementation.
//!
//! Declared as a submodule of `gpu::mtp` (macOS only) so `spec/mod.rs` remains platform-independent.
//! - `commit(first_pos, toks, taps)`: queues committed taps rows for the context stores (pushed
//!   piggybacked into the next `propose` command buffer). Rejected rows never reach a store.
//! - `propose(anchor, anchor_pos, max)`: runs up to `max` Markov steps (`1..=7`), returning draft
//!   token ids and each draft's softmax probability `q`.

use super::{CycleStats, Mtp};
use crate::spec::{Proposal, Proposer, TapsRows};

pub struct MtpMetal<'e> {
    pub d: Mtp<'e>,
    /// Per-cycle GPU/host timing stats in order.
    pub cycles: Vec<CycleStats>,
}

impl<'e> MtpMetal<'e> {
    pub fn new(d: Mtp<'e>) -> MtpMetal<'e> {
        MtpMetal { d, cycles: Vec::new() }
    }
}

impl Proposer for MtpMetal<'_> {
    fn commit(&mut self, first_pos: usize, toks: &[u32], taps: Option<TapsRows>) -> Result<(), String> {
        let t = taps.ok_or("bundled MTP drafter requires taps: commit called without them")?;
        let w = 4 * self.d.model.cfg.hidden;
        if t.data.len() != t.rows * w || t.rows != toks.len() {
            return Err(format!(
                "{} taps rows ({} floats) for {} committed positions: layer 1 requires every committed row",
                t.rows,
                t.data.len(),
                toks.len()
            ));
        }
        if first_pos == 0 {
            self.d.reset();
        }
        self.d.stage(first_pos, t.data)
    }

    fn propose(&mut self, anchor: u32, anchor_pos: usize, max: usize) -> Result<Proposal, String> {
        if max == 0 {
            return Ok(Proposal { ids: Vec::new(), q: Vec::new() });
        }
        let n = max.min(self.d.model.cfg.k());
        self.d.steps = n;
        let p = self.d.propose(anchor, anchor_pos)?;
        self.cycles.push(self.d.model.last.clone());
        Ok(Proposal { ids: p.ids, q: p.q })
    }

    fn wants_taps(&self) -> bool {
        true
    }
}
