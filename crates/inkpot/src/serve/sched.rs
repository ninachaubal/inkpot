//! Multi-slot conversation state (`--slots N`) and the scheduler that interleaves
//! active streams at token boundaries.
//!
//! A slot is a session (allocated on first use; slot 0 at load) and the `Store` of what it holds. A
//! request takes the idle slot it resumes furthest into (`choose`). The worker in `server.rs` loops on
//! ticks (`Sched::tick`): each runs either one prefill op of the head-of-line newcomer, or one decode
//! step of every decoding stream, the streams in admission order (a newcomer's last prompt token, a
//! decode step with the head, joins them). While any stream decodes, a
//! newcomer's chunks are capped at `--mix-chunk` and, after each chunk, the decoders get at least the
//! chunk's wall × (1 − s)/s (`--prefill-share s`) before the next one. With nobody decoding the chunks
//! are `--chunk` back to back, as before.
//!
//! Every stream runs the same ops on its own session as it would alone: a prompt's chunks may be cut
//! differently, which leaves its state bit-identical (docs/SERVE.md "State reuse"), and its decode steps
//! are the same one-row steps. Platform-independent: the tests in `state` run it on the fake engine.

use super::state::{Op, Resume, Store};
use crate::cartridge::VariantId;

/// What the slot choice sees of a slot.
pub struct SlotView<'a> {
    pub store: &'a Store,
    pub allocated: bool,
    pub busy: bool,
    /// The admission counter when the slot was last given a request (0: never).
    pub last_used: u64,
}

/// The slot for a prompt among the idle ones (None when none is idle): the largest resume point by
/// `Store::begin`'s rule (`Store::peek` matching both `variant_key` and full `variant_id`), ties to
/// the most recently used. When every idle slot would start cold: an allocated slot that holds nothing,
/// then an unallocated one (the lowest index), then the least recently used, whose state is evicted.
pub fn choose(slots: &[SlotView], prompt: &[u32], variant_key: u64, variant_id: &VariantId) -> Option<usize> {
    let idle = || slots.iter().enumerate().filter(|(_, s)| !s.busy);
    let warm = idle()
        .map(|(i, s)| (i, s.store.peek(prompt, variant_key, variant_id), s.last_used))
        .filter(|(_, (_, how), _)| *how != Resume::Cold)
        .max_by_key(|&(_, (at, _), used)| (at, used));
    if let Some((i, ..)) = warm {
        return Some(i);
    }
    idle()
        .find(|(_, s)| s.allocated && s.store.is_empty())
        .or_else(|| idle().find(|(_, s)| !s.allocated))
        .or_else(|| idle().min_by_key(|(_, s)| s.last_used))
        .map(|(i, _)| i)
}

/// The next prefill op of a prompt of `n` tokens on a session at `pos` (at most `n`): positions pos..
/// batched in a chunk of at most `cap` (when the chunk reaches `n`, it runs the head on row `n − 1` and
/// the caller takes `Op::Checkpoint(n)`), or `Op::Cached(n)` when `pos == n` (an exact same-prompt retry
/// whose logits are already held by `Checkpoint(n)`). Iterated with a fixed cap it is `prefill_ops`.
pub fn next_op(pos: usize, n: usize, cap: usize) -> Op {
    assert!(pos <= n && cap > 0);
    if pos < n { Op::Chunk(pos, (pos + cap).min(n)) } else { Op::Cached(n) }
}

/// `--chunk`, `--mix-chunk` and `--prefill-share`.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub chunk: usize,
    pub mix_chunk: usize,
    /// In (0, 1]: the share of the wall a newcomer's prefill takes while others decode.
    pub share: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tick {
    /// One prefill op of the head-of-line newcomer.
    Prefill,
    /// One decode step of every decoding stream.
    Decode,
}

pub struct Sched {
    pub policy: Policy,
    /// Decode wall the decoders are still owed for the chunks run beside them.
    owed_s: f64,
}

impl Sched {
    pub fn new(policy: Policy) -> Sched {
        assert!(policy.chunk > 0 && policy.mix_chunk > 0 && policy.share > 0.0 && policy.share <= 1.0);
        Sched { policy, owed_s: 0.0 }
    }

    /// What the next tick runs, given whether a newcomer is prefilling, whether it is an `Op::Cached`
    /// same-prompt checkpoint hit (zero GPU work) and how many streams decode.
    pub fn tick(&self, prefilling: bool, cached: bool, decoding: usize) -> Option<Tick> {
        match (prefilling, decoding) {
            (false, 0) => None,
            (true, 0) => Some(Tick::Prefill),
            (false, _) => Some(Tick::Decode),
            (true, _) => Some(if cached { Tick::Prefill } else if self.owed_s > 0.0 { Tick::Decode } else { Tick::Prefill }),
        }
    }

    /// The most positions the newcomer's next chunk may take.
    pub fn cap(&self, decoding: usize) -> usize {
        if decoding > 0 { self.policy.chunk.min(self.policy.mix_chunk) } else { self.policy.chunk }
    }

    /// After a chunk of the newcomer that took `wall_s`, with `decoding` streams waiting on it.
    pub fn ran_chunk(&mut self, wall_s: f64, decoding: usize) {
        let s = self.policy.share;
        self.owed_s = if decoding == 0 { 0.0 } else { self.owed_s + wall_s * (1.0 - s) / s };
    }

    /// After a decode tick that took `wall_s`.
    pub fn ran_decode(&mut self, wall_s: f64) {
        self.owed_s = (self.owed_s - wall_s).max(0.0);
    }

    pub fn owed_s(&self) -> f64 {
        self.owed_s
    }
}
