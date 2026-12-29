//! S0/S0b: the drafters' taps, a flag-gated copy of four rows of the forward for every position fed.
//!
//! Both drafters (the bundled `mtp.safetensors`, `config.json` `mtp_config.target_layer_ids` [5, 23, 41, 48],
//! and the DFlash2 draft) read the same four hidden states of the verify pass. omlx
//! (`patches/inkling2/model.py:1300-1303`, Apache-2.0): "`i` < num visits is the partial block sum entering
//! layer visit `i`; num visits is the final-norm output". In this reference that is:
//! - slots 0, 1, 2: the `h` handed to visit 5, 23, 41 (`forward_pass`'s `step`), i.e. the `out` of visit
//!   4, 22, 40: raw, un-normed; `Probe::stream[4]`, `stream[22]`, `stream[40]` at a probed row. (Visits
//!   5, 23, 41 are layer 5, layer 11 on pass 1, layer 17 on pass 2; none is a pass restart, `config.rs`
//!   `visits()`.)
//! - slot 3: `fin`, the output of `final_hidden` (the final depth mix, then `norm`), the head's input
//!   ("48", the number of visits); `Probe::final_hidden`.
//!
//! Layout `[rows][4][hidden]` f32, appended chunk by chunk in the order the positions are fed. Nothing
//! is copied unless `Session::taps` is `Some`; the copy only reads, so a forward with the taps on gives
//! the same bits as one with them off (the unit test in `forward.rs`).

/// The visits whose input is tapped, in slot order (slot 3 is the final hidden).
pub const INKLING2_TAP_VISITS: [usize; 3] = [5, 23, 41];

/// The number of slots a row: three visit inputs and the final hidden.
pub const SLOTS: usize = 4;

#[derive(Clone)]
pub struct Taps {
    /// The visit indices of slots 0, 1, 2 (`INKLING2_TAP_VISITS` for the real model).
    pub visits: [usize; 3],
    pub hidden: usize,
    /// `[rows][SLOTS][hidden]`.
    pub data: Vec<f32>,
}

impl Taps {
    /// The real model's taps: visits 5, 23, 41 and the final hidden, of width `hidden` (2,304).
    pub fn inkling2(hidden: usize) -> Taps {
        Taps::new(INKLING2_TAP_VISITS, hidden)
    }

    pub fn new(visits: [usize; 3], hidden: usize) -> Taps {
        Taps { visits, hidden, data: Vec::new() }
    }

    /// Rows held (positions fed since the last `take` or `clear`).
    pub fn rows(&self) -> usize {
        self.data.len() / (SLOTS * self.hidden)
    }

    /// The four taps of row `i`, `[SLOTS][hidden]`.
    pub fn row(&self, i: usize) -> &[f32] {
        let n = SLOTS * self.hidden;
        &self.data[i * n..(i + 1) * n]
    }

    /// Slot `slot` of row `i`, `[hidden]`.
    pub fn tap(&self, i: usize, slot: usize) -> &[f32] {
        let d = self.hidden;
        &self.data[(i * SLOTS + slot) * d..(i * SLOTS + slot + 1) * d]
    }

    /// Hand back every row held and start empty.
    pub fn take(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.data)
    }

    pub fn clear(&mut self) {
        self.data.clear();
    }

    /// The slot of visit `vi`, if it is tapped.
    pub(crate) fn slot_of(&self, vi: usize) -> Option<usize> {
        self.visits.iter().position(|&v| v == vi)
    }

    /// Room for a chunk of `t` rows; returns the first of them.
    pub(crate) fn grow(&mut self, t: usize) -> usize {
        let first = self.rows();
        self.data.resize(self.data.len() + t * SLOTS * self.hidden, 0.0);
        first
    }

    /// Copy `x` (`t` rows of `hidden`) into slot `slot` of rows `first..first + t`.
    pub(crate) fn put(&mut self, first: usize, slot: usize, x: &[f32]) {
        let d = self.hidden;
        for (k, r) in x.chunks_exact(d).enumerate() {
            let at = ((first + k) * SLOTS + slot) * d;
            self.data[at..at + d].copy_from_slice(r);
        }
    }
}
