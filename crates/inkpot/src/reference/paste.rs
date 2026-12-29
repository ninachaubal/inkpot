//! KV paste: a span's state is taken from one reference run
//! and seeded into another run's session at the span's place, instead of prefilling the span there:
//! - the full visits' keys and values at every pasted position (they hold every position);
//! - the sliding visits' keys and values at the span's last `window − 1` positions, which is all a
//!   later query can see (its window of `window` positions ends at itself);
//! - every visit's four short-convolution states at the span's end (the last K − 1 inputs).
//!
//! docs/MODEL.md §8: nothing else is kept between tokens, so a cartridge taken from a run of the whole
//! prompt and seeded back at the same place gives the true prefill's bits (verified by the identity
//! unit test below). `inkpot ref --paste <plan.json>` (cmd.rs) is the only caller; without it nothing runs.
//!
//! K2: a cartridge's own run can take the full visits' τ at the positions the span will hold in the
//! prompt (`tau_offset`, `Session::tau_offset`); τ is the only thing in the forward that reads a
//! position other than through a difference of two (docs/MODEL.md §1).

use serde_json::Value;

use super::forward::{Reference, Session};
use super::ops::round_f16;

/// One visit's part of a cartridge: the span's last `rows` positions of keys and values (rows × the
/// visit's KV width each) and the convolution states at the span's end.
pub struct VisitCart {
    pub rows: usize,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub conv: [Vec<f32>; 4],
}

pub struct Cartridge {
    /// The span's length, and the first index of it that is pasted (the ones before it are
    /// prefilled in context by the caller).
    pub n: usize,
    pub from: usize,
    pub visits: Vec<VisitCart>,
}

impl Cartridge {
    /// The cartridge of the span of `n` positions that ends at `s.pos`, for its indices `from..n`.
    pub fn capture(s: &Session, n: usize, from: usize) -> Cartridge {
        let end = s.pos;
        assert!(from < n && n <= end, "a span of {n} from {from} ending at {end}");
        let visits = s
            .visits
            .iter()
            .map(|v| {
                let kv = &v.kv;
                let rows = match kv.window {
                    None => n - from,
                    Some(w) => (n - from).min(w - 1),
                };
                let lo = end - rows;
                assert!(lo >= kv.first && kv.next_pos() == end, "the cache holds {}..{}, not {lo}..{end}", kv.first, kv.next_pos());
                let (i0, i1) = ((lo - kv.first) * kv.row, (end - kv.first) * kv.row);
                VisitCart { rows, keys: kv.keys[i0..i1].to_vec(), values: kv.values[i0..i1].to_vec(), conv: v.conv.clone() }
            })
            .collect();
        Cartridge { n, from, visits }
    }

    /// Run `prefix` then `ids` through a fresh session of `rf` in chunks of `chunk`, and take the
    /// cartridge of `ids` (its indices `from..`). The full visits take τ at `tau_offset` plus each
    /// position of that run (0: a normal run's τ).
    pub fn compute(rf: &Reference, prefix: &[u32], ids: &[u32], from: usize, chunk: usize, tau_offset: usize) -> Cartridge {
        let mut s = rf.session();
        s.tau_offset = tau_offset;
        let all: Vec<u32> = prefix.iter().chain(ids).copied().collect();
        let mut at = 0;
        while at < all.len() {
            let n = chunk.min(all.len() - at);
            rf.forward(&mut s, &all[at..at + n], None);
            at += n;
        }
        Cartridge::capture(&s, ids.len(), from)
    }

    /// Keys and values rounded to IEEE half (round to nearest even), as `--kv half` stores them;
    /// the convolution states stay f32.
    pub fn round_half(&mut self) {
        for v in &mut self.visits {
            for x in v.keys.iter_mut().chain(v.values.iter_mut()) {
                *x = round_f16(*x);
            }
        }
    }

    /// Bytes of keys and values held, at 2 bytes a value (what half precision would store), and of
    /// the convolution states at 2 bytes a value.
    pub fn half_bytes(&self) -> (usize, usize) {
        let kv = self.visits.iter().map(|v| 2 * (v.keys.len() + v.values.len())).sum();
        let conv = self.visits.iter().map(|v| v.conv.iter().map(|c| 2 * c.len()).sum::<usize>()).sum();
        (kv, conv)
    }

    /// FNV-1a over the bits of every visit's rows, keys, values and convolution states: two cartridges
    /// with the same digest hold the same bits (a `cmp` of cartridges that are never written out).
    pub fn digest(&self) -> String {
        let mut h = 0xcbf29ce484222325u64;
        let mut eat = |x: u64| h = (h ^ x).wrapping_mul(0x100000001b3);
        for v in &self.visits {
            eat(v.rows as u64);
            for x in v.keys.iter().chain(&v.values).chain(v.conv.iter().flatten()) {
                eat(x.to_bits() as u64);
            }
        }
        format!("{h:016x}")
    }

    /// Seed `s`, which is at the span's index `from`, with the cartridge; `s` is then at the span's end.
    pub fn seed(&self, s: &mut Session) {
        assert!(s.taps.is_none(), "a pasted session has no taps");
        let end = s.pos + (self.n - self.from);
        for (v, c) in s.visits.iter_mut().zip(&self.visits) {
            let kv = &mut v.kv;
            let lo = end - c.rows;
            assert!(lo >= kv.next_pos(), "the cartridge starts at {lo}, the cache is at {}", kv.next_pos());
            if lo > kv.next_pos() {
                // A sliding visit: the positions between are ones no later query can see.
                kv.keys.clear();
                kv.values.clear();
                kv.first = lo;
                kv.len = 0;
            }
            kv.append(&c.keys, &c.values);
            kv.trim();
            v.conv = c.conv.clone();
        }
        s.pos = end;
    }
}

/// One span of a `--paste` plan, in prompt positions: `[start, end)` is not prefilled; from
/// `start + recompute` on it is the cartridge of `ids` (default: the prompt's own ids there) computed
/// after `prefix` (with τ offset by `tau_offset`, K2), and positions `start .. start + recompute` are
/// prefilled in context.
pub struct Segment {
    pub start: usize,
    pub end: usize,
    pub prefix: Vec<u32>,
    pub ids: Option<Vec<u32>>,
    pub recompute: usize,
    pub half: bool,
    pub tau_offset: usize,
    pub label: String,
}

impl Segment {
    pub fn paste_at(&self) -> usize {
        self.start + self.recompute
    }
}

fn ids(v: &Value) -> Result<Vec<u32>, String> {
    v.as_array().ok_or("not an array of ids")?.iter().map(|x| x.as_u64().map(|u| u as u32).ok_or("bad id".to_string())).collect()
}

/// `{"label": …, "segments": [{"start", "end", "prefix": [ids], "ids"?: [ids], "recompute"?: n, "half"?: bool,
/// "tau_offset"?: n, "label"?: …}, …]}`, checked against a prompt of `plen` ids: in order, apart, inside the prompt and
/// before its last id (that one is always prefilled: its logits are the first scored).
pub fn load_plan(plan: &Value, plen: usize, vocab: usize) -> Result<Vec<Segment>, String> {
    let segs = plan["segments"].as_array().ok_or("the plan has no segments")?;
    let mut out: Vec<Segment> = Vec::new();
    for (i, g) in segs.iter().enumerate() {
        let num = |k: &str| g[k].as_u64().map(|x| x as usize).ok_or(format!("segment {i}: no {k}"));
        let (start, end) = (num("start")?, num("end")?);
        let seg = Segment {
            start,
            end,
            prefix: ids(&g["prefix"]).map_err(|e| format!("segment {i}: prefix: {e}"))?,
            ids: g.get("ids").filter(|v| !v.is_null()).map(ids).transpose().map_err(|e| format!("segment {i}: ids: {e}"))?,
            recompute: g["recompute"].as_u64().unwrap_or(0) as usize,
            half: g["half"].as_bool().unwrap_or(false),
            tau_offset: g["tau_offset"].as_u64().unwrap_or(0) as usize,
            label: g["label"].as_str().unwrap_or("").to_string(),
        };
        if start >= end || end + 1 > plen || out.last().is_some_and(|p| p.end > start) {
            return Err(format!("segment {i}: [{start}, {end}) is not after the last one, or not before the prompt's last id ({plen})"));
        }
        if seg.ids.as_ref().is_some_and(|x| x.len() != end - start) {
            return Err(format!("segment {i}: {} ids for a span of {}", seg.ids.as_ref().unwrap().len(), end - start));
        }
        if seg.prefix.iter().chain(seg.ids.iter().flatten()).any(|&t| t as usize >= vocab) {
            return Err(format!("segment {i}: an id outside the vocabulary"));
        }
        if seg.recompute >= end - start {
            return Err(format!("segment {i}: recompute {} leaves nothing to paste", seg.recompute));
        }
        out.push(seg);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use super::super::forward::tests::with_tiny;
    use super::super::weights::Weights;
    use super::*;

    const TOKENS: [u32; 20] = [3, 17, 5, 36, 0, 22, 9, 9, 14, 30, 1, 2, 27, 8, 33, 19, 4, 11, 25, 6];

    fn bits(x: &[f32]) -> Vec<u32> {
        x.iter().map(|v| v.to_bits()).collect()
    }

    /// The head's input at every position from `start` on: prefill to `paste_at`, seed `cart`, prefill the rest.
    fn pasted(rf: &Reference, cart: &Cartridge, paste_at: usize, end: usize, chunk: usize) -> Vec<f32> {
        let mut s = rf.session();
        let mut at = 0;
        let mut out = Vec::new();
        while at < TOKENS.len() {
            if at == paste_at {
                cart.seed(&mut s);
                at = end;
                assert_eq!(s.pos, end);
                continue;
            }
            let lim = if at < paste_at { paste_at } else { TOKENS.len() };
            let n = chunk.min(lim - at);
            let (h, _) = rf.forward(&mut s, &TOKENS[at..at + n], None);
            if at >= end {
                out.extend(h);
            }
            at += n;
        }
        out
    }

    /// Identity: a span's cartridge taken from a run of the prompt itself (its true preceding text as
    /// the prefix) and seeded back at its place gives the true prefill's bits after it, for spans longer
    /// and shorter than the tiny model's window (6), with and without positions recomputed in context,
    /// in other chunks; a throwaway prefix, another text of the same length and half precision do not.
    #[test]
    fn a_cartridge_of_the_prompt_itself_seeds_the_true_bits() {
        with_tiny(|st, cfg| {
            let rf = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            let d = cfg.hidden;
            let mut s = rf.session();
            let (truth, _) = rf.forward(&mut s, &TOKENS, None);
            for (start, end, from, chunk) in [(5, 14, 0, 20), (5, 14, 3, 4), (9, 13, 0, 3), (2, 18, 7, 1), (0, 4, 0, 20)] {
                let cart = Cartridge::compute(&rf, &TOKENS[..start], &TOKENS[start..end], from, chunk, 0);
                assert_eq!(cart.visits.len(), cfg.visits().len());
                let full_rows = cart.visits.iter().filter(|v| v.rows == end - start - from).count();
                assert!(full_rows >= 5, "the five full visits hold every pasted position");
                let h = pasted(&rf, &cart, start + from, end, chunk);
                assert_eq!(bits(&h), bits(&truth[end * d..]), "span [{start}, {end}) from {from}, chunk {chunk}");
            }
            // Not the identity: a throwaway prefix, no prefix, another span's ids, half precision.
            let (start, end) = (5, 14);
            let want = bits(&truth[end * d..]);
            let other: Vec<u32> = TOKENS[start..end].iter().map(|t| (t + 1) % 37).collect();
            let mut half = Cartridge::compute(&rf, &TOKENS[..start], &TOKENS[start..end], 0, 20, 0);
            half.round_half();
            for (what, cart) in [
                ("throwaway", Cartridge::compute(&rf, &[1, 2], &TOKENS[start..end], 0, 20, 0)),
                ("none", Cartridge::compute(&rf, &[], &TOKENS[start..end], 0, 20, 0)),
                ("other", Cartridge::compute(&rf, &TOKENS[..start], &other, 0, 20, 0)),
                ("half", half),
            ] {
                let h = pasted(&rf, &cart, start, end, 20);
                assert!(h.iter().all(|x| x.is_finite()), "{what}");
                assert_ne!(bits(&h), want, "{what}");
            }
        });
    }

    /// K2: a span's own run in a fresh session with the τ offset k takes, at every full visit and every
    /// position p of that run, exactly the τ a normal run takes at position p + k (the same bits), in any
    /// chunks; an offset that keeps every position under the floor leaves the cartridge's bits as they were,
    /// and one that crosses it does not.
    #[test]
    fn a_tau_offset_takes_the_tau_of_the_positions_k_on() {
        with_tiny(|st, cfg| {
            let mut rf = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            rf.tau_log = Some(Mutex::new(Vec::new()));
            let take = |rf: &Reference| std::mem::take(&mut *rf.tau_log.as_ref().unwrap().lock().unwrap());
            let full: Vec<usize> = cfg.visits().iter().enumerate().filter(|(_, v)| !rf.w.layers[v.layer].sliding).map(|(i, _)| i).collect();
            assert!(full.len() >= 5, "the tiny model's full visits");
            let mut s = rf.session();
            rf.forward(&mut s, &TOKENS, None);
            let normal: HashMap<(usize, usize), u32> = take(&rf).into_iter().map(|(vi, p, b)| ((vi, p), b)).collect();
            assert_eq!(normal.len(), full.len() * TOKENS.len());
            let one = 1f32.to_bits();
            for (pre, n, k, chunk) in [(2, 9, 6, 20), (2, 9, 6, 4), (0, 6, 13, 1), (8, 4, 3, 5), (5, 7, 7, 3)] {
                let ids = &TOKENS[pre..pre + n];
                let cart = Cartridge::compute(&rf, &TOKENS[..pre], ids, 0, chunk, k);
                let log = take(&rf);
                assert_eq!(log.len(), full.len() * (pre + n), "every full visit at every position of the run");
                for &(vi, p, b) in &log {
                    assert!(full.contains(&vi) && p < pre + n);
                    assert_eq!(b, normal[&(vi, p + k)], "visit {vi}, position {p} of the run, offset {k}");
                }
                assert!(log.iter().any(|&(_, p, b)| b != one && b != normal[&(log[0].0, p)]), "offset {k} moves τ somewhere");
                assert_ne!(cart.digest(), Cartridge::compute(&rf, &TOKENS[..pre], ids, 0, chunk, 0).digest(), "offset {k} changes the cartridge");
                take(&rf);
            }
            // The tiny model's floor is 4: τ is 1 at positions 0..=3. A run of 3 positions offset by 1 stays
            // under it (the cartridge of no offset, bit for bit); offset by 2 its last position crosses it.
            let none = Cartridge::compute(&rf, &TOKENS[..1], &TOKENS[1..3], 0, 2, 0);
            assert_eq!(none.digest(), Cartridge::compute(&rf, &TOKENS[..1], &TOKENS[1..3], 0, 2, 1).digest());
            assert_ne!(none.digest(), Cartridge::compute(&rf, &TOKENS[..1], &TOKENS[1..3], 0, 2, 2).digest());
        });
    }

    #[test]
    fn plans_are_checked() {
        let p = |s: &str| load_plan(&serde_json::from_str(s).unwrap(), 20, 37);
        let g = p(r#"{"segments":[{"start":2,"end":5,"prefix":[1]},{"start":5,"end":19,"prefix":[],"recompute":3,"half":true,"tau_offset":9}]}"#).unwrap();
        assert_eq!((g[1].paste_at(), g[1].half, g[0].ids.is_none()), (8, true, true));
        assert_eq!((g[0].tau_offset, g[1].tau_offset), (0, 9));
        for bad in [
            r#"{"segments":[{"start":2,"end":20,"prefix":[]}]}"#,
            r#"{"segments":[{"start":5,"end":9,"prefix":[]},{"start":8,"end":10,"prefix":[]}]}"#,
            r#"{"segments":[{"start":2,"end":5,"prefix":[],"ids":[1,2]}]}"#,
            r#"{"segments":[{"start":2,"end":5,"prefix":[40]}]}"#,
            r#"{"segments":[{"start":2,"end":5,"prefix":[],"recompute":3}]}"#,
        ] {
            assert!(p(bad).is_err(), "{bad}");
        }
    }
}
