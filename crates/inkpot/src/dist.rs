//! T1: `inkpot run --teacher-forced --dump-dist <dir>` (and W1: `inkpot ref`, same bytes): the distribution the model puts on the next
//! token at every scored position, kept small enough to commit and compare (`scripts/screen/`).
//!
//! One file `<dir>/<prompt id>.dist`, little-endian, n scored positions, k = 64:
//!
//! | bytes | content |
//! |---|---|
//! | 8 | magic `INKDIST1` |
//! | 4 × 4 | u32 n, u32 k, u32 vocab (the logits' length, 200,058), u32 prompt length |
//! | 4 n | u32 position (the position whose logits these are) |
//! | 4 n | u32 target (the forced next token) |
//! | 4 n | f32 target_logp: log-probability of the target over ALL the logits, in or out of the top k |
//! | 4 n | f32 tail_p: total probability of every token outside the top k |
//! | 4 n k | u32 top ids, per position, by logit descending (ties: lower id first) |
//! | 4 n k | f32 top log-probabilities, same order |
//!
//! The log-sum-exp is taken in f64 over all `vocab` logits.

use std::path::Path;

pub const K: usize = 64;
const MAGIC: &[u8; 8] = b"INKDIST1";

pub struct DistDump {
    plen: usize,
    vocab: usize,
    pos: Vec<u32>,
    target: Vec<u32>,
    target_logp: Vec<f32>,
    tail_p: Vec<f32>,
    ids: Vec<u32>,
    logp: Vec<f32>,
}

impl DistDump {
    pub fn new(plen: usize) -> Self {
        DistDump { plen, vocab: 0, pos: vec![], target: vec![], target_logp: vec![], tail_p: vec![], ids: vec![], logp: vec![] }
    }

    pub fn len(&self) -> usize {
        self.pos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// Record the logits `l` of position `p`, whose forced next token is `target`.
    pub fn push(&mut self, p: usize, l: &[f32], target: usize) -> Result<(), String> {
        if l.len() < K || target >= l.len() || l.iter().any(|x| !x.is_finite()) {
            return Err(format!("--dump-dist: position {p}: {} logits, target {target}, or a non-finite logit", l.len()));
        }
        self.vocab = l.len();
        // The top K: a sorted list, replaced only on a strictly greater logit, so of equal logits the lower id stays.
        let mut top: Vec<(f32, u32)> = Vec::with_capacity(K + 1);
        let mut max = f32::NEG_INFINITY;
        for (i, &x) in l.iter().enumerate() {
            max = max.max(x);
            if top.len() < K || x > top[K - 1].0 {
                let at = top.partition_point(|t| t.0 >= x);
                top.insert(at, (x, i as u32));
                top.truncate(K);
            }
        }
        let z: f64 = l.iter().map(|&x| ((x - max) as f64).exp()).sum();
        let lse = max as f64 + z.ln();
        let in_top: f64 = top.iter().map(|t| ((t.0 - max) as f64).exp()).sum();
        self.pos.push(p as u32);
        self.target.push(target as u32);
        self.target_logp.push((l[target] as f64 - lse) as f32);
        self.tail_p.push(((z - in_top) / z).max(0.0) as f32);
        for (x, i) in top {
            self.ids.push(i);
            self.logp.push((x as f64 - lse) as f32);
        }
        Ok(())
    }

    pub fn write(&self, path: &Path) -> Result<(), String> {
        let mut b = Vec::with_capacity(24 + self.len() * (16 + 8 * K));
        b.extend_from_slice(MAGIC);
        for v in [self.len(), K, self.vocab, self.plen] {
            b.extend_from_slice(&(v as u32).to_le_bytes());
        }
        for v in [&self.pos, &self.target] {
            v.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        }
        for v in [&self.target_logp, &self.tail_p] {
            v.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        }
        self.ids.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        self.logp.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        std::fs::write(path, b).map_err(|e| format!("{}: {e}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_tail_and_target_outside() {
        let l: Vec<f32> = (0..300).map(|i| ((i * 37) % 301) as f32 * 0.05).collect();
        let mut d = DistDump::new(3);
        let target = l.iter().position(|&x| x == l.iter().cloned().fold(f32::INFINITY, f32::min)).unwrap();
        d.push(5, &l, target).unwrap();
        let z: f64 = l.iter().map(|&x| (x as f64).exp()).sum();
        let mut order: Vec<usize> = (0..l.len()).collect();
        order.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
        for j in 0..K {
            assert_eq!(d.ids[j] as usize, order[j]);
            assert!((d.logp[j] as f64 - (l[order[j]] as f64 - z.ln())).abs() < 1e-5);
        }
        let tail: f64 = order[K..].iter().map(|&i| (l[i] as f64).exp()).sum::<f64>() / z;
        assert!((d.tail_p[0] as f64 - tail).abs() < 1e-6);
        assert!((d.target_logp[0] as f64 - (l[target] as f64 - z.ln())).abs() < 1e-5);
        assert!(order[..K].iter().all(|&i| i != target));
    }

    #[test]
    fn ties_keep_the_lower_id() {
        let l = vec![1.0f32; 100];
        let mut d = DistDump::new(1);
        d.push(0, &l, 99).unwrap();
        assert_eq!(d.ids[..K].to_vec(), (0..K as u32).collect::<Vec<_>>());
    }
}
