//! Speculative decoding for solo decode under exact verification.
//!
//! A stream has committed positions 0 .. p-1 and holds an anchor, the token at position p whose forward
//! has not run. A cycle: the proposer gives up to N-1 drafts d1 .. d(N-1); the verify runs the target on
//! rows j = 0 .. N-1 at positions p + j, teacher-forced on [anchor, d1, .., d(N-1)]; row j's argmax g_j
//! predicts position p + j + 1; accept a = the largest count with d_i == g_(i-1) for i = 1 .. a; emit
//! d1 .. da and then g_a (a + 1 tokens); commit, so the stream's state is plain decode's after position
//! p + a and pos = p + a + 1; the new anchor is g_a. With a greedy verify the output is the model's own,
//! token for token, whatever the proposer says.
//!
//! The loop's calls on a proposer (the scorer's indexing, `scripts/score/FORMAT.md:18-27`):
//! - after prefill of x[0..P): `commit(0, &x[..P], taps of 0..P)`, then `propose(g0, P, ..)`;
//! - after a cycle: `commit(p, &[anchor, d1 .. da], taps of rows 0..=a)`, then `propose(g_a, p + a + 1, ..)`.
//!
//! The test proposers here (`NoProposer`, `OracleProposer`, `WrongProposer`) carry no model: they are
//! what proves the verify exact (stages A and B).

#[cfg(target_os = "macos")]
pub mod run;

/// Up to `max` drafts that follow an anchor. `q[i]` is the proposer's own probability of `ids[i]`
/// (NaN if it has none); `q.len() == ids.len()`.
pub struct Proposal {
    pub ids: Vec<u32>,
    pub q: Vec<f32>,
}

/// The taps of `rows` consecutive committed positions: `[rows][4][2304]` f32 in position order
/// (`S/reference/taps.rs:14`'s layout: the stream after visits 4, 22, 40, then the final hidden).
pub struct TapsRows<'a> {
    pub rows: usize,
    pub data: &'a [f32],
}

pub trait Proposer {
    /// Positions first_pos .. first_pos + toks.len() have now run through the target and are committed;
    /// `taps` holds their taps rows when `wants_taps()`, else None.
    fn commit(&mut self, first_pos: usize, toks: &[u32], taps: Option<TapsRows>) -> Result<(), String>;
    /// Up to `max` tokens to follow `anchor`, which sits at `anchor_pos` (= the last committed position + 1).
    fn propose(&mut self, anchor: u32, anchor_pos: usize, max: usize) -> Result<Proposal, String>;
    fn wants_taps(&self) -> bool;
}

/// The accepted count: the largest a with `drafts[i] == g[i]` for i < a, where `g[i]` is row i's argmax
/// (the token the model puts after row i's input) and `drafts[i]` is d(i+1). `a <= drafts.len()`.
pub fn accepted(drafts: &[u32], g: &[u32]) -> usize {
    drafts.iter().zip(g).take_while(|(d, g)| d == g).count()
}

fn nan_q(n: usize) -> Vec<f32> {
    vec![f32::NAN; n]
}

/// Proposes nothing: every cycle is one row, a plain step through the verify path.
pub struct NoProposer;

impl Proposer for NoProposer {
    fn commit(&mut self, _first_pos: usize, _toks: &[u32], _taps: Option<TapsRows>) -> Result<(), String> {
        Ok(())
    }
    fn propose(&mut self, _anchor: u32, _anchor_pos: usize, _max: usize) -> Result<Proposal, String> {
        Ok(Proposal { ids: Vec::new(), q: Vec::new() })
    }
    fn wants_taps(&self) -> bool {
        false
    }
}

/// Proposes a recorded text's true next tokens. `ids[p]` is the token at position p (the prompt and
/// then plain decode's generated ids, from the same binary), so with a greedy verify every draft is
/// accepted while the stream stays on the record. `diverged` counts committed tokens that differ from
/// the record (0 when the record is the model's own text).
pub struct OracleProposer {
    pub ids: Vec<u32>,
    pub diverged: usize,
}

impl OracleProposer {
    pub fn new(ids: Vec<u32>) -> OracleProposer {
        OracleProposer { ids, diverged: 0 }
    }

    /// The record's ids at anchor_pos + 1 .., at most `max`.
    fn next(&self, anchor_pos: usize, max: usize) -> Vec<u32> {
        let lo = (anchor_pos + 1).min(self.ids.len());
        let hi = (anchor_pos + 1 + max).min(self.ids.len());
        self.ids[lo..hi].to_vec()
    }
}

impl Proposer for OracleProposer {
    fn commit(&mut self, first_pos: usize, toks: &[u32], _taps: Option<TapsRows>) -> Result<(), String> {
        for (i, &t) in toks.iter().enumerate() {
            if self.ids.get(first_pos + i) != Some(&t) {
                self.diverged += 1;
            }
        }
        Ok(())
    }
    fn propose(&mut self, _anchor: u32, anchor_pos: usize, max: usize) -> Result<Proposal, String> {
        let ids = self.next(anchor_pos, max);
        let q = nan_q(ids.len());
        Ok(Proposal { ids, q })
    }
    fn wants_taps(&self) -> bool {
        false
    }
}

/// Where a `WrongProposer` puts its errors.
#[derive(Clone, Debug)]
pub enum WrongAt {
    /// Every draft a seeded random id (`--spec wrong[:seed]`): a is 0 but for chance hits.
    Random,
    /// The oracle with an error at these rows (1-based draft indices, d1 is row 1) of every cycle.
    Rows(Vec<usize>),
    /// The oracle with an error at the cycle's last draft, d(max) (row N-1).
    Last,
    /// The oracle with an error at row (max + 1) / 2, the middle of the cycle (N/2).
    Mid,
    /// Even cycles all right (the oracle), odd cycles all wrong (d1 wrong).
    Alternate,
    /// The oracle with an error at a seeded random row of 1 ..= max + 1 every cycle (max + 1: none),
    /// so every a in 0 ..= max occurs.
    Mixed,
}

/// The test proposer that is wrong on purpose: seeded random ids, or the oracle with errors at chosen rows.
/// A wrong id is never the oracle's id at that position (`oracle + 1 + r mod (vocab - 1)`, mod vocab).
pub struct WrongProposer {
    pub at: WrongAt,
    pub oracle: OracleProposer,
    pub vocab: u32,
    rng: crate::serve::sample::Rng,
    cycles: usize,
}

impl WrongProposer {
    /// `oracle` may be empty for `WrongAt::Random`; `vocab` is the range of the wrong ids (the unpadded
    /// vocabulary, 200,058).
    pub fn new(at: WrongAt, oracle: Vec<u32>, vocab: u32, seed: u64) -> WrongProposer {
        WrongProposer { at, oracle: OracleProposer::new(oracle), vocab, rng: crate::serve::sample::Rng::new(seed), cycles: 0 }
    }

    /// Parses `wrong`, `wrong:<seed>`, `wrong-at:<k>[,<k>..]`, `wrong-at:mid`, `wrong-at:last`,
    /// `wrong-at:alternate`, `wrong-mixed[:<seed>]`.
    pub fn parse(spec: &str, oracle: Vec<u32>, vocab: u32) -> Result<WrongProposer, String> {
        let seed_of = |s: Option<&str>| s.map_or(Ok(1), |x| x.parse::<u64>().map_err(|e| format!("--spec {spec}: {e}")));
        let (head, arg) = match spec.split_once(':') {
            Some((h, a)) => (h, Some(a)),
            None => (spec, None),
        };
        let (at, seed) = match head {
            "wrong" => (WrongAt::Random, seed_of(arg)?),
            "wrong-mixed" => (WrongAt::Mixed, seed_of(arg)?),
            "wrong-at" => {
                let arg = arg.ok_or_else(|| format!("--spec {spec}: wrong-at needs rows"))?;
                let at = match arg {
                    "mid" => WrongAt::Mid,
                    "last" => WrongAt::Last,
                    "alternate" => WrongAt::Alternate,
                    rows => WrongAt::Rows(
                        rows.split(',').map(|k| k.parse::<usize>().map_err(|e| format!("--spec {spec}: {e}"))).collect::<Result<_, _>>()?,
                    ),
                };
                if let WrongAt::Rows(r) = &at {
                    if r.contains(&0) {
                        return Err(format!("--spec {spec}: rows are 1-based draft indices (row 0 is the anchor)"));
                    }
                }
                (at, 1)
            }
            _ => return Err(format!("--spec {spec}: not a wrong proposer")),
        };
        if !matches!(at, WrongAt::Random) && oracle.is_empty() {
            return Err(format!("--spec {spec} needs the oracle's record (--spec-from)"));
        }
        Ok(WrongProposer::new(at, oracle, vocab, seed))
    }

    fn wrong_id(&mut self, right: u32) -> u32 {
        let r = (self.rng.next_u64() % (self.vocab as u64 - 1)) as u32;
        (right % self.vocab + 1 + r) % self.vocab
    }
}

impl Proposer for WrongProposer {
    fn commit(&mut self, first_pos: usize, toks: &[u32], taps: Option<TapsRows>) -> Result<(), String> {
        self.oracle.commit(first_pos, toks, taps)
    }
    fn propose(&mut self, anchor: u32, anchor_pos: usize, max: usize) -> Result<Proposal, String> {
        let cycle = self.cycles;
        self.cycles += 1;
        let mut ids = if matches!(self.at, WrongAt::Random) { Vec::new() } else { self.oracle.propose(anchor, anchor_pos, max)?.ids };
        let n = ids.len();
        // The 1-based draft rows to make wrong this cycle.
        let rows: Vec<usize> = match &self.at {
            WrongAt::Random => {
                ids = (0..max).map(|_| (self.rng.next_u64() % self.vocab as u64) as u32).collect();
                Vec::new()
            }
            WrongAt::Rows(r) => r.clone(),
            WrongAt::Last => vec![max],
            WrongAt::Mid => vec![(max + 1) / 2],
            WrongAt::Alternate => {
                if cycle % 2 == 1 {
                    vec![1]
                } else {
                    Vec::new()
                }
            }
            WrongAt::Mixed => vec![1 + (self.rng.next_u64() % (max as u64 + 1)) as usize],
        };
        for k in rows {
            if k >= 1 && k <= n {
                ids[k - 1] = self.wrong_id(ids[k - 1]);
            }
        }
        let q = nan_q(ids.len());
        Ok(Proposal { ids, q })
    }
    fn wants_taps(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_accepted_counts_the_matching_prefix() {
        assert_eq!(accepted(&[], &[5]), 0);
        assert_eq!(accepted(&[1, 2, 3], &[1, 2, 3, 4]), 3);
        assert_eq!(accepted(&[1, 9, 3], &[1, 2, 3, 4]), 1);
        assert_eq!(accepted(&[9, 2, 3], &[1, 2, 3, 4]), 0);
    }

    #[test]
    fn spec_wrong_proposers_err_where_asked() {
        let rec: Vec<u32> = (100..200).collect();
        let mut o = OracleProposer::new(rec.clone());
        assert_eq!(o.propose(110, 10, 3).unwrap().ids, vec![111, 112, 113]);
        assert_eq!(o.propose(198, 98, 7).unwrap().ids, vec![199]);
        let g = &rec[11..18];
        for (spec, want) in [("wrong-at:1", 0), ("wrong-at:3", 2), ("wrong-at:last", 6), ("wrong-at:mid", 3)] {
            let mut w = WrongProposer::parse(spec, rec.clone(), 1000).unwrap();
            let p = w.propose(110, 10, 7).unwrap();
            assert_eq!((p.ids.len(), p.q.len()), (7, 7));
            assert_eq!(accepted(&p.ids, g), want, "{spec}");
        }
        let mut w = WrongProposer::parse("wrong-at:alternate", rec.clone(), 1000).unwrap();
        assert_eq!(accepted(&w.propose(110, 10, 7).unwrap().ids, g), 7);
        assert_eq!(accepted(&w.propose(110, 10, 7).unwrap().ids, g), 0);
        let mut seen = [false; 8];
        let mut w = WrongProposer::parse("wrong-mixed:7", rec.clone(), 1000).unwrap();
        for _ in 0..200 {
            seen[accepted(&w.propose(110, 10, 7).unwrap().ids, g)] = true;
        }
        assert!(seen.iter().all(|&s| s));
        let mut w = WrongProposer::parse("wrong:3", Vec::new(), 1000).unwrap();
        let p = w.propose(110, 10, 7).unwrap();
        assert!(p.ids.len() == 7 && p.ids.iter().all(|&x| x < 1000));
        assert!(WrongProposer::parse("wrong-at:0", rec.clone(), 1000).is_err());
        assert!(WrongProposer::parse("wrong-at:mid", Vec::new(), 1000).is_err());
    }
}
