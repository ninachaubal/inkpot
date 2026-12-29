//! Expert routes as a file: the experts chosen at each (position, visit), in rank order. `inkpot ref`
//! and `inkpot run` both write them (`--dump-routes`) and both read them back (`--load-routes`), so
//! either side can run with the other's expert choice FORCED (DESIGN.md Rulers 1: this model's 8th
//! and 9th experts are often within 1e-4, and two correct implementations flip some of them).
//!
//! Format (JSON): `{"format": "inkpot routes v1", "source": …, "visits": 48, "top_k": 8,
//! "positions": [{"position": p, "experts": [[e0, …, e7] for each visit]}]}`.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use serde_json::{Value, json};

pub const FORMAT: &str = "inkpot routes v1";

/// (visit index, position) → the experts in rank order.
pub type RouteMap = HashMap<(usize, usize), Vec<usize>>;

/// Routes collected during a run, by position.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct Routes {
    pub by_pos: BTreeMap<usize, Vec<Vec<usize>>>,
}

impl Routes {
    pub fn record(&mut self, visit: usize, pos: usize, experts: &[usize]) {
        let v = self.by_pos.entry(pos).or_default();
        if v.len() <= visit {
            v.resize(visit + 1, Vec::new());
        }
        v[visit] = experts.to_vec();
    }

    pub fn to_json(&self, source: &str, visits: usize, top_k: usize) -> Value {
        let positions: Vec<Value> = self.by_pos.iter().map(|(p, e)| json!({"position": p, "experts": e})).collect();
        json!({"format": FORMAT, "source": source, "visits": visits, "top_k": top_k, "positions": positions})
    }

    pub fn save(&self, path: &Path, source: &str, visits: usize, top_k: usize) -> Result<(), String> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        std::fs::write(path, serde_json::to_string(&self.to_json(source, visits, top_k)).unwrap()).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_json(v: &Value, visits: usize, top_k: usize) -> Result<Routes, String> {
        if v["format"].as_str() != Some(FORMAT) {
            return Err(format!("routes: not an {FORMAT:?} file"));
        }
        let mut r = Routes::default();
        for p in v["positions"].as_array().ok_or("routes: no positions")? {
            let pos = p["position"].as_u64().ok_or("routes: bad position")? as usize;
            let ex = p["experts"].as_array().ok_or("routes: no experts")?;
            if ex.len() != visits {
                return Err(format!("routes: position {pos} has {} visits, the model has {visits}", ex.len()));
            }
            let mut vs = Vec::with_capacity(visits);
            for e in ex {
                let ids: Vec<usize> = e.as_array().ok_or("routes: bad visit")?.iter().map(|x| x.as_u64().map(|u| u as usize)).collect::<Option<_>>().ok_or("routes: bad expert id")?;
                if ids.len() != top_k {
                    return Err(format!("routes: position {pos}: {} experts at a visit, top_k is {top_k}", ids.len()));
                }
                vs.push(ids);
            }
            r.by_pos.insert(pos, vs);
        }
        Ok(r)
    }

    pub fn load(path: &Path, visits: usize, top_k: usize) -> Result<Routes, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        Routes::from_json(&v, visits, top_k).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The forcing map for the positions in `only` (all positions if `None`).
    pub fn to_map(&self, only: Option<&[usize]>) -> RouteMap {
        let mut m = HashMap::new();
        for (&p, vs) in &self.by_pos {
            if only.is_some_and(|o| !o.contains(&p)) {
                continue;
            }
            for (vi, e) in vs.iter().enumerate() {
                m.insert((vi, p), e.clone());
            }
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_round_trip_and_filter() {
        let mut r = Routes::default();
        r.record(0, 5, &[3, 1]);
        r.record(1, 5, &[2, 0]);
        r.record(0, 6, &[1, 3]);
        r.record(1, 6, &[0, 2]);
        let back = Routes::from_json(&r.to_json("test", 2, 2), 2, 2).unwrap();
        assert_eq!(back, r);
        let m = back.to_map(Some(&[6]));
        assert_eq!(m.len(), 2);
        assert_eq!(m[&(0, 6)], vec![1, 3]);
        assert!(!m.contains_key(&(0, 5)));
        assert_eq!(back.to_map(None).len(), 4);
        assert!(Routes::from_json(&r.to_json("test", 2, 2), 3, 2).is_err());
        assert!(Routes::from_json(&r.to_json("test", 2, 2), 2, 8).is_err());
    }
}
