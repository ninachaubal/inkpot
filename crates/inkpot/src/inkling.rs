//! What the tensors of Inkling 2 Mini are, and how many of their bytes one decoded token reads.
//!
//! Per-token memory read model:
//! - layers outside the loop core run once, core layers `core_start..core_end` run `num_passes`
//!   times, and every dense per-layer tensor is read whole on every visit (a looped layer's
//!   weights are re-read from DRAM on each pass);
//! - experts: `top_k` of `n_experts` per visit, i.e. that fraction of every expert tensor,
//!   block and tensor scales included;
//! - loop controllers and the loop message queries: passes 2.. of the core only;
//! - embedding: one row; head: whole, once; depth mixes: once; vision tower: never.
//!
//! Counts are kept exact: per-visit expert reads are fractions of a tensor, so every read is
//! accumulated in units of 1/`n_experts` byte and divided once at the end.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use serde_json::Value;

use crate::safetensors::{Dtype, Header, TensorInfo};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub n_layers: u64,
    pub hidden: u64,
    pub vocab: u64,
    pub n_experts: u64,
    pub top_k: u64,
    pub core_start: u64,
    pub core_end: u64,
    pub num_passes: u64,
}

impl Config {
    /// `thinkingmachines/Inkling-2-Mini` config.json at ed40e7da, for when no config file is at hand.
    pub fn inkling2_mini() -> Config {
        Config {
            n_layers: 24,
            hidden: 2304,
            vocab: 201_024,
            n_experts: 128,
            top_k: 8,
            core_start: 6,
            core_end: 18,
            num_passes: 3,
        }
    }

    pub fn from_json(text: &str) -> Result<Config, String> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("config.json: {e}"))?;
        let tc = root.get("text_config").unwrap_or(&root);
        let lc = tc.get("loop_config").or_else(|| root.get("loop_config")).ok_or("config.json: no loop_config")?;
        let get = |v: &Value, k: &str| v.get(k).and_then(Value::as_u64).ok_or(format!("config.json: no integer {k}"));
        Ok(Config {
            n_layers: get(tc, "num_hidden_layers")?,
            hidden: get(tc, "hidden_size")?,
            vocab: get(tc, "vocab_size")?,
            n_experts: get(tc, "n_routed_experts")?,
            top_k: get(tc, "num_experts_per_tok")?,
            core_start: get(lc, "core_start")?,
            core_end: get(lc, "core_end")?,
            num_passes: get(lc, "num_passes")?,
        })
    }

    pub fn load(path: &Path) -> Result<Config, String> {
        Config::from_json(&std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?)
    }

    fn in_core(&self, layer: u64) -> bool {
        (self.core_start..self.core_end).contains(&layer)
    }

    /// Layer visits per token: 48 for Inkling 2 Mini.
    pub fn visits_total(&self) -> u64 {
        let core = self.core_end - self.core_start;
        (self.n_layers - core) + core * self.num_passes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    ExpertsNvfp4,
    ExpertsMxfp8,
    Attention,
    Embedding,
    Head,
    Vision,
    Controllers,
    Router,
    DepthMixes,
    MlpConv,
    Norms,
    Other,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::ExpertsNvfp4 => "experts NVFP4",
            Role::ExpertsMxfp8 => "experts MXFP8",
            Role::Attention => "attention",
            Role::Embedding => "embedding",
            Role::Head => "head (unembed)",
            Role::Vision => "vision tower",
            Role::Controllers => "loop controllers + msg queries",
            Role::Router => "router",
            Role::DepthMixes => "depth mixes",
            Role::MlpConv => "MLP short conv",
            Role::Norms => "norms",
            Role::Other => "OTHER (unclassified)",
        }
    }
}

/// What the bytes of a tensor are, within its role.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Part {
    /// Plain weights (BF16 / F32).
    Weights,
    /// NVFP4: two e2m1 codes per byte.
    Fp4Codes,
    /// NVFP4: one E4M3 scale per 16 codes.
    Fp4BlockScales,
    /// NVFP4: per-expert amax and the outer-scale denominator.
    Fp4TensorScales,
    /// MXFP8: E4M3 values.
    Fp8Values,
    /// MXFP8: one E8M0 scale per 32 values.
    Fp8BlockScales,
}

impl Part {
    pub fn name(self) -> &'static str {
        match self {
            Part::Weights => "weights",
            Part::Fp4Codes => "e2m1 codes, 2/byte",
            Part::Fp4BlockScales => "E4M3 scale per 16",
            Part::Fp4TensorScales => "amax + denominator",
            Part::Fp8Values => "E4M3 values",
            Part::Fp8BlockScales => "E8M0 scale per 32",
        }
    }
}

/// The storage class a token's bytes are summarised by (DESIGN.md "Budgets").
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    Bf16,
    Nvfp4,
    Mxfp8,
    F32,
    Other,
}

impl Class {
    pub fn name(self) -> &'static str {
        match self {
            Class::Bf16 => "BF16",
            Class::Nvfp4 => "NVFP4 (codes + scales)",
            Class::Mxfp8 => "MXFP8 (values + scales)",
            Class::F32 => "F32",
            Class::Other => "other",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Classified {
    pub role: Role,
    pub part: Part,
    pub layer: Option<u64>,
    /// How many times one token reads the tensor (or the stated fraction of it).
    pub visits: u64,
    /// Bytes read per visit, in units of 1/n_experts byte.
    pub units_per_visit: u128,
}

impl Classified {
    pub fn class(&self, dtype: Dtype) -> Class {
        match self.role {
            Role::ExpertsNvfp4 => Class::Nvfp4,
            Role::ExpertsMxfp8 => Class::Mxfp8,
            _ => match dtype {
                Dtype::BF16 => Class::Bf16,
                Dtype::F32 => Class::F32,
                _ => Class::Other,
            },
        }
    }
}

fn layer_of(name: &str) -> Option<u64> {
    let rest = name.split_once(".layers.")?.1;
    rest.split('.').next()?.parse().ok()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpertFormat {
    Nvfp4,
    Mxfp8,
}

/// The classifier: needs the whole header because an expert tensor's format is the format of its
/// layer, read off that layer's `w13_weight` dtype (U8 codes = NVFP4, F8_E4M3 values = MXFP8).
pub struct Classifier<'a> {
    cfg: &'a Config,
    formats: BTreeMap<u64, ExpertFormat>,
}

impl<'a> Classifier<'a> {
    pub fn new(cfg: &'a Config, header: &Header) -> Classifier<'a> {
        let mut formats = BTreeMap::new();
        for t in &header.tensors {
            if t.name.contains(".mlp.experts.") && t.name.ends_with(".w13_weight") {
                let f = match t.dtype {
                    Dtype::U8 => ExpertFormat::Nvfp4,
                    Dtype::F8E4M3 => ExpertFormat::Mxfp8,
                    _ => continue,
                };
                if let Some(l) = layer_of(&t.name) {
                    formats.insert(l, f);
                }
            }
        }
        Classifier { cfg, formats }
    }

    fn per_layer_visits(&self, layer: u64) -> u64 {
        if self.cfg.in_core(layer) { self.cfg.num_passes } else { 1 }
    }

    pub fn classify(&self, t: &TensorInfo) -> Classified {
        let cfg = self.cfg;
        let n = t.name.as_str();
        let layer = layer_of(n);
        let whole = t.nbytes() as u128 * cfg.n_experts as u128;
        let mk = |role, part, visits, units_per_visit| Classified { role, part, layer, visits, units_per_visit };
        let dense = |role| mk(role, Part::Weights, layer.map_or(1, |l| self.per_layer_visits(l)), whole);

        if n.starts_with("model.visual.") {
            return mk(Role::Vision, Part::Weights, 0, whole);
        }
        if n.ends_with(".embed.weight") && t.shape.len() == 2 {
            return mk(Role::Embedding, Part::Weights, 1, (t.shape[1] * t.dtype.size()) as u128 * cfg.n_experts as u128);
        }
        if n.ends_with(".unembed.weight") {
            return mk(Role::Head, Part::Weights, 1, whole);
        }
        if n.contains(".mlp.experts.") {
            let Some(fmt) = layer.and_then(|l| self.formats.get(&l)) else {
                return dense(Role::Other);
            };
            let leaf = n.rsplit('.').next().unwrap_or(n);
            let (role, part) = match (fmt, t.dtype) {
                (ExpertFormat::Nvfp4, Dtype::U8) if leaf.ends_with("_weight") => (Role::ExpertsNvfp4, Part::Fp4Codes),
                (ExpertFormat::Nvfp4, Dtype::F8E4M3) if leaf.ends_with("_weight_scale") => {
                    (Role::ExpertsNvfp4, Part::Fp4BlockScales)
                }
                (ExpertFormat::Nvfp4, Dtype::F32)
                    if leaf.ends_with("_weight_amax") || leaf.ends_with("_weight_outer_scale_denominator") =>
                {
                    (Role::ExpertsNvfp4, Part::Fp4TensorScales)
                }
                (ExpertFormat::Mxfp8, Dtype::F8E4M3) if leaf.ends_with("_weight") => (Role::ExpertsMxfp8, Part::Fp8Values),
                (ExpertFormat::Mxfp8, Dtype::U8) if leaf.ends_with("_weight_scale") => {
                    (Role::ExpertsMxfp8, Part::Fp8BlockScales)
                }
                _ => return dense(Role::Other),
            };
            let visits = self.per_layer_visits(layer.unwrap());
            // top_k of n_experts per visit: whole/n_experts*top_k bytes = bytes*top_k units.
            return mk(role, part, visits, t.nbytes() as u128 * cfg.top_k as u128);
        }
        if n.contains(".mlp.gate.") {
            return dense(Role::Router);
        }
        if n.contains(".controllers.") {
            let visits = layer.map_or(0, |l| if cfg.in_core(l) { cfg.num_passes - 1 } else { 0 });
            return mk(Role::Controllers, Part::Weights, visits, whole);
        }
        if n.contains("middle_cycle_cross_pass_") {
            return mk(Role::Controllers, Part::Weights, cfg.num_passes - 1, whole);
        }
        if n.contains(".attn_res.") {
            return mk(Role::DepthMixes, Part::Weights, 1, whole);
        }
        if n.ends_with("norm.weight") {
            return dense(Role::Norms);
        }
        if n.contains(".attn.") || n.contains(".attn_sconv.") {
            return dense(Role::Attention);
        }
        if n.contains(".mlp_sconv.") {
            return dense(Role::MlpConv);
        }
        dense(Role::Other)
    }
}

/// An exact byte count in units of 1/den byte.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Units(pub u128);

impl Units {
    pub fn bytes(self, den: u64) -> (u128, u128) {
        (self.0 / den as u128, self.0 % den as u128)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Row {
    pub tensors: u64,
    pub disk: u64,
    pub read: Units,
}

/// The byte budget of a header: rows keyed by (role, part, dtype), and totals.
pub struct Budget {
    pub cfg: Config,
    pub rows: BTreeMap<(Role, Part, Dtype), Row>,
    pub by_class: BTreeMap<Class, Units>,
    pub by_role: BTreeMap<Role, Units>,
    pub disk_total: u64,
    pub read_total: Units,
    pub tensors: Vec<(TensorInfo, Classified)>,
    pub warnings: Vec<String>,
}

impl Budget {
    pub fn compute(cfg: &Config, header: &Header) -> Budget {
        let cl = Classifier::new(cfg, header);
        let mut b = Budget {
            cfg: cfg.clone(),
            rows: BTreeMap::new(),
            by_class: BTreeMap::new(),
            by_role: BTreeMap::new(),
            disk_total: 0,
            read_total: Units(0),
            tensors: Vec::with_capacity(header.tensors.len()),
            warnings: Vec::new(),
        };
        for t in &header.tensors {
            let c = cl.classify(t);
            let read = c.units_per_visit * c.visits as u128;
            let row = b.rows.entry((c.role, c.part, t.dtype)).or_default();
            row.tensors += 1;
            row.disk += t.nbytes();
            row.read.0 += read;
            b.by_class.entry(c.class(t.dtype)).or_default().0 += read;
            b.by_role.entry(c.role).or_default().0 += read;
            b.disk_total += t.nbytes();
            b.read_total.0 += read;
            if c.role == Role::Other {
                b.warnings.push(format!("unclassified tensor {} ({} {:?}), counted as dense", t.name, t.dtype, t.shape));
            }
            b.tensors.push((t.clone(), c));
        }
        b.check_block_shapes(header);
        b
    }

    /// Each block-scale tensor must have one scale per 16 NVFP4 codes or per 32 MXFP8 values.
    fn check_block_shapes(&mut self, header: &Header) {
        for (t, c) in &self.tensors {
            let (block, per_byte) = match c.part {
                Part::Fp4BlockScales => (16, 2),
                Part::Fp8BlockScales => (32, 1),
                _ => continue,
            };
            let weights_name = t.name.trim_end_matches("_scale");
            let ok = header.get(weights_name).is_some_and(|w| {
                w.shape.len() == t.shape.len()
                    && w.shape[..w.shape.len() - 1] == t.shape[..t.shape.len() - 1]
                    && w.shape.last().unwrap() * per_byte == t.shape.last().unwrap() * block
            });
            if !ok {
                self.warnings.push(format!("{}: shape {:?} is not one scale per {block} of {weights_name}", t.name, t.shape));
            }
        }
    }

    pub fn den(&self) -> u64 {
        self.cfg.n_experts
    }

    /// DESIGN.md's drinkme what-if, as arithmetic: BF16 at 12 bits, MXFP8 values at 7.2 bits.
    pub fn packed_what_if(&self) -> f64 {
        let mut total = 0f64;
        for ((_, part, dtype), row) in &self.rows {
            let r = row.read.0 as f64 / self.den() as f64;
            total += match (part, dtype) {
                (Part::Weights, Dtype::BF16) => r * 12.0 / 16.0,
                (Part::Fp8Values, _) => r * 7.2 / 8.0,
                _ => r,
            };
        }
        total
    }
}

/// `1234567` → `1,234,567`.
pub fn commas(n: u128) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

pub struct ShowUnits(pub Units, pub u64);

impl fmt::Display for ShowUnits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (whole, rem) = self.0.bytes(self.1);
        let s = if rem == 0 { commas(whole) } else { format!("{}+{rem}/{}", commas(whole), self.1) };
        f.pad(&s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::{parse_header, tests::build};

    fn cfg() -> Config {
        // A two-layer model whose layer 1 is a 3-pass core, 4 experts, top-1.
        Config { n_layers: 2, hidden: 4, vocab: 3, n_experts: 4, top_k: 1, core_start: 1, core_end: 2, num_passes: 3 }
    }

    #[test]
    fn config_from_the_real_json_shape() {
        let json = r#"{"text_config":{"num_hidden_layers":24,"hidden_size":2304,"vocab_size":201024,
            "n_routed_experts":128,"num_experts_per_tok":8,
            "loop_config":{"core_start":6,"core_end":18,"num_passes":3}}}"#;
        let c = Config::from_json(json).unwrap();
        assert_eq!(c, Config::inkling2_mini());
        assert_eq!(c.visits_total(), 48);
    }

    #[test]
    fn layer_numbers() {
        assert_eq!(layer_of("model.llm.layers.17.attn.wq_du.weight"), Some(17));
        assert_eq!(layer_of("model.llm.attn_res.attn_queries.4"), None);
        assert_eq!(layer_of("model.visual.backbone.layers.3.ln_1.bias"), Some(3));
    }

    #[test]
    fn read_model_on_a_toy_header() {
        let z = |n: usize| vec![0u8; n];
        let img = build(
            &[
                ("model.llm.embed.weight", "BF16", &[3, 4], z(24)),
                ("model.llm.layers.0.attn.wq_du.weight", "BF16", &[4, 4], z(32)),
                ("model.llm.layers.1.attn.wq_du.weight", "BF16", &[4, 4], z(32)),
                ("model.llm.layers.0.mlp.experts.w13_weight", "U8", &[4, 4, 8], z(128)),
                ("model.llm.layers.0.mlp.experts.w13_weight_scale", "F8_E4M3", &[4, 4, 1], z(16)),
                ("model.llm.layers.0.mlp.experts.w13_weight_amax", "F32", &[4], z(16)),
                ("model.llm.layers.1.mlp.experts.w13_weight", "F8_E4M3", &[4, 4, 64], z(1024)),
                ("model.llm.layers.1.mlp.experts.w13_weight_scale", "U8", &[4, 4, 2], z(32)),
                ("model.llm.layers.1.controllers.attn.down_weight", "BF16", &[2, 4], z(16)),
                ("model.llm.middle_cycle_cross_pass_queries", "F32", &[2, 4], z(32)),
                ("model.llm.attn_res.output_query", "F32", &[4], z(16)),
                ("model.llm.unembed.weight", "BF16", &[3, 4], z(24)),
                ("model.visual.proj_in.weight", "BF16", &[4, 4], z(32)),
                ("model.llm.mystery", "BF16", &[2], z(4)),
            ],
            None,
        );
        let h = parse_header(&img, img.len() as u64).unwrap();
        let b = Budget::compute(&cfg(), &h);
        let get = |r, p, d| b.rows.get(&(r, p, d)).map(|row| (row.disk, row.read.bytes(4))).unwrap();
        assert_eq!(get(Role::Embedding, Part::Weights, Dtype::BF16), (24, (8, 0))); // one row
        assert_eq!(get(Role::Attention, Part::Weights, Dtype::BF16), (64, (32 + 96, 0))); // 1 + 3 visits
        assert_eq!(get(Role::ExpertsNvfp4, Part::Fp4Codes, Dtype::U8), (128, (32, 0))); // 1/4, once
        assert_eq!(get(Role::ExpertsNvfp4, Part::Fp4BlockScales, Dtype::F8E4M3), (16, (4, 0)));
        assert_eq!(get(Role::ExpertsNvfp4, Part::Fp4TensorScales, Dtype::F32), (16, (4, 0)));
        assert_eq!(get(Role::ExpertsMxfp8, Part::Fp8Values, Dtype::F8E4M3), (1024, (768, 0))); // 1/4 × 3
        assert_eq!(get(Role::ExpertsMxfp8, Part::Fp8BlockScales, Dtype::U8), (32, (24, 0)));
        assert_eq!(get(Role::Controllers, Part::Weights, Dtype::BF16), (16, (32, 0))); // passes 2 and 3
        assert_eq!(get(Role::Controllers, Part::Weights, Dtype::F32), (32, (64, 0)));
        assert_eq!(get(Role::DepthMixes, Part::Weights, Dtype::F32), (16, (16, 0)));
        assert_eq!(get(Role::Head, Part::Weights, Dtype::BF16), (24, (24, 0)));
        assert_eq!(get(Role::Vision, Part::Weights, Dtype::BF16), (32, (0, 0)));
        assert_eq!(get(Role::Other, Part::Weights, Dtype::BF16), (4, (4, 0)));
        assert_eq!(b.disk_total, h.data_len);
        assert_eq!(b.warnings.len(), 1, "{:?}", b.warnings); // only the mystery tensor
        assert!(b.warnings[0].contains("model.llm.mystery"));
    }

    #[test]
    fn block_shape_check_catches_a_wrong_scale() {
        let z = |n: usize| vec![0u8; n];
        let img = build(
            &[
                ("model.llm.layers.0.mlp.experts.w13_weight", "U8", &[4, 4, 2], z(32)),
                ("model.llm.layers.0.mlp.experts.w13_weight_scale", "F8_E4M3", &[4, 4, 2], z(32)),
            ],
            None,
        );
        let h = parse_header(&img, img.len() as u64).unwrap();
        let b = Budget::compute(&cfg(), &h);
        assert_eq!(b.warnings.len(), 1);
        assert!(b.warnings[0].contains("not one scale per 16"));
    }

    #[test]
    fn fractional_reads_are_shown_exactly() {
        assert_eq!(ShowUnits(Units(9), 4).to_string(), "2+1/4");
        assert_eq!(ShowUnits(Units(8_000_000), 4).to_string(), "2,000,000");
        assert_eq!(commas(5_497_680_150), "5,497,680,150");
    }
}
