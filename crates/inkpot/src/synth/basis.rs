//! Compact BF16 Orthogonal Basis Bank (`inkpot-basis-v1.safetensors`) reader & writer.
//!
//! Stores:
//! - 6 orthogonalized live pad axes (`warmth`, `pushback`, `thinking_economy`, `rigor`,
//!   `boldness`, `candor`), where `thinking_economy` (and optionally `rigor`) spans both
//!   Tier-A `attn.wo_ud` and Tier-B `controllers.{attn,k,v,mlp}.{gain_weight,forget_weight}`
//! - 5 resting synthesis-time axes (`assistant_tether`, `format_rigidity`, `tool_proactivity`,
//!   `operator_deference`, `pluralism`)
//! - 8 orthogonal `uce-gemma` `language_structure` voice-register archetype directions
//!   (`archaic_literary`, `terse_technical`, `hardboiled_narrative`, `socratic_inquiry`,
//!    `anti_corporate_slop`, `poetic_lyrical`, `clinical_procedural`, `colloquial_dialogue`)
//! - `Inkling-2-Mini-Base` Layer-0 neutral turn-termination stem (`turn_stem`)
//! - Precomputed `uce-gemma` prototypes (`uce.archetype_embs`, `uce.archetype_struct_weights`,
//!   `uce.axis_embs`, `uce.slop_baseline_ids`, `uce.slop_baseline_vals`) so `< 0.5s` synthesis
//!   never needs to re-encode the slop baseline or archetype anchors.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};

use crate::cartridge::{Target, parse_knob_key};
use crate::export::write_safetensors;
use crate::formats::{bf16_to_f32, f32_to_bf16};
use crate::reference::config::TextConfig;
use crate::safetensors::{Dtype, SafeTensors};

use super::uce::{LANG_STRUCT_END, LANG_STRUCT_START};

pub const VOICE_ARCHETYPES: [&str; 8] = [
    "archaic_literary",
    "terse_technical",
    "hardboiled_narrative",
    "socratic_inquiry",
    "anti_corporate_slop",
    "poetic_lyrical",
    "clinical_procedural",
    "colloquial_dialogue",
];

pub const ALL_BASIS_AXES: [&str; 11] = [
    "warmth",
    "pushback",
    "thinking_economy",
    "rigor",
    "boldness",
    "candor",
    "assistant_tether",
    "format_rigidity",
    "tool_proactivity",
    "operator_deference",
    "pluralism",
];

pub const LANG_STRUCT_DIM: usize = LANG_STRUCT_END - LANG_STRUCT_START; // 3,964

/// One low-rank update factor pair `ΔW = B @ A` (`A`: `[rank, in_dim]`, `B`: `[out_dim, rank]`).
#[derive(Clone, Debug)]
pub struct LowRankFactor {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl LowRankFactor {
    pub fn a_bf16_bytes(&self) -> Vec<u8> {
        self.a.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect()
    }

    pub fn b_bf16_bytes(&self) -> Vec<u8> {
        self.b.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect()
    }
}

pub type TargetMap = BTreeMap<(usize, Target), LowRankFactor>;

/// Loaded BF16 Orthogonal Basis Bank.
#[derive(Clone, Debug)]
pub struct BasisBank {
    pub version: String,
    /// Optional target trunk recorded in `__metadata__` (`"instruct"` or `"base"`).
    pub trunk: Option<String>,
    /// 6 live pad axes + 5 resting axes (`axis.<name>.layers.<L>.<proj>.{A,B}`).
    pub axes: BTreeMap<String, TargetMap>,
    /// 8 orthogonal voice-register archetypes (`voice.<name>.layers.<L>.<proj>.{A,B}`).
    pub voices: BTreeMap<String, TargetMap>,
    /// Neutral `Inkling-2-Mini-Base` turn-termination stem (`stem.turn_stem.layers.<L>.<proj>.{A,B}`).
    pub turn_stem: TargetMap,
    /// Ordered voice archetype names matching `archetype_embs` and `archetype_struct_weights`.
    pub archetype_names: Vec<String>,
    /// `[N_arch][768]` unit `uce-gemma` embeddings.
    pub archetype_embs: Vec<Vec<f32>>,
    /// `[N_arch][3964]` normalized `language_structure` concept lift vectors.
    pub archetype_struct_weights: Vec<Vec<f32>>,
    /// Ordered `(axis_name, emb_768)` unit contrastive `uce-gemma` directions for fast custom-pad projection.
    pub axis_names: Vec<String>,
    pub axis_embs: Vec<Vec<f32>>,
    /// Precomputed `DEFAULT_SLOP_BASELINE` sparse concept probs.
    pub slop_baseline: Vec<(usize, f32)>,
}

fn read_tensor_f32(st: &SafeTensors, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
    let info = st
        .header
        .get(name)
        .ok_or_else(|| format!("basis: missing tensor {name:?}"))?;
    let bytes = st.bytes(info);
    let shape: Vec<usize> = info.shape.iter().map(|&d| d as usize).collect();
    let vals = match info.dtype {
        Dtype::BF16 => bytes
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        dt => return Err(format!("basis: tensor {name:?} has unsupported dtype {dt}")),
    };
    Ok((vals, shape))
}

fn read_tensor_u32(st: &SafeTensors, name: &str) -> Result<Vec<u32>, String> {
    let info = st
        .header
        .get(name)
        .ok_or_else(|| format!("basis: missing tensor {name:?}"))?;
    if info.dtype != Dtype::U32 {
        return Err(format!("basis: {name:?} expected U32, got {}", info.dtype));
    }
    Ok(st
        .bytes(info)
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn parse_prefixed_factor_key(key: &str, prefix: &str) -> Result<Option<(String, usize, Target, bool)>, String> {
    let Some(rest) = key.strip_prefix(prefix) else {
        return Ok(None);
    };
    let rewritten = format!("knob.{rest}");
    let (name, layer, target, is_a) = parse_knob_key(&rewritten)?;
    Ok(Some((name, layer, target, is_a)))
}

fn collect_factor_group(
    st: &SafeTensors,
    prefix: &str,
    cfg: &TextConfig,
) -> Result<BTreeMap<String, TargetMap>, String> {
    let mut raw: BTreeMap<(String, usize, Target), (Option<String>, Option<String>)> = BTreeMap::new();
    for t in &st.header.tensors {
        if let Some((name, layer, target, is_a)) = parse_prefixed_factor_key(&t.name, prefix)? {
            let entry = raw.entry((name, layer, target)).or_default();
            if is_a {
                entry.0 = Some(t.name.clone());
            } else {
                entry.1 = Some(t.name.clone());
            }
        }
    }
    let mut out: BTreeMap<String, TargetMap> = BTreeMap::new();
    for ((name, layer, target), (ka, kb)) in raw {
        let (ka, kb) = match (ka, kb) {
            (Some(a), Some(b)) => (a, b),
            _ => {
                return Err(format!(
                    "basis: incomplete A/B pair for {prefix}{name}.layers.{layer}.{}",
                    target.knob_proj_name()
                ));
            }
        };
        let (exp_out, exp_in) = target.dims(cfg, layer)?;
        let (a, a_shape) = read_tensor_f32(st, &ka)?;
        let (b, b_shape) = read_tensor_f32(st, &kb)?;
        if a_shape.len() != 2 || b_shape.len() != 2 || a_shape[0] != b_shape[1] {
            return Err(format!("basis: rank mismatch {ka} {a_shape:?} vs {kb} {b_shape:?}"));
        }
        if a_shape[1] != exp_in || b_shape[0] != exp_out {
            return Err(format!(
                "basis: shape mismatch {ka} {a_shape:?}, {kb} {b_shape:?}, expected [{exp_out}, {exp_in}]"
            ));
        }
        out.entry(name).or_default().insert(
            (layer, target),
            LowRankFactor {
                rank: a_shape[0],
                in_dim: exp_in,
                out_dim: exp_out,
                a,
                b,
            },
        );
    }
    Ok(out)
}

impl BasisBank {
    pub fn load(path: &Path, cfg: &TextConfig) -> Result<BasisBank, String> {
        let st = SafeTensors::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let meta_map: BTreeMap<&str, &str> = st
            .header
            .metadata
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let version = meta_map
            .get("format")
            .copied()
            .unwrap_or("inkpot_basis_v1")
            .to_string();
        let trunk = meta_map.get("trunk").map(|s| s.to_string());

        let axes = collect_factor_group(&st, "axis.", cfg)?;
        let voices = collect_factor_group(&st, "voice.", cfg)?;
        let mut stems = collect_factor_group(&st, "stem.", cfg)?;
        let turn_stem = stems.remove("turn_stem").unwrap_or_default();

        let archetype_names: Vec<String> = meta_map
            .get("archetype_names")
            .and_then(|s| serde_json::from_str::<Vec<String>>(s).ok())
            .unwrap_or_else(|| VOICE_ARCHETYPES.iter().map(|s| s.to_string()).collect());
        let axis_names: Vec<String> = meta_map
            .get("axis_names")
            .and_then(|s| serde_json::from_str::<Vec<String>>(s).ok())
            .unwrap_or_else(|| ALL_BASIS_AXES.iter().map(|s| s.to_string()).collect());

        let archetype_embs = if st.header.get("uce.archetype_embs").is_some() {
            let (vals, shape) = read_tensor_f32(&st, "uce.archetype_embs")?;
            if shape.len() != 2 {
                return Err(format!("basis: uce.archetype_embs bad shape {shape:?}"));
            }
            vals.chunks_exact(shape[1]).map(|c| c.to_vec()).collect()
        } else {
            Vec::new()
        };

        let archetype_struct_weights = if st.header.get("uce.archetype_struct_weights").is_some() {
            let (vals, shape) = read_tensor_f32(&st, "uce.archetype_struct_weights")?;
            if shape.len() != 2 {
                return Err(format!("basis: uce.archetype_struct_weights bad shape {shape:?}"));
            }
            vals.chunks_exact(shape[1]).map(|c| c.to_vec()).collect()
        } else {
            Vec::new()
        };

        let axis_embs = if st.header.get("uce.axis_embs").is_some() {
            let (vals, shape) = read_tensor_f32(&st, "uce.axis_embs")?;
            if shape.len() != 2 {
                return Err(format!("basis: uce.axis_embs bad shape {shape:?}"));
            }
            vals.chunks_exact(shape[1]).map(|c| c.to_vec()).collect()
        } else {
            Vec::new()
        };

        let slop_baseline = if st.header.get("uce.slop_baseline_ids").is_some()
            && st.header.get("uce.slop_baseline_vals").is_some()
        {
            let ids = read_tensor_u32(&st, "uce.slop_baseline_ids")?;
            let (vals, _) = read_tensor_f32(&st, "uce.slop_baseline_vals")?;
            ids.into_iter()
                .zip(vals)
                .map(|(id, v)| (id as usize, v))
                .collect()
        } else {
            Vec::new()
        };

        Ok(BasisBank {
            version,
            trunk,
            axes,
            voices,
            turn_stem,
            archetype_names,
            archetype_embs,
            archetype_struct_weights,
            axis_names,
            axis_embs,
            slop_baseline,
        })
    }

    /// Serialize this `BasisBank` to a compact BF16 safetensors file.
    pub fn save(&self, path: &Path, extra_meta: &[(String, String)]) -> Result<u64, String> {
        let mut entries: Vec<(String, Dtype, Vec<u64>, Vec<u8>)> = Vec::new();

        let push_group = |entries: &mut Vec<(String, Dtype, Vec<u64>, Vec<u8>)>,
                          prefix: &str,
                          group: &BTreeMap<String, TargetMap>| {
            for (name, tmap) in group {
                for (&(layer, target), fac) in tmap {
                    let base = format!("{prefix}{name}.layers.{layer}.{}", target.knob_proj_name());
                    entries.push((
                        format!("{base}.A"),
                        Dtype::BF16,
                        vec![fac.rank as u64, fac.in_dim as u64],
                        fac.a_bf16_bytes(),
                    ));
                    entries.push((
                        format!("{base}.B"),
                        Dtype::BF16,
                        vec![fac.out_dim as u64, fac.rank as u64],
                        fac.b_bf16_bytes(),
                    ));
                }
            }
        };

        push_group(&mut entries, "axis.", &self.axes);
        push_group(&mut entries, "voice.", &self.voices);
        if !self.turn_stem.is_empty() {
            let mut m = BTreeMap::new();
            m.insert("turn_stem".to_string(), self.turn_stem.clone());
            push_group(&mut entries, "stem.", &m);
        }

        if !self.archetype_embs.is_empty() {
            let n = self.archetype_embs.len();
            let d = self.archetype_embs[0].len();
            let bytes: Vec<u8> = self
                .archetype_embs
                .iter()
                .flat_map(|v| v.iter().flat_map(|x| x.to_le_bytes()))
                .collect();
            entries.push((
                "uce.archetype_embs".into(),
                Dtype::F32,
                vec![n as u64, d as u64],
                bytes,
            ));
        }

        if !self.archetype_struct_weights.is_empty() {
            let n = self.archetype_struct_weights.len();
            let d = self.archetype_struct_weights[0].len();
            let bytes: Vec<u8> = self
                .archetype_struct_weights
                .iter()
                .flat_map(|v| v.iter().flat_map(|x| x.to_le_bytes()))
                .collect();
            entries.push((
                "uce.archetype_struct_weights".into(),
                Dtype::F32,
                vec![n as u64, d as u64],
                bytes,
            ));
        }

        if !self.axis_embs.is_empty() {
            let n = self.axis_embs.len();
            let d = self.axis_embs[0].len();
            let bytes: Vec<u8> = self
                .axis_embs
                .iter()
                .flat_map(|v| v.iter().flat_map(|x| x.to_le_bytes()))
                .collect();
            entries.push((
                "uce.axis_embs".into(),
                Dtype::F32,
                vec![n as u64, d as u64],
                bytes,
            ));
        }

        if !self.slop_baseline.is_empty() {
            let n = self.slop_baseline.len() as u64;
            let id_bytes: Vec<u8> = self
                .slop_baseline
                .iter()
                .flat_map(|&(id, _)| (id as u32).to_le_bytes())
                .collect();
            let val_bytes: Vec<u8> = self
                .slop_baseline
                .iter()
                .flat_map(|&(_, v)| v.to_le_bytes())
                .collect();
            entries.push(("uce.slop_baseline_ids".into(), Dtype::U32, vec![n], id_bytes));
            entries.push(("uce.slop_baseline_vals".into(), Dtype::F32, vec![n], val_bytes));
        }

        let mut meta = vec![
            ("format".into(), self.version.clone()),
            ("archetype_names".into(), Value::from(self.archetype_names.clone()).to_string()),
            ("axis_names".into(), Value::from(self.axis_names.clone()).to_string()),
            (
                "summary".into(),
                json!({
                    "n_axes": self.axes.len(),
                    "n_voices": self.voices.len(),
                    "has_turn_stem": !self.turn_stem.is_empty(),
                    "has_uce_prototypes": !self.archetype_struct_weights.is_empty(),
                })
                .to_string(),
            ),
        ];
        if let Some(ref trunk) = self.trunk {
            if !extra_meta.iter().any(|(k, _)| k == "trunk") {
                meta.push(("trunk".into(), trunk.clone()));
            }
        }
        meta.extend_from_slice(extra_meta);
        write_safetensors(path, &entries, &meta)
    }
}
