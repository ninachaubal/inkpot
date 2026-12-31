//! Native low-rank character cartridges & live behavioral knobs for Inkling 2 Mini.
//!
//! A cartridge directory (or `.json` manifest) may contain:
//! - optional `character.json` (`id`, `name`, `description`, `system_prompt`, `scale`, `default_knobs`)
//! - optional PEFT LoRA (`adapter_config.json` + `adapter_model.safetensors`, BF16 or F32)
//!   in any of the 3 wild Inkling-2-Mini key dialects:
//!   - Dialect A (Transformers / Unsloth): `...language_model.layers.{i}.self_attn.*`,
//!     `...{q,k,v,mlp}_message_gate.*`, `...mlp.gate`
//!   - Dialect B (Native / vLLM): `...llm.layers.{i}.attn.*`, `...controllers.*`, `...mlp.gate`
//!   - Dialect C (Tinker raw): `language_model.layers.{i}.attn.*`
//! - optional `knobs.safetensors` with keys `knob.<name>.layers.<L>.<target>.{A,B}` (BF16 or F32).
//!
//! Runtime execution applies active low-rank side-paths `y += sum_j eff_scale_j * B_j @ (A_j @ x)`
//! alongside the untouched base weights (raw or `.inkpack`) across all 12 Tier-A + Tier-B linear
//! targets. When no active term has non-zero scale, zero extra work is performed.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::formats::bf16_to_f32;
use crate::reference::config::TextConfig;
use crate::safetensors::{Dtype, SafeTensors};
use crate::serve::json::J;

/// Maximum permitted absolute magnitude for a live knob multiplier.
pub const MAX_KNOB_MAGNITUDE: f32 = 100.0;

/// Asymptotic floor for negative `thinking_economy` multipliers on Tier-B recurrent loop
/// controllers (`L6..17`). Positive `thinking_economy` tightens reasoning cleanly, whereas
/// strongly negative values push the 12-layer recurrent loop controller off-manifold into
/// degenerate repetition. Smoothly saturating negative Tier-B scaling into `(-0.28, 0.0)`
/// protects both already-compiled cartridges on disk and freshly synthesized ones.
pub const THINKING_ECONOMY_TIER_B_NEG_MIN: f32 = -0.25;

/// Asymptotic floor for negative `thinking_economy` multipliers on Tier-A attention projections.
/// Keeps `lush` (`-0.4`) lush (`-0.34`) while preventing extreme left-edge Mind XY pad
/// drags (`-1.5`..`-2.0`) from locking the model into unclosed `<think>` monologues or late-tail
/// repetition loops.
pub const THINKING_ECONOMY_TIER_A_NEG_MIN: f32 = -0.55;

/// Resolve the runtime multiplier for `(knob_name, target)` given the raw knob value `mult`.
#[inline]
pub fn effective_knob_multiplier(knob_name: &str, target: Target, mult: f32) -> f32 {
    if knob_name == "thinking_economy" && mult < 0.0 {
        let limit = if target.is_tier_b() {
            -THINKING_ECONOMY_TIER_B_NEG_MIN
        } else {
            -THINKING_ECONOMY_TIER_A_NEG_MIN
        };
        -limit * ((-mult) / limit).tanh()
    } else {
        mult
    }
}

/// Which of the four loop controllers on a core layer (`controllers.{attn,k,v,mlp}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CtlSlot {
    Attn = 0,
    K = 1,
    V = 2,
    Mlp = 3,
}

impl CtlSlot {
    pub const ALL: [CtlSlot; 4] = [CtlSlot::Attn, CtlSlot::K, CtlSlot::V, CtlSlot::Mlp];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn native_name(self) -> &'static str {
        match self {
            CtlSlot::Attn => "attn",
            CtlSlot::K => "k",
            CtlSlot::V => "v",
            CtlSlot::Mlp => "mlp",
        }
    }

    pub fn hf_prefix(self) -> &'static str {
        match self {
            CtlSlot::Attn => "q_message_gate",
            CtlSlot::K => "k_message_gate",
            CtlSlot::V => "v_message_gate",
            CtlSlot::Mlp => "mlp_message_gate",
        }
    }

    pub fn gguf_prefix(self) -> &'static str {
        match self {
            CtlSlot::Attn => "loop_q_ctrl",
            CtlSlot::K => "loop_k_ctrl",
            CtlSlot::V => "loop_v_ctrl",
            CtlSlot::Mlp => "loop_ffn_ctrl",
        }
    }
}

/// All 12 Tier-A + Tier-B linear projection target families on a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Target {
    // Tier-A: attention projections (all layers)
    AttnWq,
    AttnWk,
    AttnWv,
    AttnWr,
    AttnWo,
    AttnGate,
    AttnSink,
    // Tier-B: dynamic KV short-conv projections (full-attention layers)
    AttnKConvProj,
    AttnVConvProj,
    // Tier-B: loop controllers (core layers, 4 slots x 3 projections)
    CtrlDown(CtlSlot),
    CtrlForget(CtlSlot),
    CtrlGain(CtlSlot),
    // Tier-B: MoE router (all layers)
    MlpRouter,
}

impl Target {
    pub fn is_tier_a(self) -> bool {
        matches!(
            self,
            Target::AttnWq
                | Target::AttnWk
                | Target::AttnWv
                | Target::AttnWr
                | Target::AttnWo
                | Target::AttnGate
                | Target::AttnSink
        )
    }

    pub fn is_tier_b(self) -> bool {
        !self.is_tier_a()
    }

    /// Expected `(out_features, in_features)` for `(layer, self)` under `cfg`.
    pub fn dims(self, cfg: &TextConfig, layer: usize) -> Result<(usize, usize), String> {
        if layer >= cfg.n_layers {
            return Err(format!("layer {layer} is out of range (model has {} layers)", cfg.n_layers));
        }
        let d = cfg.hidden;
        let (hq, hkv, hd) = cfg.attn_dims(layer);
        let kvd = hkv * hd;
        match self {
            Target::AttnWq => Ok((hq * hd, d)),
            Target::AttnWk => Ok((kvd, d)),
            Target::AttnWv => Ok((kvd, d)),
            Target::AttnWr => Ok((hq * cfg.d_rel, d)),
            Target::AttnWo => Ok((d, hq * hd)),
            Target::AttnGate => Ok((hq * hd, d)),
            Target::AttnSink => Ok((hq, d)),
            Target::AttnKConvProj | Target::AttnVConvProj => {
                if cfg.local[layer] {
                    return Err(format!(
                        "layer {layer} is a sliding-window layer and has no dynamic {}",
                        self.knob_proj_name()
                    ));
                }
                Ok((hkv * cfg.conv_k, d))
            }
            Target::CtrlDown(_) => {
                if !cfg.in_core(layer) {
                    return Err(format!(
                        "layer {layer} is outside the loop core ({}..{}) and has no controller {}",
                        cfg.core_start,
                        cfg.core_end,
                        self.knob_proj_name()
                    ));
                }
                Ok((cfg.gate_rank, 2 * d))
            }
            Target::CtrlForget(_) | Target::CtrlGain(_) => {
                if !cfg.in_core(layer) {
                    return Err(format!(
                        "layer {layer} is outside the loop core ({}..{}) and has no controller {}",
                        cfg.core_start,
                        cfg.core_end,
                        self.knob_proj_name()
                    ));
                }
                Ok((d, cfg.gate_rank))
            }
            Target::MlpRouter => Ok((cfg.n_experts, d)),
        }
    }

    /// Canonical suffix inside `knobs.safetensors` (`knob.<name>.layers.<L>.<proj>.{A,B}`).
    pub fn knob_proj_name(self) -> &'static str {
        match self {
            Target::AttnWq => "attn.wq_du",
            Target::AttnWk => "attn.wk_dv",
            Target::AttnWv => "attn.wv_dv",
            Target::AttnWr => "attn.wr_du",
            Target::AttnWo => "attn.wo_ud",
            Target::AttnGate => "attn.gate_attn",
            Target::AttnSink => "attn.attn_sink_proj",
            Target::AttnKConvProj => "attn.k_sconv.weight_proj",
            Target::AttnVConvProj => "attn.v_sconv.weight_proj",
            Target::CtrlDown(CtlSlot::Attn) => "controllers.attn.down_weight",
            Target::CtrlDown(CtlSlot::K) => "controllers.k.down_weight",
            Target::CtrlDown(CtlSlot::V) => "controllers.v.down_weight",
            Target::CtrlDown(CtlSlot::Mlp) => "controllers.mlp.down_weight",
            Target::CtrlForget(CtlSlot::Attn) => "controllers.attn.forget_weight",
            Target::CtrlForget(CtlSlot::K) => "controllers.k.forget_weight",
            Target::CtrlForget(CtlSlot::V) => "controllers.v.forget_weight",
            Target::CtrlForget(CtlSlot::Mlp) => "controllers.mlp.forget_weight",
            Target::CtrlGain(CtlSlot::Attn) => "controllers.attn.gain_weight",
            Target::CtrlGain(CtlSlot::K) => "controllers.k.gain_weight",
            Target::CtrlGain(CtlSlot::V) => "controllers.v.gain_weight",
            Target::CtrlGain(CtlSlot::Mlp) => "controllers.mlp.gain_weight",
            Target::MlpRouter => "mlp.gate",
        }
    }

    /// Native Inkling-2-Mini checkpoint tensor name (`model.llm.layers.{layer}.…`).
    pub fn native_tensor_name(self, layer: usize) -> String {
        let suffix = match self {
            Target::AttnWq => "attn.wq_du.weight",
            Target::AttnWk => "attn.wk_dv.weight",
            Target::AttnWv => "attn.wv_dv.weight",
            Target::AttnWr => "attn.wr_du.weight",
            Target::AttnWo => "attn.wo_ud.weight",
            Target::AttnGate => "attn.gate_attn.weight",
            Target::AttnSink => "attn.attn_sink_proj.weight",
            Target::AttnKConvProj => "attn.k_sconv.weight_proj",
            Target::AttnVConvProj => "attn.v_sconv.weight_proj",
            Target::CtrlDown(_) | Target::CtrlForget(_) | Target::CtrlGain(_) => self.knob_proj_name(),
            Target::MlpRouter => "mlp.gate.weight",
        };
        format!("model.llm.layers.{layer}.{suffix}")
    }

    /// Dialect B (native / vLLM) PEFT module prefix (without `.lora_A.weight` / `.lora_B.weight`).
    pub fn vllm_peft_module(self, layer: usize) -> String {
        format!("base_model.model.model.llm.layers.{layer}.{}", self.knob_proj_name())
    }

    /// Unambiguous module suffix path for `adapter_config.json`'s `target_modules` (Dialect B).
    pub fn vllm_target_module_leaf(self) -> &'static str {
        self.knob_proj_name()
    }

    /// Dialect A (Transformers / Unsloth) PEFT module prefix (without `.lora_A.weight` / `.lora_B.weight`).
    pub fn hf_peft_module(self, layer: usize) -> String {
        format!("base_model.model.model.language_model.layers.{layer}.{}", self.hf_target_module_leaf())
    }

    /// Unambiguous module suffix path for `adapter_config.json`'s `target_modules` (Dialect A).
    /// Avoids bare leaf names like `"down_proj"` or `"gate"` that could over-match MoE experts in HF PEFT.
    pub fn hf_target_module_leaf(self) -> &'static str {
        match self {
            Target::AttnWq => "self_attn.q_proj.linear",
            Target::AttnWk => "self_attn.k_proj.linear",
            Target::AttnWv => "self_attn.v_proj.linear",
            Target::AttnWr => "self_attn.relative_position_bias.linear",
            Target::AttnWo => "self_attn.o_proj.linear",
            Target::AttnGate => "self_attn.o_proj.gate_proj",
            Target::AttnSink => "self_attn.sink_proj",
            Target::AttnKConvProj => "self_attn.k_proj.sconv.weight_proj",
            Target::AttnVConvProj => "self_attn.v_proj.sconv.weight_proj",
            Target::CtrlDown(CtlSlot::Attn) => "q_message_gate.down_proj",
            Target::CtrlDown(CtlSlot::K) => "k_message_gate.down_proj",
            Target::CtrlDown(CtlSlot::V) => "v_message_gate.down_proj",
            Target::CtrlDown(CtlSlot::Mlp) => "mlp_message_gate.down_proj",
            Target::CtrlForget(CtlSlot::Attn) => "q_message_gate.forget_gate_proj",
            Target::CtrlForget(CtlSlot::K) => "k_message_gate.forget_gate_proj",
            Target::CtrlForget(CtlSlot::V) => "v_message_gate.forget_gate_proj",
            Target::CtrlForget(CtlSlot::Mlp) => "mlp_message_gate.forget_gate_proj",
            Target::CtrlGain(CtlSlot::Attn) => "q_message_gate.message_gate_proj",
            Target::CtrlGain(CtlSlot::K) => "k_message_gate.message_gate_proj",
            Target::CtrlGain(CtlSlot::V) => "v_message_gate.message_gate_proj",
            Target::CtrlGain(CtlSlot::Mlp) => "mlp_message_gate.message_gate_proj",
            Target::MlpRouter => "mlp.gate",
        }
    }

    /// `llama.cpp` GGUF base tensor name (`blk.{layer}.….weight`), to which `.lora_a` / `.lora_b` is appended.
    pub fn gguf_tensor_weight_name(self, layer: usize) -> String {
        let stem = match self {
            Target::AttnWq => "attn_q".to_string(),
            Target::AttnWk => "attn_k".to_string(),
            Target::AttnWv => "attn_v".to_string(),
            Target::AttnWr => "attn_rel".to_string(),
            Target::AttnWo => "attn_output".to_string(),
            Target::AttnGate => "attn_gate".to_string(),
            Target::AttnSink => "attn_sink_proj".to_string(),
            Target::AttnKConvProj => "attn_k_conv_proj".to_string(),
            Target::AttnVConvProj => "attn_v_conv_proj".to_string(),
            Target::CtrlDown(s) => format!("{}_down", s.gguf_prefix()),
            Target::CtrlForget(s) => format!("{}_forget", s.gguf_prefix()),
            Target::CtrlGain(s) => format!("{}_gain", s.gguf_prefix()),
            Target::MlpRouter => "ffn_gate_inp".to_string(),
        };
        format!("blk.{layer}.{stem}.weight")
    }
}

/// Which of the 3 wild PEFT key dialects a module path came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Dialect {
    /// Transformers / Unsloth: `...language_model.layers.{i}.self_attn.*` / `*_message_gate.*`
    A,
    /// Native / vLLM: `...llm.layers.{i}.attn.*` / `controllers.*`
    B,
    /// Tinker raw: `language_model.layers.{i}.attn.*`
    C,
}

impl fmt::Display for Dialect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dialect::A => f.write_str("A (transformers/unsloth)"),
            Dialect::B => f.write_str("B (native/vllm)"),
            Dialect::C => f.write_str("C (tinker)"),
        }
    }
}

/// Parse a layer-local projection suffix (after `layers.{i}.`) into `(Target, is_dialect_a_suffix)`.
fn resolve_layer_suffix(rest: &str, full_name: &str) -> Result<(Target, bool), String> {
    if rest.contains(".experts.") || rest.starts_with("mlp.experts") {
        return Err(format!(
            "expert LoRA key {full_name:?} is not supported: Inkling 2 Mini expert weights stay quantized NVFP4/MXFP8 (use Tier-A attention or Tier-B spine/controller/router LoRAs)"
        ));
    }
    // Dialect A attention & dynamic short-conv
    let da = match rest {
        "self_attn.q_proj.linear" => Some(Target::AttnWq),
        "self_attn.k_proj.linear" => Some(Target::AttnWk),
        "self_attn.v_proj.linear" => Some(Target::AttnWv),
        "self_attn.o_proj.linear" => Some(Target::AttnWo),
        "self_attn.o_proj.gate_proj" => Some(Target::AttnGate),
        "self_attn.relative_position_bias.linear" | "self_attn.r_proj" => Some(Target::AttnWr),
        "self_attn.sink_proj" => Some(Target::AttnSink),
        "self_attn.k_proj.sconv.weight_proj"
        | "self_attn.k_conv.weight_proj"
        | "self_attn.k_sconv.weight_proj" => Some(Target::AttnKConvProj),
        "self_attn.v_proj.sconv.weight_proj"
        | "self_attn.v_conv.weight_proj"
        | "self_attn.v_sconv.weight_proj" => Some(Target::AttnVConvProj),
        _ => None,
    };
    if let Some(t) = da {
        return Ok((t, true));
    }
    // Dialect A message gates: {q,k,v,mlp,attn}_message_gate.{down_proj,forget_gate_proj,message_gate_proj}
    if let Some((who_part, proj_part)) = rest.split_once("_message_gate.") {
        let slot = match who_part {
            "q" | "attn" => Some(CtlSlot::Attn),
            "k" => Some(CtlSlot::K),
            "v" => Some(CtlSlot::V),
            "mlp" | "ffn" => Some(CtlSlot::Mlp),
            _ => None,
        };
        if let Some(slot) = slot {
            let t = match proj_part {
                "down_proj" => Some(Target::CtrlDown(slot)),
                "forget_gate_proj" => Some(Target::CtrlForget(slot)),
                "message_gate_proj" => Some(Target::CtrlGain(slot)),
                _ => None,
            };
            if let Some(t) = t {
                return Ok((t, true));
            }
        }
    }
    // Dialect A transformers/llama.cpp tensor_mapping.py naming:
    // {q,k,v,mlp,ffn}_controller.{down_proj,forget_proj,gain_proj}
    if let Some((who_part, proj_part)) = rest.split_once("_controller.") {
        let slot = match who_part {
            "q" | "attn" => Some(CtlSlot::Attn),
            "k" => Some(CtlSlot::K),
            "v" => Some(CtlSlot::V),
            "mlp" | "ffn" => Some(CtlSlot::Mlp),
            _ => None,
        };
        if let Some(slot) = slot {
            let t = match proj_part {
                "down_proj" => Some(Target::CtrlDown(slot)),
                "forget_proj" => Some(Target::CtrlForget(slot)),
                "gain_proj" => Some(Target::CtrlGain(slot)),
                _ => None,
            };
            if let Some(t) = t {
                return Ok((t, true));
            }
        }
    }
    // Native (Dialect B / C) attention, dynamic conv, router (with or without trailing `.weight`)
    let stripped = rest.strip_suffix(".weight").unwrap_or(rest);
    let native = match stripped {
        "attn.wq_du" => Some(Target::AttnWq),
        "attn.wk_dv" => Some(Target::AttnWk),
        "attn.wv_dv" => Some(Target::AttnWv),
        "attn.wr_du" => Some(Target::AttnWr),
        "attn.wo_ud" => Some(Target::AttnWo),
        "attn.gate_attn" => Some(Target::AttnGate),
        "attn.attn_sink_proj" => Some(Target::AttnSink),
        "attn.k_sconv.weight_proj" => Some(Target::AttnKConvProj),
        "attn.v_sconv.weight_proj" => Some(Target::AttnVConvProj),
        "mlp.gate" => Some(Target::MlpRouter),
        _ => None,
    };
    if let Some(t) = native {
        return Ok((t, false));
    }
    // Native controllers: controllers.{attn,k,v,mlp}.{down_weight,forget_weight,gain_weight}
    if let Some(ctl_rest) = rest.strip_prefix("controllers.") {
        if let Some((who, part)) = ctl_rest.split_once('.') {
            let slot = match who {
                "attn" | "q" => Some(CtlSlot::Attn),
                "k" => Some(CtlSlot::K),
                "v" => Some(CtlSlot::V),
                "mlp" => Some(CtlSlot::Mlp),
                _ => None,
            };
            if let Some(slot) = slot {
                let t = match part {
                    "down_weight" => Some(Target::CtrlDown(slot)),
                    "forget_weight" => Some(Target::CtrlForget(slot)),
                    "gain_weight" => Some(Target::CtrlGain(slot)),
                    _ => None,
                };
                if let Some(t) = t {
                    return Ok((t, false));
                }
            }
        }
    }
    Err(format!("unsupported Inkling-2-Mini LoRA module suffix {rest:?} (from {full_name:?})"))
}

/// Resolve a PEFT module path (without `.lora_A.weight` / `.lora_B.weight`) into
/// `Ok(None)` for vision-tower keys (skipped cleanly) or `Ok(Some((layer, target, dialect)))`.
pub fn resolve_peft_module(peft_module: &str) -> Result<Option<(usize, Target, Dialect)>, String> {
    let mut s = peft_module;
    for pref in ["base_model.model.model.", "base_model.model.", "model."] {
        if let Some(rest) = s.strip_prefix(pref) {
            s = rest;
        }
    }
    if s.starts_with("vision_tower.") || s.starts_with("visual.") {
        return Ok(None);
    }
    let (is_lm_prefix, after_layers) = if let Some(r) = s.strip_prefix("language_model.layers.") {
        (true, r)
    } else if let Some(r) = s.strip_prefix("llm.layers.") {
        (false, r)
    } else if let Some(r) = s.strip_prefix("layers.") {
        (true, r)
    } else {
        return Err(format!("unrecognized PEFT module path: {peft_module:?}"));
    };
    let (layer_str, rest) = after_layers
        .split_once('.')
        .ok_or_else(|| format!("malformed PEFT layer path: {peft_module:?}"))?;
    let layer: usize = layer_str
        .parse()
        .map_err(|_| format!("bad layer index {layer_str:?} in {peft_module:?}"))?;
    let (target, is_da_suffix) = resolve_layer_suffix(rest, peft_module)?;
    let dialect = if !is_lm_prefix {
        Dialect::B
    } else if is_da_suffix || rest == "mlp.gate" {
        Dialect::A
    } else {
        Dialect::C
    };
    Ok(Some((layer, target, dialect)))
}

/// Resolve a knob tensor key `knob.<name>.layers.<L>.<proj>.{A|B}`.
/// Returns `(knob_name, layer, target, is_a)`.
pub fn parse_knob_key(key: &str) -> Result<(String, usize, Target, bool), String> {
    let rest = key
        .strip_prefix("knob.")
        .ok_or_else(|| format!("invalid knob tensor key {key:?}: expected prefix \"knob.\""))?;
    let (knob_name, after_name) = rest
        .split_once(".layers.")
        .ok_or_else(|| format!("invalid knob tensor key {key:?}: expected \".layers.<L>.\""))?;
    if knob_name.is_empty() || knob_name.contains('.') {
        return Err(format!("invalid knob name {knob_name:?} in {key:?}"));
    }
    let (layer_str, proj_side) = after_name
        .split_once('.')
        .ok_or_else(|| format!("invalid knob tensor key {key:?}: missing projection"))?;
    let layer: usize = layer_str
        .parse()
        .map_err(|_| format!("bad layer index {layer_str:?} in {key:?}"))?;
    let (proj, is_a) = if let Some(p) = proj_side.strip_suffix(".A") {
        (p, true)
    } else if let Some(p) = proj_side.strip_suffix(".B") {
        (p, false)
    } else {
        return Err(format!("invalid knob tensor key {key:?}: expected suffix .A or .B"));
    };
    let (target, _) = resolve_layer_suffix(proj, key)?;
    Ok((knob_name.to_string(), layer, target, is_a))
}

/// Low-rank matrix storage preserving source dtype (`BF16` or `F32`).
#[derive(Clone, Debug)]
pub enum FactorData {
    Bf16(Vec<u16>),
    F32(Vec<f32>),
}

impl FactorData {
    pub fn dtype(&self) -> Dtype {
        match self {
            FactorData::Bf16(_) => Dtype::BF16,
            FactorData::F32(_) => Dtype::F32,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            FactorData::Bf16(v) => v.len(),
            FactorData::F32(v) => v.len(),
        }
    }

    pub fn nbytes(&self) -> usize {
        match self {
            FactorData::Bf16(v) => v.len() * 2,
            FactorData::F32(v) => v.len() * 4,
        }
    }

    pub fn get_f32(&self, i: usize) -> f32 {
        match self {
            FactorData::Bf16(v) => bf16_to_f32(v[i]),
            FactorData::F32(v) => v[i],
        }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        match self {
            FactorData::Bf16(v) => v.iter().map(|&b| bf16_to_f32(b)).collect(),
            FactorData::F32(v) => v.clone(),
        }
    }

    pub fn from_st(st: &SafeTensors, name: &str) -> Result<(FactorData, Vec<usize>), String> {
        let info = st.header.get(name).ok_or_else(|| format!("tensor {name:?} missing"))?;
        let bytes = st.bytes(info);
        let shape: Vec<usize> = info.shape.iter().map(|&d| d as usize).collect();
        let data = match info.dtype {
            Dtype::BF16 => {
                FactorData::Bf16(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
            }
            Dtype::F32 => {
                FactorData::F32(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
            }
            dt => return Err(format!("tensor {name:?}: unsupported dtype {dt} (expected BF16 or F32)")),
        };
        Ok((data, shape))
    }

    /// Raw little-endian bytes for Metal buffer upload.
    pub fn as_le_bytes(&self) -> Vec<u8> {
        match self {
            FactorData::Bf16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            FactorData::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }
}

/// One low-rank update pair `(A, B)`: `A` is `[rank, in_dim]`, `B` is `[out_dim, rank]`.
/// Applied as `y += scale * (B @ (A @ x))`.
#[derive(Clone, Debug)]
pub struct LoraPair {
    pub a: FactorData,
    pub b: FactorData,
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    /// Intrinsic scale for base PEFT (`(alpha / r_eff) * character.scale`) or `1.0` for knobs.
    pub base_scale: f32,
    /// Unscaled PEFT factor (`alpha / r_eff`, independent of `character.scale`) or `1.0` for knobs.
    /// Preserved so `--format inkpot` export never zeroes `B` when `character.scale == 0.0`.
    pub peft_scale: f32,
}

impl LoraPair {
    pub fn validate_and_new(
        name_ctx: &str,
        a: FactorData,
        a_shape: &[usize],
        b: FactorData,
        b_shape: &[usize],
        expected_out: usize,
        expected_in: usize,
        base_scale: f32,
        peft_scale: f32,
    ) -> Result<LoraPair, String> {
        if a_shape.len() != 2 || b_shape.len() != 2 {
            return Err(format!("{name_ctx}: expected 2D A and B tensors, got A={a_shape:?} B={b_shape:?}"));
        }
        let (r_a, in_a) = (a_shape[0], a_shape[1]);
        let (out_b, r_b) = (b_shape[0], b_shape[1]);
        if r_a == 0 || r_a != r_b {
            return Err(format!("{name_ctx}: rank mismatch A={a_shape:?} vs B={b_shape:?}"));
        }
        if in_a != expected_in || out_b != expected_out {
            return Err(format!(
                "{name_ctx}: shape mismatch A={a_shape:?}, B={b_shape:?}, expected [{expected_out}, {expected_in}]"
            ));
        }
        if !base_scale.is_finite() || !peft_scale.is_finite() {
            return Err(format!("{name_ctx}: non-finite scale base={base_scale} peft={peft_scale}"));
        }
        Ok(LoraPair { a, b, rank: r_a, in_dim: in_a, out_dim: out_b, base_scale, peft_scale })
    }

    pub fn nbytes(&self) -> usize {
        self.a.nbytes() + self.b.nbytes()
    }
}

/// Optional `character.json` metadata.
#[derive(Clone, Debug)]
pub struct CharacterManifest {
    pub id: String,
    pub name: String,
    pub description: String,
    pub target_trunk: Option<String>,
    pub system_prompt: Option<String>,
    pub scale: f32,
    pub default_knobs: BTreeMap<String, f32>,
}

impl CharacterManifest {
    pub fn default_for(path: &Path) -> CharacterManifest {
        // Use file_name for directories so versioned names like `maren.v2` keep their full id
        // (only strip `.safetensors` for standalone knob files).
        let raw = if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            path.file_stem()
        } else {
            path.file_name()
        };
        let id = raw
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("character")
            .to_string();
        CharacterManifest {
            id: id.clone(),
            name: id,
            description: String::new(),
            target_trunk: None,
            system_prompt: None,
            scale: 1.0,
            default_knobs: BTreeMap::new(),
        }
    }

    pub fn from_json(text: &str, fallback_id: &str) -> Result<CharacterManifest, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("character.json: {e}"))?;
        let obj = v.as_object().ok_or("character.json: root must be a JSON object")?;
        let id = match obj.get("id") {
            Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
            Some(Value::Null) | None => fallback_id.to_string(),
            Some(_) => return Err("character.json: id must be a non-empty string".into()),
        };
        let name = match obj.get("name") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) | None => id.clone(),
            Some(_) => return Err("character.json: name must be a string".into()),
        };
        let description = match obj.get("description") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) | None => String::new(),
            Some(_) => return Err("character.json: description must be a string".into()),
        };
        let target_trunk = match obj.get("target_trunk") {
            Some(Value::String(s)) if !s.trim().is_empty() => {
                let norm = s.trim().to_ascii_lowercase();
                Some(match norm.as_str() {
                    "instruct" | "mini" => "instruct".to_string(),
                    "base" => "base".to_string(),
                    _ => s.trim().to_string(),
                })
            }
            Some(Value::Null) | None => None,
            Some(_) => return Err("character.json: target_trunk must be a string or null".into()),
        };
        let system_prompt = match obj.get("system_prompt") {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Null) | None => None,
            Some(_) => return Err("character.json: system_prompt must be a string or null".into()),
        };
        let scale = match obj.get("scale") {
            Some(x) if !x.is_null() => {
                let f = x.as_f64().ok_or("character.json: scale must be a number")? as f32;
                if !f.is_finite() {
                    return Err("character.json: scale must be finite".into());
                }
                f
            }
            _ => 1.0,
        };
        let mut default_knobs = BTreeMap::new();
        if let Some(dk) = obj.get("default_knobs").filter(|x| !x.is_null()) {
            let map = dk.as_object().ok_or("character.json: default_knobs must be an object")?;
            for (k, val) in map {
                let f = val.as_f64().ok_or_else(|| format!("character.json: default_knobs.{k} must be a number"))? as f32;
                if !f.is_finite() {
                    return Err(format!("character.json: default_knobs.{k} must be finite"));
                }
                default_knobs.insert(k.clone(), f);
            }
        }
        Ok(CharacterManifest { id, name, description, target_trunk, system_prompt, scale, default_knobs })
    }

    pub fn to_json_value(&self) -> Value {
        let mut out = json!({
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "system_prompt": self.system_prompt,
            "scale": round4(self.scale),
            "default_knobs": rounded_knobs_json(&self.default_knobs),
        });
        if let Some(ref trunk) = self.target_trunk {
            out["target_trunk"] = json!(trunk);
        }
        out
    }
}

/// Round an `f32` to 4 decimal places as `f64` for clean JSON serialization (no `0.6000000238418579` noise).
pub fn round4(v: f32) -> f64 {
    (v as f64 * 10_000.0).round() / 10_000.0
}

/// Serialize a knob map with 4-decimal rounding so JSON floats stay clean and deterministic.
pub fn rounded_knobs_json(knobs: &BTreeMap<String, f32>) -> Value {
    let m: serde_json::Map<String, Value> = knobs
        .iter()
        .map(|(k, &v)| (k.clone(), json!(round4(v))))
        .collect();
    Value::Object(m)
}

/// Summary of the loaded PEFT adapter (if present).
#[derive(Clone, Debug)]
pub struct PeftMeta {
    pub r: Option<usize>,
    pub lora_alpha: Option<f32>,
    pub use_rslora: bool,
    pub base_model: Option<String>,
    pub n_mapped: usize,
    pub skipped_vision: usize,
    pub dialects: BTreeMap<Dialect, usize>,
}

/// A loaded character cartridge (base PEFT LoRA + live knobs + manifest).
#[derive(Clone, Debug)]
pub struct Cartridge {
    pub manifest: CharacterManifest,
    pub source_path: PathBuf,
    pub peft_meta: Option<PeftMeta>,
    /// Base PEFT LoRA terms keyed by `(layer, target)`.
    pub base_terms: BTreeMap<(usize, Target), Vec<LoraPair>>,
    /// Live knobs: `knob_name -> (layer, target) -> LoraPair`.
    pub knobs: BTreeMap<String, BTreeMap<(usize, Target), LoraPair>>,
    /// Optional metadata from `knobs.safetensors` header.
    pub knobs_metadata: Vec<(String, String)>,
    pub has_tier_b: bool,
    pub n_layers: usize,
}

/// Match a PEFT `rank_pattern` / `alpha_pattern` list against a module name.
/// Follows HF PEFT's `get_pattern_key` semantics: checks keys in exact JSON insertion order,
/// returning the first key matching `(.*\.)?(<key>)$` via plain suffix/dot-boundary matching
/// (no untrusted regex compilation or backtracking).
fn match_peft_pattern(patterns: &[(String, f64)], full_mod: &str) -> Option<f64> {
    for (pat, v) in patterns {
        if pat.is_empty() {
            continue;
        }
        if full_mod == pat
            || (full_mod.len() > pat.len()
                && full_mod.ends_with(pat.as_str())
                && full_mod.as_bytes()[full_mod.len() - pat.len() - 1] == b'.')
        {
            return Some(*v);
        }
    }
    None
}

impl Cartridge {
    /// Load a cartridge from a directory, a `.json` manifest file, or a standalone `knobs.safetensors` file.
    pub fn load(path: &Path, cfg: &TextConfig) -> Result<Cartridge, String> {
        let meta = std::fs::metadata(path).map_err(|e| format!("--cartridge {}: {e}", path.display()))?;
        let (dir, manifest_path, standalone_knobs) = if meta.is_dir() {
            let mp = path.join("character.json");
            (path.to_path_buf(), mp.is_file().then_some(mp), None)
        } else if path.extension().and_then(|e| e.to_str()) == Some("json") {
            let parent = path.parent().unwrap_or(Path::new(".")).to_path_buf();
            (parent, Some(path.to_path_buf()), None)
        } else if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            let parent = path.parent().unwrap_or(Path::new(".")).to_path_buf();
            (parent, None, Some(path.to_path_buf()))
        } else {
            return Err(format!(
                "--cartridge {}: expected a directory, character.json, or knobs.safetensors",
                path.display()
            ));
        };

        let fallback = CharacterManifest::default_for(if standalone_knobs.is_some() { path } else { &dir });
        let manifest = match &manifest_path {
            Some(mp) => {
                let txt = std::fs::read_to_string(mp).map_err(|e| format!("{}: {e}", mp.display()))?;
                CharacterManifest::from_json(&txt, &fallback.id)?
            }
            None => fallback,
        };

        let mut base_terms: BTreeMap<(usize, Target), Vec<LoraPair>> = BTreeMap::new();
        let mut peft_meta = None;
        let mut has_tier_b = false;

        let adapter_st_path = dir.join("adapter_model.safetensors");
        let adapter_cfg_path = dir.join("adapter_config.json");
        if standalone_knobs.is_none() && (adapter_st_path.is_file() || adapter_cfg_path.is_file()) {
            if !adapter_st_path.is_file() {
                return Err(format!("{}: adapter_config.json found without adapter_model.safetensors", dir.display()));
            }
            let (cfg_r, cfg_alpha, use_rslora, base_model, rank_pattern, alpha_pattern, has_cfg) = if adapter_cfg_path.is_file() {
                let txt = std::fs::read_to_string(&adapter_cfg_path)
                    .map_err(|e| format!("{}: {e}", adapter_cfg_path.display()))?;
                let v = J::parse(&txt)
                    .map_err(|e| format!("{}: {e}", adapter_cfg_path.display()))?;
                let r = v.get("r").and_then(J::as_i64).and_then(|x| usize::try_from(x).ok());
                // HF PEFT LoraConfig default for missing lora_alpha is 8.0.
                let alpha = match v.get("lora_alpha") {
                    Some(x) if !x.is_null() => Some(
                        x.as_f64()
                            .ok_or_else(|| format!("{}: lora_alpha must be a number", adapter_cfg_path.display()))?
                            as f32,
                    ),
                    _ => Some(8.0f32),
                };
                let use_rslora = v.get("use_rslora").and_then(J::as_bool).unwrap_or(false);
                let base_model = v.get("base_model_name_or_path").and_then(J::as_str).map(str::to_string);
                let parse_pat = |k: &str| -> Result<Vec<(String, f64)>, String> {
                    let mut m = Vec::new();
                    if let Some(o) = v.get(k).and_then(J::as_obj) {
                        for (pk, pv) in o {
                            let num = pv.as_f64().ok_or_else(|| format!("{}: {k}.{pk} must be a number", adapter_cfg_path.display()))?;
                            m.push((pk.clone(), num));
                        }
                    }
                    Ok(m)
                };
                // Prefer standard HF PEFT `rank_pattern`; accept legacy `r_pattern` as fallback alias.
                let rp = if v.get("rank_pattern").is_some_and(|x| !x.is_null()) {
                    parse_pat("rank_pattern")?
                } else {
                    parse_pat("r_pattern")?
                };
                (r, alpha, use_rslora, base_model, rp, parse_pat("alpha_pattern")?, true)
            } else {
                (None, None, false, None, Vec::new(), Vec::new(), false)
            };

            let st = SafeTensors::open(&adapter_st_path).map_err(|e| format!("{}: {e}", adapter_st_path.display()))?;
            let mut raw_pairs: BTreeMap<String, (Option<String>, Option<String>)> = BTreeMap::new();
            for t in &st.header.tensors {
                if let Some(mod_path) = t.name.strip_suffix(".lora_A.weight") {
                    raw_pairs.entry(mod_path.to_string()).or_default().0 = Some(t.name.clone());
                } else if let Some(mod_path) = t.name.strip_suffix(".lora_B.weight") {
                    raw_pairs.entry(mod_path.to_string()).or_default().1 = Some(t.name.clone());
                } else if t.name.contains("vision_tower.") || t.name.contains("visual.") {
                    continue;
                } else {
                    return Err(format!(
                        "{}: unexpected tensor {:?} (expected *.lora_A.weight / *.lora_B.weight)",
                        adapter_st_path.display(),
                        t.name
                    ));
                }
            }

            let mut skipped_vision = 0usize;
            let mut dialects: BTreeMap<Dialect, usize> = BTreeMap::new();
            let mut n_mapped = 0usize;
            let mut seen_targets: HashMap<(usize, Target), String> = HashMap::new();
            for (mod_path, (ka, kb)) in raw_pairs {
                let resolved = resolve_peft_module(&mod_path)?;
                let Some((layer, target, dialect)) = resolved else {
                    skipped_vision += 1;
                    continue;
                };
                if let Some(prev) = seen_targets.insert((layer, target), mod_path.clone()) {
                    return Err(format!(
                        "{}: duplicate PEFT target for layer {layer} {} ({prev:?} and {mod_path:?})",
                        adapter_st_path.display(),
                        target.knob_proj_name()
                    ));
                }
                let (ka, kb) = match (ka, kb) {
                    (Some(a), Some(b)) => (a, b),
                    _ => return Err(format!("{}: incomplete lora_A/lora_B pair for {mod_path:?}", adapter_st_path.display())),
                };
                let (expected_out, expected_in) = target.dims(cfg, layer)?;
                let (a_data, a_shape) = FactorData::from_st(&st, &ka)?;
                let (b_data, b_shape) = FactorData::from_st(&st, &kb)?;
                let inferred_r = *a_shape.first().unwrap_or(&0);
                let pat_r = match_peft_pattern(&rank_pattern, &mod_path).map(|x| x as usize);
                let r_eff = pat_r.or(cfg_r).unwrap_or(inferred_r);
                if inferred_r != r_eff {
                    // If `r` in config differs from actual tensor rank (e.g. truncated/heterogeneous without rank_pattern),
                    // use the tensor's own rank if rank_pattern wasn't explicitly violated.
                    if pat_r.is_some() {
                        return Err(format!("{mod_path}: rank_pattern specifies r={r_eff} but lora_A has shape {a_shape:?}"));
                    }
                }
                let r_for_scale = inferred_r;
                let alpha_eff = match_peft_pattern(&alpha_pattern, &mod_path)
                    .map(|x| x as f32)
                    .or(cfg_alpha)
                    .unwrap_or(if has_cfg { 8.0 } else { r_for_scale as f32 });
                let denom = if use_rslora { (r_for_scale as f32).sqrt() } else { r_for_scale as f32 };
                let peft_scale = alpha_eff / denom;
                let scale_proj = peft_scale * manifest.scale;
                let pair = LoraPair::validate_and_new(
                    &mod_path,
                    a_data,
                    &a_shape,
                    b_data,
                    &b_shape,
                    expected_out,
                    expected_in,
                    scale_proj,
                    peft_scale,
                )?;
                if target.is_tier_b() {
                    has_tier_b = true;
                }
                base_terms.entry((layer, target)).or_default().push(pair);
                *dialects.entry(dialect).or_default() += 1;
                n_mapped += 1;
            }
            peft_meta = Some(PeftMeta {
                r: cfg_r,
                lora_alpha: cfg_alpha,
                use_rslora,
                base_model,
                n_mapped,
                skipped_vision,
                dialects,
            });
        }

        let knobs_path = standalone_knobs.or_else(|| {
            let p = dir.join("knobs.safetensors");
            p.is_file().then_some(p)
        });
        let mut knobs: BTreeMap<String, BTreeMap<(usize, Target), LoraPair>> = BTreeMap::new();
        let mut knobs_metadata = Vec::new();
        if let Some(kp) = &knobs_path {
            let st = SafeTensors::open(kp).map_err(|e| format!("{}: {e}", kp.display()))?;
            knobs_metadata = st.header.metadata.clone();
            let mut raw: BTreeMap<(String, usize, Target), (Option<String>, Option<String>)> = BTreeMap::new();
            for t in &st.header.tensors {
                let (kname, layer, target, is_a) = parse_knob_key(&t.name)?;
                let entry = raw.entry((kname.clone(), layer, target)).or_default();
                if is_a {
                    if let Some(prev) = &entry.0 {
                        return Err(format!(
                            "{}: duplicate knob A tensor for knob {kname:?} layer {layer} {} ({prev:?} and {:?})",
                            kp.display(),
                            target.knob_proj_name(),
                            t.name
                        ));
                    }
                    entry.0 = Some(t.name.clone());
                } else {
                    if let Some(prev) = &entry.1 {
                        return Err(format!(
                            "{}: duplicate knob B tensor for knob {kname:?} layer {layer} {} ({prev:?} and {:?})",
                            kp.display(),
                            target.knob_proj_name(),
                            t.name
                        ));
                    }
                    entry.1 = Some(t.name.clone());
                }
            }
            for ((kname, layer, target), (ka, kb)) in raw {
                let (ka, kb) = match (ka, kb) {
                    (Some(a), Some(b)) => (a, b),
                    _ => {
                        return Err(format!(
                            "{}: incomplete A/B pair for knob {kname:?} layer {layer} {}",
                            kp.display(),
                            target.knob_proj_name()
                        ));
                    }
                };
                let (expected_out, expected_in) = target.dims(cfg, layer)?;
                let (a_data, a_shape) = FactorData::from_st(&st, &ka)?;
                let (b_data, b_shape) = FactorData::from_st(&st, &kb)?;
                let ctx = format!("knob.{kname}.layers.{layer}.{}", target.knob_proj_name());
                let pair = LoraPair::validate_and_new(
                    &ctx,
                    a_data,
                    &a_shape,
                    b_data,
                    &b_shape,
                    expected_out,
                    expected_in,
                    1.0,
                    1.0,
                )?;
                if target.is_tier_b() {
                    has_tier_b = true;
                }
                knobs.entry(kname).or_default().insert((layer, target), pair);
            }
        }

        // Validate default_knobs names against available knobs.
        for dk in manifest.default_knobs.keys() {
            if !knobs.contains_key(dk) {
                let avail: Vec<&str> = knobs.keys().map(String::as_str).collect();
                return Err(format!(
                    "{}: character.json default_knobs references unknown knob {:?} (available: {:?})",
                    path.display(),
                    dk,
                    avail
                ));
            }
        }

        if peft_meta.is_none() && knobs.is_empty() && manifest_path.is_none() {
            return Err(format!(
                "--cartridge {}: directory contains none of character.json, adapter_model.safetensors, or knobs.safetensors",
                path.display()
            ));
        }

        Ok(Cartridge {
            manifest,
            source_path: path.to_path_buf(),
            peft_meta,
            base_terms,
            knobs,
            knobs_metadata,
            has_tier_b,
            n_layers: cfg.n_layers,
        })
    }

    pub fn available_knobs(&self) -> Vec<String> {
        self.knobs.keys().cloned().collect()
    }

    /// Total parameter bytes of all loaded low-rank matrices (base PEFT + knobs).
    pub fn param_bytes(&self) -> usize {
        let base: usize = self.base_terms.values().flat_map(|v| v.iter()).map(LoraPair::nbytes).sum();
        let kn: usize = self.knobs.values().flat_map(|m| m.values()).map(LoraPair::nbytes).sum();
        base + kn
    }

    /// Resolve `default_knobs` overlaid with `overrides`, validating every override name and float value.
    pub fn resolve_knobs(&self, overrides: &BTreeMap<String, f32>) -> Result<BTreeMap<String, f32>, String> {
        let mut eff = self.manifest.default_knobs.clone();
        for (k, &v) in overrides {
            if !v.is_finite() || v.abs() > MAX_KNOB_MAGNITUDE {
                return Err(format!(
                    "knob {k:?} must be a finite number in [-{MAX_KNOB_MAGNITUDE}, {MAX_KNOB_MAGNITUDE}], got {v}"
                ));
            }
            if !self.knobs.contains_key(k) {
                let avail: Vec<&str> = self.knobs.keys().map(String::as_str).collect();
                return Err(format!(
                    "unknown knob {k:?} for character {:?} (available knobs: {avail:?})",
                    self.manifest.id
                ));
            }
            eff.insert(k.clone(), v);
        }
        Ok(eff)
    }

    /// Build a fast, layer-indexed view of all active (non-zero effective scale) low-rank terms.
    pub fn activate(&self, overrides: &BTreeMap<String, f32>) -> Result<ActiveAdapter<'_>, String> {
        let effective_knobs = self.resolve_knobs(overrides)?;
        let mut layers: Vec<LayerAdapter<'_>> = (0..self.n_layers).map(|_| LayerAdapter::default()).collect();
        let mut total_terms = 0usize;
        let mut has_active_base = false;

        for (&(layer, target), pairs) in &self.base_terms {
            for p in pairs {
                if p.base_scale != 0.0 {
                    layers[layer].push(target, ActiveTerm { pair: p, scale: p.base_scale });
                    total_terms += 1;
                    has_active_base = true;
                }
            }
        }

        let mut active_knobs: BTreeMap<String, f32> = BTreeMap::new();
        for (kname, &mult) in &effective_knobs {
            if mult == 0.0 {
                continue;
            }
            if let Some(map) = self.knobs.get(kname) {
                for (&(layer, target), p) in map {
                    let eff = effective_knob_multiplier(kname, target, mult) * p.base_scale;
                    if eff != 0.0 {
                        layers[layer].push(target, ActiveTerm { pair: p, scale: eff });
                        total_terms += 1;
                    }
                }
                active_knobs.insert(kname.clone(), mult);
            }
        }

        let (variant_key, variant_id) = if total_terms == 0 {
            (0, VariantId::base())
        } else {
            let vid = VariantId::from_active(
                &self.manifest.id,
                has_active_base.then_some(self.manifest.scale),
                &active_knobs,
            );
            let vk = compute_variant_key(
                &self.manifest.id,
                has_active_base.then_some(self.manifest.scale),
                &active_knobs,
            );
            (vk, vid)
        };

        Ok(ActiveAdapter {
            character_id: self.manifest.id.clone(),
            variant_key,
            variant_id,
            effective_knobs,
            layers,
            total_terms,
        })
    }

    pub fn summary_json(&self) -> Value {
        json!({
            "id": self.manifest.id,
            "name": self.manifest.name,
            "description": self.manifest.description,
            "scale": round4(self.manifest.scale),
            "has_system_prompt": self.manifest.system_prompt.is_some(),
            "has_peft": self.peft_meta.is_some(),
            "peft_tensors": self.base_terms.len(),
            "skipped_vision": self.peft_meta.as_ref().map_or(0, |m| m.skipped_vision),
            "default_knobs": rounded_knobs_json(&self.manifest.default_knobs),
            "available_knobs": self.available_knobs(),
            "has_tier_b": self.has_tier_b,
            "param_bytes": self.param_bytes(),
        })
    }
}

/// Full canonical identity of an active weight variant, checked alongside `variant_key: u64`
/// so hash collisions can never cross-group B-row decode streams or cross-reuse KV/checkpoints.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct VariantId {
    pub character_id: Option<String>,
    pub base_scale_bits: u32,
    pub active_knobs: Vec<(String, u32)>,
}

impl VariantId {
    pub fn base() -> VariantId {
        VariantId { character_id: None, base_scale_bits: 0, active_knobs: Vec::new() }
    }

    pub fn from_active(
        character_id: &str,
        active_base_scale: Option<f32>,
        nonzero_knobs: &BTreeMap<String, f32>,
    ) -> VariantId {
        let base_scale_bits = match active_base_scale {
            Some(s) if s != 0.0 => s.to_bits(),
            _ => 0,
        };
        let active_knobs: Vec<(String, u32)> = nonzero_knobs
            .iter()
            .filter(|(_, v)| **v != 0.0)
            .map(|(k, v)| (k.clone(), v.to_bits()))
            .collect();
        if base_scale_bits == 0 && active_knobs.is_empty() {
            return VariantId::base();
        }
        VariantId {
            character_id: Some(character_id.to_string()),
            base_scale_bits,
            active_knobs,
        }
    }
}

/// Deterministic 64-bit hash of the active weight variant for KV cache / slot isolation.
/// Returns `0` ONLY for the unmodified base model (or an adapter with zero active terms).
pub fn compute_variant_key(
    character_id: &str,
    active_base_scale: Option<f32>,
    nonzero_knobs: &BTreeMap<String, f32>,
) -> u64 {
    if active_base_scale.is_none() && nonzero_knobs.is_empty() {
        return 0;
    }
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    };
    mix(character_id.as_bytes());
    if let Some(s) = active_base_scale {
        let norm = if s == 0.0 { 0.0f32 } else { s };
        mix(&norm.to_bits().to_le_bytes());
    }
    for (k, &v) in nonzero_knobs {
        if v == 0.0 {
            continue;
        }
        mix(k.as_bytes());
        mix(&v.to_bits().to_le_bytes());
    }
    if h == 0 { 1 } else { h }
}

/// One active low-rank term to apply at runtime: `y += scale * B @ (A @ x)`.
#[derive(Clone, Copy, Debug)]
pub struct ActiveTerm<'a> {
    pub pair: &'a LoraPair,
    pub scale: f32,
}

/// Active low-rank terms grouped by target for one layer (empty vecs = zero overhead).
#[derive(Clone, Debug, Default)]
pub struct LayerAdapter<'a> {
    pub wq: Vec<ActiveTerm<'a>>,
    pub wk: Vec<ActiveTerm<'a>>,
    pub wv: Vec<ActiveTerm<'a>>,
    pub wr: Vec<ActiveTerm<'a>>,
    pub wo: Vec<ActiveTerm<'a>>,
    pub wgate: Vec<ActiveTerm<'a>>,
    pub wsink: Vec<ActiveTerm<'a>>,
    pub k_conv_proj: Vec<ActiveTerm<'a>>,
    pub v_conv_proj: Vec<ActiveTerm<'a>>,
    pub ctl_down: [Vec<ActiveTerm<'a>>; 4],
    pub ctl_forget: [Vec<ActiveTerm<'a>>; 4],
    pub ctl_gain: [Vec<ActiveTerm<'a>>; 4],
    pub router: Vec<ActiveTerm<'a>>,
}

impl<'a> LayerAdapter<'a> {
    pub fn push(&mut self, target: Target, term: ActiveTerm<'a>) {
        match target {
            Target::AttnWq => self.wq.push(term),
            Target::AttnWk => self.wk.push(term),
            Target::AttnWv => self.wv.push(term),
            Target::AttnWr => self.wr.push(term),
            Target::AttnWo => self.wo.push(term),
            Target::AttnGate => self.wgate.push(term),
            Target::AttnSink => self.wsink.push(term),
            Target::AttnKConvProj => self.k_conv_proj.push(term),
            Target::AttnVConvProj => self.v_conv_proj.push(term),
            Target::CtrlDown(s) => self.ctl_down[s.index()].push(term),
            Target::CtrlForget(s) => self.ctl_forget[s.index()].push(term),
            Target::CtrlGain(s) => self.ctl_gain[s.index()].push(term),
            Target::MlpRouter => self.router.push(term),
        }
    }

    pub fn terms(&self, target: Target) -> &[ActiveTerm<'a>] {
        match target {
            Target::AttnWq => &self.wq,
            Target::AttnWk => &self.wk,
            Target::AttnWv => &self.wv,
            Target::AttnWr => &self.wr,
            Target::AttnWo => &self.wo,
            Target::AttnGate => &self.wgate,
            Target::AttnSink => &self.wsink,
            Target::AttnKConvProj => &self.k_conv_proj,
            Target::AttnVConvProj => &self.v_conv_proj,
            Target::CtrlDown(s) => &self.ctl_down[s.index()],
            Target::CtrlForget(s) => &self.ctl_forget[s.index()],
            Target::CtrlGain(s) => &self.ctl_gain[s.index()],
            Target::MlpRouter => &self.router,
        }
    }
}

/// Layer-indexed active low-rank plan for one forward pass / request.
#[derive(Clone, Debug)]
pub struct ActiveAdapter<'a> {
    pub character_id: String,
    pub variant_key: u64,
    pub variant_id: VariantId,
    pub effective_knobs: BTreeMap<String, f32>,
    pub layers: Vec<LayerAdapter<'a>>,
    pub total_terms: usize,
}

impl<'a> ActiveAdapter<'a> {
    pub fn is_empty(&self) -> bool {
        self.total_terms == 0
    }

    #[inline]
    pub fn terms(&self, layer: usize, target: Target) -> &[ActiveTerm<'a>] {
        if self.total_terms == 0 {
            &[]
        } else {
            self.layers[layer].terms(target)
        }
    }
}

/// CPU helper: apply `y += sum_j scale_j * (B_j @ (A_j @ x))` in f32 over `t` rows.
/// `x` has shape `[t, in_dim]`, `y` has shape `[t, out_dim]`.
/// Does nothing when `terms` is empty.
#[inline]
pub fn apply_cpu(terms: &[ActiveTerm<'_>], x: &[f32], y: &mut [f32], t: usize) {
    if terms.is_empty() {
        return;
    }
    for term in terms {
        let s = term.scale;
        if s == 0.0 {
            continue;
        }
        let p = term.pair;
        let (r, k, n) = (p.rank, p.in_dim, p.out_dim);
        debug_assert_eq!(x.len(), t * k);
        debug_assert_eq!(y.len(), t * n);
        let mut tmp = vec![0f32; r];
        for row in 0..t {
            let xr = &x[row * k..(row + 1) * k];
            let yr = &mut y[row * n..(row + 1) * n];
            // tmp = A @ x_row  ([r, k] @ [k])
            match &p.a {
                FactorData::Bf16(ab) => {
                    for j in 0..r {
                        let arow = &ab[j * k..(j + 1) * k];
                        let mut acc = 0f32;
                        for c in 0..k {
                            acc += bf16_to_f32(arow[c]) * xr[c];
                        }
                        tmp[j] = acc;
                    }
                }
                FactorData::F32(af) => {
                    for j in 0..r {
                        let arow = &af[j * k..(j + 1) * k];
                        let mut acc = 0f32;
                        for c in 0..k {
                            acc += arow[c] * xr[c];
                        }
                        tmp[j] = acc;
                    }
                }
            }
            // y_row += s * (B @ tmp)  ([n, r] @ [r])
            match &p.b {
                FactorData::Bf16(bb) => {
                    for i in 0..n {
                        let brow = &bb[i * r..(i + 1) * r];
                        let mut acc = 0f32;
                        for j in 0..r {
                            acc += bf16_to_f32(brow[j]) * tmp[j];
                        }
                        yr[i] += s * acc;
                    }
                }
                FactorData::F32(bf) => {
                    for i in 0..n {
                        let brow = &bf[i * r..(i + 1) * r];
                        let mut acc = 0f32;
                        for j in 0..r {
                            acc += brow[j] * tmp[j];
                        }
                        yr[i] += s * acc;
                    }
                }
            }
        }
    }
}

/// Parse repeatable `--knob name=val` flags into a map.
pub fn parse_knob_flags(items: &[String]) -> Result<BTreeMap<String, f32>, String> {
    let mut out = BTreeMap::new();
    for item in items {
        let (k, v) = item
            .split_once('=')
            .ok_or_else(|| format!("--knob expects name=value, got {item:?}"))?;
        let k = k.trim();
        if k.is_empty() {
            return Err(format!("--knob: empty knob name in {item:?}"));
        }
        let val: f32 = v
            .trim()
            .parse()
            .map_err(|_| format!("--knob {k}: bad float {v:?}"))?;
        if !val.is_finite() {
            return Err(format!("--knob {k}: value must be finite, got {v:?}"));
        }
        out.insert(k.to_string(), val);
    }
    Ok(out)
}

/// Validate that `inkpot run --cartridge` / `--knob` is not combined with unsupported diagnostic modes.
pub fn validate_run_cartridge_flags(
    has_cartridge_or_knob: bool,
    _has_spec: bool,
    has_spec_cost: bool,
    has_compare_prefill: bool,
    check_kernels: bool,
) -> Result<(), String> {
    if !has_cartridge_or_knob {
        return Ok(());
    }
    if has_spec_cost {
        return Err("--cartridge / --knob is not supported with --spec-cost".into());
    }
    if has_compare_prefill {
        return Err("--cartridge / --knob is not supported with --compare-prefill".into());
    }
    if check_kernels {
        return Err("--cartridge / --knob is not supported with --check-kernels".into());
    }
    Ok(())
}

/// Whether `dir` contains at least one cartridge marker file.
fn is_cartridge_dir(dir: &Path) -> bool {
    dir.join("character.json").is_file()
        || dir.join("adapter_model.safetensors").is_file()
        || dir.join("adapter_config.json").is_file()
        || dir.join("knobs.safetensors").is_file()
}

/// Registry of loaded characters for `inkpot serve` (`--cartridge` and/or `--characters`).
#[derive(Clone, Debug)]
pub struct Registry {
    pub base_model_id: String,
    /// Ordered character IDs (deterministic listing in `/v1/models` and `/health`).
    pub order: Vec<String>,
    pub characters: HashMap<String, Cartridge>,
    /// Optional default character associated with `base_model_id` when `--cartridge` is used alone.
    pub default_character: Option<String>,
}

impl Registry {
    pub fn empty(base_model_id: impl Into<String>) -> Registry {
        Registry {
            base_model_id: base_model_id.into(),
            order: Vec::new(),
            characters: HashMap::new(),
            default_character: None,
        }
    }

    pub fn load(
        base_model_id: impl Into<String>,
        single_cartridge: Option<&Path>,
        characters_root: Option<&Path>,
        cfg: &TextConfig,
    ) -> Result<Registry, String> {
        Self::load_quiet(base_model_id, single_cartridge, characters_root, cfg, false)
    }

    pub fn load_quiet(
        base_model_id: impl Into<String>,
        single_cartridge: Option<&Path>,
        characters_root: Option<&Path>,
        cfg: &TextConfig,
        quiet: bool,
    ) -> Result<Registry, String> {
        let mut reg = Registry::empty(base_model_id);
        let mut seen = BTreeSet::new();
        if let Some(p) = single_cartridge {
            let c = Cartridge::load(p, cfg)?;
            let id = c.manifest.id.clone();
            seen.insert(id.clone());
            reg.default_character = Some(id.clone());
            reg.order.push(id.clone());
            reg.characters.insert(id, c);
        }
        if let Some(root) = characters_root {
            let rd = std::fs::read_dir(root)
                .map_err(|e| format!("--characters {}: {e}", root.display()))?;
            let mut entries: Vec<PathBuf> = Vec::new();
            for e in rd {
                let e = e.map_err(|err| format!("--characters {}: {err}", root.display()))?;
                let p = e.path();
                if p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'))
                {
                    continue;
                }
                if p.is_dir() {
                    entries.push(p);
                }
            }
            entries.sort();
            for p in entries {
                if !is_cartridge_dir(&p) {
                    if !quiet && !crate::is_tui_stderr_suppressed() {
                        eprintln!("serve: skipping non-cartridge directory {}", p.display());
                    }
                    continue;
                }
                let c = Cartridge::load(&p, cfg)?;
                let id = c.manifest.id.clone();
                if id == reg.base_model_id {
                    return Err(format!(
                        "--characters {}: character id {id:?} collides with --model-id",
                        p.display()
                    ));
                }
                if !seen.insert(id.clone()) {
                    return Err(format!("duplicate character id {id:?} (in {})", p.display()));
                }
                reg.order.push(id.clone());
                reg.characters.insert(id, c);
            }
        }
        Ok(reg)
    }

    /// Return `(character_id, target_trunk)` pairs whose `target_trunk` differs from `server_trunk`.
    pub fn trunk_mismatches(&self, server_trunk: &str) -> Vec<(String, String)> {
        let srv = match server_trunk.trim().to_ascii_lowercase().as_str() {
            "base" => "base",
            _ => "instruct",
        };
        let mut out = Vec::new();
        for id in &self.order {
            if let Some(c) = self.characters.get(id) {
                if let Some(raw) = c.manifest.target_trunk.as_deref() {
                    let norm = match raw.trim().to_ascii_lowercase().as_str() {
                        "mini" | "instruct" => "instruct".to_string(),
                        "base" => "base".to_string(),
                        other => other.to_string(),
                    };
                    if norm != srv {
                        out.push((c.manifest.id.clone(), norm));
                    }
                }
            }
        }
        out
    }

    /// Emit one clear warning per loaded cartridge whose `target_trunk` does not match `server_trunk`.
    pub fn warn_trunk_mismatches(&self, server_trunk: &str) {
        self.warn_trunk_mismatches_quiet(server_trunk, false);
    }

    /// Emit one clear warning per loaded cartridge whose `target_trunk` does not match `server_trunk`,
    /// suppressed when `quiet` is `true` or `inkpot studio`'s TUI owns the terminal.
    pub fn warn_trunk_mismatches_quiet(&self, server_trunk: &str, quiet: bool) {
        if quiet || crate::is_tui_stderr_suppressed() {
            return;
        }
        let srv = match server_trunk.trim().to_ascii_lowercase().as_str() {
            "base" => "base",
            _ => "instruct",
        };
        for (id, char_trunk) in self.trunk_mismatches(srv) {
            eprintln!(
                "inkpot serve: warning: character {id:?} specifies target_trunk {char_trunk:?}, \
                 but server is running on trunk {srv:?}"
            );
        }
    }

    /// Resolve a requested `model` string to `Ok(None)` (unmodified base model) or `Ok(Some(&Cartridge))`.
    /// - When NO characters are loaded (`self.is_empty()`), any `model` string is accepted and routed
    ///   to the unmodified base model (backward-compatible with `main` and `docs/SERVE.md`).
    /// - When `--cartridge` or `--characters` IS loaded:
    ///   - A character's exact `id` routes to that character (including if a character explicitly claims `base_model_id`).
    ///   - `base_model_id` routes to the unmodified base model unless a character explicitly claimed that id.
    ///   - Omitted `model` (`None`) routes to `default_character` (set by `--cartridge`), or base if none.
    ///   - Any other unknown `model` string returns `Err` (HTTP `404` `model_not_found`).
    pub fn resolve_model(&self, model: Option<&str>) -> Result<Option<&Cartridge>, String> {
        if self.is_empty() {
            return Ok(None);
        }
        match model {
            None => Ok(self.default_character.as_deref().and_then(|id| self.characters.get(id))),
            Some(m) => {
                if let Some(c) = self.characters.get(m) {
                    Ok(Some(c))
                } else if m == self.base_model_id {
                    Ok(None)
                } else {
                    let mut known = vec![self.base_model_id.as_str()];
                    for id in &self.order {
                        if id != &self.base_model_id {
                            known.push(id.as_str());
                        }
                    }
                    Err(format!("unknown model {m:?} (available: {known:?})"))
                }
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }
}

#[cfg(test)]
pub(crate) fn synthetic_all_targets_cartridge(cfg: &TextConfig) -> Cartridge {
    use crate::formats::f32_to_bf16;
    let mut rng = 0x123456789abcdef0u64;
    let mut next_f = |scale: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((rng >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
        u * scale
    };
    let mut make_pair = |layer: usize, target: Target, rank: usize, bf16: bool, scale: f32| -> LoraPair {
        let (out_d, in_d) = target.dims(cfg, layer).unwrap();
        let a = if bf16 {
            FactorData::Bf16((0..rank * in_d).map(|_| f32_to_bf16(next_f(0.15))).collect())
        } else {
            FactorData::F32((0..rank * in_d).map(|_| next_f(0.15)).collect())
        };
        let b = if bf16 {
            FactorData::Bf16((0..out_d * rank).map(|_| f32_to_bf16(next_f(0.15))).collect())
        } else {
            FactorData::F32((0..out_d * rank).map(|_| next_f(0.15)).collect())
        };
        LoraPair { a, b, rank, in_dim: in_d, out_dim: out_d, base_scale: scale, peft_scale: scale }
    };
    let full_layer = (0..cfg.n_layers).find(|&l| !cfg.local[l]).unwrap();
    let core_layer = cfg.core_start;
    let sliding_layer = (0..cfg.n_layers).find(|&l| cfg.local[l]).unwrap();
    let mut base_terms: BTreeMap<(usize, Target), Vec<LoraPair>> = BTreeMap::new();
    // All 7 Tier-A targets across sliding, full, and core layers (mix of BF16 and F32)
    for &(l, bf16) in &[(sliding_layer, true), (full_layer, false), (core_layer, true)] {
        for &t in &[
            Target::AttnWq,
            Target::AttnWk,
            Target::AttnWv,
            Target::AttnWr,
            Target::AttnWo,
            Target::AttnGate,
            Target::AttnSink,
        ] {
            base_terms.entry((l, t)).or_default().push(make_pair(l, t, 3, bf16, 0.25));
        }
    }
    // Tier-B: dynamic k/v short-conv projections on full layer
    base_terms.entry((full_layer, Target::AttnKConvProj)).or_default().push(make_pair(full_layer, Target::AttnKConvProj, 2, true, 0.25));
    base_terms.entry((full_layer, Target::AttnVConvProj)).or_default().push(make_pair(full_layer, Target::AttnVConvProj, 2, false, 0.25));
    // Tier-B: all 4 loop controllers (down, forget, gain) on core_layer
    for &slot in &CtlSlot::ALL {
        base_terms.entry((core_layer, Target::CtrlDown(slot))).or_default().push(make_pair(core_layer, Target::CtrlDown(slot), 2, true, 0.2));
        base_terms.entry((core_layer, Target::CtrlForget(slot))).or_default().push(make_pair(core_layer, Target::CtrlForget(slot), 2, true, 0.2));
        base_terms.entry((core_layer, Target::CtrlGain(slot))).or_default().push(make_pair(core_layer, Target::CtrlGain(slot), 2, false, 0.2));
    }
    // Tier-B: MoE router on sliding and core layers
    base_terms.entry((sliding_layer, Target::MlpRouter)).or_default().push(make_pair(sliding_layer, Target::MlpRouter, 2, true, 0.2));
    base_terms.entry((core_layer, Target::MlpRouter)).or_default().push(make_pair(core_layer, Target::MlpRouter, 2, false, 0.2));

    // Also add two live knobs (Tier-A + Tier-B)
    let mut k_a = BTreeMap::new();
    k_a.insert((core_layer, Target::AttnWo), make_pair(core_layer, Target::AttnWo, 2, true, 1.0));
    k_a.insert((full_layer, Target::AttnWq), make_pair(full_layer, Target::AttnWq, 2, true, 1.0));
    let mut k_b = BTreeMap::new();
    k_b.insert((core_layer, Target::CtrlGain(CtlSlot::Mlp)), make_pair(core_layer, Target::CtrlGain(CtlSlot::Mlp), 2, true, 1.0));
    k_b.insert((core_layer, Target::MlpRouter), make_pair(core_layer, Target::MlpRouter, 2, true, 1.0));
    let mut knobs = BTreeMap::new();
    knobs.insert("warmth".to_string(), k_a);
    knobs.insert("economy".to_string(), k_b);

    Cartridge {
        manifest: CharacterManifest {
            id: "synth_all".into(),
            name: "Synthetic All-12 Targets".into(),
            description: "Tests all 12 Tier-A and Tier-B targets".into(),
            target_trunk: None,
            system_prompt: None,
            scale: 1.0,
            default_knobs: BTreeMap::from([("warmth".into(), 0.5), ("economy".into(), 0.0)]),
        },
        source_path: PathBuf::from("synthetic"),
        peft_meta: None,
        base_terms,
        knobs,
        knobs_metadata: vec![],
        has_tier_b: true,
        n_layers: cfg.n_layers,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::f32_to_bf16;
    use crate::reference::config::tests::INKLING2_MINI;
    use crate::reference::forward::tests::TINY;
    use crate::safetensors::tests::build;

    #[test]
    fn resolves_all_three_peft_dialects_and_rejects_experts_and_skips_vision() {
        // Dialect A (Transformers / Unsloth)
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.12.self_attn.q_proj.linear").unwrap(),
            Some((12, Target::AttnWq, Dialect::A))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.12.self_attn.k_proj.linear").unwrap(),
            Some((12, Target::AttnWk, Dialect::A))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.12.self_attn.v_proj.linear").unwrap(),
            Some((12, Target::AttnWv, Dialect::A))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.12.self_attn.o_proj.linear").unwrap(),
            Some((12, Target::AttnWo, Dialect::A))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.12.self_attn.o_proj.gate_proj").unwrap(),
            Some((12, Target::AttnGate, Dialect::A))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.12.self_attn.relative_position_bias.linear").unwrap(),
            Some((12, Target::AttnWr, Dialect::A))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.12.self_attn.sink_proj").unwrap(),
            Some((12, Target::AttnSink, Dialect::A))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.11.self_attn.k_proj.sconv.weight_proj").unwrap(),
            Some((11, Target::AttnKConvProj, Dialect::A))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.11.self_attn.v_proj.sconv.weight_proj").unwrap(),
            Some((11, Target::AttnVConvProj, Dialect::A))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.8.q_message_gate.down_proj").unwrap(),
            Some((8, Target::CtrlDown(CtlSlot::Attn), Dialect::A))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.8.k_message_gate.forget_gate_proj").unwrap(),
            Some((8, Target::CtrlForget(CtlSlot::K), Dialect::A))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.8.v_message_gate.message_gate_proj").unwrap(),
            Some((8, Target::CtrlGain(CtlSlot::V), Dialect::A))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.8.mlp_message_gate.message_gate_proj").unwrap(),
            Some((8, Target::CtrlGain(CtlSlot::Mlp), Dialect::A))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.language_model.layers.5.mlp.gate").unwrap(),
            Some((5, Target::MlpRouter, Dialect::A))
        );

        // Dialect B (Native / vLLM)
        assert_eq!(
            resolve_peft_module("base_model.model.model.llm.layers.9.attn.wo_ud").unwrap(),
            Some((9, Target::AttnWo, Dialect::B))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.llm.layers.9.attn.wq_du").unwrap(),
            Some((9, Target::AttnWq, Dialect::B))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.llm.layers.11.attn.k_sconv.weight_proj").unwrap(),
            Some((11, Target::AttnKConvProj, Dialect::B))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.llm.layers.7.controllers.attn.gain_weight").unwrap(),
            Some((7, Target::CtrlGain(CtlSlot::Attn), Dialect::B))
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.llm.layers.7.mlp.gate").unwrap(),
            Some((7, Target::MlpRouter, Dialect::B))
        );

        // Dialect C (Tinker raw)
        assert_eq!(
            resolve_peft_module("language_model.layers.3.attn.wq_du").unwrap(),
            Some((3, Target::AttnWq, Dialect::C))
        );
        assert_eq!(
            resolve_peft_module("language_model.layers.3.attn.gate_attn").unwrap(),
            Some((3, Target::AttnGate, Dialect::C))
        );

        // Vision skipped cleanly
        assert_eq!(
            resolve_peft_module("base_model.model.model.vision_tower.layers.0.self_attn.q_proj").unwrap(),
            None
        );
        assert_eq!(
            resolve_peft_module("base_model.model.model.visual.backbone.layers.2.mlp.c_fc").unwrap(),
            None
        );

        // Experts rejected clearly
        let err = resolve_peft_module("base_model.model.model.language_model.layers.4.mlp.experts.0.gate_proj").unwrap_err();
        assert!(err.contains("NVFP4/MXFP8"), "{err}");

        // Unknown key rejected clearly
        assert!(resolve_peft_module("base_model.model.model.language_model.layers.4.mystery_proj").is_err());
    }

    #[test]
    fn loads_directory_with_manifest_peft_and_knobs_and_validates_shapes() {
        let cfg = TextConfig::from_json(TINY).unwrap();
        let dir = std::env::temp_dir().join(format!("inkpot-cart-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Build BF16 PEFT (Dialect A + vision key + r_pattern/alpha_pattern) and F32 knobs
        let d = cfg.hidden as u64; // 64
        let a_bf16: Vec<u8> = (0..2 * 64).flat_map(|i| f32_to_bf16((i as f32) * 0.01).to_le_bytes()).collect();
        let b_bf16: Vec<u8> = (0..64 * 2).flat_map(|i| f32_to_bf16((i as f32) * 0.02).to_le_bytes()).collect();
        let vis: Vec<u8> = vec![0u8; 2 * 4 * 2];
        let peft_bytes = build(
            &[
                ("base_model.model.model.language_model.layers.1.self_attn.o_proj.linear.lora_A.weight", "BF16", &[2, d], a_bf16),
                ("base_model.model.model.language_model.layers.1.self_attn.o_proj.linear.lora_B.weight", "BF16", &[d, 2], b_bf16),
                ("base_model.model.model.vision_tower.layers.0.self_attn.q_proj.lora_A.weight", "BF16", &[2, 4], vis.clone()),
                ("base_model.model.model.vision_tower.layers.0.self_attn.q_proj.lora_B.weight", "BF16", &[4, 2], vis),
            ],
            None,
        );
        std::fs::write(dir.join("adapter_model.safetensors"), peft_bytes).unwrap();
        std::fs::write(
            dir.join("adapter_config.json"),
            r#"{"r": 2, "lora_alpha": 4, "alpha_pattern": {"o_proj.linear": 6}}"#,
        )
        .unwrap();

        let ka: Vec<u8> = (0..3 * 64).flat_map(|i| ((i as f32) * 0.005).to_le_bytes()).collect();
        let kb: Vec<u8> = (0..64 * 3).flat_map(|i| ((i as f32) * 0.005).to_le_bytes()).collect();
        let knobs_bytes = build(
            &[
                ("knob.warmth.layers.2.attn.wo_ud.A", "F32", &[3, d], ka),
                ("knob.warmth.layers.2.attn.wo_ud.B", "F32", &[d, 3], kb),
            ],
            Some(r#"{"format":"test"}"#),
        );
        std::fs::write(dir.join("knobs.safetensors"), knobs_bytes).unwrap();
        std::fs::write(
            dir.join("character.json"),
            r#"{"id":"maren","name":"Maren","description":"Warm peer","scale":0.5,"default_knobs":{"warmth":1.25}}"#,
        )
        .unwrap();

        let cart = Cartridge::load(&dir, &cfg).unwrap();
        assert_eq!(cart.manifest.id, "maren");
        assert_eq!(cart.peft_meta.as_ref().unwrap().skipped_vision, 1);
        assert_eq!(cart.peft_meta.as_ref().unwrap().n_mapped, 1);
        assert!(!cart.has_tier_b);
        // alpha_pattern gave alpha=6, r=2, character.scale=0.5 => (6/2)*0.5 = 1.5
        let base_pair = &cart.base_terms[&(1, Target::AttnWo)][0];
        assert!((base_pair.base_scale - 1.5).abs() < 1e-6);

        let act_default = cart.activate(&BTreeMap::new()).unwrap();
        assert_eq!(act_default.total_terms, 2);
        assert_ne!(act_default.variant_key, 0);

        let act_override = cart.activate(&BTreeMap::from([("warmth".into(), -0.5)])).unwrap();
        assert_ne!(act_override.variant_key, act_default.variant_key);

        // Unknown knob fails clearly
        assert!(cart.activate(&BTreeMap::from([("nope".into(), 1.0)])).is_err());

        // Non-finite knob fails clearly
        assert!(cart.activate(&BTreeMap::from([("warmth".into(), f32::NAN)])).is_err());

        // Shape mismatch fails clearly
        let bad_dir = dir.join("bad_shape");
        std::fs::create_dir_all(&bad_dir).unwrap();
        let bad_knobs = build(
            &[
                ("knob.k.layers.0.attn.wo_ud.A", "F32", &[2, 16], vec![0u8; 2 * 16 * 4]),
                ("knob.k.layers.0.attn.wo_ud.B", "F32", &[d, 2], vec![0u8; (d as usize) * 2 * 4]),
            ],
            None,
        );
        std::fs::write(bad_dir.join("knobs.safetensors"), bad_knobs).unwrap();
        assert!(Cartridge::load(&bad_dir, &cfg).unwrap_err().contains("shape mismatch"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_real_s2_cartridges_when_present() {
        let cfg = TextConfig::from_json(INKLING2_MINI).unwrap();
        let Ok(base) = std::env::var("INKPOT_TEST_CARTRIDGE_DIR") else {
            return;
        };
        let base = Path::new(&base);
        let knobs_p = base.join("knobs.safetensors");
        if knobs_p.is_file() {
            let c = Cartridge::load(&knobs_p, &cfg).unwrap();
            assert_eq!(c.available_knobs(), vec!["premise_pushback", "register_warmth", "thinking_economy"]);
            assert!(c.has_tier_b);
            let act0 = c.activate(&BTreeMap::from([("premise_pushback".into(), 0.0)])).unwrap();
            assert!(act0.is_empty());
            assert_eq!(act0.variant_key, 0);
            let act1 = c
                .activate(&BTreeMap::from([
                    ("premise_pushback".into(), 1.0),
                    ("register_warmth".into(), 1.0),
                    ("thinking_economy".into(), 1.5),
                ]))
                .unwrap();
            assert!(!act1.is_empty());
            assert_ne!(act1.variant_key, 0);
        }
        let vllm_dir = base.join("vllm_warm_pushback");
        if vllm_dir.is_dir() {
            let c = Cartridge::load(&vllm_dir, &cfg).unwrap();
            assert_eq!(c.manifest.id, "vllm_warm_pushback");
            assert_eq!(c.base_terms.len(), 15); // L9..23 wo_ud
            assert!(!c.has_tier_b);
        }
    }

    #[test]
    fn recognizes_llama_cpp_controller_aliases_and_model_layers_prefix() {
        for (key, want) in [
            ("model.layers.8.q_controller.down_proj", (8, Target::CtrlDown(CtlSlot::Attn))),
            ("model.layers.8.q_controller.forget_proj", (8, Target::CtrlForget(CtlSlot::Attn))),
            ("model.layers.8.q_controller.gain_proj", (8, Target::CtrlGain(CtlSlot::Attn))),
            ("model.layers.8.k_controller.down_proj", (8, Target::CtrlDown(CtlSlot::K))),
            ("model.layers.8.v_controller.forget_proj", (8, Target::CtrlForget(CtlSlot::V))),
            ("model.layers.8.mlp_controller.gain_proj", (8, Target::CtrlGain(CtlSlot::Mlp))),
            ("model.layers.8.ffn_controller.down_proj", (8, Target::CtrlDown(CtlSlot::Mlp))),
            ("base_model.model.model.language_model.layers.8.ffn_controller.gain_proj", (8, Target::CtrlGain(CtlSlot::Mlp))),
            ("model.layers.8.self_attn.r_proj", (8, Target::AttnWr)),
            ("model.layers.11.self_attn.k_sconv.weight_proj", (11, Target::AttnKConvProj)),
        ] {
            let got = resolve_peft_module(key).unwrap().unwrap();
            assert_eq!((got.0, got.1), want, "key {key}");
        }
    }

    #[test]
    fn rejects_duplicate_aliased_peft_and_knob_targets() {
        let cfg = TextConfig::from_json(TINY).unwrap();
        let root = std::env::temp_dir().join(format!("inkpot-dup-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);

        let d = cfg.hidden as u64;
        let (hq, _, hd) = cfg.attn_dims(1);
        let q_out = (hq * hd) as u64;
        let a_bytes = vec![0u8; (2 * d as usize) * 4];
        let b_bytes = vec![0u8; (q_out as usize * 2) * 4];

        // M3: duplicate PEFT targets across dialects
        let peft_dir = root.join("dup_peft");
        std::fs::create_dir_all(&peft_dir).unwrap();
        let k1 = "base_model.model.model.language_model.layers.1.self_attn.q_proj.linear";
        let k2 = "base_model.model.model.llm.layers.1.attn.wq_du";
        let peft_st = build(
            &[
                (&format!("{k1}.lora_A.weight"), "F32", &[2, d], a_bytes.clone()),
                (&format!("{k1}.lora_B.weight"), "F32", &[q_out, 2], b_bytes.clone()),
                (&format!("{k2}.lora_A.weight"), "F32", &[2, d], a_bytes.clone()),
                (&format!("{k2}.lora_B.weight"), "F32", &[q_out, 2], b_bytes.clone()),
            ],
            None,
        );
        std::fs::write(peft_dir.join("adapter_model.safetensors"), peft_st).unwrap();
        let err = Cartridge::load(&peft_dir, &cfg).unwrap_err();
        assert!(err.contains("duplicate PEFT target") && err.contains(k1) && err.contains(k2), "{err}");

        // Duplicate knob A tensors across aliases
        let knob_dir_a = root.join("dup_knob_a");
        std::fs::create_dir_all(&knob_dir_a).unwrap();
        let ka1 = "knob.w.layers.1.attn.wq_du.A";
        let ka2 = "knob.w.layers.1.self_attn.q_proj.linear.A";
        let kb1 = "knob.w.layers.1.attn.wq_du.B";
        let knob_st_a = build(
            &[
                (ka1, "F32", &[2, d], a_bytes.clone()),
                (ka2, "F32", &[2, d], a_bytes.clone()),
                (kb1, "F32", &[q_out, 2], b_bytes.clone()),
            ],
            None,
        );
        std::fs::write(knob_dir_a.join("knobs.safetensors"), knob_st_a).unwrap();
        let err = Cartridge::load(&knob_dir_a, &cfg).unwrap_err();
        assert!(err.contains("duplicate knob A") && err.contains(ka1) && err.contains(ka2), "{err}");

        // Duplicate knob B tensors across aliases
        let knob_dir_b = root.join("dup_knob_b");
        std::fs::create_dir_all(&knob_dir_b).unwrap();
        let kb2 = "knob.w.layers.1.self_attn.q_proj.linear.B";
        let knob_st_b = build(
            &[
                (ka1, "F32", &[2, d], a_bytes),
                (kb1, "F32", &[q_out, 2], b_bytes.clone()),
                (kb2, "F32", &[q_out, 2], b_bytes),
            ],
            None,
        );
        std::fs::write(knob_dir_b.join("knobs.safetensors"), knob_st_b).unwrap();
        let err = Cartridge::load(&knob_dir_b, &cfg).unwrap_err();
        assert!(err.contains("duplicate knob B") && err.contains(kb1) && err.contains(kb2), "{err}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn peft_rank_pattern_order_legacy_alias_and_default_lora_alpha() {
        let cfg = TextConfig::from_json(TINY).unwrap();
        let root = std::env::temp_dir().join(format!("inkpot-pat-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let d = cfg.hidden as u64;
        let a_f32: Vec<u8> = vec![1.0f32; 2 * d as usize].iter().flat_map(|x| x.to_le_bytes()).collect();
        let b_f32: Vec<u8> = vec![1.0f32; d as usize * 2].iter().flat_map(|x| x.to_le_bytes()).collect();
        let mod_k = "base_model.model.model.language_model.layers.1.self_attn.o_proj.linear";
        let st_bytes = build(
            &[
                (&format!("{mod_k}.lora_A.weight"), "F32", &[2, d], a_f32),
                (&format!("{mod_k}.lora_B.weight"), "F32", &[d, 2], b_f32),
            ],
            None,
        );

        // Insertion order first-match wins (broad first -> 16)
        let d1 = root.join("order1");
        std::fs::create_dir_all(&d1).unwrap();
        std::fs::write(d1.join("adapter_model.safetensors"), &st_bytes).unwrap();
        std::fs::write(
            d1.join("adapter_config.json"),
            r#"{"r": 2, "lora_alpha": 4, "alpha_pattern": {"o_proj.linear": 16, "1.self_attn.o_proj.linear": 32}}"#,
        )
        .unwrap();
        let c1 = Cartridge::load(&d1, &cfg).unwrap();
        assert!((c1.base_terms[&(1, Target::AttnWo)][0].base_scale - 8.0).abs() < 1e-6); // 16 / 2 = 8

        // Reversed insertion order (specific first -> 32)
        let d2 = root.join("order2");
        std::fs::create_dir_all(&d2).unwrap();
        std::fs::write(d2.join("adapter_model.safetensors"), &st_bytes).unwrap();
        std::fs::write(
            d2.join("adapter_config.json"),
            r#"{"r": 2, "lora_alpha": 4, "alpha_pattern": {"1.self_attn.o_proj.linear": 32, "o_proj.linear": 16}}"#,
        )
        .unwrap();
        let c2 = Cartridge::load(&d2, &cfg).unwrap();
        assert!((c2.base_terms[&(1, Target::AttnWo)][0].base_scale - 16.0).abs() < 1e-6); // 32 / 2 = 16

        // Boundary check: missing lora_alpha defaults to 8.0; non-dot-boundary suffix does NOT match
        let d3 = root.join("default_alpha");
        std::fs::create_dir_all(&d3).unwrap();
        std::fs::write(d3.join("adapter_model.safetensors"), &st_bytes).unwrap();
        std::fs::write(
            d3.join("adapter_config.json"),
            r#"{"r": 2, "alpha_pattern": {"proj.linear": 99}}"#,
        )
        .unwrap();
        let c3 = Cartridge::load(&d3, &cfg).unwrap();
        assert!((c3.base_terms[&(1, Target::AttnWo)][0].base_scale - 4.0).abs() < 1e-6); // default 8.0 / 2 = 4.0

        // rank_pattern (standard) and legacy r_pattern both validate mismatches
        let d4 = root.join("rank_pat");
        std::fs::create_dir_all(&d4).unwrap();
        std::fs::write(d4.join("adapter_model.safetensors"), &st_bytes).unwrap();
        std::fs::write(
            d4.join("adapter_config.json"),
            r#"{"r": 4, "rank_pattern": {"1.self_attn.o_proj.linear": 2}}"#,
        )
        .unwrap();
        assert!(Cartridge::load(&d4, &cfg).is_ok());

        std::fs::write(
            d4.join("adapter_config.json"),
            r#"{"r": 4, "rank_pattern": {"1.self_attn.o_proj.linear": 6}}"#,
        )
        .unwrap();
        assert!(Cartridge::load(&d4, &cfg).unwrap_err().contains("rank_pattern"));

        std::fs::write(
            d4.join("adapter_config.json"),
            r#"{"r": 4, "r_pattern": {"1.self_attn.o_proj.linear": 2}}"#,
        )
        .unwrap();
        assert!(Cartridge::load(&d4, &cfg).is_ok());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn default_character_id_uses_file_name_and_registry_skips_stray_dirs() {
        let cfg = TextConfig::from_json(TINY).unwrap();
        let root = std::env::temp_dir().join(format!("inkpot-reg-l2l3-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let d = cfg.hidden as u64;
        let ka = vec![0u8; (2 * d as usize) * 4];
        let kb = vec![0u8; (d as usize * 2) * 4];
        let knobs_st = build(
            &[
                ("knob.w.layers.0.attn.wo_ud.A", "F32", &[2, d], ka),
                ("knob.w.layers.0.attn.wo_ud.B", "F32", &[d, 2], kb),
            ],
            None,
        );
        // Versioned directory names keep full file_name ("maren.v2", "maren.v3")
        let v2 = root.join("maren.v2");
        let v3 = root.join("maren.v3");
        // Stray non-cartridge subdirectory is skipped with warning instead of aborting
        let stray = root.join("notes");
        std::fs::create_dir_all(&v2).unwrap();
        std::fs::create_dir_all(&v3).unwrap();
        std::fs::create_dir_all(&stray).unwrap();
        std::fs::write(v2.join("knobs.safetensors"), &knobs_st).unwrap();
        std::fs::write(v3.join("knobs.safetensors"), &knobs_st).unwrap();
        std::fs::write(stray.join("readme.txt"), "not a cartridge").unwrap();

        let reg = Registry::load("inkling-2-mini", None, Some(&root), &cfg).unwrap();
        assert_eq!(reg.order, vec!["maren.v2", "maren.v3"]);
        assert!(reg.characters.contains_key("maren.v2"));
        assert!(reg.characters.contains_key("maren.v3"));

        // Empty registry routes any model string to unmodified base (None)
        let empty = Registry::empty("inkling-2-mini");
        assert!(empty.resolve_model(None).unwrap().is_none());
        assert!(empty.resolve_model(Some("gpt-4o")).unwrap().is_none());
        assert!(empty.resolve_model(Some("m")).unwrap().is_none());

        // Single --cartridge whose id != model_id keeps model_id routable as base,
        // routes character id and None to character, and returns Err (404) for unknown models
        let reg_s = Registry::load("inkling-2-mini", Some(&v2), None, &cfg).unwrap();
        assert!(reg_s.resolve_model(Some("inkling-2-mini")).unwrap().is_none());
        assert_eq!(reg_s.resolve_model(Some("maren.v2")).unwrap().unwrap().manifest.id, "maren.v2");
        assert_eq!(reg_s.resolve_model(None).unwrap().unwrap().manifest.id, "maren.v2");
        assert!(reg_s.resolve_model(Some("unknown-model")).is_err());

        // --cartridge whose character.json explicitly claims id == model_id routes model_id to it
        let claim = root.join("claimer");
        std::fs::create_dir_all(&claim).unwrap();
        std::fs::write(claim.join("character.json"), r#"{"id":"inkling-2-mini","target_trunk":"base"}"#).unwrap();
        std::fs::write(claim.join("knobs.safetensors"), &knobs_st).unwrap();
        let reg_claim = Registry::load("inkling-2-mini", Some(&claim), None, &cfg).unwrap();
        let claim_cart = reg_claim.resolve_model(Some("inkling-2-mini")).unwrap().unwrap();
        assert_eq!(claim_cart.manifest.id, "inkling-2-mini");
        assert_eq!(claim_cart.manifest.target_trunk.as_deref(), Some("base"));
        // Base cartridge on Base server -> zero mismatch; on Instruct server -> one mismatch!
        assert!(reg_claim.trunk_mismatches("base").is_empty());
        assert_eq!(
            reg_claim.trunk_mismatches("instruct"),
            vec![("inkling-2-mini".to_string(), "base".to_string())]
        );

        // Canonical `"instruct"` and backwards-compatible `"mini"` both normalize to `"instruct"`
        let m_instruct = CharacterManifest::from_json(r#"{"id":"a","target_trunk":"instruct"}"#, "a").unwrap();
        assert_eq!(m_instruct.target_trunk.as_deref(), Some("instruct"));
        let m_mini = CharacterManifest::from_json(r#"{"id":"b","target_trunk":"mini"}"#, "b").unwrap();
        assert_eq!(m_mini.target_trunk.as_deref(), Some("instruct"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn validate_run_cartridge_flags_rejects_unsupported_modes() {
        assert!(validate_run_cartridge_flags(false, true, true, true, true).is_ok());
        assert!(validate_run_cartridge_flags(true, false, false, false, false).is_ok());
        // Speculative verify supports cartridges and live knobs via verify_rows_with_adapter.
        assert!(validate_run_cartridge_flags(true, true, false, false, false).is_ok());
        assert!(validate_run_cartridge_flags(true, true, true, false, false).unwrap_err().contains("--spec-cost"));
        assert!(validate_run_cartridge_flags(true, false, false, true, false).unwrap_err().contains("--compare-prefill"));
        assert!(validate_run_cartridge_flags(true, false, false, false, true).unwrap_err().contains("--check-kernels"));
    }

    #[test]
    fn rounded_knobs_json_eliminates_f32_noise() {
        let mut m = BTreeMap::new();
        m.insert("warmth".into(), 0.6_f32);
        m.insert("boldness".into(), -0.3_f32);
        m.insert("rigor".into(), 1.15_f32);
        let s = serde_json::to_string(&rounded_knobs_json(&m)).unwrap();
        assert!(s.contains(r#""warmth":0.6"#), "{s}");
        assert!(s.contains(r#""boldness":-0.3"#), "{s}");
        assert!(s.contains(r#""rigor":1.15"#), "{s}");
        assert!(!s.contains("6000000"), "f32->f64 noise must not appear: {s}");
    }

    #[test]
    fn thinking_economy_negative_tier_b_is_smoothly_clamped_while_tier_a_stays_linear() {
        // Positive thinking_economy is completely untouched on both Tier-A and Tier-B
        assert_eq!(effective_knob_multiplier("thinking_economy", Target::AttnWo, 0.8), 0.8);
        assert_eq!(
            effective_knob_multiplier("thinking_economy", Target::CtrlGain(CtlSlot::Attn), 0.8),
            0.8
        );
        assert_eq!(
            effective_knob_multiplier("thinking_economy", Target::CtrlForget(CtlSlot::Mlp), 1.5),
            1.5
        );

        // Negative thinking_economy on Tier-A stays lush around -0.4 (-0.34)
        // and saturates smoothly above -0.55 even at extreme Mind pad drags (-1.5..-2.0)
        let a_lush = effective_knob_multiplier("thinking_economy", Target::AttnWo, -0.4);
        let a_ext = effective_knob_multiplier("thinking_economy", Target::AttnWo, -1.5);
        let a_max = effective_knob_multiplier("thinking_economy", Target::AttnWo, -2.0);
        assert!(a_lush > -0.36 && a_lush < -0.32, "a_lush={a_lush}");
        assert!(a_lush > a_ext && a_ext > a_max);
        assert!(a_max >= THINKING_ECONOMY_TIER_A_NEG_MIN - 1e-6, "a_max={a_max}");

        // Negative thinking_economy on Tier-B saturates smoothly into (-0.25, 0.0)
        let m_mild = effective_knob_multiplier("thinking_economy", Target::CtrlGain(CtlSlot::Attn), -0.2);
        let m_lush = effective_knob_multiplier("thinking_economy", Target::CtrlGain(CtlSlot::Attn), -0.4);
        let m_ext = effective_knob_multiplier("thinking_economy", Target::CtrlGain(CtlSlot::Attn), -1.5);
        let m_max = effective_knob_multiplier("thinking_economy", Target::CtrlGain(CtlSlot::Attn), -2.0);
        assert!(m_mild < 0.0 && m_mild > m_lush && m_lush > m_ext && m_ext >= m_max);
        assert!(m_max >= THINKING_ECONOMY_TIER_B_NEG_MIN - 1e-6, "m_max={m_max}");
        assert!(m_ext > -0.251 && m_ext < -0.24, "m_ext={m_ext}");
        assert!(m_lush > -0.24 && m_lush < -0.21, "m_lush={m_lush}");

        // Other knobs on Tier-B (e.g. rigor) remain linear
        assert_eq!(effective_knob_multiplier("rigor", Target::CtrlGain(CtlSlot::Attn), -1.5), -1.5);
    }

    #[test]
    fn registry_load_quiet_and_warn_trunk_mismatches_quiet_skip_stray_and_preserve_mismatches() {
        let cfg = TextConfig::from_json(TINY).unwrap();
        let root = std::env::temp_dir().join(format!(
            "inkpot-reg-quiet-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&root);
        let d = cfg.hidden as u64;
        let ka = vec![0u8; (2 * d as usize) * 4];
        let kb = vec![0u8; (d as usize * 2) * 4];
        let knobs_st = build(
            &[
                ("knob.w.layers.0.attn.wo_ud.A", "F32", &[2, d], ka),
                ("knob.w.layers.0.attn.wo_ud.B", "F32", &[d, 2], kb),
            ],
            None,
        );

        let stray = root.join("stray_notes");
        let base_dir = root.join("base_char");
        let inst_dir = root.join("inst_char");
        std::fs::create_dir_all(&stray).unwrap();
        std::fs::create_dir_all(&base_dir).unwrap();
        std::fs::create_dir_all(&inst_dir).unwrap();
        std::fs::write(stray.join("readme.txt"), "not a cartridge").unwrap();
        std::fs::write(
            base_dir.join("character.json"),
            r#"{"id":"base_char","name":"Base Char","target_trunk":"base"}"#,
        )
        .unwrap();
        std::fs::write(base_dir.join("knobs.safetensors"), &knobs_st).unwrap();
        std::fs::write(
            inst_dir.join("character.json"),
            r#"{"id":"inst_char","name":"Inst Char","target_trunk":"instruct"}"#,
        )
        .unwrap();
        std::fs::write(inst_dir.join("knobs.safetensors"), &knobs_st).unwrap();

        let reg = Registry::load_quiet("inkling-2-mini", None, Some(&root), &cfg, true).unwrap();
        assert_eq!(reg.order, vec!["base_char", "inst_char"]);
        // Quiet warning path does not panic and preserves mismatch reporting.
        reg.warn_trunk_mismatches_quiet("instruct", true);
        assert_eq!(
            reg.trunk_mismatches("instruct"),
            vec![("base_char".to_string(), "base".to_string())]
        );
        assert_eq!(
            reg.trunk_mismatches("base"),
            vec![("inst_char".to_string(), "instruct".to_string())]
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
