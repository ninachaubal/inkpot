//! `inkpot export`: pure-Rust exporter for Inkling 2 Mini character cartridges.
//!
//! Supported formats:
//! - `peft-vllm`: Dialect B (`base_model.model.model.llm.layers.{i}.attn.*`), Tier-A only by default
//!   (`--include-tier-b` keeps Tier-B targets), with `rank_pattern` + `alpha_pattern` for mixed ranks.
//! - `peft-hf`: Dialect A (`base_model.model.model.language_model.layers.{i}.self_attn.*` + Tier-B
//!   `*_message_gate.*` / `mlp.gate`).
//! - `gguf`: GGUF v3 LoRA adapter matching `llama.cpp`'s `inkling2_loop` architecture schema
//!   (`general.type = "adapter"`, `general.architecture = "inkling2_loop"`, `adapter.type = "lora"`,
//!   `adapter.lora.alpha`, `blk.{i}.*.weight.lora_{a,b}`).
//! - `inkpot`: native inkpot cartridge directory (`character.json` + optional PEFT + live `knobs.safetensors`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::cartridge::{Cartridge, CtlSlot, FactorData, Target, parse_knob_flags};
use crate::formats::f32_to_bf16;
use crate::reference::config::TextConfig;
use crate::safetensors::Dtype;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    PeftVllm,
    PeftHf,
    Gguf,
    Inkpot,
    V2Json,
}

impl Format {
    pub fn parse(s: &str) -> Result<Format, String> {
        match s {
            "peft-vllm" => Ok(Format::PeftVllm),
            "peft-hf" => Ok(Format::PeftHf),
            "gguf" => Ok(Format::Gguf),
            "inkpot" => Ok(Format::Inkpot),
            "v2-json" => Ok(Format::V2Json),
            _ => Err(format!("--format takes peft-vllm, peft-hf, gguf, inkpot or v2-json, not {s:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutDtype {
    Bf16,
    F32,
}

pub struct Args {
    pub cartridge: PathBuf,
    pub out: PathBuf,
    pub format: Format,
    pub knobs: Vec<String>,
    pub base_model: String,
    pub include_tier_b: bool,
    pub dtype: Option<OutDtype>,
    pub config: Option<PathBuf>,
}

/// Default Inkling-2-Mini text_config JSON (used when `--config` is not passed to `inkpot export`).
const DEFAULT_INKLING2_MINI_CFG: &str = r#"{"text_config":{"hidden_size":2304,"num_hidden_layers":24,
    "vocab_size":201024,"unpadded_vocab_size":200058,"num_attention_heads":24,"num_key_value_heads":8,
    "head_dim":128,"d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,"log_scaling_alpha":0.1,
    "rms_norm_eps":1e-06,"qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,
    "local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],"sconv_kernel_size":4,
    "final_logit_softcapping":30.0,"swa_head_dim":128,"swa_num_attention_heads":24,
    "swa_num_key_value_heads":8,"sliding_window_size":1024,"n_layers_per_attn_res_block":6,
    "n_routed_experts":128,"num_experts_per_tok":8,"intermediate_size":1152,"mlp_gate_softcap":4.0,
    "mlp_up_softcap":25.0,"route_scale":8.0,
    "loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}"#;

/// Combined low-rank factors `(A_out, B_out)` in f32 for one `(layer, target)` where
/// `ΔW = B_out @ A_out` (`A_out`: `[rank, in_dim]`, `B_out`: `[out_dim, rank]`).
struct CombinedTarget {
    layer: usize,
    target: Target,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    a: Vec<f32>,
    b: Vec<f32>,
}

const ALL_TARGETS: [Target; 22] = [
    Target::AttnWq,
    Target::AttnWk,
    Target::AttnWv,
    Target::AttnWr,
    Target::AttnWo,
    Target::AttnGate,
    Target::AttnSink,
    Target::AttnKConvProj,
    Target::AttnVConvProj,
    Target::CtrlDown(CtlSlot::Attn),
    Target::CtrlDown(CtlSlot::K),
    Target::CtrlDown(CtlSlot::V),
    Target::CtrlDown(CtlSlot::Mlp),
    Target::CtrlForget(CtlSlot::Attn),
    Target::CtrlForget(CtlSlot::K),
    Target::CtrlForget(CtlSlot::V),
    Target::CtrlForget(CtlSlot::Mlp),
    Target::CtrlGain(CtlSlot::Attn),
    Target::CtrlGain(CtlSlot::K),
    Target::CtrlGain(CtlSlot::V),
    Target::CtrlGain(CtlSlot::Mlp),
    Target::MlpRouter,
];

fn combine_active(
    cart: &Cartridge,
    knob_overrides: &BTreeMap<String, f32>,
    include_tier_b: bool,
) -> Result<(Vec<CombinedTarget>, usize), String> {
    let active = cart.activate(knob_overrides)?;
    let mut out = Vec::new();
    let mut skipped_tier_b = 0usize;
    for layer in 0..active.layers.len() {
        for &target in &ALL_TARGETS {
            let terms = active.terms(layer, target);
            if terms.is_empty() {
                continue;
            }
            if target.is_tier_b() && !include_tier_b {
                skipped_tier_b += 1;
                continue;
            }
            let in_dim = terms[0].pair.in_dim;
            let out_dim = terms[0].pair.out_dim;
            let rank: usize = terms.iter().map(|t| t.pair.rank).sum();
            let mut a = Vec::with_capacity(rank * in_dim);
            let mut b = vec![0f32; out_dim * rank];
            let mut r_off = 0usize;
            for term in terms {
                let p = term.pair;
                let a_f = p.a.to_f32();
                let b_f = p.b.to_f32();
                a.extend_from_slice(&a_f);
                for o in 0..out_dim {
                    for r in 0..p.rank {
                        b[o * rank + r_off + r] = b_f[o * p.rank + r] * term.scale;
                    }
                }
                r_off += p.rank;
            }
            out.push(CombinedTarget { layer, target, rank, in_dim, out_dim, a, b });
        }
    }
    Ok((out, skipped_tier_b))
}

fn encode_f32s(vals: &[f32], dt: OutDtype) -> Vec<u8> {
    match dt {
        OutDtype::Bf16 => vals.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect(),
        OutDtype::F32 => vals.iter().flat_map(|&v| v.to_le_bytes()).collect(),
    }
}

fn encode_factor(f: &FactorData, dt_override: Option<OutDtype>) -> (Dtype, Vec<u8>) {
    match (f, dt_override) {
        (FactorData::Bf16(v), None | Some(OutDtype::Bf16)) => {
            (Dtype::BF16, v.iter().flat_map(|x| x.to_le_bytes()).collect())
        }
        (FactorData::F32(v), None | Some(OutDtype::F32)) => {
            (Dtype::F32, v.iter().flat_map(|x| x.to_le_bytes()).collect())
        }
        (FactorData::Bf16(_), Some(OutDtype::F32)) => {
            (Dtype::F32, encode_f32s(&f.to_f32(), OutDtype::F32))
        }
        (FactorData::F32(v), Some(OutDtype::Bf16)) => {
            (Dtype::BF16, encode_f32s(v, OutDtype::Bf16))
        }
    }
}

/// Pure-Rust safetensors writer (standard 8-byte aligned header, contiguous data region).
pub fn write_safetensors(
    path: &Path,
    entries: &[(String, Dtype, Vec<u64>, Vec<u8>)],
    metadata: &[(String, String)],
) -> Result<u64, String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let mut header = serde_json::Map::new();
    if !metadata.is_empty() {
        let m: serde_json::Map<String, Value> = metadata
            .iter()
            .map(|(k, v)| (k.clone(), Value::String(v.clone())))
            .collect();
        header.insert("__metadata__".to_string(), Value::Object(m));
    }
    let mut off = 0u64;
    for (name, dtype, shape, bytes) in entries {
        let end = off + bytes.len() as u64;
        header.insert(
            name.clone(),
            json!({
                "dtype": dtype.name(),
                "shape": shape,
                "data_offsets": [off, end],
            }),
        );
        off = end;
    }
    let mut json_bytes = serde_json::to_string(&Value::Object(header))
        .map_err(|e| format!("safetensors header JSON: {e}"))?
        .into_bytes();
    while json_bytes.len() % 8 != 0 {
        json_bytes.push(b' ');
    }
    let f = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&(json_bytes.len() as u64).to_le_bytes())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    w.write_all(&json_bytes)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    for (_, _, _, bytes) in entries {
        w.write_all(bytes)
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    w.flush().map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(8 + json_bytes.len() as u64 + off)
}

fn export_peft(
    out_dir: &Path,
    combined: &[CombinedTarget],
    vllm_dialect: bool,
    base_model: &str,
    dtype: OutDtype,
) -> Result<u64, String> {
    if combined.is_empty() {
        return Err("no active LoRA tensors to export (check --knob values or --include-tier-b)".into());
    }
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let st_dtype = match dtype {
        OutDtype::Bf16 => Dtype::BF16,
        OutDtype::F32 => Dtype::F32,
    };
    let r_default = combined.iter().map(|c| c.rank).max().unwrap();
    let mut rank_pattern = serde_json::Map::new();
    let mut alpha_pattern = serde_json::Map::new();
    let mut target_modules = BTreeSet::new();
    let mut tensors = Vec::with_capacity(combined.len() * 2);

    for c in combined {
        let mod_path = if vllm_dialect {
            c.target.vllm_peft_module(c.layer)
        } else {
            c.target.hf_peft_module(c.layer)
        };
        let leaf = if vllm_dialect {
            c.target.vllm_target_module_leaf()
        } else {
            c.target.hf_target_module_leaf()
        };
        target_modules.insert(leaf.to_string());
        if c.rank != r_default {
            // Strip `base_model.model.` for PEFT pattern key (matches both full & suffix matching).
            let pat = mod_path.strip_prefix("base_model.model.").unwrap_or(&mod_path).to_string();
            rank_pattern.insert(pat.clone(), json!(c.rank));
            alpha_pattern.insert(pat, json!(c.rank));
        }
        tensors.push((
            format!("{mod_path}.lora_A.weight"),
            st_dtype,
            vec![c.rank as u64, c.in_dim as u64],
            encode_f32s(&c.a, dtype),
        ));
        tensors.push((
            format!("{mod_path}.lora_B.weight"),
            st_dtype,
            vec![c.out_dim as u64, c.rank as u64],
            encode_f32s(&c.b, dtype),
        ));
    }

    let mut cfg = json!({
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": r_default,
        "lora_alpha": r_default,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": target_modules.into_iter().collect::<Vec<_>>(),
        "inference_mode": true,
    });
    if !rank_pattern.is_empty() {
        cfg["rank_pattern"] = Value::Object(rank_pattern);
        cfg["alpha_pattern"] = Value::Object(alpha_pattern);
    }
    let cfg_path = out_dir.join("adapter_config.json");
    std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg).unwrap())
        .map_err(|e| format!("{}: {e}", cfg_path.display()))?;
    let st_path = out_dir.join("adapter_model.safetensors");
    write_safetensors(&st_path, &tensors, &[("format".into(), "pt".into())])
}

// ---------------------------------------------------------------------------------------------
// Pure-Rust GGUF v3 LoRA writer matching llama.cpp's `inkling2_loop` adapter schema.

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" LE
const GGUF_VERSION: u32 = 3;
const GGUF_ALIGN: u64 = 32;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_STRING: u32 = 8;
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_BF16: u32 = 30;
const LLAMA_FTYPE_ALL_F32: u32 = 0;
const LLAMA_FTYPE_MOSTLY_BF16: u32 = 32;

fn gguf_pad(n: u64) -> u64 {
    let rem = n % GGUF_ALIGN;
    if rem == 0 { n } else { n + (GGUF_ALIGN - rem) }
}

fn gguf_write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

enum GgufKv {
    Str(String),
    U32(u32),
    F32(f32),
}

fn export_gguf(out_path: &Path, combined: &[CombinedTarget], dtype: OutDtype) -> Result<(PathBuf, u64), String> {
    if combined.is_empty() {
        return Err("no active LoRA tensors to export to GGUF".into());
    }
    let file_path = if out_path.is_dir() {
        out_path.join("adapter.gguf")
    } else {
        out_path.to_path_buf()
    };
    if let Some(parent) = file_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }

    // In llama.cpp, per-tensor LoRA scale is `adapter_scale * adapter.lora.alpha / rank_i`.
    // Setting global `alpha = r_max` and pre-scaling each tensor's `B` by `rank_i / r_max`
    // (1.0 when all ranks match) guarantees exact equivalence even with heterogeneous ranks!
    let r_max = combined.iter().map(|c| c.rank).max().unwrap() as f32;
    let (ggml_type, ftype) = match dtype {
        OutDtype::F32 => (GGML_TYPE_F32, LLAMA_FTYPE_ALL_F32),
        OutDtype::Bf16 => (GGML_TYPE_BF16, LLAMA_FTYPE_MOSTLY_BF16),
    };

    let kvs: Vec<(&str, GgufKv)> = vec![
        ("general.architecture", GgufKv::Str("inkling2_loop".into())),
        ("general.type", GgufKv::Str("adapter".into())),
        ("general.file_type", GgufKv::U32(ftype)),
        ("adapter.type", GgufKv::Str("lora".into())),
        ("adapter.lora.alpha", GgufKv::F32(r_max)),
    ];

    // Prepare tensor descriptors and encoded payloads.
    // GGML dim ordering: ne[0] = innermost contiguous column dim, ne[1] = outer row dim.
    //   lora_a: row-major [rank, in_dim]  -> ne = [in_dim, rank]
    //   lora_b: row-major [out_dim, rank] -> ne = [rank, out_dim]
    struct GgufTensor {
        name: String,
        ne: [u64; 2],
        bytes: Vec<u8>,
    }
    let mut tensors = Vec::with_capacity(combined.len() * 2);
    for c in combined {
        let base = c.target.gguf_tensor_weight_name(c.layer);
        let a_bytes = encode_f32s(&c.a, dtype);
        let ratio = (c.rank as f32) / r_max;
        let b_bytes = if (ratio - 1.0).abs() < 1e-7 {
            encode_f32s(&c.b, dtype)
        } else {
            let scaled: Vec<f32> = c.b.iter().map(|&v| v * ratio).collect();
            encode_f32s(&scaled, dtype)
        };
        tensors.push(GgufTensor {
            name: format!("{base}.lora_a"),
            ne: [c.in_dim as u64, c.rank as u64],
            bytes: a_bytes,
        });
        tensors.push(GgufTensor {
            name: format!("{base}.lora_b"),
            ne: [c.rank as u64, c.out_dim as u64],
            bytes: b_bytes,
        });
    }

    let mut hdr = Vec::new();
    hdr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    hdr.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in &kvs {
        gguf_write_str(&mut hdr, k);
        match v {
            GgufKv::Str(s) => {
                hdr.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
                gguf_write_str(&mut hdr, s);
            }
            GgufKv::U32(u) => {
                hdr.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
                hdr.extend_from_slice(&u.to_le_bytes());
            }
            GgufKv::F32(f) => {
                hdr.extend_from_slice(&GGUF_TYPE_FLOAT32.to_le_bytes());
                hdr.extend_from_slice(&f.to_le_bytes());
            }
        }
    }

    let mut data_off = 0u64;
    for t in &tensors {
        gguf_write_str(&mut hdr, &t.name);
        hdr.extend_from_slice(&2u32.to_le_bytes()); // n_dims = 2
        hdr.extend_from_slice(&t.ne[0].to_le_bytes());
        hdr.extend_from_slice(&t.ne[1].to_le_bytes());
        hdr.extend_from_slice(&ggml_type.to_le_bytes());
        hdr.extend_from_slice(&data_off.to_le_bytes());
        data_off += gguf_pad(t.bytes.len() as u64);
    }

    // Pad header+TI to GGUF_ALIGN bytes before writing tensor data.
    let hdr_padded = gguf_pad(hdr.len() as u64) as usize;
    hdr.resize(hdr_padded, 0u8);

    let f = File::create(&file_path).map_err(|e| format!("{}: {e}", file_path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&hdr).map_err(|e| format!("{}: {e}", file_path.display()))?;
    let zeros = [0u8; GGUF_ALIGN as usize];
    let mut written = hdr.len() as u64;
    for t in &tensors {
        w.write_all(&t.bytes).map_err(|e| format!("{}: {e}", file_path.display()))?;
        let pad = (gguf_pad(t.bytes.len() as u64) - t.bytes.len() as u64) as usize;
        if pad > 0 {
            w.write_all(&zeros[..pad]).map_err(|e| format!("{}: {e}", file_path.display()))?;
        }
        written += t.bytes.len() as u64 + pad as u64;
    }
    w.flush().map_err(|e| format!("{}: {e}", file_path.display()))?;
    Ok((file_path, written))
}

fn export_inkpot(
    out_dir: &Path,
    src_dir: Option<&Path>,
    cart: &Cartridge,
    knob_overrides: &BTreeMap<String, f32>,
    base_model: &str,
    dtype_override: Option<OutDtype>,
) -> Result<u64, String> {
    let eff_knobs = cart.resolve_knobs(knob_overrides)?;
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;

    let mut manifest = cart.manifest.clone();
    manifest.default_knobs = eff_knobs;
    let mut char_val = manifest.to_json_value();
    if let Some(src) = src_dir {
        let src_char = src.join("character.json");
        if src_char.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&src_char) {
                if let Ok(src_val) = serde_json::from_str::<Value>(&raw) {
                    if let (Some(dst_obj), Some(src_obj)) =
                        (char_val.as_object_mut(), src_val.as_object())
                    {
                        for key in ["pads", "uce_pins", "uce_tags"] {
                            if let Some(v) = src_obj.get(key) {
                                dst_obj.insert(key.to_string(), v.clone());
                            }
                        }
                    }
                }
            }
        }
    }
    let mpath = out_dir.join("character.json");
    let mtext = serde_json::to_string_pretty(&char_val).unwrap() + "\n";
    std::fs::write(&mpath, &mtext).map_err(|e| format!("{}: {e}", mpath.display()))?;
    let mut total_bytes = mtext.len() as u64;

    if let Some(src) = src_dir {
        let src_spec = src.join("spec.json");
        if src_spec.is_file() {
            let dst_spec = out_dir.join("spec.json");
            let same_file = std::fs::canonicalize(&src_spec).ok()
                == std::fs::canonicalize(&dst_spec).ok()
                && dst_spec.exists();
            let spec_bytes = std::fs::read(&src_spec)
                .map_err(|e| format!("{}: {e}", src_spec.display()))?;
            if !same_file {
                std::fs::write(&dst_spec, &spec_bytes)
                    .map_err(|e| format!("{}: {e}", dst_spec.display()))?;
            }
            total_bytes += spec_bytes.len() as u64;
        }
    }

    if !cart.base_terms.is_empty() {
        // Export base PEFT terms unbaked using their intrinsic `peft_scale` (independent of
        // `manifest.scale`), so `character.scale == 0.0` never zeroes out the exported `B` weights.
        let mut combined = Vec::new();
        for (&(layer, target), pairs) in &cart.base_terms {
            let in_dim = pairs[0].in_dim;
            let out_dim = pairs[0].out_dim;
            let rank: usize = pairs.iter().map(|p| p.rank).sum();
            let mut a = Vec::with_capacity(rank * in_dim);
            let mut b = vec![0f32; out_dim * rank];
            let mut r_off = 0usize;
            for p in pairs {
                let s = p.peft_scale;
                a.extend_from_slice(&p.a.to_f32());
                let bf = p.b.to_f32();
                for o in 0..out_dim {
                    for r in 0..p.rank {
                        b[o * rank + r_off + r] = bf[o * p.rank + r] * s;
                    }
                }
                r_off += p.rank;
            }
            combined.push(CombinedTarget { layer, target, rank, in_dim, out_dim, a, b });
        }
        let dt = dtype_override.unwrap_or(OutDtype::Bf16);
        total_bytes += export_peft(out_dir, &combined, true, base_model, dt)?;
    }

    if !cart.knobs.is_empty() {
        let mut entries = Vec::new();
        for (kname, map) in &cart.knobs {
            for (&(layer, target), pair) in map {
                let prefix = format!("knob.{kname}.layers.{layer}.{}", target.knob_proj_name());
                let (dt_a, bytes_a) = encode_factor(&pair.a, dtype_override);
                let (dt_b, bytes_b) = encode_factor(&pair.b, dtype_override);
                entries.push((format!("{prefix}.A"), dt_a, vec![pair.rank as u64, pair.in_dim as u64], bytes_a));
                entries.push((format!("{prefix}.B"), dt_b, vec![pair.out_dim as u64, pair.rank as u64], bytes_b));
            }
        }
        let kp = out_dir.join("knobs.safetensors");
        total_bytes += write_safetensors(&kp, &entries, &cart.knobs_metadata)?;
    }
    Ok(total_bytes)
}

pub fn run(a: &Args) -> Result<bool, String> {
    run_quiet(a, false)
}

pub fn run_quiet(a: &Args, quiet: bool) -> Result<bool, String> {
    let suppress = quiet || crate::is_tui_stderr_suppressed();
    let cfg = match &a.config {
        Some(p) => TextConfig::load(p)?,
        None => TextConfig::from_json(DEFAULT_INKLING2_MINI_CFG)?,
    };
    let cart = Cartridge::load(&a.cartridge, &cfg)?;
    let overrides = parse_knob_flags(&a.knobs)?;
    let base_model = if !a.base_model.is_empty() {
        a.base_model.clone()
    } else {
        cart.peft_meta
            .as_ref()
            .and_then(|m| m.base_model.clone())
            .unwrap_or_else(|| "thinkingmachines/Inkling-2-Mini".into())
    };
    match a.format {
        Format::PeftVllm => {
            let dt = a.dtype.unwrap_or(OutDtype::Bf16);
            let (combined, skipped_b) = combine_active(&cart, &overrides, a.include_tier_b)?;
            let bytes = export_peft(&a.out, &combined, true, &base_model, dt)?;
            if !suppress {
                println!(
                    "export peft-vllm: wrote {} target(s) ({} tensors, {bytes} B, {:?}) to {}{}",
                    combined.len(),
                    combined.len() * 2,
                    dt,
                    a.out.display(),
                    if skipped_b > 0 {
                        format!(" (omitted {skipped_b} Tier-B target(s); pass --include-tier-b to keep them)")
                    } else {
                        String::new()
                    }
                );
            }
        }
        Format::PeftHf => {
            let dt = a.dtype.unwrap_or(OutDtype::Bf16);
            let (combined, _) = combine_active(&cart, &overrides, true)?;
            let bytes = export_peft(&a.out, &combined, false, &base_model, dt)?;
            if !suppress {
                println!(
                    "export peft-hf: wrote {} target(s) ({} tensors, {bytes} B, {:?}) to {}",
                    combined.len(),
                    combined.len() * 2,
                    dt,
                    a.out.display()
                );
            }
        }
        Format::Gguf => {
            let dt = a.dtype.unwrap_or(OutDtype::F32);
            let (combined, _) = combine_active(&cart, &overrides, true)?;
            let (file, bytes) = export_gguf(&a.out, &combined, dt)?;
            if !suppress {
                println!(
                    "export gguf: wrote {} target(s) ({} tensors, {bytes} B, {:?}) to {}",
                    combined.len(),
                    combined.len() * 2,
                    dt,
                    file.display()
                );
            }
        }
        Format::Inkpot => {
            let bytes = export_inkpot(&a.out, Some(&a.cartridge), &cart, &overrides, &base_model, a.dtype)?;
            if !suppress {
                println!(
                    "export inkpot: wrote cartridge {:?} ({bytes} B, {} knob(s)) to {}",
                    cart.manifest.id,
                    cart.knobs.len(),
                    a.out.display()
                );
            }
        }
        Format::V2Json => {
            let spec_path = a.cartridge.join("spec.json");
            let spec = if spec_path.is_file() {
                crate::synth::spec::SynthSpec::load(&spec_path)?
            } else {
                crate::synth::spec::SynthSpec {
                    id: cart.manifest.id.clone(),
                    name: cart.manifest.name.clone(),
                    description: cart.manifest.description.clone(),
                    ..Default::default()
                }
            };
            let card = spec.to_card_v2_json();
            if let Some(parent) = a.out.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            let text = serde_json::to_string_pretty(&card).unwrap() + "\n";
            std::fs::write(&a.out, &text).map_err(|e| format!("{}: {e}", a.out.display()))?;
            if !suppress {
                println!(
                    "export v2-json: wrote Character Card V2 ({} B) to {}",
                    text.len(),
                    a.out.display()
                );
            }
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::forward::Reference;
    use crate::reference::forward::tests::{TINY, with_tiny};
    use crate::reference::weights::Weights;

    fn run_logits(rf: &Reference, toks: &[u32]) -> Vec<f32> {
        let mut s = rf.session();
        let (h, _) = rf.forward(&mut s, toks, None);
        rf.logits(&h)
    }

    #[test]
    fn round_trip_peft_vllm_peft_hf_inkpot_and_gguf_layout() {
        with_tiny(|st, cfg| {
            let root = std::env::temp_dir().join(format!("inkpot-export-test-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).unwrap();

            let cart = crate::cartridge::synthetic_all_targets_cartridge(&cfg);
            let overrides = BTreeMap::from([("warmth".into(), 1.25f32), ("economy".into(), 0.5f32)]);
            let toks = [3u32, 17, 5, 36, 0, 22, 9, 14];

            // Original active logits (all targets: Tier-A + Tier-B)
            let act_orig = cart.activate(&overrides).unwrap();
            let mut rf_orig = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            rf_orig.adapter = Some(act_orig);
            let logits_orig = run_logits(&rf_orig, &toks);

            // 1. peft-hf (Dialect A, Tier-A + Tier-B, F32 -> exact round-trip!)
            let hf_dir = root.join("peft_hf");
            let (comb_all, skipped_hf) = combine_active(&cart, &overrides, true).unwrap();
            assert_eq!(skipped_hf, 0);
            export_peft(&hf_dir, &comb_all, false, "thinkingmachines/Inkling-2-Mini", OutDtype::F32).unwrap();
            let cart_hf = Cartridge::load(&hf_dir, &cfg).unwrap();
            assert!(cart_hf.has_tier_b);
            let mut rf_hf = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            rf_hf.adapter = Some(cart_hf.activate(&BTreeMap::new()).unwrap());
            let logits_hf = run_logits(&rf_hf, &toks);
            let diff_hf = logits_orig.iter().zip(&logits_hf).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(diff_hf < 1e-5, "peft-hf F32 round-trip max diff {diff_hf}");

            // 2. peft-vllm (Dialect B):
            //    (a) default Tier-A only omits Tier-B cleanly
            let vllm_a_dir = root.join("peft_vllm_tier_a");
            let (comb_a, skipped_b) = combine_active(&cart, &overrides, false).unwrap();
            assert!(skipped_b > 0, "Tier-B targets should be counted as omitted by default");
            export_peft(&vllm_a_dir, &comb_a, true, "thinkingmachines/Inkling-2-Mini", OutDtype::F32).unwrap();
            let cart_vllm_a = Cartridge::load(&vllm_a_dir, &cfg).unwrap();
            assert!(!cart_vllm_a.has_tier_b);
            //    (b) --include-tier-b round-trips identically to original!
            let vllm_all_dir = root.join("peft_vllm_all");
            export_peft(&vllm_all_dir, &comb_all, true, "thinkingmachines/Inkling-2-Mini", OutDtype::F32).unwrap();
            let cart_vllm = Cartridge::load(&vllm_all_dir, &cfg).unwrap();
            let mut rf_vllm = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            rf_vllm.adapter = Some(cart_vllm.activate(&BTreeMap::new()).unwrap());
            let logits_vllm = run_logits(&rf_vllm, &toks);
            let diff_vllm = logits_orig.iter().zip(&logits_vllm).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(diff_vllm < 1e-5, "peft-vllm F32 round-trip max diff {diff_vllm}");

            // 3. inkpot format preserves live knobs and updates default_knobs
            let ink_dir = root.join("inkpot_dir");
            export_inkpot(&ink_dir, None, &cart, &overrides, "thinkingmachines/Inkling-2-Mini", Some(OutDtype::F32)).unwrap();
            let cart_ink = Cartridge::load(&ink_dir, &cfg).unwrap();
            assert_eq!(cart_ink.manifest.default_knobs, overrides);
            assert_eq!(cart_ink.available_knobs(), vec!["economy", "warmth"]);
            let mut rf_ink = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            rf_ink.adapter = Some(cart_ink.activate(&BTreeMap::new()).unwrap());
            let logits_ink = run_logits(&rf_ink, &toks);
            let diff_ink = logits_orig.iter().zip(&logits_ink).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(diff_ink < 1e-5, "inkpot F32 round-trip max diff {diff_ink}");

            // 4. GGUF v3 binary header, KV metadata, dims, alignment, and heterogeneous-rank scaling check
            let gguf_path = root.join("adapter.gguf");
            let (out_file, written) = export_gguf(&gguf_path, &comb_all, OutDtype::F32).unwrap();
            assert_eq!(out_file, gguf_path);
            let raw = std::fs::read(&gguf_path).unwrap();
            assert_eq!(raw.len() as u64, written);
            assert_eq!(&raw[0..4], b"GGUF");
            assert_eq!(u32::from_le_bytes(raw[4..8].try_into().unwrap()), 3);
            let n_tensors = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
            let n_kv = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
            assert_eq!(n_tensors, comb_all.len() * 2);
            assert_eq!(n_kv, 5);
            // Parse KVs and tensor infos
            let mut cur = 24usize;
            let read_str = |buf: &[u8], c: &mut usize| -> String {
                let l = u64::from_le_bytes(buf[*c..*c + 8].try_into().unwrap()) as usize;
                *c += 8;
                let s = std::str::from_utf8(&buf[*c..*c + l]).unwrap().to_string();
                *c += l;
                s
            };
            let mut kv_map = BTreeMap::new();
            for _ in 0..n_kv {
                let k = read_str(&raw, &mut cur);
                let ty = u32::from_le_bytes(raw[cur..cur + 4].try_into().unwrap());
                cur += 4;
                let val = match ty {
                    GGUF_TYPE_STRING => json!(read_str(&raw, &mut cur)),
                    GGUF_TYPE_UINT32 => {
                        let u = u32::from_le_bytes(raw[cur..cur + 4].try_into().unwrap());
                        cur += 4;
                        json!(u)
                    }
                    GGUF_TYPE_FLOAT32 => {
                        let f = f32::from_le_bytes(raw[cur..cur + 4].try_into().unwrap());
                        cur += 4;
                        json!(f)
                    }
                    other => panic!("unexpected GGUF kv type {other}"),
                };
                kv_map.insert(k, val);
            }
            assert_eq!(kv_map["general.architecture"], "inkling2_loop");
            assert_eq!(kv_map["general.type"], "adapter");
            assert_eq!(kv_map["general.file_type"], LLAMA_FTYPE_ALL_F32);
            assert_eq!(kv_map["adapter.type"], "lora");
            let r_max = comb_all.iter().map(|c| c.rank).max().unwrap() as f32;
            assert!((kv_map["adapter.lora.alpha"].as_f64().unwrap() as f32 - r_max).abs() < 1e-6);

            let mut tis = Vec::new();
            for _ in 0..n_tensors {
                let name = read_str(&raw, &mut cur);
                let nd = u32::from_le_bytes(raw[cur..cur + 4].try_into().unwrap());
                cur += 4;
                assert_eq!(nd, 2);
                let ne0 = u64::from_le_bytes(raw[cur..cur + 8].try_into().unwrap());
                let ne1 = u64::from_le_bytes(raw[cur + 8..cur + 16].try_into().unwrap());
                let dt = u32::from_le_bytes(raw[cur + 16..cur + 20].try_into().unwrap());
                let off = u64::from_le_bytes(raw[cur + 20..cur + 28].try_into().unwrap());
                cur += 28;
                assert_eq!(dt, GGML_TYPE_F32);
                assert_eq!(off % GGUF_ALIGN, 0);
                tis.push((name, ne0, ne1, off));
            }
            let data_start = gguf_pad(cur as u64) as usize;
            assert_eq!(data_start % (GGUF_ALIGN as usize), 0);
            // Verify first pair's values and effective scaling match llama.cpp's `alpha / rank`
            let c0 = &comb_all[0];
            let (ref na, ne0_a, ne1_a, _off_a) = tis[0];
            let (ref nb, ne0_b, ne1_b, off_b) = tis[1];
            assert_eq!(na, &format!("{}.lora_a", c0.target.gguf_tensor_weight_name(c0.layer)));
            assert_eq!(nb, &format!("{}.lora_b", c0.target.gguf_tensor_weight_name(c0.layer)));
            assert_eq!((ne0_a as usize, ne1_a as usize), (c0.in_dim, c0.rank));
            assert_eq!((ne0_b as usize, ne1_b as usize), (c0.rank, c0.out_dim));
            let b_raw = &raw[data_start + off_b as usize..data_start + off_b as usize + c0.b.len() * 4];
            let b_read: Vec<f32> = b_raw.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
            let llama_scale = r_max / (c0.rank as f32);
            for (got, want) in b_read.iter().zip(&c0.b) {
                assert!((got * llama_scale - want).abs() < 1e-6);
            }

            // Also verify CLI `run()` with `--config`
            let cfg_file = root.join("config.json");
            std::fs::write(&cfg_file, TINY).unwrap();
            let cli_out = root.join("cli_gguf.gguf");
            run(&Args {
                cartridge: ink_dir,
                out: cli_out.clone(),
                format: Format::Gguf,
                knobs: vec!["warmth=0.75".into()],
                base_model: String::new(),
                include_tier_b: true,
                dtype: Some(OutDtype::Bf16),
                config: Some(cfg_file),
            })
            .unwrap();
            assert!(cli_out.is_file());

            let _ = std::fs::remove_dir_all(&root);
        });
    }

    #[test]
    fn export_peft_emits_rank_pattern_unambiguous_target_modules_and_inkpot_preserves_scale_zero() {
        with_tiny(|st, cfg| {
            let root = std::env::temp_dir().join(format!("inkpot-export-h2l1-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).unwrap();

            // H2 + L10: mixed-rank peft-hf & peft-vllm export
            let cart = crate::cartridge::synthetic_all_targets_cartridge(&cfg);
            let overrides = BTreeMap::from([("warmth".into(), 1.0f32), ("economy".into(), 0.5f32)]);
            let (comb_all, _) = combine_active(&cart, &overrides, true).unwrap();

            let hf_dir = root.join("mixed_hf");
            export_peft(&hf_dir, &comb_all, false, "thinkingmachines/Inkling-2-Mini", OutDtype::F32).unwrap();
            let hf_cfg: Value = serde_json::from_str(&std::fs::read_to_string(hf_dir.join("adapter_config.json")).unwrap()).unwrap();
            assert!(hf_cfg.get("rank_pattern").is_some(), "must emit rank_pattern: {hf_cfg}");
            assert!(hf_cfg.get("r_pattern").is_none(), "must NOT emit r_pattern: {hf_cfg}");
            assert!(hf_cfg.get("alpha_pattern").is_some(), "must emit alpha_pattern: {hf_cfg}");
            let tmods: Vec<&str> = hf_cfg["target_modules"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
            assert!(tmods.contains(&"q_message_gate.down_proj"), "{tmods:?}");
            assert!(tmods.contains(&"mlp.gate"), "{tmods:?}");
            assert!(!tmods.contains(&"down_proj"), "bare down_proj would over-match experts: {tmods:?}");
            assert!(!tmods.contains(&"gate"), "bare gate would over-match experts: {tmods:?}");

            let vllm_dir = root.join("mixed_vllm");
            export_peft(&vllm_dir, &comb_all, true, "thinkingmachines/Inkling-2-Mini", OutDtype::F32).unwrap();
            let vllm_cfg: Value = serde_json::from_str(&std::fs::read_to_string(vllm_dir.join("adapter_config.json")).unwrap()).unwrap();
            assert!(vllm_cfg.get("rank_pattern").is_some());
            assert!(vllm_cfg.get("r_pattern").is_none());
            let vtmods: Vec<&str> = vllm_cfg["target_modules"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
            assert!(vtmods.contains(&"controllers.attn.down_weight"), "{vtmods:?}");
            assert!(vtmods.contains(&"mlp.gate"), "{vtmods:?}");
            assert!(!vtmods.contains(&"gate"), "{vtmods:?}");

            // L1: export --format inkpot with character.scale == 0.0 must preserve unscaled base B weights!
            let src_dir = root.join("scale0_src");
            let mut cart_s1 = cart.clone();
            cart_s1.manifest.default_knobs.clear();
            cart_s1.knobs.clear();
            export_inkpot(&src_dir, None, &cart_s1, &BTreeMap::new(), "thinkingmachines/Inkling-2-Mini", Some(OutDtype::F32)).unwrap();
            // Compute reference logits at scale=1.0
            let loaded_s1 = Cartridge::load(&src_dir, &cfg).unwrap();
            let toks = [3u32, 17, 5, 36];
            let mut rf1 = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            rf1.adapter = Some(loaded_s1.activate(&BTreeMap::new()).unwrap());
            let logits_s1 = run_logits(&rf1, &toks);

            // Set character.json scale = 0.0, reload, and export_inkpot again
            let mut m0: Value = serde_json::from_str(&std::fs::read_to_string(src_dir.join("character.json")).unwrap()).unwrap();
            m0["scale"] = json!(0.0);
            std::fs::write(src_dir.join("character.json"), serde_json::to_string_pretty(&m0).unwrap()).unwrap();
            let loaded_s0 = Cartridge::load(&src_dir, &cfg).unwrap();
            assert!(loaded_s0.activate(&BTreeMap::new()).unwrap().is_empty());

            let out_dir = root.join("scale0_out");
            export_inkpot(&out_dir, Some(&src_dir), &loaded_s0, &BTreeMap::new(), "thinkingmachines/Inkling-2-Mini", Some(OutDtype::F32)).unwrap();
            // Restore scale = 1.0 in exported character.json and verify base weights were NOT zeroed!
            let mut m_restored: Value = serde_json::from_str(&std::fs::read_to_string(out_dir.join("character.json")).unwrap()).unwrap();
            assert_eq!(m_restored["scale"].as_f64(), Some(0.0));
            m_restored["scale"] = json!(1.0);
            std::fs::write(out_dir.join("character.json"), serde_json::to_string_pretty(&m_restored).unwrap()).unwrap();

            let reloaded = Cartridge::load(&out_dir, &cfg).unwrap();
            let mut rf_re = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            rf_re.adapter = Some(reloaded.activate(&BTreeMap::new()).unwrap());
            let logits_re = run_logits(&rf_re, &toks);
            let diff = logits_s1.iter().zip(&logits_re).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(diff < 1e-5, "L1 scale=0 export lost base PEFT weights: diff={diff}");

            // L7: export --format inkpot preserves pads (including fallback labels), uce_pins, uce_tags, and spec.json!
            let rich_src = root.join("rich_src");
            export_inkpot(&rich_src, None, &cart, &BTreeMap::new(), "thinkingmachines/Inkling-2-Mini", Some(OutDtype::F32)).unwrap();
            let mut rich_cj: Value =
                serde_json::from_str(&std::fs::read_to_string(rich_src.join("character.json")).unwrap())
                    .unwrap();
            rich_cj["pads"] = json!([
                {"id": "custom", "x_neg": "Low Anti-Slop (fallback)", "x_pos": "High Anti-Slop (fallback)"}
            ]);
            rich_cj["uce_pins"] = json!(["terse_technical"]);
            rich_cj["uce_tags"] = json!(["salvage", "deadpan"]);
            std::fs::write(
                rich_src.join("character.json"),
                serde_json::to_string_pretty(&rich_cj).unwrap(),
            )
            .unwrap();
            std::fs::write(rich_src.join("spec.json"), r#"{"id":"maren","name":"Maren"}"#).unwrap();

            let rich_out = root.join("rich_out");
            let rich_cart = Cartridge::load(&rich_src, &cfg).unwrap();
            export_inkpot(
                &rich_out,
                Some(&rich_src),
                &rich_cart,
                &BTreeMap::new(),
                "thinkingmachines/Inkling-2-Mini",
                Some(OutDtype::F32),
            )
            .unwrap();
            let out_cj: Value =
                serde_json::from_str(&std::fs::read_to_string(rich_out.join("character.json")).unwrap())
                    .unwrap();
            assert_eq!(out_cj["pads"][0]["x_neg"], "Low Anti-Slop (fallback)");
            assert_eq!(out_cj["uce_pins"], json!(["terse_technical"]));
            assert_eq!(out_cj["uce_tags"], json!(["salvage", "deadpan"]));
            assert!(rich_out.join("spec.json").is_file(), "exported inkpot cartridge must preserve spec.json");

            let _ = std::fs::remove_dir_all(&root);
        });
    }
}
