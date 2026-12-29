//! W1: edits of the released weights for `inkpot ref --edit <spec.json>`, applied at load in PRIVATE
//! memory; the model file is never written. Off by default: without `--edit` nothing here runs and
//! the reference reads the file exactly as before.
//!
//! The spec (JSON; paths relative to the spec's directory):
//!
//! | key | meaning |
//! |---|---|
//! | `label` | free text, copied to the output |
//! | `kind` | `weight` (the default) or `schedule` (E3b's 2-pass arm: no weight changes) |
//! | `replace` | safetensors files whose tensors replace the released ones of the same name at load: same dtype and shape, or the run refuses; each must be a tensor the reference reads (BF16 matrices and small BF16/F32 vectors: the routers' `mlp.gate.weight` and `.bias`, the controllers' `down`/`forget`/`gain_weight`, …), and not an expert tensor |
//! | `gate_delete` | `{"dir": d, "layers": [l, …]}`: per layer `d/L<l>.bits`, one bit per weight of the expert GATE rows (the even rows of `w13`), indexed `(expert · intermediate + gate row) · hidden + column`, little-endian bit order (numpy `packbits(…, bitorder="little")`). A set bit sets that NVFP4 code to 0 (+0; the block's scale and the expert's amax stay) or that MXFP8 value to 0x00 (+0), in a private copy of the layer's `w13` |
//! | `passes` | the core's pass count (a schedule, not a weight edit) |
//!
//! An expert ban is a router-BIAS replacement (written by `scripts/w1/`), not a special case here.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::safetensors::{Dtype, SafeTensors};

use super::weights::{ExpertFormat, ExpertMat};

/// One replacement tensor, copied out of its file into memory that lives as long as the process
/// (the weights are views with the model file's lifetime).
pub struct Replacement {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub bytes: &'static [u8],
    /// The same data as u16 (BF16 tensors only), 2-byte aligned for `Bf16Mat`.
    pub bf16: Option<&'static [u16]>,
    pub file: String,
}

pub struct Edit {
    pub label: String,
    pub kind: String,
    pub spec: PathBuf,
    pub replace: HashMap<String, Replacement>,
    pub gate_delete: BTreeMap<usize, PathBuf>,
    pub passes: Option<usize>,
}

impl Edit {
    pub fn load(spec: &Path) -> Result<Edit, String> {
        let text = std::fs::read_to_string(spec).map_err(|e| format!("{}: {e}", spec.display()))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", spec.display()))?;
        let base = spec.parent().unwrap_or(Path::new(".")).to_path_buf();
        let known = ["label", "kind", "replace", "gate_delete", "passes", "note", "generator"];
        if let Some(k) = v.as_object().ok_or("--edit: the spec is not a JSON object")?.keys().find(|k| !known.contains(&k.as_str())) {
            return Err(format!("--edit: unknown key {k:?} in {}", spec.display()));
        }
        let kind = v["kind"].as_str().unwrap_or("weight").to_string();
        if kind != "weight" && kind != "schedule" {
            return Err(format!("--edit: kind is weight or schedule, not {kind:?}"));
        }
        let mut replace = HashMap::new();
        for f in v["replace"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            let p = base.join(f.as_str().ok_or("--edit: replace holds file names")?);
            let st = SafeTensors::open(&p).map_err(|e| format!("{}: {e:?}", p.display()))?;
            for t in &st.header.tensors {
                let (name, b) = (&t.name, st.bytes(t));
                let bf16 = (t.dtype == Dtype::BF16).then(|| &*Vec::leak(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()));
                // A1: one copy of a BF16 tensor, its bytes a view of the u16 data (little-endian: weights.rs).
                let bytes: &'static [u8] = match bf16 {
                    // SAFETY: the leaked u16 slice lives as long as the process; u8 has no alignment.
                    Some(u) => unsafe { std::slice::from_raw_parts(u.as_ptr().cast::<u8>(), 2 * u.len()) },
                    None => Vec::leak(b.to_vec()),
                };
                let r = Replacement { dtype: t.dtype, shape: t.shape.clone(), bytes, bf16, file: p.display().to_string() };
                if replace.insert(name.clone(), r).is_some() {
                    return Err(format!("--edit: tensor {name} is replaced twice"));
                }
            }
        }
        let mut gate_delete = BTreeMap::new();
        if let Some(g) = v.get("gate_delete") {
            let dir = base.join(g["dir"].as_str().ok_or("--edit: gate_delete needs dir")?);
            for l in g["layers"].as_array().ok_or("--edit: gate_delete needs layers")? {
                let l = l.as_u64().ok_or("--edit: bad layer")? as usize;
                gate_delete.insert(l, dir.join(format!("L{l}.bits")));
            }
        }
        let passes = v["passes"].as_u64().map(|n| n as usize);
        if passes == Some(0) {
            return Err("--edit: passes must be at least 1".into());
        }
        if kind == "schedule" && (!replace.is_empty() || !gate_delete.is_empty()) {
            return Err("--edit: a schedule edit changes no weight".into());
        }
        Ok(Edit { label: v["label"].as_str().unwrap_or("").to_string(), kind, spec: spec.to_path_buf(), replace, gate_delete, passes })
    }

    /// Every replacement against the model file: the tensor exists there with the same dtype and shape.
    pub fn check_against(&self, st: &SafeTensors) -> Result<(), String> {
        for (name, r) in &self.replace {
            let t = st.header.get(name).ok_or(format!("--edit: {name} (from {}) is not a tensor of the model", r.file))?;
            if t.dtype != r.dtype || t.shape != r.shape {
                return Err(format!("--edit: {name}: the replacement is {} {:?}, the model's {} {:?}", r.dtype, r.shape, t.dtype, t.shape));
            }
            if name.contains(".mlp.experts.") {
                return Err(format!("--edit: {name}: expert tensors are edited by gate_delete only"));
            }
        }
        Ok(())
    }

    /// How many of each replacement's bytes differ from the file's (a no-op reads 0 everywhere).
    pub fn changed_bytes(&self, st: &SafeTensors) -> Value {
        let mut names: Vec<&String> = self.replace.keys().collect();
        names.sort();
        let per: Vec<(String, usize)> = names
            .iter()
            .map(|n| (n.to_string(), st.bytes(st.header.get(n).unwrap()).iter().zip(self.replace[*n].bytes).filter(|(a, b)| a != b).count()))
            .collect();
        json!({"tensors": per.len(), "tensors_changed": per.iter().filter(|x| x.1 > 0).count(), "bytes_changed": per.iter().map(|x| x.1).sum::<usize>(),
            "changed": per.iter().filter(|x| x.1 > 0).map(|x| json!([x.0, x.1])).collect::<Vec<_>>()})
    }

    pub fn summary(&self) -> Value {
        let mut names: Vec<&String> = self.replace.keys().collect();
        names.sort();
        json!({"spec": self.spec.display().to_string(), "label": self.label, "kind": self.kind,
            "replaced_tensors": names, "gate_delete_layers": self.gate_delete.keys().collect::<Vec<_>>(), "passes": self.passes})
    }
}

/// A private copy of `w13`'s codes with the gate weights set in `mask` zeroed (see the module's
/// table). Returns the copy and what was done: bits set, and how many of those codes were already
/// ±0 (a no-op there).
pub fn delete_gate(w13: &ExpertMat, experts: usize, mask_path: &Path) -> Result<(&'static [u8], Value), String> {
    let (data, log) = delete_gate_vec(w13, experts, mask_path)?;
    Ok((Vec::leak(data), log))
}

/// A1: `delete_gate` without the leak (`inkpot edit-file` runs it one layer at a time and frees each copy).
pub fn delete_gate_vec(w13: &ExpertMat, experts: usize, mask_path: &Path) -> Result<(Vec<u8>, Value), String> {
    let (rows, cols) = (w13.rows, w13.cols);
    let inter = rows / 2;
    let n = experts * inter * cols;
    let mask = std::fs::read(mask_path).map_err(|e| format!("{}: {e}", mask_path.display()))?;
    if mask.len() != n.div_ceil(8) {
        return Err(format!("{}: {} bytes, a gate mask of {experts} × {inter} × {cols} bits is {}", mask_path.display(), mask.len(), n.div_ceil(8)));
    }
    let mut data = w13.data.to_vec();
    let (mut set, mut was_zero) = (0u64, 0u64);
    for (byte_i, &m) in mask.iter().enumerate() {
        if m == 0 {
            continue;
        }
        for bit in 0..8 {
            if m >> bit & 1 == 0 {
                continue;
            }
            let i = byte_i * 8 + bit;
            let (row, c) = (i / cols, i % cols);
            let (e, j) = (row / inter, row % inter);
            // Gate row j of expert e is row 2j of w13.
            let r = e * rows + 2 * j;
            set += 1;
            match w13.format {
                ExpertFormat::Nvfp4 => {
                    let b = &mut data[r * (cols / 2) + c / 2];
                    let (shift, keep) = if c % 2 == 0 { (0, 0xF0) } else { (4, 0x0F) };
                    if (*b >> shift) & 0x7 == 0 {
                        was_zero += 1;
                    }
                    *b &= keep;
                }
                ExpertFormat::Mxfp8 => {
                    let b = &mut data[r * cols + c];
                    if *b & 0x7F == 0 {
                        was_zero += 1;
                    }
                    *b = 0;
                }
            }
        }
    }
    let changed = data.iter().zip(w13.data).filter(|(a, b)| a != b).count();
    Ok((data, json!({"mask": mask_path.display().to_string(), "format": format!("{:?}", w13.format), "gate_weights": n,
        "bits_set": set, "already_zero": was_zero, "density": set as f64 / n as f64, "bytes_changed": changed})))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::weights::Weights;

    /// A replacement reaches the weights for BF16 matrices and F32 vectors alike (an F32 bias once fell
    /// through to the file's bytes, which a no-op edit cannot show), and the changed-bytes count sees it.
    #[test]
    fn replacements_reach_the_weights_bf16_and_f32() {
        crate::reference::forward::tests::with_tiny(|st, cfg| {
            let (nb, nw) = ("model.llm.layers.3.mlp.gate.bias", "model.llm.layers.3.mlp.gate.weight");
            let (tb, tw) = (st.header.get(nb).unwrap().clone(), st.header.get(nw).unwrap().clone());
            let n = tb.numel() as usize;
            let bias: Vec<f32> = (0..n).map(|i| i as f32 - 3.0).collect();
            let mut replace = HashMap::new();
            let bb: Vec<u8> = bias.iter().flat_map(|x| x.to_le_bytes()).collect();
            replace.insert(nb.to_string(), Replacement { dtype: tb.dtype, shape: tb.shape.clone(), bytes: Vec::leak(bb), bf16: None, file: "test".into() });
            let w0 = vec![0u16; tw.numel() as usize];
            replace.insert(nw.to_string(), Replacement { dtype: tw.dtype, shape: tw.shape.clone(), bytes: Vec::leak(vec![0u8; 2 * w0.len()]), bf16: Some(Vec::leak(w0)), file: "test".into() });
            let e = Edit { label: String::new(), kind: "weight".into(), spec: PathBuf::new(), replace, gate_delete: BTreeMap::new(), passes: None };
            let w = Weights::with_edit(st, cfg.clone(), &e).unwrap();
            assert_eq!(w.layers[3].router_bias, bias);
            assert!(w.layers[3].router.data.iter().all(|&x| x == 0));
            assert_ne!(w.layers[2].router_bias, bias);
            assert_eq!(e.changed_bytes(st)["tensors_changed"], 2);
            // The same tensors as their own bytes: nothing changes.
            let own = |t: &crate::safetensors::TensorInfo| {
                let b = st.bytes(t);
                Replacement { dtype: t.dtype, shape: t.shape.clone(), bytes: Vec::leak(b.to_vec()), bf16: (t.dtype == Dtype::BF16).then(|| &*Vec::leak(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())), file: "own".into() }
            };
            let e2 = Edit { replace: HashMap::from([(nb.to_string(), own(&tb)), (nw.to_string(), own(&tw))]), ..e };
            let w2 = Weights::with_edit(st, cfg.clone(), &e2).unwrap();
            let w1 = Weights::new(st, cfg).unwrap();
            assert_eq!(w2.layers[3].router_bias, w1.layers[3].router_bias);
            assert_eq!(w2.layers[3].router.data, w1.layers[3].router.data);
            assert_eq!(e2.changed_bytes(st)["tensors_changed"], 0);
        });
    }

    #[test]
    fn replacements_of_embed_norm_output_query_and_final_norm_succeed_and_move_logits() {
        use crate::reference::forward::Reference;
        crate::reference::forward::tests::with_tiny(|st, cfg| {
            let plain = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            let mut ps = plain.session();
            let base_logits = plain.logits(&plain.forward(&mut ps, &[3, 17, 5], None).0);
            for name in [
                "model.llm.embed_norm.weight",
                "model.llm.attn_res.output_query",
                "model.llm.norm.weight",
            ] {
                let info = st.header.get(name).unwrap().clone();
                let b = st.bytes(&info);
                let bytes: Vec<u8> = match info.dtype {
                    Dtype::BF16 => b
                        .chunks_exact(2)
                        .flat_map(|c| {
                            let v = crate::formats::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                            crate::formats::f32_to_bf16(v + 0.5).to_le_bytes()
                        })
                        .collect(),
                    _ => b
                        .chunks_exact(4)
                        .flat_map(|c| (f32::from_le_bytes([c[0], c[1], c[2], c[3]]) + 0.5).to_le_bytes())
                        .collect(),
                };
                let bf16 = (info.dtype == Dtype::BF16)
                    .then(|| &*Vec::leak(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()));
                let rep = Replacement { dtype: info.dtype, shape: info.shape.clone(), bytes: Vec::leak(bytes), bf16, file: "test".into() };
                let e = Edit {
                    label: name.into(),
                    kind: "weight".into(),
                    spec: PathBuf::new(),
                    replace: HashMap::from([(name.to_string(), rep)]),
                    gate_delete: BTreeMap::new(),
                    passes: None,
                };
                let w = Weights::with_edit(st, cfg.clone(), &e).unwrap();
                let rf = Reference::new(w, false);
                let mut s = rf.session();
                let logits = rf.logits(&rf.forward(&mut s, &[3, 17, 5], None).0);
                assert_ne!(logits, base_logits, "{name} replacement must move logits");
            }
        });
    }

    #[test]
    fn gate_delete_zeroes_exactly_the_chosen_gate_codes() {
        // Two experts, intermediate 2 (w13 rows 4), 32 columns: NVFP4 (16 bytes a row) and MXFP8.
        let (e, rows, cols) = (2usize, 4usize, 32usize);
        let nv: Vec<u8> = (0..e * rows * cols / 2).map(|i| (i as u8).wrapping_mul(37) | 0x11).collect();
        let mx: Vec<u8> = (0..e * rows * cols).map(|i| (i as u8).wrapping_mul(53) | 0x01).collect();
        let dir = std::env::temp_dir().join(format!("inkpot-edit-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Bits: expert 1, gate row 1, column 5 (odd: high nibble), and expert 0, gate row 0, column 0.
        let n = e * (rows / 2) * cols;
        let mut mask = vec![0u8; n.div_ceil(8)];
        for i in [((1 * 2) + 1) * cols + 5, 0] {
            mask[i / 8] |= 1 << (i % 8);
        }
        let mp = dir.join("L0.bits");
        std::fs::write(&mp, &mask).unwrap();
        for (format, data) in [(ExpertFormat::Nvfp4, &nv), (ExpertFormat::Mxfp8, &mx)] {
            let m = ExpertMat { format, data, scales: &[], rows, cols, global: vec![] };
            let (out, log) = delete_gate(&m, e, &mp).unwrap();
            assert_eq!(log["bits_set"], 2);
            let rb = if format == ExpertFormat::Nvfp4 { cols / 2 } else { cols };
            // Expert 1's gate row 1 is w13 row 1·4 + 2 = 6; expert 0's gate row 0 is row 0.
            let diff: Vec<usize> = (0..data.len()).filter(|&i| out[i] != data[i]).collect();
            if format == ExpertFormat::Nvfp4 {
                assert_eq!(diff, vec![0, 6 * rb + 2]);
                assert_eq!(out[6 * rb + 2], data[6 * rb + 2] & 0x0F);
                assert_eq!(out[0], data[0] & 0xF0);
            } else {
                assert_eq!(diff, vec![0, 6 * rb + 5]);
                assert_eq!((out[0], out[6 * rb + 5]), (0, 0));
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
