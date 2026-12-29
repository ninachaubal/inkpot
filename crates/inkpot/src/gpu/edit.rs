//! A1: an edit's replacement tensors on the GPU, for `inkpot run --edit <spec.json>` and `inkpot serve --edit
//! <spec.json>`: the spec `inkpot ref --edit` reads (reference/edit.rs). Off by default: without `--edit` nothing
//! here runs and every tensor is placed exactly as before.
//!
//! Each replacement is copied into its own shared buffer, pushed onto `GpuWeights::bufs`, and `Look::t` returns it
//! as a raw tensor (`px: None`, offset 0) for its name. The kernels choose their raw or packed variant per tensor
//! from `T.px`, so a replacement is read raw with or without the pack. The reference view the engine is made from
//! (`Weights::with_source_edit`) carries the same edit, and `GpuWeights::new` refuses a different one.
//!
//! Refused here: expert gate-row deletions (`gate_delete`: the reference's private copy of `w13` is 9.5 GB, which
//! must never be made on the Mac; `inkpot edit-file` writes them into a derived model file instead, crate::edit_file)
//! and a pass count (`passes`: no GPU schedule).

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use serde_json::{Value, json};

use super::weights::T;
use crate::metal::{Buffer, Gpu};
use crate::reference::edit::Edit;
use crate::safetensors::SafeTensors;

/// Load a spec for the engine (replacement tensors only), checked against the model, and its record:
/// `{label, spec, spec_sha256, tensors, tensors_changed, bytes_changed}` (for `/health`, the run JSON and
/// `timings`; a no-op edit reads 0 changed).
pub fn load(spec: &Path, st: &SafeTensors) -> Result<(Edit, Value), String> {
    let e = Edit::load(spec)?;
    if !e.gate_delete.is_empty() {
        return Err(format!(
            "--edit {}: gate_delete is not loaded by run or serve (it needs a private 9.5 GB copy of w13): write a derived model \
             file with `inkpot edit-file <model> --edit <spec> --out <derived.safetensors>` and give that file instead",
            spec.display()
        ));
    }
    if e.passes.is_some() || e.kind != "weight" {
        return Err(format!("--edit {}: a pass count (passes, kind schedule) has no GPU path", spec.display()));
    }
    if e.replace.is_empty() {
        return Err(format!("--edit {}: the spec replaces no tensor", spec.display()));
    }
    e.check_against(st)?;
    let text = std::fs::read(spec).map_err(|x| format!("{}: {x}", spec.display()))?;
    let ch = e.changed_bytes(st);
    let rec = json!({"label": e.label, "spec": spec.display().to_string(), "spec_sha256": crate::pack::sha256::digest(&text),
        "tensors": ch["tensors"], "tensors_changed": ch["tensors_changed"], "bytes_changed": ch["bytes_changed"]});
    Ok((e, rec))
}

/// One line for the logs, from `load`'s record.
pub fn describe(rec: &Value) -> String {
    format!(
        "{} ({}): {} tensors replaced, {} of them changed, {} bytes changed; spec sha256 {}",
        rec["label"].as_str().unwrap_or(""),
        rec["spec"].as_str().unwrap_or(""),
        rec["tensors"],
        rec["tensors_changed"],
        rec["bytes_changed"],
        rec["spec_sha256"].as_str().unwrap_or("")
    )
}

/// The replacements as placed: each name's raw tensor in its own buffer, and the names read so far.
pub struct Placed {
    t: HashMap<String, T>,
    used: RefCell<BTreeSet<String>>,
}

impl Placed {
    /// Copy every replacement into its own shared buffer, pushed onto `bufs` (`gpu.buffer`, as `gs` is made).
    pub fn new(gpu: &Gpu, edit: &Edit, bufs: &mut Vec<Buffer>) -> Result<Placed, String> {
        let mut names: Vec<&String> = edit.replace.keys().collect();
        names.sort();
        let mut t = HashMap::new();
        for n in names {
            let r = &edit.replace[n];
            let b = gpu.buffer(r.bytes.len())?;
            crate::metal::buffer_slice_mut::<u8>(&b, r.bytes.len()).copy_from_slice(r.bytes);
            bufs.push(b);
            t.insert(n.clone(), T { buf: bufs.len() - 1, off: 0, bytes: r.bytes.len(), px: None });
        }
        Ok(Placed { t, used: RefCell::new(BTreeSet::new()) })
    }

    /// The replacement for `name`, if there is one (and it counts as read).
    pub fn get(&self, name: &str) -> Option<T> {
        let t = *self.t.get(name)?;
        self.used.borrow_mut().insert(name.to_string());
        Some(t)
    }

    /// Every replacement was read by the engine's placement, or the edit is refused.
    pub fn all_read(&self) -> Result<(), String> {
        let used = self.used.borrow();
        let mut unread: Vec<&String> = self.t.keys().filter(|n| !used.contains(*n)).collect();
        unread.sort();
        if !unread.is_empty() {
            return Err(format!("--edit: the GPU engine never reads {unread:?}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};
    use std::path::PathBuf;

    use crate::gpu::engine::{Engine, KvFormat};
    use crate::reference::edit::{Edit, Replacement};
    use crate::reference::weights::Weights;
    use crate::safetensors::{Dtype, SafeTensors, TensorInfo};

    const TOKENS: [u32; 12] = [3, 17, 5, 36, 0, 22, 9, 9, 14, 30, 1, 2];

    fn own(st: &SafeTensors, t: &TensorInfo) -> Replacement {
        let b = st.bytes(t);
        let bf16 = (t.dtype == Dtype::BF16).then(|| &*Vec::leak(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()));
        Replacement { dtype: t.dtype, shape: t.shape.clone(), bytes: Vec::leak(b.to_vec()), bf16, file: "own".into() }
    }

    /// A replacement of `t` with every value changed (BF16: the bits + 1 below the exponent; F32: + 0.25).
    fn changed(st: &SafeTensors, t: &TensorInfo) -> Replacement {
        let b = st.bytes(t);
        let bytes: Vec<u8> = match t.dtype {
            Dtype::BF16 => b.chunks_exact(2).flat_map(|c| (u16::from_le_bytes([c[0], c[1]]) ^ 0x0001).to_le_bytes()).collect(),
            _ => b.chunks_exact(4).flat_map(|c| (f32::from_le_bytes([c[0], c[1], c[2], c[3]]) + 0.25).to_le_bytes()).collect(),
        };
        let bf16 = (t.dtype == Dtype::BF16).then(|| &*Vec::leak(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()));
        Replacement { dtype: t.dtype, shape: t.shape.clone(), bytes: Vec::leak(bytes), bf16, file: "changed".into() }
    }

    fn edit_of(replace: HashMap<String, Replacement>) -> Edit {
        Edit { label: "test".into(), kind: "weight".into(), spec: PathBuf::new(), replace, gate_delete: BTreeMap::new(), passes: None }
    }

    /// The tensors the tests replace: a router W (BF16 matrix), a router bias (F32 vector) and a controller's
    /// down projection (BF16 matrix, packed in quarters), all on a core layer.
    fn names(st: &SafeTensors) -> [String; 3] {
        let core = (0..64).find(|l| st.header.get(&format!("model.llm.layers.{l}.controllers.mlp.down_weight")).is_some()).unwrap();
        let p = format!("model.llm.layers.{core}.");
        [format!("{p}mlp.gate.weight"), format!("{p}mlp.gate.bias"), format!("{p}controllers.mlp.down_weight")]
    }

    fn logits_bits(eng: &Engine, prefill: bool) -> Vec<Vec<u32>> {
        let n = TOKENS.len();
        let mut out = Vec::new();
        if prefill {
            let f = eng.prefiller(n, n).unwrap();
            let mut s = eng.session(n).unwrap();
            eng.prefill(&f, &mut s, &TOKENS, Some(0..n), false).unwrap();
            for i in 0..n {
                out.push(eng.pf_logits(&f, i).iter().map(|x| x.to_bits()).collect());
            }
        } else {
            let mut s = eng.session(n).unwrap();
            for &t in &TOKENS {
                eng.step(&mut s, t, true, false).unwrap();
                out.push(eng.logits().iter().map(|x| x.to_bits()).collect());
            }
        }
        out
    }

    /// A1: replaced BF16 matrices (a router W, a controller D) and an F32 vector (a router bias) reach the GPU's
    /// weights, raw and under the pack: the tensor is the replacement's bytes in its own buffer, with no `px`;
    /// every other tensor is placed as without the edit. A changed edit moves the logits, the same with and without
    /// the pack, decoding and prefilling; its own bytes as the replacement move nothing.
    #[test]
    fn gpu_replacements_reach_the_weights_packed_and_raw() {
        let json = crate::reference::forward::tests::mid_config();
        crate::pack::tests::with_model_pack(&crate::reference::forward::tests::tiny_model_of(&json), |model, pack| {
            let st = SafeTensors::open(model).unwrap();
            let cfg = crate::reference::config::TextConfig::from_json(&json).unwrap();
            let pk = crate::pack::Pack::open(pack).unwrap();
            let src: &dyn crate::reference::weights::Bf16Source = &pk;
            let ns = names(&st);
            let infos: Vec<TensorInfo> = ns.iter().map(|n| st.header.get(n).unwrap().clone()).collect();
            assert!(pk.get(&ns[0]).unwrap().coded && pk.get(&ns[2]).unwrap().coded, "the pack codes the router W and the controller D");
            let ed = edit_of(ns.iter().zip(&infos).map(|(n, t)| (n.clone(), changed(&st, t))).collect());
            let noop = edit_of(ns.iter().zip(&infos).map(|(n, t)| (n.clone(), own(&st, t))).collect());
            let mut runs: Vec<(Vec<Vec<u32>>, Vec<Vec<u32>>)> = Vec::new();
            for (e, packed) in [(None, false), (None, true), (Some(&ed), false), (Some(&ed), true), (Some(&noop), false), (Some(&noop), true)] {
                let rw = Weights::with_source_edit(&st, cfg.clone(), packed.then_some(src), e).unwrap();
                let eng = Engine::with_pack(&st, &rw, KvFormat::F32, packed.then_some(&pk)).unwrap();
                let plain_rw = Weights::with_source(&st, cfg.clone(), packed.then_some(src)).unwrap();
                let plain = Engine::with_pack(&st, &plain_rw, KvFormat::F32, packed.then_some(&pk)).unwrap();
                let core = (0..cfg.n_layers).find(|&l| cfg.in_core(l)).unwrap();
                let (l, pl) = (&eng.w.layers[core], &plain.w.layers[core]);
                let got = [l.router, l.router_bias, l.controllers.as_ref().unwrap()[3].down];
                let before = [pl.router, pl.router_bias, pl.controllers.as_ref().unwrap()[3].down];
                for (i, (t, t0)) in got.iter().zip(&before).enumerate() {
                    match e {
                        Some(e) => {
                            let want = e.replace[&ns[i]].bytes;
                            assert!(t.px.is_none() && t.off == 0 && t.bytes == want.len(), "{}: placed raw at 0 of its own buffer", ns[i]);
                            assert!(t.buf >= plain.w.bufs.len(), "{}: in a buffer of its own", ns[i]);
                            assert_eq!(crate::metal::buffer_slice::<u8>(eng.w.buf(t), t.bytes), want, "{}: the replacement's bytes", ns[i]);
                        }
                        None => assert_eq!(t, t0),
                    }
                }
                assert_eq!(packed, before[0].px.is_some() && before[2].px.is_some());
                // Every tensor not replaced is where it was.
                assert_eq!((l.wq, l.wo, l.w13.data, l.mlp_norm), (pl.wq, pl.wo, pl.w13.data, pl.mlp_norm));
                assert_eq!((eng.w.embed, eng.w.unembed), (plain.w.embed, plain.w.unembed));
                assert_eq!(eng.w.bufs.len(), plain.w.bufs.len() + e.map_or(0, |e| e.replace.len()));
                assert_eq!(rw.edit.is_some(), e.is_some());
                runs.push((logits_bits(&eng, false), logits_bits(&eng, true)));
            }
            let (base, base_px, ed_raw, ed_px, noop_raw, noop_px) = (&runs[0], &runs[1], &runs[2], &runs[3], &runs[4], &runs[5]);
            assert_eq!(base, base_px, "the pack changes nothing");
            assert_eq!(ed_raw, ed_px, "the edit is the same edit packed and raw");
            assert_ne!(ed_raw.0, base.0, "the edit moves the decode logits");
            assert_ne!(ed_raw.1, base.1, "the edit moves the prefill logits");
            assert_eq!(noop_raw, base, "a no-op edit changes nothing (raw)");
            assert_eq!(noop_px, base, "a no-op edit changes nothing (packed)");
        });
    }

    /// The edited GPU engine against the CPU reference with the same edit, token by token with the edited
    /// reference's experts forced: every kernel on its own inputs (`check_token`, what `--check-kernels` runs, the
    /// checker carrying the edit) and the logits, as `gpu_forward_matches_the_reference_on_the_tiny_model` checks
    /// the plain engine. The edit moves the reference's logits.
    #[test]
    fn gpu_edited_kernels_match_the_edited_reference() {
        use crate::gpu::check::{check_token, diff};
        use crate::reference::forward::Reference;
        crate::reference::forward::tests::with_tiny(|st, cfg| {
            let ns = names(st);
            let ed = edit_of(ns.iter().map(|n| (n.clone(), changed(st, st.header.get(n).unwrap()))).collect());
            let rw = Weights::with_source_edit(st, cfg.clone(), None, Some(&ed)).unwrap();
            let eng = Engine::new(st, &rw).unwrap();
            let mut rf = Reference::new(Weights::with_source_edit(st, cfg.clone(), None, Some(&ed)).unwrap(), false);
            rf.route_log = Some(std::sync::Mutex::new(crate::routes::Routes::default()));
            let plain = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            let (mut cs, mut ps) = (rf.session(), plain.session());
            let mut cpu = Vec::new();
            let mut moved = false;
            for &t in &TOKENS {
                let l = rf.logits(&rf.forward(&mut cs, &[t], None).0);
                moved |= l != plain.logits(&plain.forward(&mut ps, &[t], None).0);
                cpu.push(l);
            }
            assert!(moved, "the edit moves the reference's logits");
            let routes = rf.route_log.take().unwrap().into_inner().unwrap();
            let checker = Reference::new(Weights::with_source_edit(st, cfg.clone(), None, Some(&ed)).unwrap(), false);
            let mut s = eng.session(TOKENS.len()).unwrap();
            s.forced = routes.to_map(None);
            for (p, &t) in TOKENS.iter().enumerate() {
                eng.step(&mut s, t, true, false).unwrap();
                let ck = check_token(&eng, &checker, &s, t, true).unwrap();
                assert_eq!(ck.exact_failures(), 0, "position {p}: {}", ck.to_json()["exact"]);
                let d = diff(eng.logits(), &cpu[p]);
                assert!(d.max_abs < 1e-4, "position {p} logits: {d:?}");
            }
        });
    }

    /// An unread replacement is refused: a reference view that does not carry the engine's edit, and an edit whose
    /// tensor the engine never places.
    #[test]
    fn gpu_an_unread_or_mismatched_replacement_is_refused() {
        crate::reference::forward::tests::with_tiny(|st, cfg| {
            let ns = names(st);
            let ed = edit_of(HashMap::from([(ns[1].clone(), changed(st, st.header.get(&ns[1]).unwrap()))]));
            let plain = Weights::new(st, cfg.clone()).unwrap();
            let gpu = crate::metal::Gpu::new().unwrap();
            let err = super::super::weights::GpuWeights::new(&gpu, st, &plain, None, Some(&ed)).err().unwrap();
            assert!(err.contains("different edit"), "{err}");
            // A name no placement reads (the tiny model's expert amax vector is read by the reference's decoder only).
            let amax = (0..cfg.n_layers)
                .map(|l| format!("model.llm.layers.{l}.mlp.experts.w13_weight_amax"))
                .find(|n| st.header.get(n).is_some())
                .expect("an NVFP4 layer");
            let odd = edit_of(HashMap::from([(amax.clone(), own(st, st.header.get(&amax).unwrap()))]));
            let err = Weights::with_source_edit(st, cfg.clone(), None, Some(&odd)).err().unwrap();
            assert!(err.contains("gate_delete only"), "{err}");
            let mut bufs = Vec::new();
            let odd = edit_of(HashMap::from([(amax.clone(), own(st, st.header.get(&amax).unwrap()))]));
            let placed = super::Placed::new(&gpu, &odd, &mut bufs).unwrap();
            let err = placed.all_read().err().unwrap();
            assert!(err.contains("never reads") && err.contains(&amax), "{err}");
            let _ = placed.get(&amax);
            placed.all_read().unwrap();
        });
    }
}
