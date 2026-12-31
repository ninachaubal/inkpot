//! P1: Metal GPU tests for runtime low-rank cartridges & live knobs (macOS).
//!
//! Verifies on `tiny_model` (raw) and `mid_config` (raw AND `--pack`):
//! 1. Zero-multiplier cartridge (`knob=0.0`) is bit-identical to unmodified `Engine` (decode & prefill).
//! 2. All 12 Tier-A + Tier-B target families active together match CPU `Reference` on:
//!    - 1-row decode (`step_with_adapter`),
//!    - batched prefill (`prefill_with_adapter`),
//!    - B-row batched decode (`step_rows_with_adapter`),
//!    both raw and under `--pack`!
//! 3. Each of the 12 target families individually moves Metal logits and matches CPU `Reference`!

use std::collections::BTreeMap;
use std::sync::Mutex;

use super::cartridge::GpuCartridge;
use super::check::diff;
use super::engine::{Engine, KvFormat};
use crate::cartridge::{Cartridge, CtlSlot, Target, synthetic_all_targets_cartridge};
use crate::reference::config::TextConfig;
use crate::reference::forward::Reference;
use crate::reference::forward::tests::{mid_config, tiny_model_of, with_tiny};
use crate::reference::weights::{Bf16Source, Weights};
use crate::routes::Routes;
use crate::safetensors::SafeTensors;

const TOKENS: [u32; 12] = [3, 17, 5, 36, 0, 22, 9, 9, 14, 30, 1, 2];

#[test]
fn gpu_cartridge_zero_is_bit_identical_and_all_12_targets_match_reference() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg.clone()).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let pf = eng.prefiller(12, 12).unwrap();

        // 1. Unmodified base logits (decode and prefill)
        let mut s_base_d = eng.session(16).unwrap();
        let mut base_dec = Vec::new();
        for &tok in &TOKENS {
            eng.step(&mut s_base_d, tok, true, false).unwrap();
            base_dec.push(eng.logits().iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
        let mut s_base_p = eng.session(16).unwrap();
        eng.prefill(&pf, &mut s_base_p, &TOKENS, Some(0..TOKENS.len()), false).unwrap();
        let base_pf: Vec<Vec<u32>> = (0..TOKENS.len())
            .map(|i| eng.pf_logits(&pf, i).iter().map(|x| x.to_bits()).collect())
            .collect();

        // 2. Zero-multiplier cartridge -> bit-identical to unmodified!
        let mut cart_zero = synthetic_all_targets_cartridge(&cfg);
        cart_zero.base_terms.clear();
        let gc_zero = GpuCartridge::upload(&eng.gpu, &cart_zero).unwrap();
        let gad_zero = gc_zero
            .activate(&BTreeMap::from([("warmth".into(), 0.0), ("economy".into(), 0.0)]))
            .unwrap();
        assert!(gad_zero.is_empty() && gad_zero.variant_key == 0);
        let mut s_zd = eng.session(16).unwrap();
        for (i, &tok) in TOKENS.iter().enumerate() {
            eng.step_with_adapter(&mut s_zd, tok, true, false, Some(&gad_zero)).unwrap();
            let bits: Vec<u32> = eng.logits().iter().map(|x| x.to_bits()).collect();
            assert_eq!(bits, base_dec[i], "zero knob decode differed at pos {i}");
        }
        let mut s_zp = eng.session(16).unwrap();
        eng.prefill_with_adapter(&pf, &mut s_zp, &TOKENS, Some(0..TOKENS.len()), false, Some(&gad_zero))
            .unwrap();
        for i in 0..TOKENS.len() {
            let bits: Vec<u32> = eng.pf_logits(&pf, i).iter().map(|x| x.to_bits()).collect();
            assert_eq!(bits, base_pf[i], "zero knob prefill differed at pos {i}");
        }

        // 3. Full all-12-targets cartridge + live knobs: GPU decode, GPU prefill, and GPU B-row decode
        //    match CPU Reference (with forced routes)!
        let cart = synthetic_all_targets_cartridge(&cfg);
        let overrides = BTreeMap::from([("warmth".into(), 1.0f32), ("economy".into(), 0.75f32)]);
        let cpu_ad = cart.activate(&overrides).unwrap();
        let mut rf = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
        rf.route_log = Some(Mutex::new(Routes::default()));
        rf.adapter = Some(cpu_ad);
        let mut cs = rf.session();
        let (hid, _) = rf.forward(&mut cs, &TOKENS, None);
        let cpu_logits = rf.logits(&hid);
        let uv = cfg.unpadded_vocab;
        let routes = rf.route_log.take().unwrap().into_inner().unwrap();

        let gc = GpuCartridge::upload(&eng.gpu, &cart).unwrap();
        let gad = gc.activate(&overrides).unwrap();
        assert_eq!(gad.variant_key, rf.adapter.as_ref().unwrap().variant_key);

        // 3a. GPU 1-row decode
        let mut sd = eng.session(16).unwrap();
        sd.forced = routes.to_map(None);
        let mut gpu_dec_bits = Vec::new();
        for (p, &tok) in TOKENS.iter().enumerate() {
            eng.step_with_adapter(&mut sd, tok, true, false, Some(&gad)).unwrap();
            let d = diff(eng.logits(), &cpu_logits[p * uv..(p + 1) * uv]);
            assert!(d.max_abs < 2e-4, "decode pos {p} vs ref: {d:?}");
            gpu_dec_bits.push(eng.logits().iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
        assert_ne!(gpu_dec_bits, base_dec, "active cartridge must move GPU decode logits");

        // 3b. GPU batched prefill
        let mut sp = eng.session(16).unwrap();
        sp.forced = routes.to_map(None);
        eng.prefill_with_adapter(&pf, &mut sp, &TOKENS, Some(0..TOKENS.len()), false, Some(&gad))
            .unwrap();
        for p in 0..TOKENS.len() {
            let d = diff(eng.pf_logits(&pf, p), &cpu_logits[p * uv..(p + 1) * uv]);
            assert!(d.max_abs < 2e-4, "prefill pos {p} vs ref: {d:?}");
        }

        // 3c. GPU B-row decode (B=2 identical streams) matches solo 1-row decode bit-for-bit!
        let rows = eng.rows(2).unwrap();
        let mut s0 = eng.session(16).unwrap();
        let mut s1 = eng.session(16).unwrap();
        s0.forced = routes.to_map(None);
        s1.forced = routes.to_map(None);
        for (p, &tok) in TOKENS.iter().enumerate() {
            let mut ss = [&mut s0, &mut s1];
            eng.step_rows_with_adapter(&rows, &mut ss, &[tok, tok], true, false, Some(&gad))
                .unwrap();
            let b0: Vec<u32> = rows.logits(&eng, 0).iter().map(|x| x.to_bits()).collect();
            let b1: Vec<u32> = rows.logits(&eng, 1).iter().map(|x| x.to_bits()).collect();
            assert_eq!(b0, gpu_dec_bits[p], "B-row row 0 vs solo decode at pos {p}");
            assert_eq!(b1, gpu_dec_bits[p], "B-row row 1 vs solo decode at pos {p}");
        }

        // 4. Each of the 12 target families individually matches CPU Reference on both decode & prefill!
        let full_l = (0..cfg.n_layers).find(|&l| !cfg.local[l]).unwrap();
        let core_l = cfg.core_start;
        let individual: [(usize, Target); 12] = [
            (0, Target::AttnWq),
            (0, Target::AttnWk),
            (0, Target::AttnWv),
            (0, Target::AttnWr),
            (0, Target::AttnWo),
            (0, Target::AttnGate),
            (0, Target::AttnSink),
            (full_l, Target::AttnKConvProj),
            (core_l, Target::CtrlDown(CtlSlot::Attn)),
            (core_l, Target::CtrlForget(CtlSlot::K)),
            (core_l, Target::CtrlGain(CtlSlot::Mlp)),
            (core_l, Target::MlpRouter),
        ];
        for (layer, target) in individual {
            let mut single = Cartridge {
                manifest: cart.manifest.clone(),
                source_path: cart.source_path.clone(),
                peft_meta: None,
                base_terms: BTreeMap::from([((layer, target), cart.base_terms[&(layer, target)].clone())]),
                knobs: BTreeMap::new(),
                knobs_metadata: vec![],
                has_tier_b: target.is_tier_b(),
                n_layers: cfg.n_layers,
            };
            single.manifest.default_knobs.clear();
            let cad = single.activate(&BTreeMap::new()).unwrap();
            let mut r1 = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            r1.route_log = Some(Mutex::new(Routes::default()));
            r1.adapter = Some(cad);
            let mut s1 = r1.session();
            let (h1, _) = r1.forward(&mut s1, &TOKENS, None);
            let l1 = r1.logits(&h1);
            let rt = r1.route_log.take().unwrap().into_inner().unwrap();

            let gc1 = GpuCartridge::upload(&eng.gpu, &single).unwrap();
            let gad1 = gc1.activate(&BTreeMap::new()).unwrap();

            // Decode check
            let mut sd1 = eng.session(16).unwrap();
            sd1.forced = rt.to_map(None);
            let mut moved = false;
            for (p, &tok) in TOKENS.iter().enumerate() {
                eng.step_with_adapter(&mut sd1, tok, true, false, Some(&gad1)).unwrap();
                let d = diff(eng.logits(), &l1[p * uv..(p + 1) * uv]);
                assert!(d.max_abs < 2e-4, "target {target:?} L{layer} decode pos {p}: {d:?}");
                moved |= eng.logits().iter().map(|x| x.to_bits()).collect::<Vec<_>>() != base_dec[p];
            }
            assert!(moved, "target {target:?} L{layer} did not move GPU logits");

            // Prefill check
            let mut sp1 = eng.session(16).unwrap();
            sp1.forced = rt.to_map(None);
            eng.prefill_with_adapter(&pf, &mut sp1, &TOKENS, Some(0..TOKENS.len()), false, Some(&gad1))
                .unwrap();
            for p in 0..TOKENS.len() {
                let d = diff(eng.pf_logits(&pf, p), &l1[p * uv..(p + 1) * uv]);
                assert!(d.max_abs < 2e-4, "target {target:?} L{layer} prefill pos {p}: {d:?}");
            }
        }
    });
}

#[test]
fn gpu_cartridge_packed_matches_raw_bit_for_bit() {
    let json = mid_config();
    crate::pack::tests::with_model_pack(&tiny_model_of(&json), |model, pack| {
        let st = SafeTensors::open(model).unwrap();
        let cfg = TextConfig::from_json(&json).unwrap();
        let pk = crate::pack::Pack::open(pack).unwrap();
        let src: &dyn Bf16Source = &pk;

        let rw_raw = Weights::new(&st, cfg.clone()).unwrap();
        let rw_pk = Weights::with_source(&st, cfg.clone(), Some(src)).unwrap();
        let eng_raw = Engine::with_pack(&st, &rw_raw, KvFormat::F32, None).unwrap();
        let eng_pk = Engine::with_pack(&st, &rw_pk, KvFormat::F32, Some(&pk)).unwrap();

        let cart = synthetic_all_targets_cartridge(&cfg);
        let overrides = BTreeMap::from([("warmth".into(), 1.0f32), ("economy".into(), 0.5f32)]);
        let gad_raw = GpuCartridge::upload(&eng_raw.gpu, &cart).unwrap().activate(&overrides).unwrap();
        let gad_pk = GpuCartridge::upload(&eng_pk.gpu, &cart).unwrap().activate(&overrides).unwrap();

        // Decode: packed vs raw bit-identical!
        let mut sr = eng_raw.session(16).unwrap();
        let mut sp = eng_pk.session(16).unwrap();
        let mut solo_pk = Vec::new();
        for (i, &tok) in TOKENS.iter().enumerate() {
            eng_raw.step_with_adapter(&mut sr, tok, true, false, Some(&gad_raw)).unwrap();
            eng_pk.step_with_adapter(&mut sp, tok, true, false, Some(&gad_pk)).unwrap();
            let br: Vec<u32> = eng_raw.logits().iter().map(|x| x.to_bits()).collect();
            let bp: Vec<u32> = eng_pk.logits().iter().map(|x| x.to_bits()).collect();
            assert_eq!(br, bp, "packed vs raw decode with cartridge at pos {i}");
            solo_pk.push(bp);
        }

        // B-row decode on packed (exercises gemv_px_rows on adapted wo_ud + Twin::Grid controllers + Twin::Router)!
        let rows = eng_pk.rows(2).unwrap();
        let mut s0 = eng_pk.session(16).unwrap();
        let mut s1 = eng_pk.session(16).unwrap();
        for (i, &tok) in TOKENS.iter().enumerate() {
            let mut ss = [&mut s0, &mut s1];
            eng_pk.step_rows_with_adapter(&rows, &mut ss, &[tok, tok], true, false, Some(&gad_pk))
                .unwrap();
            let b0: Vec<u32> = rows.logits(&eng_pk, 0).iter().map(|x| x.to_bits()).collect();
            let b1: Vec<u32> = rows.logits(&eng_pk, 1).iter().map(|x| x.to_bits()).collect();
            assert_eq!(b0, solo_pk[i], "packed B-row row 0 vs solo at pos {i}");
            assert_eq!(b1, solo_pk[i], "packed B-row row 1 vs solo at pos {i}");
        }

        // Prefill: packed vs raw bit-identical!
        let pf_r = eng_raw.prefiller(12, 12).unwrap();
        let pf_p = eng_pk.prefiller(12, 12).unwrap();
        let mut srp = eng_raw.session(16).unwrap();
        let mut spp = eng_pk.session(16).unwrap();
        eng_raw.prefill_with_adapter(&pf_r, &mut srp, &TOKENS, Some(0..TOKENS.len()), false, Some(&gad_raw)).unwrap();
        eng_pk.prefill_with_adapter(&pf_p, &mut spp, &TOKENS, Some(0..TOKENS.len()), false, Some(&gad_pk)).unwrap();
        for i in 0..TOKENS.len() {
            let br: Vec<u32> = eng_raw.pf_logits(&pf_r, i).iter().map(|x| x.to_bits()).collect();
            let bp: Vec<u32> = eng_pk.pf_logits(&pf_p, i).iter().map(|x| x.to_bits()).collect();
            assert_eq!(br, bp, "packed vs raw prefill with cartridge at pos {i}");
        }

        // L12: B = 4 (>= 3, exercising gemv_px_rowsq/rowsp on adapted wo_ud!) with 4 distinct token
        // streams matches each stream's solo 1-row decode bit-for-bit!
        let streams_toks: [[u32; 6]; 4] = [
            [3, 17, 5, 36, 0, 22],
            [9, 14, 30, 1, 2, 7],
            [11, 4, 25, 8, 19, 3],
            [20, 6, 13, 29, 10, 5],
        ];
        let mut solo_bits: Vec<Vec<Vec<u32>>> = Vec::new();
        for toks in &streams_toks {
            let mut ss = eng_pk.session(16).unwrap();
            let mut per_pos = Vec::new();
            for &tok in toks {
                eng_pk.step_with_adapter(&mut ss, tok, true, false, Some(&gad_pk)).unwrap();
                per_pos.push(eng_pk.logits().iter().map(|x| x.to_bits()).collect());
            }
            solo_bits.push(per_pos);
        }
        let rows4 = eng_pk.rows(4).unwrap();
        let mut s0 = eng_pk.session(16).unwrap();
        let mut s1 = eng_pk.session(16).unwrap();
        let mut s2 = eng_pk.session(16).unwrap();
        let mut s3 = eng_pk.session(16).unwrap();
        for pos in 0..6 {
            let mut ss = [&mut s0, &mut s1, &mut s2, &mut s3];
            let step_toks = [
                streams_toks[0][pos],
                streams_toks[1][pos],
                streams_toks[2][pos],
                streams_toks[3][pos],
            ];
            eng_pk
                .step_rows_with_adapter(&rows4, &mut ss, &step_toks, true, false, Some(&gad_pk))
                .unwrap();
            for r in 0..4 {
                let got: Vec<u32> = rows4.logits(&eng_pk, r).iter().map(|x| x.to_bits()).collect();
                assert_eq!(got, solo_bits[r][pos], "packed B=4 stream {r} pos {pos} vs solo");
            }
        }
    });
}

/// L12 + M1 + N2:
/// 1. rank = 16 (> 8, multi-threadgroup-column `lora_a`) matches CPU Reference across decode, prefill, and B=4 decode.
/// 2. Large controller gate activations (`|x| > 60`, past Metal's ~44.36 raw `tanh` overflow) stay finite and match CPU Reference.
/// 3. `NaN` injected into a controller LoRA propagates as `NaN` through `safe_tanh` (never silently clamped to -1).
#[test]
fn gpu_cartridge_rank16_and_safe_tanh_overflow_and_nan_passthrough() {
    use crate::cartridge::{CharacterManifest, FactorData, LoraPair};

    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg.clone()).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let pf = eng.prefiller(8, 8).unwrap();
        let uv = cfg.unpadded_vocab;
        let core_l = cfg.core_start;

        // 1. rank = 16 (> 8) across Tier-A (wo) and Tier-B (controller gain)
        let make_r16 = |layer: usize, target: Target, seed_in: u64, scale: f32| -> LoraPair {
            let (out_d, in_d) = target.dims(&cfg, layer).unwrap();
            let rank = 16usize;
            let mut rng = seed_in;
            let mut next_f = || -> f32 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((rng >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0) * 0.08
            };
            let a = FactorData::F32((0..rank * in_d).map(|_| next_f()).collect());
            let b = FactorData::F32((0..out_d * rank).map(|_| next_f()).collect());
            LoraPair { a, b, rank, in_dim: in_d, out_dim: out_d, base_scale: scale, peft_scale: scale }
        };

        let mut base_terms = BTreeMap::new();
        base_terms.insert((core_l, Target::AttnWo), vec![make_r16(core_l, Target::AttnWo, 0x1111, 0.5)]);
        base_terms.insert(
            (core_l, Target::CtrlGain(CtlSlot::Attn)),
            vec![make_r16(core_l, Target::CtrlGain(CtlSlot::Attn), 0x2222, 0.5)],
        );
        let cart_r16 = Cartridge {
            manifest: CharacterManifest {
                id: "rank16".into(),
                name: "rank16".into(),
                description: String::new(),
                target_trunk: None,
                system_prompt: None,
                scale: 1.0,
                default_knobs: BTreeMap::new(),
            },
            source_path: std::path::PathBuf::from("synthetic"),
            peft_meta: None,
            base_terms,
            knobs: BTreeMap::new(),
            knobs_metadata: vec![],
            has_tier_b: true,
            n_layers: cfg.n_layers,
        };
        let toks = &TOKENS[..8];
        let mut rf = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
        rf.route_log = Some(Mutex::new(Routes::default()));
        rf.adapter = Some(cart_r16.activate(&BTreeMap::new()).unwrap());
        let mut cs = rf.session();
        let (hid, _) = rf.forward(&mut cs, toks, None);
        let cpu_logits = rf.logits(&hid);
        let routes = rf.route_log.take().unwrap().into_inner().unwrap();

        let gad = GpuCartridge::upload(&eng.gpu, &cart_r16).unwrap().activate(&BTreeMap::new()).unwrap();
        let mut sd = eng.session(16).unwrap();
        sd.forced = routes.to_map(None);
        let mut solo_bits = Vec::new();
        for (p, &tok) in toks.iter().enumerate() {
            eng.step_with_adapter(&mut sd, tok, true, false, Some(&gad)).unwrap();
            let d = diff(eng.logits(), &cpu_logits[p * uv..(p + 1) * uv]);
            assert!(d.max_abs < 2e-4, "rank=16 decode pos {p} vs ref: {d:?}");
            solo_bits.push(eng.logits().iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
        let mut sp = eng.session(16).unwrap();
        sp.forced = routes.to_map(None);
        eng.prefill_with_adapter(&pf, &mut sp, toks, Some(0..toks.len()), false, Some(&gad)).unwrap();
        for p in 0..toks.len() {
            let d = diff(eng.pf_logits(&pf, p), &cpu_logits[p * uv..(p + 1) * uv]);
            assert!(d.max_abs < 2e-4, "rank=16 prefill pos {p} vs ref: {d:?}");
        }
        // B=4 decode with rank=16 matches solo bit-for-bit
        let rows4 = eng.rows(4).unwrap();
        let mut s0 = eng.session(16).unwrap();
        let mut s1 = eng.session(16).unwrap();
        let mut s2 = eng.session(16).unwrap();
        let mut s3 = eng.session(16).unwrap();
        for s in [&mut s0, &mut s1, &mut s2, &mut s3] {
            s.forced = routes.to_map(None);
        }
        for (p, &tok) in toks.iter().enumerate() {
            let mut ss = [&mut s0, &mut s1, &mut s2, &mut s3];
            eng.step_rows_with_adapter(&rows4, &mut ss, &[tok; 4], true, false, Some(&gad)).unwrap();
            for r in 0..4 {
                let got: Vec<u32> = rows4.logits(&eng, r).iter().map(|x| x.to_bits()).collect();
                assert_eq!(got, solo_bits[p], "rank=16 B=4 row {r} pos {p}");
            }
        }

        // 2. N2: Huge controller forget/gain activations (|x| >> 44.36) stay finite & match CPU Reference
        let (out_d, in_d) = Target::CtrlForget(CtlSlot::Attn).dims(&cfg, core_l).unwrap();
        let big_pair = LoraPair {
            a: FactorData::F32(vec![20.0f32; in_d]),
            b: FactorData::F32(vec![20.0f32; out_d]),
            rank: 1,
            in_dim: in_d,
            out_dim: out_d,
            base_scale: 1.0,
            peft_scale: 1.0,
        };
        let cart_big = Cartridge {
            manifest: cart_r16.manifest.clone(),
            source_path: cart_r16.source_path.clone(),
            peft_meta: None,
            base_terms: BTreeMap::from([((core_l, Target::CtrlForget(CtlSlot::Attn)), vec![big_pair])]),
            knobs: BTreeMap::new(),
            knobs_metadata: vec![],
            has_tier_b: true,
            n_layers: cfg.n_layers,
        };
        let mut rf_big = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
        rf_big.route_log = Some(Mutex::new(Routes::default()));
        rf_big.adapter = Some(cart_big.activate(&BTreeMap::new()).unwrap());
        let mut cs_big = rf_big.session();
        let (h_big, _) = rf_big.forward(&mut cs_big, &toks[..3], None);
        let l_big = rf_big.logits(&h_big);
        let rt_big = rf_big.route_log.take().unwrap().into_inner().unwrap();

        let gad_big = GpuCartridge::upload(&eng.gpu, &cart_big).unwrap().activate(&BTreeMap::new()).unwrap();
        let mut s_big = eng.session(8).unwrap();
        s_big.forced = rt_big.to_map(None);
        for (p, &tok) in toks[..3].iter().enumerate() {
            eng.step_with_adapter(&mut s_big, tok, true, false, Some(&gad_big)).unwrap();
            assert!(eng.logits().iter().all(|x| x.is_finite()), "large controller activation must stay finite at pos {p}");
            let d = diff(eng.logits(), &l_big[p * uv..(p + 1) * uv]);
            assert!(d.max_abs < 5e-4, "large controller activation vs ref pos {p}: {d:?}");
        }

        // 3. M1: NaN injected into a controller LoRA propagates as NaN through safe_tanh (not swallowed!)
        let nan_pair = LoraPair {
            a: FactorData::F32(vec![1.0f32; in_d]),
            b: FactorData::F32(vec![f32::NAN; out_d]),
            rank: 1,
            in_dim: in_d,
            out_dim: out_d,
            base_scale: 1.0,
            peft_scale: 1.0,
        };
        let cart_nan = Cartridge {
            manifest: cart_r16.manifest.clone(),
            source_path: cart_r16.source_path.clone(),
            peft_meta: None,
            base_terms: BTreeMap::from([((core_l, Target::CtrlForget(CtlSlot::Attn)), vec![nan_pair])]),
            knobs: BTreeMap::new(),
            knobs_metadata: vec![],
            has_tier_b: true,
            n_layers: cfg.n_layers,
        };
        let gad_nan = GpuCartridge::upload(&eng.gpu, &cart_nan).unwrap().activate(&BTreeMap::new()).unwrap();
        let mut s_nan = eng.session(8).unwrap();
        eng.step_with_adapter(&mut s_nan, toks[0], true, false, Some(&gad_nan)).unwrap();
        assert!(
            eng.logits().iter().any(|x| x.is_nan()),
            "M1 regression: NaN in controller pre-activation must propagate through safe_tanh to logits"
        );
    });
}

#[test]
fn gpu_cartridge_verify_rows_with_adapter_matches_solo_bit_for_bit() {
    let json = mid_config();
    crate::pack::tests::with_model_pack(&tiny_model_of(&json), |model, pack| {
        let st = SafeTensors::open(model).unwrap();
        let cfg = TextConfig::from_json(&json).unwrap();
        let pk = crate::pack::Pack::open(pack).unwrap();
        let src: &dyn Bf16Source = &pk;

        let rw_raw = Weights::new(&st, cfg.clone()).unwrap();
        let rw_pk = Weights::with_source(&st, cfg.clone(), Some(src)).unwrap();
        let eng_raw = Engine::with_pack(&st, &rw_raw, KvFormat::F32, None).unwrap();
        let eng_pk = Engine::with_pack(&st, &rw_pk, KvFormat::F32, Some(&pk)).unwrap();

        let cart = synthetic_all_targets_cartridge(&cfg);
        let overrides = BTreeMap::from([("warmth".into(), 1.0f32), ("economy".into(), 0.75f32)]);

        for (label, eng) in [("raw", &eng_raw), ("packed", &eng_pk)] {
            let gad = GpuCartridge::upload(&eng.gpu, &cart).unwrap().activate(&overrides).unwrap();
            let v = eng.verifier(8, "a2").unwrap();

            // Reference solo 1-row trace over all 12 tokens.
            let mut solo = eng.session(24).unwrap();
            let mut solo_bits = Vec::new();
            let mut solo_digests = Vec::new();
            for &tok in &TOKENS {
                eng.step_with_adapter(&mut solo, tok, true, false, Some(&gad)).unwrap();
                solo_bits.push(eng.logits().iter().map(|x| x.to_bits()).collect::<Vec<_>>());
                solo_digests.push(eng.state_digest(&solo));
            }

            // Exercise verify_rows_with_adapter + commit_rows across partial & full commits
            // (including rollbacks with a < n - 1 and full accepts with a == n - 1) + continuation!
            for (n_verify, commit_a) in [(4usize, 0usize), (4, 2), (4, 3), (6, 1), (6, 5)] {
                let mut sv = eng.session_verify(24, 8).unwrap();
                // Prime 3 prefix positions first so conv parities & KV are non-trivial.
                for &tok in &TOKENS[..3] {
                    eng.step_with_adapter(&mut sv, tok, true, false, Some(&gad)).unwrap();
                }
                let p0 = sv.pos;
                // Feed [TOKENS[p0], ..., TOKENS[p0 + commit_a], bogus rejected drafts...].
                let mut batch = Vec::with_capacity(n_verify);
                for j in 0..n_verify {
                    if j <= commit_a {
                        batch.push(TOKENS[p0 + j]);
                    } else {
                        batch.push((TOKENS[p0 + j] + 7) % cfg.unpadded_vocab as u32);
                    }
                }
                let (_, outs) = eng
                    .verify_rows_with_adapter(&v, &mut sv, &batch, false, false, Some(&gad))
                    .unwrap();
                for j in 0..=commit_a {
                    let got: Vec<u32> = v.logits(eng, j).iter().map(|x| x.to_bits()).collect();
                    assert_eq!(
                        got,
                        solo_bits[p0 + j],
                        "{label} (n={n_verify}, a={commit_a}) verify row {j} logits diverged from solo"
                    );
                    assert_eq!(
                        outs[j].argmax.0,
                        solo_bits[p0 + j]
                            .iter()
                            .enumerate()
                            .max_by(|a, b| f32::from_bits(*a.1).total_cmp(&f32::from_bits(*b.1)).then(b.0.cmp(&a.0)))
                            .unwrap()
                            .0 as u32
                    );
                }
                eng.commit_rows(&v, &mut sv, commit_a).unwrap();
                assert_eq!(sv.pos, p0 + commit_a + 1);
                assert_eq!(
                    eng.state_digest(&sv),
                    solo_digests[p0 + commit_a],
                    "{label} (n={n_verify}, a={commit_a}) committed state digest diverged from solo"
                );
                // Step remaining tokens after rollback to prove KV & conv parities remain bit-exact!
                for pos in sv.pos..TOKENS.len() {
                    eng.step_with_adapter(&mut sv, TOKENS[pos], true, false, Some(&gad)).unwrap();
                    let got: Vec<u32> = eng.logits().iter().map(|x| x.to_bits()).collect();
                    assert_eq!(
                        got, solo_bits[pos],
                        "{label} (n={n_verify}, a={commit_a}) post-rollback step pos {pos} diverged"
                    );
                }
            }
        }
    });
}
