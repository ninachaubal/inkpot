//! G2's decode kernels against the ones they replace, bit for bit, on the seven-layer synthetic model
//! (`reference::forward::tests`): the same tokens through both, every visit's intermediates and the
//! logits compared as bits.

use super::engine::{Engine, KvFormat};
use crate::reference::forward::tests::with_tiny;
use crate::reference::weights::Weights;

const TOKENS: [u32; 20] = [3, 17, 5, 36, 0, 22, 9, 9, 14, 30, 1, 2, 27, 8, 33, 19, 4, 11, 25, 6];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `attention_gqa` (a KV head's query heads in one threadgroup) gives `attention_split`'s
/// bits: every visit's attention output and gated output and the logits at every position, with the
/// keys in one threadgroup and split every 3 keys (the merge), in both KV formats. The sliding window
/// of 6 wraps and the full layers' bias extent of 8 runs out within the 20 tokens. Z1: attention_gqa0 (the
/// kernel before Z1's E1, INKPOT_ATTN=gqa0) as well.
#[test]
fn gpu_gqa_attention_is_attention_split_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg.clone()).unwrap();
        for kv in [KvFormat::F32, KvFormat::Half] {
            let mut eng = Engine::with_kv(st, &rw, kv).unwrap();
            for keys in [256, 3] {
                eng.attn_keys = keys;
                let mut runs: Vec<Vec<Vec<u32>>> = Vec::new();
                // Z1: and attention_gqa0 (G2's kernel before Z1's E1) beside today's attention_gqa.
                for (gqa, gqa0) in [(false, false), (true, false), (true, true)] {
                    eng.attn_gqa = gqa;
                    eng.attn_gqa0 = gqa0;
                    let mut s = eng.session(TOKENS.len()).unwrap();
                    let mut got = Vec::new();
                    for &t in &TOKENS {
                        eng.step(&mut s, t, true, false).unwrap();
                        let mut v = bits(eng.logits());
                        for vs in &eng.plan.visits {
                            let (hq, _, hd) = cfg.attn_dims(vs.layer);
                            v.extend(bits(eng.read(vs.attn, hq * hd)));
                            v.extend(bits(eng.read(vs.gated, hq * hd)));
                        }
                        got.push(v);
                    }
                    runs.push(got);
                }
                for (r, name) in [(1, "attention_gqa"), (2, "attention_gqa0")] {
                    for (p, (a, b)) in runs[0].iter().zip(&runs[r]).enumerate() {
                        let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
                        assert_eq!(n, 0, "{} KV, {keys} keys a threadgroup, position {p}: {name}: {n} of {} values differ", kv.name(), a.len());
                    }
                }
            }
        }
    });
}
