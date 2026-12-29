# Inkling 2 Mini: the forward pass, written down

This is what `inkpot ref` (`crates/inkpot/src/reference/`) computes, in prose, precise enough to
implement from. The definition is `mlx-lm`'s Inkling 2 implementation (`mlx_lm/models/inkling2/`,
MIT): `model.py` (`TextModel`, `Model`), `layers.py` (everything inside a layer),
`checkpoint.py` (names and the NVFP4 tensor scale), `kernels.py` (the reference GPU kernels),
and `mlx_lm/kernels/expert_routing.py`. `llama.cpp`'s `src/models/inkling2.cpp` (MIT) was read as
a second description and agrees. Quoted lines are from `mlx-lm` unless marked. Text only: the vision
tower (`model.visual.*`) and the drafter (`mtp.safetensors`) are not used.

"BF16" in the dtype column is what the reference holds at that point. inkpot's reference computes
every step in f32. `--round bf16` rounds to BF16 (round to nearest, ties to even) at exactly the
points marked BF16. The reference arithmetic rules (matching `mlx-lm`):
- A BF16 `nn.Linear` (x BF16 · Wᵀ BF16) accumulates in f32 and rounds the result to BF16 once.
- `nn.RMSNorm` on a BF16 input gives `bf16(w · bf16(x · n))`. On an f32 input with a BF16 weight it
  gives f32 `w · (x · n)`, with `n = 1/sqrt(mean(x²) + eps)` and `eps = 1e-6`.
- Any op mixing f32 and BF16 arrays runs in f32.

## 1. Sizes (config.json `text_config`)

| | |
|---|---|
| hidden d | 2304 |
| layers | 24; sliding-window layers `local_layer_ids` = all but **5, 11, 17, 23** (full attention) |
| loop | layers 6..17 (the core) run `num_passes` = 3 times: **48 layer visits** |
| attention | 24 query heads, 8 KV heads, head size 128 (same on sliding and full layers); GQA group 3 |
| sliding window | 1,024 (a query sees itself and the 1,023 positions before it) |
| relative bias | d_rel 16; table extent R = 1,024 on both kinds of layer |
| clips | q and k at L2 22.627 (= 16·√2) per head; r at 8.0 |
| log scale | full layers: τ = 1 + 0.1 · ln(max((pos + 1) / 8192, 1)) |
| short convolutions | kernel K = 4 |
| depth blocks | `n_layers_per_attn_res_block` 6: block boundaries at layers 0, 6, 12, 18 |
| MoE | 128 experts, top 8, intermediate 1,152, no shared expert; route scale 8; softcaps gate 4, up 25 |
| controllers | rank 64 |
| vocab | 201,024 rows in the embedding and head; logits kept: the first **200,058** |
| final softcap | 30 |

There is no positional encoding other than the relative bias and τ. There is no RoPE.

## 2. The tensors (file names; dtypes as stored)

Global:

| tensor | shape | dtype | role |
|---|---|---|---|
| `model.llm.embed.weight` | [201024, 2304] | BF16 | token embedding |
| `model.llm.embed_norm.weight` | [2304] | BF16 | RMSNorm after the embedding |
| `model.llm.attn_res.attn_queries.{i}`, i = 0..22 | [2304] or [3, 2304] | F32 | depth-mix queries of layer **i + 1**'s attention input; [3, 2304] (q, k, v) for full layers 5, 11, 17, 23 |
| `model.llm.attn_res.mlp_queries.{i}`, i = 0..23 | [2304] | F32 | depth-mix query of layer **i**'s MLP input |
| `model.llm.attn_res.output_query` | [2304] | F32 | depth-mix query before the head |
| `model.llm.middle_cycle_cross_pass_queries` | [24, 2304] | F32 | per core layer: rows 2i (q message) and 2i+1 (mlp message) |
| `model.llm.middle_cycle_cross_pass_kv_queries` | [24, 2304] | F32 | per core layer: rows 2i (k message) and 2i+1 (v message) |
| `model.llm.norm.weight` | [2304] | BF16 | RMSNorm before the head |
| `model.llm.unembed.weight` | [201024, 2304] | BF16 | the head (not tied to the embedding) |

> `# Layer 0 has no attention input, so query i is for layer i + 1.` (checkpoint.py `_rename`)

> `query = mx.concatenate([q[:, :1], kv, q[:, 1:]], axis=1)`: the message queries are reordered to
> (q, k, v, mlp) per core layer (checkpoint.py `sanitize`).

Per layer `model.llm.layers.{l}.` (all BF16 unless stated):

| tensor | shape | |
|---|---|---|
| `attn.wq_du.weight` | [3072, 2304] | q projection |
| `attn.wk_dv.weight`, `attn.wv_dv.weight` | [1024, 2304] | k, v projections |
| `attn.wr_du.weight` | [384, 2304] | r projection: 16 per head, feeds the relative bias |
| `attn.gate_attn.weight` | [3072, 2304] | output gate |
| `attn.attn_sink_proj.weight` | [24, 2304] | the sink logit per head |
| `attn.wo_ud.weight` | [2304, 3072] | output projection |
| `attn.q_l2_clip.scale` | [24, 128] | per-channel scale before the q clip |
| `attn.rel_l2_clip.scale` | [24, 16] | per-channel scale before the r clip |
| `attn.rel_logits_proj.proj` | [16, 1024] | r → bias table over distances 0..1023 |
| sliding layers: `attn.k_sconv.weight`, `attn.v_sconv.weight` | [1024, 1, 4] | static depthwise conv taps |
| full layers: `attn.{k,v}_sconv.static_w` | [4, 1024] | static taps, row = lag (0 = current token) |
| full layers: `attn.{k,v}_sconv.weight_proj` | [32, 2304] | per-token taps: 8 heads × 4 lags |
| `attn_sconv.weight` | [2304, 1, 4] | conv after attention |
| `mlp_sconv.weight` | [2304, 1, 4] | conv after the MoE |
| sliding layers: `attn_norm.weight` | [2304] | input RMSNorm |
| full layers: `{q,k,v}_input_norm.weight` | [2304] | three input RMSNorms |
| `mlp_norm.weight` | [2304] | RMSNorm before the MoE |
| `mlp.gate.weight` | [128, 2304] | router; **cast to f32 at load** (exact) |
| `mlp.gate.bias` | [128] F32 | selection bias (`e_score_correction_bias`) |
| `mlp.experts.w13_weight` + `_scale` (+ `_amax`, `_outer_scale_denominator`) | see below | gate and up, rows interleaved |
| `mlp.experts.w2_weight` + `_scale` (+ …) | see below | down |
| core layers 6..17: `controllers.{attn,k,v,mlp}.down_weight` | [64, 4608] | controller down projection |
| core: `controllers.*.forget_weight`, `controllers.*.gain_weight` | [2304, 64] | **cast to f32 at load** (exact) |

The experts. Layers 0–19 are NVFP4 and layers 20–23 are MXFP8:

| | w13 (gate/up) | w2 (down) |
|---|---|---|
| NVFP4 `_weight` | U8 [128, 2304, 1152] (two codes a byte) | U8 [128, 2304, 576] |
| NVFP4 `_weight_scale` | F8_E4M3 [128, 2304, 144] (one per 16) | F8_E4M3 [128, 2304, 72] |
| NVFP4 `_weight_amax` | F32 [128] | F32 [128] |
| NVFP4 `_weight_outer_scale_denominator` | F32 [1] (2688.0 in every layer) | F32 [1] (2688.0) |
| MXFP8 `_weight` | F8_E4M3 [128, 2304, 2304] | F8_E4M3 [128, 2304, 1152] |
| MXFP8 `_weight_scale` | U8 E8M0 [128, 2304, 72] (one per 32) | U8 [128, 2304, 36] |

Decoding is exact f32 arithmetic and is tested bit for bit against `mx.dequantize`
(`crates/inkpot/fixtures/decoders.json`):
- NVFP4 element `j` of a row is the E2M1 code in the **low** nibble of byte j/2 when j is even, and in
  the high nibble when j is odd. E2M1 = ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}, and code 8 is −0. The value is
  `e2m1 · (e4m3(scale[j/16]) · (g / 2688))`, each product rounded to f32 in that order, with
  `g = amax[e] · (2688 / denominator)`:
  > `scale = _NVFP4_E2M1_MAX * _NVFP4_E4M3_MAX; scale = scale / denominator[name].astype(mx.float32);`
  > `sanitized[f"{name}.global_scale"] = amax[name].astype(mx.float32) * scale`

  Since the denominator is 2688, g = amax exactly. The order matters: `g · (1/2688)` is a different f32
  for 1,119 of the 5,120 NVFP4 expert matrices (20 layers × 2 × 128).
- E4M3 is the "fn" variant: bias 7, exponent 0 is subnormal (m · 2⁻⁹), S.1111.111 is NaN, there is no
  infinity, and the max is 448.
- MXFP8 element = `e4m3(v) · 2^(s − 127)`. An E8M0 of 0 is 2⁻¹²⁷, a subnormal that MLX keeps.

## 3. The schedule: 48 visits

```
prelude:  layers 0..5                      visits 1-6     (pass 1)
core:     layers 6..17, three times         visits 7-18 (pass 1), 19-30 (pass 2), 31-42 (pass 3)
suffix:   layers 18..23                     visits 43-48
```

Every visit has its own state (§8). A core layer has three KV caches and three sets of conv states,
one per pass (mlx-lm `make_cache` makes one `CacheList` per entry of `layer_visits`).

**Block states.** The model keeps a list of normalized states per token, `blocks` (f32). A visit to a
layer l with l % 6 == 0 (a block boundary) appends `rms(h_in)`, the unweighted RMS norm of its own
input stream, and restarts the residual stream (§5.4). Over one token: layer 0 appends `rms(embed)`,
layer 6 appends `rms(prelude output)`, layer 12 appends one, and layer 18 appends one. So at the head
there are 4 blocks: b0, b6 (pass 3), b12 (pass 3) and b18.

**The loop** (`TextModel._run_loop`):
```python
prelude = run(self.layers[: core.start], hidden_states, None)
hidden_states, block_states = prelude
for loop_pass in range(self.args.loop_config["num_passes"]):
    bank = None
    if loop_pass > 0:
        bank = (
            block_states[prelude[1].shape[0] + 1 :],
            unweighted_rms_norm(hidden_states.astype(mx.float32)),
        )
        hidden_states, block_states = prelude
    hidden_states, block_states = run(self.layers[core.start : core.stop], hidden_states, block_states, bank)
return run(self.layers[core.stop :], hidden_states, block_states)
```
Passes 2 and 3 **restart from the prelude's output and its block list**. They do not continue from the
previous pass. What carries over is the bank: the block states the previous pass added after its first
one (`[1 + 1:]` = b12 of that pass, one block), plus the previous pass's normalized output. For each
core layer i (0..11) on passes 2 and 3, the messages are a depth mix (§4) over
`[bank block, bank partial]` with the four queries of `message_input.query[i]`, giving m_q, m_k, m_v
and m_mlp (f32).

## 4. The depth mix (`_depth_attention`; "attention residuals")

Given sources S₀..S_{N−1} (the block states, then a partial state, all f32 and all RMS-normalized) and
Q learned f32 queries: `w = softmax_i((S_i · q) / sqrt(2304))` over the sources, and out_q = Σ w_i S_i
(f32). The sources are both keys and values. It is per token, with no cross-token state. It is used for:
the attention input of layers 1..23 (1 query on sliding layers; 3 = q, k, v on full layers), the MLP
input of every layer (1 query), the messages (4 queries) and the head's input (1 query).

## 5. One visit (`DecoderLayer.__call__`), for a token at position p

Input: the stream h (BF16; for visit 1, the normed embedding), `blocks`, and on core passes 2..3 the
messages m (4 × 2304 f32).

| step | what | dtype |
|---|---|---|
| 5.1 | `n_in = rms(h)` (no weight) | f32 |
| | layers ≥ 1: `a = depth_mix(blocks + [n_in], attention queries)`, 1 or 3 vectors | f32 |
| 5.2 | the attention inputs, below | BF16 |
| 5.3 | attention, below | (see steps) |
| 5.4 | residual | f32 |
| 5.5 | MLP input | BF16 |
| 5.6 | MoE | BF16 |
| 5.7 | `y = conv_mlp(moe)`, `out = bf16(resid + y)` | BF16 |

**5.2 Attention inputs.** Sliding layers: s = a (or h itself on layer 0, which has no depth mix).
Without messages, `x_q = x_k = x_v = bf16(attn_norm(s))`. With messages (core passes 2..3), each of the
three gets its own controller first: `x_q = bf16(attn_norm(gate_q(s, m_q)))`, and likewise x_k with
gate_k, m_k and x_v with gate_v, m_v. So a sliding layer's q, k and v inputs differ only on passes 2..3.
Full layers: (s_q, s_k, s_v) = the three outputs of the depth mix; with messages, each goes through its
controller; then `x_q = bf16(q_input_norm(s_q))`, and likewise x_k and x_v.

A controller (`MessageGate`), with x and m both f32:
`c = down(bf16([rms(x), rms(m)]))` (4608 → 64, BF16 output), then
`f = tanh(F · c)` and `g = tanh(G · c)` (64 → 2304, f32 weights, f32 output), and the result is
`(1 − f) · x + g · m` (f32).
> `return (1 - forget_gate) * hidden_states + message_gate * message`

**5.3 Attention** (`Attention._attend`, `SlidingAttention`/`FullAttention.__call__`):

| | computation | dtype |
|---|---|---|
| q | `wq · x_q` → [24, 128] | BF16 |
| r | `wr · x_q` → [24, 16] | BF16 |
| gate | `gate_attn · x_q` → [3072] | BF16 |
| sinks | `attn_sink_proj · x_q` → [24]: **one sink logit per head per token** | BF16 |
| k | `wk · x_k` → [1024], then the short convolution below | BF16 |
| v | `wv · x_v` → [1024], then the short convolution | BF16 |
| q clip | per head: s = q · q_l2_clip.scale; s · min(22.627 / (‖s‖ + 1e-6), 1) | BF16 |
| k clip | per KV head, no scale, threshold 22.627 | BF16 |
| v norm | per KV head: rms(v) (no weight; "use_value_norm_no_gamma") | BF16 |
| r clip | per head: scale by rel_l2_clip.scale, clip at 8.0 | BF16 |
| τ (full layers only) | q ← bf16(q · τ(p)), r ← bf16(r · τ(p)); τ = 1 below position 8191 | BF16 |
| bias table | `r[h] (16) · proj (16 × 1024)` → [24, 1024] | BF16 |
| scores | head h, key j ≤ p (and p − j < 1024 on sliding layers): (q_h · k_{h/3, j}) / sqrt(128) + (p − j < 1024 ? table[h][p − j] : 0) | f32 |
| softmax | over the visible keys **and the sink logit** sinks[h], which has no value | f32 |
| out | Σ softmax · v → [24 · 128] | BF16 |
| gated | out · sigmoid(gate) | BF16 |
| o | `wo_ud · gated` → [2304] | BF16 |
| post conv | `attn_sconv` short convolution on o | BF16 |

The short convolution (`ShortConvolution`, used on k and v of sliding layers and after attention and
the MoE everywhere): with taps w[c][0..3] and the last three inputs of this visit held as state,
`out_t[c] = Σ_k w[c][k] · x_{t−3+k}[c]` (so tap 3 is the current token; it is a causal
cross-correlation, zeros before the first token), then
> `out = (out.astype(mx.float32) + residual) / math.sqrt(K + 1)`

i.e. (conv + x) / √5. The conv itself runs in BF16 ("As the reference, the conv runs in the weight
dtype"), so its sum is rounded before the residual is added and the result is rounded again.

The dynamic convolution (`DynamicShortConvolution`, k and v of full layers): the taps per token are
`static_w[lag][c] + dyn[h][lag]`, where dyn = `weight_proj · x_k` (BF16, [8 heads × 4 lags]) is shared
by the 128 channels of KV head h. Here lag 0 is the current token (the opposite index order to the
static conv). out_t[c] = Σ_lag x_{t−lag}[c] · tap, in f32, then (out + x) / √9 (BF16).

The oracle's two attention paths: one token at a time, `mx.fast.scaled_dot_product_attention` with the
bias as a BF16 additive mask and `sinks=`; more than one token on the GPU, `relative_attention`
(kernels.py), which converts q, k, v and the probabilities to IEEE **half**:
> `// q and k are clipped and v has unit RMS, so half holds them.`

**5.4 Residual.** `hs = f32(post conv)`. At a block boundary (l % 6 == 0) the layer appends n_in to
`blocks` and sets `resid = hs`; otherwise `resid = f32(h) + hs`.
> `if self.is_block_boundary: block = normed_residual[None] … else: residual = hidden_states = block_residual.astype(mx.float32) + hidden_states`

**5.5 MLP input.** `u = depth_mix(blocks + [rms(resid)], mlp_query)` (f32). On passes 2..3,
`u = gate_mlp(u, m_mlp)`. Then `x = bf16(mlp_norm(u))`.

**5.6 MoE** (`SparseMoeBlock`, `TopKRouter`, `expert_routing`, `Experts`):
- router logits = f32(x) · W_routerᵀ (f32 weight, f32 output); score = sigmoid(logit);
- the 8 experts with the largest **score + bias**, with ties going to the lower index (the GPU kernel's
  rule), in rank order;
- weights = score / (Σ of the 8 scores + 1e-20) · 8. The bias chooses the experts but does not weight
  them.
- each chosen expert e: `gu = W13_e · x` (BF16, 2304 rows), with gate = gu[0::2] and up = gu[1::2]
  (> `# The rows alternate between gate and up, as in the checkpoint.`); then
  `act = bf16(tanh(g/4)·4 · sigmoid(g) · tanh(u/25)·25)` in f32. **The sigmoid takes the uncapped
  gate**: > `return (gate_capped * mx.sigmoid(gate) * up_capped).astype(input_dtype)`. Then
  `down_e = W2_e · act` (BF16, 2304).
- `moe = bf16(Σ_k f32(down_k) · weight_k)`.

**5.7** `y = conv_mlp(moe)` (short convolution, BF16); `out = bf16(resid + f32(y))`. This is "the
stream after the visit" that the oracle's `activations-short` saves.

## 6. The head

`n = rms(h_48)`; `f = depth_mix([b0, b6, b12, b18, n], output_query)`; `y = bf16(norm(f))`;
`logits = bf16(unembed · y)`; then in f32 `30 · tanh(logits / 30)`, keeping the first 200,058. The
remaining 966 rows are padding, and inkpot does not compute them.

## 7. The embedding

`bf16(embed_norm(embed[token]))`. This is an RMSNorm on a BF16 input, so it is `bf16(w · bf16(x · n))`.

## 8. State kept between tokens, per visit (48 of each)

- KV: k after conv and clip, and v after conv and norm, 8 heads × 128 each, per position (BF16 in the
  reference). Sliding visits need only the last 1,023 positions (the oracle keeps a `RotatingKVCache`
  of 1,024); full-attention visits (8 of 48) keep all of them.
- Convolutions: the last 3 inputs of each of the four convolutions (k: 1024, v: 1024, after attention:
  2304, after the MoE: 2304), 19,968 values a visit.
- Nothing else. The depth mixes, the bank and the messages are per token.

inkpot's reference keeps K and V in f32. A sliding visit drops old positions once it holds 2 × 1,024.
At 2,571 tokens in chunks of 128 they hold at most about 0.85 GB, and 0.59 GB at the end (computed from the trimming rule).

## 9. Implementation Notes & Subtle Details

1. **Passes restart from the prelude.** Passes 2 and 3 do not continue the stream. They recompute the
   core from the prelude's output, and the previous pass only reaches them through the messages. Each
   pass has its own KV and conv state.
2. **The residual stream restarts at every block boundary** (layers 0, 6, 12, 18), from the attention
   output. Everything before that point is only reachable through the depth mixes. The "stream after
   visit n" is therefore not one continuous residual: its norm drops at visits 7, 13, 19, 25, 31, 37
   and 43.
3. **There are no positions except the relative bias (data-dependent: r comes from the query token)
   and τ** on the full layers. Past distance 1,024, a full-attention layer adds no bias at all.
4. **The sink is a per-token, per-head logit** (a projection of the query input), not a learned
   constant.
5. **The short convolutions carry their own residual and scale**: (conv + x)/√5, or (conv + x)/3 for
   the dynamic ones. The dynamic conv's tap index runs the opposite way to the static one's.
6. The **MoE activation's sigmoid takes the uncapped gate**. The up projection is capped at 25 and the
   gate at 4.
7. **w13's rows interleave gate and up** (even rows gate, odd rows up), unlike the usual [gate; up]
   stacking.
8. The router weight, the controllers' forget and gain matrices, and all queries are **f32 at run
   time**. The router logits are f32 and are never rounded.
9. The NVFP4 tensor scale is applied as `e4m3 · (g / 2688)` per block, with g = amax.
10. **Routing near-ties are common.** The 8th and 9th experts' score + bias are often within 1e-3
    to 1e-4 of each other. Two correct implementations with different rounding will choose different
    experts at a few visits per token. That moves the stream by 3–9 % at once and the logits by up to
    a few tenths. GPU kernel checks against the CPU reference should **force the
    reference's expert choice** (`inkpot ref --force-routes` / `inkpot run --load-routes`) or
    expect such jumps.
11. The oracle's logits are BF16 before the softcap. Near the top (≈ 27.5 after the cap, ≈ 47
    before), one BF16 step is ≈ 0.04 after the cap. Margins of 0.0397 and 0.0403, and exact ties, are
    common in the oracle's own records.
12. The oracle runs a multi-token chunk through a different attention kernel (half precision) than a
    single token. Its `generate_step` runs the last prompt token alone, so the prompt's KV comes from
    the half-precision kernel and everything after it from SDPA.
