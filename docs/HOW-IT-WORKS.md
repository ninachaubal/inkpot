# How It Works: Weight-Space Character Synthesis & Live X/Y Steering

`inkpot` compiles a character specification into low-rank weight perturbations for `Inkling-2-Mini` (**Instruct**, recommended default) — plus experimental support for `Inkling-2-Mini-Base` (**Base**) — on CPU (~20 ms basis-only; `< 500 ms` compute with `uce-gemma` once loaded — zero SGD, zero training dataset, and zero modifications to the shared base checkpoint), and exposes live 2D XY steering pads that update scalar multipliers with no weight rebuild.

This document walks through the exact runtime equation, offline basis construction, `uce-gemma` voice projection, base-model turn termination, portable export formats, and the multi-character serving and studio architecture. Every module path and constant below maps directly to `crates/inkpot/src/`.

---

## 1. Why Weight-Space Steering

Character control usually falls into one of two failure modes:

- **Prompt cramming** appends persona instructions, style rules, and dialogue examples into the system prompt. Those tokens eat context budget, drift as conversation history grows, and still have to fight the model's post-trained assistant priors at every turn.
- **Per-character fine-tuning** runs SGD over curated dialogue pairs on a GPU. It requires minutes to hours per character, produces a single frozen behavioral point, and makes live exploration (e.g. dialing warmth or pushback mid-conversation) impossible without swapping checkpoints.

`inkpot` keeps identity facts (name, role, era/setting) in a short auto-synthesized system prompt while moving voice, stance, and style into low-rank weight perturbations, separating **one-time model analysis** from **per-character synthesis** and **live performance**:

1. **Offline (once per trunk):** harvest contrastive residual-stream directions across `Inkling-2-Mini`'s 48 layer visits, orthogonalize them per layer, and solve closed-form low-rank preimages into compact `7.99 MiB` basis banks (`artifacts/inkpot-basis-v1.safetensors` for Instruct and `artifacts/inkpot-basis-base-v1.safetensors` for Base).
2. **Synthesis time (`~20 ms` basis-only; `< 500 ms` compute with `uce-gemma` once loaded, CPU, deterministic, 0 SGD):** combine resting traits and voice-archetype projections into a compact static LoRA (`adapter_model.safetensors`) plus a separate live-knob bank (`knobs.safetensors`).
3. **Inference time (Metal GPU or CPU reference):** leave the base model untouched and shared in memory, evaluate active low-rank side paths on the fly, and steer live 2D XY pads by changing scalar multipliers with no weight rebuild (the next turn pays a cold KV prefill under the new variant).

---

## 2. The Three-Layer Runtime Split

At inference time, every targeted linear projection evaluates:

```text
y = W_base · x  +  B_persona(A_persona · x)  +  Σ_k m_k · B_k(A_k · x)
```

Implementation: `crates/inkpot/src/cartridge/mod.rs` (CPU reference & cartridge algebra), `crates/inkpot/src/gpu/cartridge.rs` (Metal host bindings), and `crates/inkpot/src/shaders/lora.metal` (Metal side-path kernels).

### Base Trunk (`W_base`)
The base checkpoint (`model-00001-of-00001.safetensors`, or its bit-exact lossless `.inkpack` companion from `crates/inkpot/src/pack/codec.rs` on macOS/Metal) stays read-only and shared across all loaded characters and concurrent slots. With `.inkpack` on Metal, BF16 tensors compress to `11.25 bits/weight` (`16.70 GiB` wired text-only weights vs `17.59 GiB` raw, excluding the vision tower) and decode inside the Metal kernels with bit-identical output (`docs/DESIGN.md`). When a request has no active cartridge terms, the side path is skipped completely.

### Static Persona (`adapter_model.safetensors`) & Identity `system_prompt`
Compiled by `synthesize_cartridge()` in `crates/inkpot/src/synth/compile.rs` (`~1.23 MiB` BF16). The weight adapter holds ONLY:

- The **5 resting-only dials** (`RESTING_ONLY_AXES` in `crates/inkpot/src/synth/spec.rs`): `assistant_tether`, `format_rigidity`, `tool_proactivity`, `operator_deference`, and `pluralism` (scaled by `RESTING_SCALE = 0.45`).
- The **voice-register archetype mix** derived from `uce-gemma` and explicit `uce_pins` (`VOICE_SCALE = 0.55`).
- Optionally, the neutral `0.75×` **`turn_stem`** when `target_trunk == "base"` (for native serving and export on `Inkling-2-Mini-Base`; see §5).

When compiling for `target_trunk == "base"`, `synthesize_cartridge()` also applies calibrated low-entropy Base gains (`BASE_PERSONA_GAIN = 0.65` on resting dials, voice mix, and the static Frobenius norm cap; `BASE_KNOB_GAIN = 0.55` on live knob factors in `knobs.safetensors`). Because `Inkling-2-Mini-Base` has no RLHF gravity well and lower sampling entropy—and stacks `turn_stem` on coda layers `L18..23`—these gains keep Base steering inside its coherent linear regime across full pad travel.

Alongside the weight adapter, whenever `world.era` or `world.role` is configured in `spec.json`, `SynthSpec::synthesized_system_prompt()` (`crates/inkpot/src/synth/spec.rs`) writes a concise identity `system_prompt` (`Speaker: ... Role: ... Setting: ...`) into `character.json`. At serve time (`crates/inkpot/src/serve/mod.rs`), `inkpot serve` prepends that `system_prompt` as a leading `system` message unless the request already contains a `system` message or sets `"ignore_character_system": true`.

The 6 live pad axes (`warmth`, `pushback`, `thinking_economy`, `rigor`, `boldness`, `candor`) are **never** baked into `adapter_model.safetensors`. Baking them into the static adapter would double-count every live axis and prevent sliding a pad back to `0.0` from returning to neutral.

Per `(layer, target)`, `compress_low_rank()` compresses the weighted sum via f64 modified Gram-Schmidt QR + Jacobi SVD to rank `<= 8` for Tier-A targets (`<= 4` for Tier-B). Before writing, the static persona factor is Frobenius-capped to `1.05×` the reference axis norm (`STATIC_PERSONA_NORM_CAP_RATIO = 1.05`, calibrated against the `warmth` basis axis at `~2.4%` of `||W_o||_F`, i.e., `~2.5%` relative Frobenius norm). This prevents extreme resting sliders from saturating the residual stream, causing repetition collapse, or stealing headroom from the live pads.

### Live Knobs (`knobs.safetensors`)
Stores the orthogonal rank-2 live pad axes (`warmth`, `pushback`, `thinking_economy`, `rigor`, `boldness`, `candor`, plus optional `custom_x` / `custom_y`; `~4.27 MiB` with all 8 axes) keyed as `knob.<name>.layers.<L>.<proj>.{A,B}`. A character's resting coordinates on those pads live in `character.json` under `default_knobs`, and per-request overrides arrive as `"knobs": { ... }` on `/v1/chat/completions`.

Dragging one of the 3+1 2D XY pads (**Tone**, **Mind**, **Stance**, **Custom**) changes only the scalar multipliers `m_k` with **no weight rebuild**. Because changing any knob changes the `VariantId` used for KV cache matching (§6), the next turn pays a cold KV prefill (`~310 tok/s` on Metal, e.g. `~8 s` for a 2.5k-token history). In `inkpot studio`, two overdrive guards (`crates/inkpot/src/studio/app.rs`) flag coordinates beyond the calibrated linear operating envelope:

```rust
// Single-pad overdrive
is_pad_overdrive(x, y):      (x * x + y * y).sqrt() > 1.45 || x.abs() > 1.5 || y.abs() > 1.5
// Combined multi-pad L2 norm across all active pad knobs
is_multi_pad_overdrive():    total_knobs_norm() > MULTI_PAD_HOT_NORM  // 2.2
```

Pushing a single pad past `|r| > 1.45` (or either axis past `±1.5`) lights the coral-amber `HOT` badge; stacking knobs across multiple pads past combined Euclidean norm `Σr > 2.2` lights `HOT Σr=<norm>` so users immediately see when multi-pad stacking crosses the calibrated linear envelope.

---

## 3. Offline Basis Harvesting (`inkpot synth --build-basis`)

`inkpot` ships **two** `7.99 MiB` offline basis banks built by `build_basis_bank()` in `crates/inkpot/src/synth/compile.rs` and loaded via `BasisBank::load()` in `crates/inkpot/src/synth/basis.rs`:

- **`artifacts/inkpot-basis-v1.safetensors`** (`8,379,944` bytes / `7.99 MiB`; BF16 factors + F32 `uce-gemma` prototypes) — harvested on `thinkingmachines/Inkling-2-Mini` (`--trunk instruct`) using its chat template, with `thinking_economy` steering `<think>` length (`Lush ↔ Crisp <think>`).
- **`artifacts/inkpot-basis-base-v1.safetensors`** (`8,379,976` bytes / `7.99 MiB`; BF16 factors + F32 `uce-gemma` prototypes) — harvested natively on `thinkingmachines/Inkling-2-Mini-Base` (`--trunk base`) in plain-dialogue format (`User: ...` / `Speaker:`), with `thinking_economy` harvested as response verbosity (`Expansive ↔ Concise`) and the calibrated `0.75×` neutral `turn_stem` (`BASE_TURN_STEM_SCALE = 0.75`) built directly on Base.

At synthesis time (`crates/inkpot/src/synth/mod.rs`), `find_basis_for_trunk()` automatically picks `inkpot-basis-base-v1.safetensors` (via `INKPOT_BASIS_BASE` or standard search paths) when `target_trunk == "base"`, and `inkpot-basis-v1.safetensors` (via `INKPOT_BASIS`) for `target_trunk == "instruct"`.

### Inkling-2-Mini's Looped Residual Stream
As documented in `docs/MODEL.md`, `Inkling-2-Mini` has 24 physical layers (`hidden = 2304`), where core layers `6..17` execute three passes for **48 total visits**:
- **Prelude:** layers `0..5` (visits `0..5`)
- **Looped core:** layers `6..17` × 3 passes (visits `6..41`), modulated by four rank-64 recurrent loop controllers per layer (`controllers.{attn,k,v,mlp}.{down,forget,gain}_weight`)
- **Coda:** layers `18..23` (visits `42..47`)

Every attention block is followed by a depthwise short convolution (`attn_sconv`, kernel size `K = 4`).

### Contrastive Harvesting & Orthogonalization
For each of the 11 behavioral axes (`ALL_BASIS_AXES`) and 8 voice-register archetypes (`VOICE_ARCHETYPES`), `build_basis_bank()` runs contrastive positive/negative prompt pairs through the exact pure-Rust CPU reference (`crate::reference::forward::Reference`), recording the 48-visit residual stream `[48][2304]` at the final token.

Per layer, directions are orthogonalized with two-pass modified Gram-Schmidt (`gram_schmidt_orth`) so steering along one axis (such as `warmth`) does not inadvertently drag another axis (such as `pushback` or `rigor`).

### Closed-Form Preimages & `attn_sconv` Compensation
Steering directions are mapped back into weight updates without gradient descent across two target tiers (`crates/inkpot/src/cartridge/mod.rs` and `crates/inkpot/src/synth/compile.rs`):

- **Tier-A (`L9..23` `attn.wo_ud`):** `compile_tier_a_wo_preimage()` accounts for the post-attention short convolution's lag-0 sign (`sconv_lag0_sign`, reading `attn_post_conv[ch * K + (K - 1)]`) to align both the target residual shift `u_res` and the background layer-write direction `c_raw` before `attn_sconv`. It then computes exact transpose preimages through `W_o`:
  - `v1 = unit(W_o^T · c_dir)` (triggers consistently across prompts)
  - `v2 = gram_schmidt_orth(W_o^T · u_pre, [v1])` (orthogonal self-alignment component)
  - Packed as a rank-2 factor (`A = [v1; v2]`, `B = [√0.85 · τ · u_pre, √0.15 · τ · u_pre]`) scaled to `target_rel_frob · ||W_o||_F`.
- **Tier-B (`L6..17` recurrent loop controllers):** `compile_tier_b_controllers()` compiles rank-2 preimages into `controllers.{attn,k,v,mlp}.{gain_weight,forget_weight}` on the looped core layers for axes that regulate multi-pass computation depth (such as `thinking_economy` and `rigor`).
- **Wiener-inverted `attn_sconv` compensation:** for precision residual injection (such as `turn_stem` on coda layers `L18..23`), `compile.rs` computes each channel's effective lag-0 gain `g[ch] = (conv[ch, K-1] + 1) / sqrt(K + 1)` and applies a regularized Wiener inverse `u_pre[ch] = u_target[ch] * g[ch] / (g[ch]^2 + 0.15)` so the post-convolution residual lands cleanly on the target unembed direction without amplifying near-zero channels.

The basis bank also embeds precomputed `uce-gemma` prototypes (`uce.archetype_embs`, `uce.archetype_struct_weights`, `uce.axis_embs`, and the sparse `DEFAULT_SLOP_BASELINE` concept vector) so fast synthesis never has to re-encode anchor baselines.

---

## 4. How `uce-gemma` Limits Topic Bleed

When a user supplies `[+ GOLD]` and `[- ANTI-SLOP]` dialogue samples in a character spec, naive embedding similarity picks up the *topics* in those examples: an orbital salvage sample mentioning tether winches and L4 bulkheads would steer the model to talk about orbital hardware even when asked about music.

`inkpot` limits topic bleed by combining concept-band filtering in `klpeng/uce-gemma` (`319M` BF16; concept heads and dictionary Apache-2.0, bundled `gemma_embedder` is `google/embeddinggemma` governed by the Gemma Terms of Use) with a low-dimensional **8-archetype output bottleneck**. The encoder runs through a pure-Rust CPU forward pass in `crates/inkpot/src/synth/uce.rs` (custom Gemma SentencePiece BPE tokenizer, transformer embedder, and sparse concept encoder built directly on `inkpot`'s `SafeTensors` mmapper and `rayon` matmuls, with zero extra Cargo dependencies).

`uce-gemma` partitions its 62,311 learned concepts into three contiguous bands (`crates/inkpot/src/synth/uce.rs`):

| Band | Concept ID Range | Count | Role in `inkpot` |
|---|---:|---:|---|
| `semantic` | `[0 .. 37463)` | 37,463 | **Masked out** — discarded before projection |
| `lexical` | `[37463 .. 58347)` | 20,884 | **Tags only (not projected)** — surfaces in `uce_tags` metadata |
| `language_structure` | `[58347 .. 62311)` | **3,964** | **Primary signal** — cadence, discourse register, syntax, formality |

At synthesis time (`embed_batch()` → `encode_embeddings()` → `voice_lift_from_encoded()` in `crates/inkpot/src/synth/compile.rs`):
1. `UceGemma` encodes the character's `[+ GOLD]` samples and subtracts its `[- ANTI-SLOP]` samples plus the precomputed 8-sample `DEFAULT_SLOP_BASELINE`.
2. All 37,463 `semantic` concepts are discarded (`ConceptCategory::Semantic` is filtered out). `lexical` concepts populate `uce_tags` for display only and are not projected into weights.
3. `project_voice_archetypes()` scores the **8 fixed orthogonal voice archetypes** stored in the basis bank (`archaic_literary`, `terse_technical`, `hardboiled_narrative`, `socratic_inquiry`, `anti_corporate_slop`, `poetic_lyrical`, `clinical_procedural`, `colloquial_dialogue`) using a `0.80 · language_structure + 0.20 · dense_gemma_embedding` mix (falling back to `1.0 · dense_gemma_embedding` if a sample produces no structural lift), plus any explicit `uce_pins` selected in Studio or `spec.json`. Because the output is strictly a weighting over those 8 pre-harvested stylistic archetype directions, topic nouns cannot introduce arbitrary new weight directions.
4. Custom pad axes (`custom_x`, `custom_y`) project contrastive positive/negative phrases through `uce-gemma` onto the basis in `< 500 ms` of compute once the encoder is loaded (first load from disk reads `~0.8 GiB`), or run deep `--harvest <model.safetensors>` forward passes when a full checkpoint is available. When `x_positives`/`x_negatives` (or `y_*`) are left empty, `resolve_custom_axis_phrases()` automatically parses freeform pole labels (`↔`, `<->`, ` vs `, ` / `, ` — `, e.g. `"Apothecary ↔ Courtier"`) into contrastive fallback phrases so freeform labels typed in Studio still compile real rank-2 orthogonal steering directions (`custom_y` orthogonalized against `custom_x`).

`uce-gemma` runs **only during synthesis** (`< 500 ms` compute after loading `~0.8 GiB` from disk; `~20 ms` basis-only). It is never loaded by `inkpot serve`, consumes `0` bytes of inference RAM, and adds `0 ms` to decode latency. If `uce-gemma` weights are not installed locally (and `--harvest` is not passed), `[+ GOLD]` / `[- ANTI-SLOP]` samples and custom-pad phrases are ignored: `inkpot synth` logs a warning, builds the static persona from resting dials and `uce_pins` only, and falls back to two fixed basis voice archetypes (`anti_corporate_slop × archaic_literary`) for the Custom pad with honest `"Low/High Anti-Slop (fallback)"` and `"Low/High Archaic Literary (fallback)"` axis labels in `character.json`.

---

## 5. Experimental: `Inkling-2-Mini-Base` `turn_stem`, Native Base Serving & Portable Export

> **Experimental Raw Base Support:** `thinkingmachines/Inkling-2-Mini` (**Instruct**) is the recommended default for everyday use. `thinkingmachines/Inkling-2-Mini-Base` (**Base**) is supported experimentally in `inkpot synth`, `inkpot serve`, `inkpot studio`, and `inkpot export` via the 0-step `turn_stem`. New specs and SillyTavern Card V2 imports default to `target_trunk: "instruct"` (legacy `"mini"` is accepted as an alias). Setting `target_trunk: "base"` auto-selects `artifacts/inkpot-basis-base-v1.safetensors`, applies `BASE_PERSONA_GAIN = 0.65` and `BASE_KNOB_GAIN = 0.55`, and folds the `0.75×` neutral `turn_stem` into `adapter_model.safetensors` at **`inkpot synth` time** so the character runs on `Inkling-2-Mini-Base` in `inkpot serve`/`studio` **and** exports cleanly to external engines.

### Why `turn_stem` Uses `<|endoftext|>` on `Base`
Instruct-tuned `Inkling-2-Mini` closes each message block with `<|end_message|>` (`200010`) and ends the assistant turn with `<|content_model_end_sampling|>` (`200006`). The raw base checkpoint (`Inkling-2-Mini-Base`) was never chat-tuned on those special tokens, so prompting it in dialogue format causes it to keep writing past its own turn and hallucinate the next speaker. It *was* pretrained to emit `<|endoftext|>` (token id `199999`) at document boundaries.

When `target_trunk == "base"`, `synthesize_cartridge()` folds a neutral Layer-0 foundation (`turn_stem`, scaled by `BASE_TURN_STEM_SCALE = 0.75`) under the static persona (`build_base_turn_stem()` in `crates/inkpot/src/synth/compile.rs`). Built from purely neutral human dialogues (zero AI/assistant text) on coda layers `L18..23` `attn.wo_ud` (rank 2):

- **Target vector:** `unit((w_<|endoftext|> - 0.35 · w_\n) ⊙ final_norm)` blended with empirical turn-boundary residual shifts, passed through the per-channel Wiener inverse of `attn_sconv`.
- **Negative-subspace gating:** constructs a 3D orthonormal negative subspace `N = span(mean(turn_start), mean(mid_sentence), mean(running_prose))` in pre-`attn_sconv` attention output space, then orthogonalizes both boundary triggers (`y1` at finished sentence `.`, and `y2` at post-newline `.\n`) against `N`. Because `y^T · attn_out == 0` on turn starts (`"Speaker:"`), mid-sentence continuations, and prose, `turn_stem` fires only at completed turn boundaries without truncating replies early.

### Native `Trunk::Base` Serving (`inkpot serve` & `inkpot studio`)
`crates/inkpot/src/serve/mod.rs` and `crates/inkpot/src/serve/chat.rs` implement native Base serving across both Metal (`server.rs`) and Linux CPU (`refserver.rs`):

- **Trunk detection (`--trunk auto|instruct|base`):** `Trunk::resolve()` inspects the checkpoint directory—if `chat_template.jinja` is present, `--trunk auto` selects `Trunk::Instruct`; if absent (as in `Inkling-2-Mini-Base`), it selects `Trunk::Base`. `GET /health` exposes `"trunk": "instruct" | "base"`, and `Registry::warn_trunk_mismatches()` logs a clear warning on load or reload whenever a character's `target_trunk` does not match the running server.
- **Plain-dialogue prompt formatter (`format_base_prompt()`):** renders leading `system` messages at the top, followed by `User: ...` and `{speaker_name}: ...` turns, ending with `{speaker_name}:` (no trailing space so BPE attaches the leading space naturally).
- **Streaming `OutputDecoder` + `StopMatcher` backstop:** `OutputDecoder::base()` streams decoded UTF-8 directly without Instruct special-token parsing, stops immediately on `<|endoftext|>` (`base_eos_id`, `199999`), and feeds a streaming holdback `StopMatcher` seeded with `BASE_DEFAULT_STOPS` (`"\nUser:"`, `"\n\nUser:"`, `"\r\nUser:"`, `"\nuser:"`, `"\nHuman:"`, `"\nhuman:"`, self-cue `"\n{speaker}:"` + CRLF variants, `"<|endoftext|>"`) merged with any client-supplied OpenAI `"stop"` strings. Leading-space trimming runs *after* stop matching (so client stops like `" STOP"` match at reply start), and trailing whitespace is trimmed cleanly at EOS so streamed SSE and non-streamed responses match byte-for-byte without leaking partial stop markers or stray trailing newlines.
- **Dialogue-only scope:** `Trunk::Base` has no `<think>` blocks and ignores `tools` declarations cleanly (no `^L` workspace tools in Studio). In Studio, the Mind pad automatically relabels `thinking_economy` from `Lush ↔ Crisp <think>` to `Expansive ↔ Concise`.

### Portable Export (`inkpot export`)
`crates/inkpot/src/export.rs` folds the static persona LoRA (carrying `turn_stem` automatically if synthesized with `target_trunk: "base"`) and any chosen live knob overrides (`--knob warmth=1.2 ...`) into five standalone output formats:

| Format | Flag | Target Ecosystem & Layout |
|---|---|---|
| vLLM PEFT | `--format peft-vllm` | Dialect B (`base_model.model.model.llm.layers.{i}.attn.*`), Tier-A default (`--include-tier-b` optional), mixed `rank_pattern` + `alpha_pattern` |
| Hugging Face PEFT | `--format peft-hf` | Dialect A (`base_model.model.model.language_model.layers.{i}.self_attn.*` + `*_message_gate.*` / `mlp.gate`) |
| llama.cpp GGUF v3 | `--format gguf` | GGUF v3 LoRA adapter (`general.type = "adapter"`, `general.architecture = "inkling2_loop"`, `blk.{i}.*.weight.lora_{a,b}`); requires `inkling2_loop` support in `llama.cpp` |
| Native Cartridge | `--format inkpot` | Self-contained directory (`character.json`, `adapter_model.safetensors`, `knobs.safetensors`) preserving live 2D XY pads |
| Character Card V2 | `--format v2-json` | Standard SillyTavern Character Card V2 JSON (`--knob` flags ignored) |

---

## 6. Studio Cockpit & Multi-Character Serving

`inkpot serve` (`crates/inkpot/src/serve/{server,sched,state,refserver}.rs`) and `inkpot studio` (`crates/inkpot/src/studio/{app,ui,char_agent,tools,client}.rs`) are designed to run together against one shared checkpoint in RAM:

- **Concurrent A/B Audition Split (`^A`):** Studio can send paired requests (`Unsteered vs Live`, `Snapshot A vs Live B`, or `Char A vs Char B`) concurrently to `inkpot serve --slots 3 --batch 2` (Metal). On Apple Silicon Metal, mixed-variant lanes interleave token by token (each lane runs at roughly half the solo decode rate). `crates/inkpot/src/gpu/grouped.rs` groups routed experts across active rows in a single batched `B`-row decode pass (`42.83 tok/s` aggregate at `B=2` vs `29.19 tok/s` at `B=1` on short prompts with `.inkpack` and `--kv f32`, `docs/DESIGN.md`) only when concurrent requests share the same character and identical knob values. On Linux (`--backend ref`), requests run cold and one at a time.
- **Strict `VariantId` KV Isolation:** Every KV slot tracks a `VariantId` (`crates/inkpot/src/cartridge/mod.rs`, `crates/inkpot/src/serve/state.rs`) encoding `(character_id, base_scale_bits, active_knobs)`. Extending or resuming a cached KV prefix succeeds only when the token prefix **and** `VariantId` match verbatim. Moving a live pad or switching characters never contaminates the stream with KV states computed under different weights (and causes the next turn to pay a cold KV prefill).
- **Atomic `POST /v1/characters/reload`:** When you press `^S` in Studio (or call the endpoint directly), the server loads and validates every cartridge in `--characters` into a fresh registry before atomically swapping it in. If any character directory contains invalid JSON or mismatched tensor shapes, reload returns HTTP `400` and leaves the previously active registry untouched.
- **Inkblot (`^W`) — Character Creator Agent:** The `[CHARACTER]` tab embeds **Inkblot** (`crates/inkpot/src/studio/char_agent.rs`). On an Instruct server, Inkblot always runs directly on stock `inkling-2-mini` Instruct (`ignore_character_system: true`, zero extra model RAM; overridable via `--agent-server <url>` / `--agent-model <id>`) with a backstage dramaturge / ink-spirit / theater wardrobe-keeper system prompt that explicitly steps out of Inkblot's own voice when writing target characters' `gold` anchors, world notes, and custom pad examples (preventing weight-space persona bleed into target specs). When running Studio against an experimental `Base` server (which does not support tool calling), passing `--agent-server <url> [--agent-model <id>]` routes `^W` Inkblot requests to a local OpenAI-compatible HTTP server (`http://host:port` or `http://host:port/v1`, plain HTTP / no auth; e.g. a second `inkpot serve`, `llama-server`, or `vLLM`, omitting the inkpot-only `ignore_character_system` field) so you can sculpt and live-test Base characters interactively in one session. By default, `^W` exposes **12 synchronous character-sculpting tools** (`get_character_spec`, `new_character`, `set_identity`, `set_world`, `set_dials`, `add_dialogue_anchor`, `remove_dialogue_anchor`, `search_uce_concepts`, `set_uce_voice`, `set_custom_pad`, `set_v2_fields`, `synthesize_character`) with **zero filesystem access** (including with `--agent-server` and on `Base`). Passing `--agent-workspace-tools` explicitly opts in to also granting `^W` the 6 jailed `--workspace` file tools (`read`, `write`, `edit`, `ls`, `find`, `grep`, NEVER `bash`), including when routed to `--agent-server`.
- **Workspace-Scoped `pi`-Style Coding Tools (`^L Tools`, `--workspace`, Instruct only):** `crates/inkpot/src/studio/tools.rs` provides 7 coding/inspection tools (`read`, `write`, `edit`, `bash`, `ls`, `find`, `grep`) alongside 3 sandbox tools (`calculator`, `roll_dice`, `scratchpad_note`), all OFF by default in `Chat` (enforced at execution time, not only schema declaration, and disabled on `Trunk::Base`, which is dialogue-only). File tools (`read`, `write`, `edit`, `ls`, `find`, `grep`) canonicalize every path and refuse anything outside `--workspace` (including `..` and symlink escapes). **`bash` is NOT sandboxed** and is disabled by default unless you launch Studio with `--allow-bash`: when enabled, it runs `bash -c` inside `--workspace` with your user's privileges and network, a scrubbed environment (`PATH`, `HOME=<workspace>`, `TERM`, `LANG` only), process-group `SIGKILL` cleanup on exit and timeout (15 s default / 30 s max), and an 8 KB output cap. Note that `setsid`/`nohup` grandchildren can outlive the process group even though the tool returns at the deadline without hanging the UI. Enable `--allow-bash` only for models and prompts you trust.
