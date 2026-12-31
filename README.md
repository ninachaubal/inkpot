![inkpot — Weight-space persona studio for Inkling-2-Mini](docs/banner.png)

Make a character from a JSON spec in ~20 ms, then steer its tone live with 2D XY pads while you chat — zero training, pure Rust, Apache-2.0.

> **Read the technical deep-dive:** [**How It Works: Weight-Space Character Synthesis & Live X/Y Steering (`docs/HOW-IT-WORKS.md`)**](docs/HOW-IT-WORKS.md)

![inkpot — Zero-SGD Character Synthesis & Live Weight-Steering Architecture](docs/architecture.png)

`inkpot` is a **weight-space persona studio** for `thinkingmachines/Inkling-2-Mini` (**Instruct**, with experimental raw Base trunk support). Identity facts (name, role, setting) travel in a short auto-synthesized system prompt; voice, stance, and style live in low-rank weight perturbations with zero fine-tuning:

- **~20 ms CPU synthesis (`0` SGD) + Inkblot (`^W`):** sculpt characters with resting sliders, `[+ GOLD]` / `[- ANTI-SLOP]` anchors, optional `klpeng/uce-gemma` voice projection, SillyTavern V2 cards (`.png`/`.json`), or **Inkblot (`^W`)** — an embedded **character creator agent** running on stock `Inkling-2-Mini` Instruct with a playful backstage dramaturge / theater wardrobe-keeper prompt (zero weight-space persona bleed into target characters' `gold` anchors) and 12 live sculpting tools. Outputs a `~1.23 MiB` static LoRA + `~4.27 MiB` of rank-2 live pad axes.
- **3-column Chat cockpit, calibrated Economy presets & Live 2D XY Pads:** switch between isolated per-character conversations in the left **`THREADS`** rail, click calibrated **`[lush] / [crisp] / [terse]`** `<think>` Economy presets, and drag across four 2D pads (**Tone**, **Mind**, **Stance**, **Custom** — supporting freeform `"Left ↔ Right"` axis labels or Inkblot-authored contrastive examples) updating scalar multipliers with no weight rebuild (next turn pays a cold KV prefill).
- **Concurrent A/B Audition Split (`^A`) & Workspace Tools (`^L`):** audition two lanes side by side (`Unsteered vs Live`, `Snap A vs Live B`, `Char A vs Char B`, interleaving token by token on Metal at `~half` solo rate per lane), and opt in to path-jailed workspace file tools.
- **Shared-trunk serving & portable export:** `inkpot serve` hosts one read-only checkpoint in RAM (losslessly `.inkpack`-compressed on macOS/Metal) with per-request `"model"` + `"knobs"`, strict per-variant KV isolation, and atomic `POST /v1/characters/reload`. Export any character + pad coordinates to **vLLM PEFT**, **HF PEFT**, **llama.cpp GGUF v3** (`inkling2_loop`), **V2 Card JSON**, or a native **`inkpot` cartridge**.

---

## Studio Preview

*UI previews rendered headlessly by `inkpot studio --dump-screens` from scripted demo state; the dialogue text and metrics shown are illustrative, not live model output.*

| Live Chat (`THREADS` Rail + 2D XY Pad + Economy Presets) | Concurrent A/B Audition Split |
|---|---|
| ![Live Chat](docs/screenshots/chat_live.png) | ![A/B Audition Split](docs/screenshots/chat_ab_split.png) |

| Character Synthesis Workbench | Inkblot (`^W`) — Character Creator Agent |
|---|---|
| ![Character Sheet](docs/screenshots/character_sheet.png) | ![Inkblot](docs/screenshots/character_agent.png) |

---

## Measured Numbers

All memory figures use binary units (`MiB`/`GiB`). Metal throughput and memory were measured on a **32 GiB Apple Silicon Mac (`160.5 GB/s` measured memory bandwidth)**, `Inkling-2-Mini` + `.inkpack`, greedy decoding, median of ≥3 runs ([`docs/DESIGN.md`](docs/DESIGN.md), [`docs/SERVE.md`](docs/SERVE.md)). Decode is bandwidth-bound and scales with memory bandwidth; smaller Macs are untested (`--abort-under` defaults to 15% free).

| Metric | Measured Value |
|---|---|
| Offline basis bank (Instruct) | `7.99 MiB` (`artifacts/inkpot-basis-v1.safetensors`, `8,379,944` B; BF16 factors + F32 `uce-gemma` prototypes; experimental Base bank `artifacts/inkpot-basis-base-v1.safetensors` is also `7.99 MiB`) |
| Synthesized character artifacts | `~1.23 MiB` static persona LoRA + `~4.27 MiB` live knobs (`8` axes) |
| CPU character synthesis latency | `~20 ms` basis-only (measured); with `uce-gemma`, `< 500 ms` compute once the encoder is loaded (`~0.8 GiB` read on first load) |
| Live 2D XY pad update | No weight rebuild (scalar multipliers only); next turn pays a cold KV prefill (`~310 tok/s` on Metal, `~8 s` at 2.5k tokens); `HOT` overdrive past single-pad `\|r\| > 1.45` or combined multi-pad `Σr > 2.2` |
| Apple Silicon Metal decode (`.inkpack`, 160.5 GB/s Mac) | `~29.1–29.6 tok/s` short, `~26.1 tok/s` at 2.5k (`--kv f32`) / `~26.9 tok/s` at 2.5k (`--kv half`), `42.8 tok/s` aggregate at `B=2` (`--kv f32`, same-variant only) |
| Metal working set (`.inkpack`, `--kv half`, vision tower excluded) | `~17.3 GiB` during decode (`16.70 GiB` wired weights + `~0.44 GiB` half-KV session at 8k + `~0.3 GiB` arena; measured on 32 GiB Mac; smaller Macs untested) |
| `uce-gemma` inference RAM / decode overhead | `0` bytes / `0 ms` (runs at synthesis time only) |

---

## Getting Started

*Fastest path from clone to Studio (3 commands): build, run `inkpot init`, and launch `inkpot studio`.*

### 1. Quickstart (`inkpot init` → `inkpot studio`)
```bash
git clone https://github.com/ninachaubal/inkpot.git && cd inkpot && cargo build --release
./target/release/inkpot init
./target/release/inkpot studio
```

`inkpot init` is idempotent and safe to re-run at any time:
- Downloads (with `curl` HTTP Range resume) `thinkingmachines/Inkling-2-Mini` (`~20.2 GB`, Apache-2.0) and `klpeng/uce-gemma` (`~0.80 GB`; concept heads & dictionary Apache-2.0, bundled `gemma_embedder` is `google/embeddinggemma` governed by the Gemma Terms of Use) into `~/.inkpot/` — or prompts you to paste existing local paths.
- Copies `artifacts/inkpot-basis-v1.safetensors` to `~/.inkpot/`, creates lossless `.inkpack` weights on macOS (skipped automatically on Linux or with `--no-pack`), synthesizes the four starter characters into `~/.inkpot/characters` without overwriting existing edits (`--no-starters` to skip), and writes `~/.inkpot/config.json`.
- After `inkpot init`, bare `inkpot studio` (and `inkpot serve` on macOS, or `inkpot serve --backend ref` on Linux) auto-discover your configured model, `uce-gemma`, and characters directory with zero positional arguments.

Already have local checkpoints? Point `inkpot init` at them directly (zero downloads):
```bash
./target/release/inkpot init \
  --model ~/models/Inkling-2-Mini \
  --uce-dir ~/.inkpot/uce-gemma
```
Use `--yes` (`-y`) for non-interactive mode (also auto-enabled when stdin is not a TTY) and `--characters <dir>` to pick a custom characters directory.

### 2. Prerequisites
- **Rust ≥ 1.85** (edition 2024) and **`curl`** (pre-installed on macOS and Linux).
- **macOS (Apple Silicon Metal):** Xcode Command Line Tools (`xcode-select --install`) for runtime Metal shader compilation. Full interactive engine: `.inkpack` lossless compression, multi-slot KV cache reuse (`--slots`), concurrent interleaving, same-variant `B`-row batching, `~29 tok/s` short-context decode (`~17.3 GiB` working set; `32 GiB` tested, smaller Macs untested).
- **Linux x86-64 (`--backend ref`):** exact `f32` CPU engine for evaluation, synthesis, and testing. Every request runs cold and sequentially (no KV reuse; `.inkpack`, `--slots`, `--batch`, and `--kv half` are Metal-only and rejected by `--backend ref`). Expect `~30–55 tok/s` prefill and `~7–14 tok/s` decode on a 16–32-thread AVX-512 CPU, and `≥ 20 GiB` RAM (`~18.6 GiB` resident/mapped). Note that `.cargo/config.toml` sets `target-cpu=native` (enabling AVX-512 when supported by the build host; resulting binaries are not portable across CPUs).
- **Disk:** `~21 GB` free for `Inkling-2-Mini` + `uce-gemma` (plus `~2.1 GiB` for `.inkpack` on macOS).

### 3. Manual Setup Alternative (`huggingface-cli`, `pack`, `synth`)
If you prefer to download and wire each piece manually instead of running `inkpot init`:
```bash
huggingface-cli download thinkingmachines/Inkling-2-Mini --local-dir ~/models/Inkling-2-Mini  # ~19.5 GB (Instruct)
huggingface-cli download klpeng/uce-gemma                --local-dir ~/.inkpot/uce-gemma      # optional, synthesis only
```
Expected `uce-gemma` layout under `~/.inkpot/uce-gemma/`: `config.json`, `encoder.safetensors`, `labels.csv`, and `gemma_embedder/{config.json,model.safetensors,tokenizer.json}`.

**(macOS optional) Lossless `.inkpack` Compression:**
```bash
./target/release/inkpot pack ~/models/Inkling-2-Mini/model-00001-of-00001.safetensors
```
Writes a bit-exact `.inkpack` companion (`11.25 bits/weight` on BF16 matrices, `~2.11 GiB`) beside the checkpoint (ignored on Linux). On macOS, `inkpot serve` and `inkpot studio` detect a sibling `.inkpack` automatically, cutting wired text-only weights from `17.59 GiB` to `16.70 GiB` and raising short-prompt decode from `~25 tok/s` to `~29 tok/s`. If an auto-detected sibling pack fails integrity checks, the server skips it with a warning and reports `"pack_rejected"` in `GET /health`. (`inkpot run` requires `--pack <file>` explicitly.)

**Synthesize the Starter Characters:**
Four genre starters live in [`examples/characters/`](examples/characters/):
- [`orbital_salvage_engineer`](examples/characters/orbital_salvage_engineer/spec.json) — **Vex Calder** *(Sci-Fi)*: dry orbital salvage & tether engineer on an L4 ring station (`By-the-Book ↔ Improvised` × `Deadpan ↔ Feral`)
- [`wandering_bard`](examples/characters/wandering_bard/spec.json) — **Sylvienne** *(Fantasy)*: wandering elven bard carrying a battered lute and story-fragments across borders (`Weary ↔ Reckless` × `Plain ↔ Metaphor-Heavy`)
- [`wry_systems_peer`](examples/characters/wry_systems_peer/spec.json) — **Tamsin** *(Present-day)*: staff systems engineer (`Dry Wit` × `First-Principles Depth`)
- [`noir_detective`](examples/characters/noir_detective/spec.json) — **Marlowe Vance** *(1948 Noir)*: Los Angeles private investigator (`Noir Cadence` × `Street Cynicism`)

```bash
mkdir -p ~/.inkpot/characters
cp artifacts/inkpot-basis-v1.safetensors ~/.inkpot/inkpot-basis-v1.safetensors

for ch in orbital_salvage_engineer wandering_bard wry_systems_peer noir_detective; do
  ./target/release/inkpot synth \
    --spec "examples/characters/$ch/spec.json" \
    --out "$HOME/.inkpot/characters/$ch"
done
```
Copying `inkpot-basis-v1.safetensors` to `~/.inkpot/` lets `inkpot synth` and Studio's `^S` synthesis find the basis bank from any working directory (`INKPOT_BASIS` / `./artifacts/inkpot-basis-v1.safetensors` / `~/.inkpot/`). `INKPOT_UCE_DIR` overrides `~/.inkpot/config.json`'s `uce_dir` and `~/.inkpot/uce-gemma/`.

**Custom Pad axes:** enable the 4th **Custom** pad in Studio and either type freeform pole labels directly (e.g. `"Apothecary ↔ Courtier"`, `"Calm <-> Storm"`, `"Terse vs Lush"`, `"Harbor / Open Sea"`, `"Sober — Dramatic"`) — which automatically compile into contrastive rank-2 orthogonal `custom_x` / `custom_y` steering directions via `uce-gemma` — or let **Inkblot (`^W`)** populate rich contrastive `x_positives` / `x_negatives` examples via `set_custom_pad`.

**Without `uce-gemma` installed** (and without `--harvest <model.safetensors>`): `[+ GOLD]` / `[- ANTI-SLOP]` dialogue samples and custom-pad phrases are **ignored** — the static persona is compiled from resting dials and explicit `uce_pins` only, `inkpot synth` warns on stderr, and the Custom pad falls back to two fixed basis voice archetypes (`anti_corporate_slop × archaic_literary`) with honest `"Low/High Anti-Slop (fallback)"` and `"Low/High Archaic Literary (fallback)"` axis labels in `character.json`. Install `klpeng/uce-gemma` (or pass `--harvest`) for sample-driven voice extraction and character-specific custom pads.

You can also import any SillyTavern Character Card V2 (`.png` or `.json`):
```bash
./target/release/inkpot synth --import-card-v2 character.png --out ~/.inkpot/characters/my_char
```

### 4. Launch `inkpot studio`
After `inkpot init`, launch directly with zero arguments (uses Metal `--slots 3 --batch 2 --default-effort low` with RAM-aware `--max-ctx` — e.g. `65536` on 32 GiB Macs — on macOS, or `--backend ref --max-ctx 8192` on Linux):
```bash
./target/release/inkpot studio
```
Or pass explicit paths / attach to a running `inkpot serve` instance:
```bash
./target/release/inkpot studio ~/models/Inkling-2-Mini/model-00001-of-00001.safetensors \
  --characters ~/.inkpot/characters --workspace .

./target/release/inkpot studio --server http://127.0.0.1:18431 \
  --characters ~/.inkpot/characters --workspace .
```

**Inside Studio:**
- **3-column Chat (`THREADS` rail):** wide terminals (`≥ 100` cols) show a left **`THREADS`** rail keeping isolated per-character threads (`[+ New Thread]`, quick character roster, collapses cleanly on narrow terminals and in A/B Split).
- **Calibrated Economy presets (`[lush] / [crisp] / [terse]`):** click the Economy pills beneath the 2D XY pad to tune `<think>` verbosity along calibrated Tier-A + Tier-B `thinking_economy` bounds without collapsing replies.
- **Inkblot (`^W`) — Character Creator Agent:** runs directly on stock `inkling-2-mini` Instruct (`ignore_character_system: true`, zero extra model RAM; overridable via `--agent-server <url>` / `--agent-model <id>`) with a backstage dramaturge / theater wardrobe-keeper system prompt that switches cleanly into the target character's own voice when authoring `gold` anchors, world notes, and custom pad examples. Includes 12 tools (`new_character` for clean scratch builds, `set_identity`, `set_world`, `set_dials`, `add_dialogue_anchor`, `remove_dialogue_anchor`, `search_uce_concepts`, `set_uce_voice`, `set_custom_pad`, `set_v2_fields`, `get_character_spec`, `synthesize_character`) and a pinned one-click `[ → Chat with ... (F2) ]` jump bar once synthesized.

**Tool safety defaults:**
- **Inkblot (`^W`)** exposes **only its 12 synchronous character-sculpting tools** by default (zero filesystem access, including with `--agent-server`). Pass `--agent-workspace-tools` to opt in to also granting `^W` the 6 path-jailed `--workspace` file tools (`read`/`write`/`edit`/`ls`/`find`/`grep`, never `bash`), including when routed to `--agent-server`.
- **Chat workspace tools (`^L Tools`)** are OFF by default and enforced at execution time. The 6 file tools canonicalize paths and stay strictly jailed inside `--workspace`. `bash` is **NOT sandboxed** and is disabled by default unless you pass `--allow-bash` (runs `bash -c` with a scrubbed environment, process-group timeout kill, and your user privileges/network).

**Keyboard & mouse controls:**
- **Global:** `Tab` flips `Chat <-> Character`, `^K` switches characters (`n` or `[+ New]` creates one), `^E` exports, `^Q` / `^C` quits.
- **Chat tab:** click/drag the 2D XY pad (`Shift+Tab` to focus pads, arrow keys to nudge, `Alt+1..4` to switch pads, `Alt+0` to reset), click `[lush] / [crisp] / [terse]` Economy pills, `^A` toggles A/B Audition Split, `^L` opens workspace & sandbox tools.
- **Character tab:** click/drag resting sliders, `^S` (or `s`) synthesizes & hot-reloads via `POST /v1/characters/reload`, `^W` toggles **Inkblot**, `F2` jumps straight to Chat with the synthesized character, `Alt+I` or `i` imports a V2 card.

### 5. Serve API (`inkpot serve`) & Export (`inkpot export`)

**macOS (Metal):**
```bash
# After `inkpot init`, `<model.safetensors>` and `--characters` are optional:
./target/release/inkpot serve --port 18431 --slots 3 --batch 2 --default-effort low

# Or pass explicit paths (--max-ctx auto-scales with RAM; bundled mtp.safetensors auto-enables on Instruct):
./target/release/inkpot serve ~/models/Inkling-2-Mini/model-00001-of-00001.safetensors \
  --characters ~/.inkpot/characters --port 18431 --slots 3 --batch 2 --default-effort low
```

**Linux (CPU reference):**
```bash
# After `inkpot init`, `<model.safetensors>` and `--characters` are optional:
./target/release/inkpot serve --backend ref --port 18431 --threads $(nproc) --chunk 256

# Or pass explicit paths:
./target/release/inkpot serve ~/models/Inkling-2-Mini/model-00001-of-00001.safetensors \
  --backend ref --characters ~/.inkpot/characters --port 18431 --threads $(nproc) --chunk 256
```

Select a character via `"model": "orbital_salvage_engineer"` and steer pads per request via `"knobs": {"warmth": 0.8, "pushback": 1.1}`. Atomically reload characters without restarting via `POST /v1/characters/reload`.

**Export for external engines:**
```bash
./target/release/inkpot export --cartridge ~/.inkpot/characters/orbital_salvage_engineer \
  --format peft-vllm --knob warmth=0.6 --out exports/vex-vllm
./target/release/inkpot export --cartridge ~/.inkpot/characters/orbital_salvage_engineer \
  --format peft-hf   --knob warmth=0.6 --out exports/vex-hf
./target/release/inkpot export --cartridge ~/.inkpot/characters/orbital_salvage_engineer \
  --format gguf      --knob warmth=0.6 --out exports/vex.gguf
./target/release/inkpot export --cartridge ~/.inkpot/characters/orbital_salvage_engineer \
  --format inkpot    --knob warmth=0.6 --out exports/vex-inkpot
./target/release/inkpot export --cartridge ~/.inkpot/characters/orbital_salvage_engineer \
  --format v2-json                     --out exports/vex-v2.json
```

| Format | What is folded | Tier-B (`controllers.*` / gates) | Notes & downstream requirements |
|---|---|---|---|
| `peft-vllm` | Static LoRA + `--knob` overrides | **Omitted by default** (pass `--include-tier-b` to keep controller half of Mind pad) | Dialect B (`llm.layers.{i}.attn.*`). External vLLM loading of controller LoRA targets is not tested in-repo. |
| `peft-hf` | Static LoRA + `--knob` overrides | Included by default | Dialect A (`language_model.layers.{i}.self_attn.*` + `*_message_gate.*` / `mlp.gate`). External HF PEFT loading of controller targets is not tested in-repo. |
| `gguf` | Static LoRA + `--knob` overrides | Included by default (`F32` / `--bf16`) | Writes `general.architecture = "inkling2_loop"`; requires a `llama.cpp` build with `inkling2_loop` LoRA support. Not tested against external `llama.cpp` in-repo. |
| `inkpot` | Baked base + live `knobs.safetensors` | Included | Preserves live 2D XY pads for `inkpot serve` / `inkpot studio` (round-trip tested in-repo). |
| `v2-json` | Character spec & prompts only | N/A | Standard SillyTavern Character Card V2 JSON; `--knob` flags are ignored. |

---

## Experimental: Raw Base Trunk (`Inkling-2-Mini-Base`)

**Instruct (`Inkling-2-Mini`) is the recommended default for everyday use:** it supports full chat formatting, `<think>` Mind steering, native tool calling for Inkblot (`^W`) and `^L` workspace tools, and clean turn termination out of the box.

`inkpot` also includes **experimental** native support for the unaligned raw base checkpoint **`thinkingmachines/Inkling-2-Mini-Base`** (zero RLHF priors, plain-dialogue mode), gated behind the explicit opt-in flag **`--experimental-use-inkling-base`** across `inkpot serve`, `inkpot studio`, and `inkpot synth` (including `--build-basis`) so default workflows stay 100% clean and Instruct-focused:
- **Dedicated Base basis bank:** `artifacts/inkpot-basis-base-v1.safetensors` (`7.99 MiB`) is harvested natively on `Inkling-2-Mini-Base` in plain-dialogue format (`User: ...` / `<Speaker>:`), with `thinking_economy` mapped to response verbosity (`Expansive ↔ Concise`) and calibrated low-entropy gains (`0.65×` static persona / `0.55×` live knobs).
- **Zero-step `0.75×` `turn_stem`:** when synthesizing with `--experimental-use-inkling-base --trunk base` (or `"target_trunk": "base"` in `spec.json` / Studio with `--experimental-use-inkling-base`), `inkpot synth` folds a neutral `0.75×` `<|endoftext|>` turn-termination LoRA (`turn_stem`) on coda layers `L18..23` alongside streaming stop-sequence backstops (`"\nUser:"`, `"\nHuman:"`, `"\n<Speaker>:"`, and OpenAI `"stop"`).
- **Dialogue-only trade-offs:** raw Base has no `<think>` channel and no native tool calling (`^L` workspace tools are disabled; `^W` Inkblot requires pairing with an external Instruct server via `--agent-server`). With `--experimental-use-inkling-base`, Studio enables the `Trunk` selector on the Character sheet, labels active Base trunks as `BASE (experimental)` / `Base (experimental)`, and allows targeting `"base"` in Inkblot; CLI `serve`/`synth` emit an experimental notice on stderr. Without the flag, legacy `"base"` characters in `~/.inkpot/characters/` still load, display, switch, and `[d]`-delete cleanly (and normalize to `"instruct"` if re-synthesized in Studio).

```bash
# Download & optionally .inkpack-compress Inkling-2-Mini-Base (~2.11 GiB, ~26.5–29.3 tok/s on Metal)
huggingface-cli download thinkingmachines/Inkling-2-Mini-Base --local-dir ~/models/Inkling-2-Mini-Base
./target/release/inkpot pack ~/models/Inkling-2-Mini-Base/model-00001-of-00001.safetensors  # macOS optional

# Synthesize a Base character (uses artifacts/inkpot-basis-base-v1.safetensors + 0.75× turn_stem)
cp artifacts/inkpot-basis-base-v1.safetensors ~/.inkpot/inkpot-basis-base-v1.safetensors
./target/release/inkpot synth \
  --spec examples/characters/noir_detective/spec.json \
  --experimental-use-inkling-base --trunk base \
  --out ~/.inkpot/characters-base/noir_detective

# Serve or launch Studio on Base (--trunk auto detects missing chat_template.jinja)
./target/release/inkpot studio ~/models/Inkling-2-Mini-Base/model-00001-of-00001.safetensors \
  --experimental-use-inkling-base --trunk auto --characters ~/.inkpot/characters-base \
  --agent-server http://127.0.0.1:18432 --agent-model inkling-2-mini  # optional external Inkblot
```

---

## Documentation
- [**`docs/HOW-IT-WORKS.md`**](docs/HOW-IT-WORKS.md) — Weight-space character synthesis, three-layer runtime split, offline basis harvesting, `uce-gemma` topic-bleed filtering, experimental Base `turn_stem`, and portable export.
- [`docs/DESIGN.md`](docs/DESIGN.md) — Engine architecture, exactness invariants, memory budgets, and Metal kernel layout.
- [`docs/SERVE.md`](docs/SERVE.md) — OpenAI-compatible HTTP server, multi-character routing, `knobs` API, KV reuse, `POST /v1/characters/reload`, and Linux `--backend ref`.
- [`docs/MODEL.md`](docs/MODEL.md) — Inkling 2 Mini looped MoE architecture reference.

## License
Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions.
