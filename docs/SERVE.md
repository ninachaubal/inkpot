# `inkpot serve`: OpenAI-Compatible Endpoint for Inkling 2 Mini

`inkpot serve` runs `inkpot`'s forward pass behind a minimal, zero-dependency HTTP server on
`127.0.0.1`. On Apple Silicon macOS it uses the Metal GPU backend (batched prefill, multi-slot KV
reuse, same-variant `B`-row decode batching, and `.inkpack` decoding); on Linux x86-64 it uses the
exact pure-Rust CPU reference backend (`--backend ref`).

It natively serves **`Inkling-2-Mini` (Instruct, recommended default)** and includes **experimental**
support for **`Inkling-2-Mini-Base` (Base)** behind the explicit opt-in flag
`--experimental-use-inkling-base` (with `--trunk auto|instruct|base`). On Instruct, it renders the checkpoint's Jinja chat template
(`chat_template.jinja`) and parses `<think>` reasoning, text, and tool calls into OpenAI message
parts; on Base, it formats plain dialogue (`User: ...` / `<Speaker>:`) with `<|endoftext|>` and a
streaming stop-sequence backstop (`"\nUser:"` plus any client `"stop"` strings). Both trunks
tokenize with the checkpoint's own BPE tokenizer (`tokenizer.json`) in Rust and support
multi-character routing, per-request live steering knobs, and atomic cartridge reloads.
Implementation lives in `crates/inkpot/src/serve/`.

---

## Running on macOS (Metal)

```bash
inkpot serve ~/models/Inkling-2-Mini/model-00001-of-00001.safetensors [--port 18431] [--max-ctx <auto>] \
    [--chunk 512] [--kv half|f32] [--pack <file.inkpack> | --no-pack] [--sampler f32|exact] \
    [--spec auto|off] [--no-spec] [--mtp <mtp.safetensors>] \
    [--ckpt <dir>] [--model-id inkling-2-mini] [--no-reuse] [--exact-resume] \
    [--idle-release <s>] [--max-lifetime <s>] [--pidfile <f>] [--record <dir>] \
    [--force-routes <routes.json>] [--abort-under 15] [--start-min 50] [--default-effort max] \
    [--slots 1] [--batch <slots>] [--mix-chunk 256] [--prefill-share 0.5] [--one-row-steps] \
    [--trunk auto|instruct|base] [--experimental-use-inkling-base] \
    [--edit <spec.json>] [--cartridge <dir>] [--characters <dir>]
```

- **Loopback only:** binds `127.0.0.1:<port>` exclusively.
- **Memory-pressure guard (macOS):** refuses to start under `--start-min`% free
  (`kern.memorystatus_level`, matching `memory_pressure`) and exits if free memory drops under
  `--abort-under`%.
- `--ckpt`: directory containing `tokenizer.json`, `config.json`, and (for Instruct)
  `chat_template.jinja` (defaults to the model file's parent directory).
- `--trunk auto|instruct|base` (default **`auto`**) & `--experimental-use-inkling-base`: selects
  the prompt/decode trunk. `auto` chooses `instruct` when `chat_template.jinja` exists in `--ckpt`
  and `base` (experimental) when it is absent (as in `Inkling-2-Mini-Base`). Serving a Base trunk
  (via `--trunk base` or `--trunk auto` detecting a Base checkpoint without `chat_template.jinja`)
  requires explicitly passing **`--experimental-use-inkling-base`** (and emits an experimental
  notice on stderr). `GET /health` reports `"trunk": "instruct" | "base"`. When `--model-id` is
  omitted, it defaults to `inkling-2-mini` on Instruct and `inkling-2-mini-base` on Base.
- `--max-ctx`: maximum sequence positions per session (prompt + completion). When omitted on macOS
  Metal, auto-scales with physical RAM (`16384` under `20 GiB`, `32768` at `>= 20 GiB`, `65536` at
  `>= 28 GiB`, `131072` at `>= 48 GiB`, fallback `8192`). With `--kv half`, each allocated session
  uses `444 MB` (`~0.44 GiB`) at `8192` or `~2.33 GiB` at `65536` (`880 MB` at `8192` / `1,954 MB`
  at `24576` with `--kv f32`). A prompt of `>= --max-ctx` tokens returns HTTP `400`. A `max_tokens`
  larger than remaining room is clamped cleanly at `--max-ctx` (`finish_reason: "length"`).
- `--chunk`: batched prefill chunk size (default `512`; allocates a `296 MB` arena once at load).
- `--kv half|f32` (default **`half`**): KV cache storage format. `half` stores IEEE FP16 keys and
  values (halving KV bytes and decode attention reads; K and V are still computed in f32 before
  storage). `/health` reports `kv`.
- `--default-effort <level|number|template>` (default **`max`**): `reasoning_effort` applied when
  a request omits it (validated against `chat_template.jinja` at startup). A request's own
  `reasoning_effort` (top-level or `chat_template_kwargs`) always takes precedence. Passing
  `template` leaves the variable unset so the template's own default (`0.9`, equivalent to `high`)
  applies. For interactive Studio chat, `--default-effort low` is recommended. `/health` reports
  `default_effort`, and each request log line prints `effort <level> (from the request|the default)`.
- `--pack <file.inkpack>` / `--no-pack`: uses the lossless BF16 pack produced by `inkpot pack`
  (decoded inside the Metal kernels; bit-identical to unpacked weights). Wired text-only weights
  drop from `17.59 GiB` to `16.70 GiB`, decode speeds up (`25.7` vs `22.5 tok/s` on a cold 2.5k
  f32 request; `29.1–29.6 tok/s` on short prompts), and prefill trades ~10% ALU (`288` vs
  `320 tok/s`). By default, a sibling `<model_stem>.inkpack` is validated (file size, SHA-256,
  shapes, codec) and loaded automatically; `--no-pack` disables it, and explicit `--pack <file>`
  is fatal on validation error. If an auto-detected sibling pack fails validation, the server starts
  without it, logs a warning, and reports `"pack": null, "pack_rejected": "<reason>"` in `/health`.
- `--spec auto|off` / `--no-spec` / `--mtp <mtp.safetensors>`: enables bundled MTP speculative
  decoding on macOS Metal (default **`auto`**). On Instruct trunks, the server automatically detects
  a sibling `mtp.safetensors` alongside `--ckpt` (or the model file), computes the Markov fold on
  GPU against the active LM head (zero raw BF16 page faults under `--pack`), and runs exact greedy
  (`temperature: 0`) or distribution-exact Leviathan rejection sampling (`temperature > 0` via
  23-bit SplitMix64 Gumbel-Max drafting) with full character cartridge, live knob, A/B Split, and
  multi-turn KV checkpoint support. On Base trunks or when `mtp.safetensors` is absent/corrupt in
  `auto` mode, the server falls back cleanly to plain decode (reporting `"spec"` and
  `"spec_rejected"` in `/health` and `timings.spec` per request). Pass `--no-spec` / `--spec off`
  to disable, or `--mtp <path>` to require a specific file.
- `--sampler f32|exact` (default **`f32`**): controls how *sampled* requests (`temperature > 0`)
  draw tokens. With `f32`, requests with `top_p == 1`, no `top_k`, no banned ids, and finite logits
  sample with f32 weights (`0.15 ms/token` vs `0.5 ms/token` exact; 0 of 72,000 test draws on real
  logits differed). All other sampled requests—and `--sampler exact`—use the exact f64 path. Greedy
  requests (`temperature: 0`) take the GPU argmax directly and never invoke the sampler. Because a
  near-flat distribution can differ for a given seed across sampler modes, compare seeded runs
  using the same `--sampler`.
- `--no-reuse`: disables KV prefix reuse (every request starts cold at position 0).
- `--exact-resume`: resumes only from the checkpoint (never extends live state), ensuring resumed
  requests are bit-identical to cold prefill at the cost of re-prefilling the previous generation
  (~0.2 s/turn).
- `--idle-release S`: drops weight GPU buffers after `S` idle seconds and re-wraps them on the next
  request (off by default; Metal already unwires idle pages automatically within ~5 s).
- `--max-lifetime S`: exits cleanly after `S` seconds.
- `--record DIR`: writes each request's prompt ids, generated ids, decoded bytes, top-2 logits, and
  parsed message to `DIR/<id>.json`, plus per-position expert routes to `DIR/<id>.routes.json`.
- `--force-routes F`: debugging flag forcing expert routes from a recorded routes file.
- `--cartridge <dir>` / `--characters <dir>`: loads a single character cartridge and/or a directory
  of character cartridge subdirectories (non-cartridge subdirectories are skipped with a warning;
  default character id is the directory name). Both Metal and `--backend ref` support these flags.
  On startup and on `POST /v1/characters/reload`, the server checks each cartridge's `target_trunk`
  against the active server trunk and logs a warning to stderr on any mismatch (e.g. an `instruct`
  cartridge loaded on a `base` server, or vice versa).

Load takes `~0.02 s` once the weights are warm in the OS page cache (Metal caches compiled MSL
kernels after the first start: `~0.06 s` cold, `~0.001 s` warm).

---

## The HTTP API

Supported endpoints:
- `POST /v1/chat/completions` — streamed (`SSE`) or non-streamed OpenAI chat completions
- `GET /v1/models` — lists `--model-id` plus every loaded character (`id`, `name`, `description`,
  `default_knobs`, `available_knobs`, `has_tier_b`, `has_system_prompt`)
- `GET /health` — server status, backend, active queue/slots, loaded characters, pack status, and
  memory telemetry
- `POST /v1/characters/reload` — atomically reloads `--cartridge` / `--characters` from disk without
  restarting the server

Any other path returns `404`; a known path with an unsupported HTTP method returns `405` (e.g.
`GET /v1/characters/reload` returns `405`). Errors follow OpenAI's shape:
`{"error": {"message", "type", "param", "code"}}`.

### `POST /v1/characters/reload`
Reloads all cartridges configured by `--cartridge` and/or `--characters` atomically:
1. Parses and validates every cartridge directory into a fresh `Registry` (checking JSON manifests,
   LoRA shapes, knob shapes, and ID uniqueness).
2. If **any** cartridge fails validation, returns HTTP `400` with the validation error and leaves
   the previously active `Registry` completely untouched.
3. On success, waits for any in-flight streams to finish (on Metal) before swapping the active
   `Registry` atomically and returning HTTP `200`:
   ```json
   {"characters": ["noir_detective", "orbital_salvage_engineer", "wandering_bard", "wry_systems_peer"], "characters_count": 4, "status": "ok"}
   ```
Both the Metal server and `--backend ref` implement this endpoint identically.

### `POST /v1/chat/completions` Request Fields
Unknown fields return HTTP `400` naming the field (`param`). A field sent as `null` counts as
omitted.

| field | supported |
|---|---|
| `messages` | `system`, `developer` (rendered as `system`), `user`, `assistant`, `tool`. `content`: string or list of `{"type": "text", "text"}` parts. Image, audio, and file parts return `400` (vision tower is not loaded). Assistant: `tool_calls` (`arguments` JSON string or object), `reasoning_content` (or `reasoning`). Tool: `tool_call_id`. Any role: `name`. `refusal`, `audio`, `function_call`, and `annotations` are accepted when `null`. |
| `tools` | `{"type": "function", "function": {"name", "description", "parameters", "strict"}}`. `strict` is accepted (boolean) and **not enforced** (no constrained decoding; tool calls are parsed from model output). |
| `tool_choice` | `"auto"` (default), `"none"`. `"required"` and named function choices return `400`. |
| `parallel_tool_calls` | `true` (default). `false`: stops generation after the first complete tool call. |
| `temperature` | `[0, 2]`, default `1`. **`0` is greedy** (deterministic argmax). |
| `top_p`, `top_k` | `(0, 1]` and `>= 0` (`0` = off). Applied in order: `logits / temperature`, `top_k`, `softmax`, `top_p`, draw. |
| `seed` | integer. Same seed, request, and `--sampler` yields the same output. |
| `max_tokens`, `max_completion_tokens` | `>= 1`. Both may be supplied if equal. Counts all generated tokens including `<think>`. Defaults to remaining `--max-ctx` room. |
| `stop` | string or list of up to 16 strings. Matched in **content** only (not reasoning) via a streaming holdback matcher; content is trimmed before the match. On `Trunk::Base`, client stops are merged with the built-in plain-dialogue backstops (`"\nUser:"`, `"\n\nUser:"`, `"\nHuman:"`, `"\n\nHuman:"`, `"<|endoftext|>"`). |
| `stream`, `stream_options.include_usage` | Server-Sent Events (see below). |
| `reasoning_effort` | effort level string or number in `[0, 0.99]` (see below). |
| `chat_template_kwargs` | `{"reasoning_effort": ...}`. Other keys return `400`. If sent alongside top-level `reasoning_effort`, the two must match. |
| `model` | With no characters loaded: any string routes to the base model (response names `--model-id`). With `--cartridge` or `--characters` loaded: `--model-id` (unmodified base unless a character explicitly claims that id) or any loaded character id; omitting `model` with `--cartridge` routes to that cartridge; unknown ids return `404` `model_not_found`. |
| `knobs`, `inkpot_knobs` | Optional object mapping live knob names of the selected character to finite numbers in `[-100, 100]` (overriding `default_knobs`; `0` disables a knob with zero overhead). Unknown knob names, out-of-range/non-finite values, or knobs sent to the unmodified base model return `400`. |
| `ignore_character_system` | Optional boolean (default `false`). When `false` and the selected character defines `system_prompt`, it is prepended as a leading `system` message only if the request contains no `system` message. |
| `n` | `1` only. |
| `user` | accepted (ignored). |
| `presence_penalty`, `frequency_penalty` | `0` only. |
| `logprobs` | `false` only. |
| `response_format` | `{"type": "text"}` only. |

### Response Format & Timings
Responses return an OpenAI `chat.completion` object whose `message` contains `content` (`null` when
only tool calls are present), optional `reasoning_content`, and optional `tool_calls`.
`finish_reason` is `"stop"`, `"tool_calls"`, or `"length"`.
- `usage`: `prompt_tokens`, `completion_tokens` (including EOS), `total_tokens`,
  `prompt_tokens_details.cached_tokens` (reused prefix tokens), and
  `completion_tokens_details.reasoning_tokens`.
- `timings`:

| key | meaning |
|---|---|
| `admission` | `parse_ms`, `render_ms`, `tokenize_ms`, `total_ms` on the connection thread before queueing |
| `queue_ms` | time spent waiting behind other requests |
| `resume` | how the prompt started: `cold`, `extend`, `back1`, or `checkpoint` |
| `cache_n` / `prefix_reused` | prompt tokens skipped via KV reuse |
| `prompt_n`, `prompt_ms`, `prompt_per_second` | prompt tokens computed and prefill throughput |
| `prefill` | `chunk`, `chunks`, `batched_n`, `batched_ms`, `batched_per_second`, `steps` (`1` for the final decode step) |
| `ttft_ms` | time to first generated token (excluding queue wait) |
| `predicted_n`, `predicted_ms`, `predicted_per_second` | generated tokens and decode throughput |
| `rewrap_ms` | set when weights were re-wrapped after `--idle-release` |
| `checkpoint` | state checkpoint metadata after this request (position, saved bytes, ring rows) |

### Streaming (`"stream": true`)
Follows OpenAI SSE chunk format:
1. Initial role delta: `{"role": "assistant", "content": ""}`.
2. Incremental `{"reasoning_content": ...}` and `{"content": ...}` deltas as tokens arrive (with
   `Utf8Stream` buffering incomplete multibyte UTF-8 sequences).
3. Validated tool calls emitted as two deltas when each tool block closes:
   `{"index", "id", "type", "function": {"name", "arguments": ""}}` followed by the complete
   `arguments` string.
4. Final chunk with `finish_reason` and `timings`, optional usage chunk if
   `stream_options.include_usage` is set, and `data: [DONE]`.
5. During long prefills, an SSE keepalive comment (`: prefill done/total`) is emitted at most every
   5 s between chunks.

Client disconnects cancel the job whether queued or actively running (checked between chunks and
between tokens).

### `GET /health`
Reports `status` (`loading`, `ok`, `error`), `backend`, `trunk` (`"instruct"` or `"base"`), `busy`,
`queued`, `characters`, `characters_count`, `weights` (`wrapped` or `released`), active state
(`state_tokens`, `checkpoint`), `pack` / `pack_rejected` / `pack_resident_gib`, `sampler`,
`default_effort`, and memory telemetry (`free_pct`, `weights_resident_gib`, `phys_footprint`). On
Metal, `/health` measures memory off the request lock (`~94 ms` via `proc_pid_rusage` + 4-thread
`mincore`) so polling never stalls active chat requests.

---

## Text Pipeline: Tokenizer, Chat Template & Dual-Trunk Formatting

All text configuration is read directly from the checkpoint directory: `tokenizer.json`,
`config.json`, and (on Instruct) `chat_template.jinja`.

- **Tokenizer (`serve/tokenizer.rs`):** byte-level BPE written directly from `tokenizer.json`
  (leftmost-longest added-token splitting, `fancy-regex` pre-tokenization for `\s+(?!\S)`,
  `ignore_merges`, and a heap-ordered O(n log n) merge loop so long unbroken runs tokenize in
  milliseconds).
- **Instruct trunk (`--trunk instruct`, or `--trunk auto` with `chat_template.jinja`):**
  - **Chat template (`serve/template.rs`):** rendered via `minijinja` matching Hugging Face
    `transformers` (`trim_blocks`/`lstrip_blocks` on, Python-compatible `tojson`, `raise_exception`,
    `{% generation %}` pass-through, and client key-order preservation via `OMap`). There is no
    generation prompt; the model emits `<|message_model|>` itself and stops on
    `<|content_model_end_sampling|>` (token id `200006`).
  - **Reasoning effort:** rendered as `<|message_system|><|content_text|>Thinking effort level: X<|end_message|>`
    with `none=0`, `minimal=0.1`, `low=0.2`, `medium=0.7`, `high=0.9`, `xhigh=0.99`, `max=0.99`, or
    any numeric value in `[0, 0.99]` (excluding `(0, 0.0001)` to avoid scientific-notation formatting
    drift). Even at `none`, the model may emit a brief thinking block.
  - **Verification:** `inkpot prompt-check --ckpt <dir>` verifies template rendering and round-trip /
    incremental tokenization against saved fixtures (`crates/inkpot/fixtures/serve/prompt-cases.json`).
- **Base trunk — experimental (`--experimental-use-inkling-base` with `--trunk base`, or `--trunk auto` without `chat_template.jinja`):**
  - **Plain-dialogue formatting (`format_base_prompt()` in `serve/mod.rs`):** joins leading `system`
    messages at the top (separated by `\n\n`), formats each `user` message as `User: <content>\n`
    and each `assistant` message as `<Speaker>: <content>\n` (sanitizing `<Speaker>` to collapse
    whitespace, strip `:` and newlines, and fall back to `"Assistant"` if empty or `"User"`/`"Human"`),
    and appends `<Speaker>:` with no trailing space so BPE attaches the space naturally.
  - **EOS & streaming stop-sequence backstop (`serve/chat.rs`):** generation stops on
    `<|endoftext|>` (`199999`, resolved from `tokenizer.json`) **or** any match in `StopMatcher`,
    which combines `BASE_DEFAULT_STOPS` (`"\nUser:"`, `"\n\nUser:"`, `"\r\nUser:"`, `"\nuser:"`,
    `"\nHuman:"`, `"\nhuman:"`, self-cue `"\n<Speaker>:"` + CRLF variants, `"<|endoftext|>"`) with
    any client-supplied OpenAI `"stop"` strings. Leading-space trimming runs after stop matching
    (so client stops with leading spaces still match at reply start), and trailing whitespace is
    trimmed cleanly at EOS so streamed SSE and non-streamed outputs match byte-for-byte without
    leaking stop markers or stray trailing newlines.
  - **Dialogue-only behavior:** `tools`, `tool_choice`, and `reasoning_effort` are accepted and
    gracefully ignored on `Trunk::Base` (no `<think>` blocks or tool-call parsing).
  - **Measured Metal throughput (32 GiB Apple Silicon Mac, `Inkling-2-Mini-Base` + `.inkpack`):**
    `.inkpack` compresses the Base BF16 weights to `2.11 GiB` (`11.25 bits/weight`), matching
    Instruct byte-for-byte in layout; single-stream Metal decode measures **`~26.5–29.3 tok/s`**
    with `--kv half`.

---

## Tool Calls

An assistant turn consists of blocks closed by `<|end_message|>` (`200010`) and terminated by
`<|content_model_end_sampling|>` (`200006`):

```text
<|message_model|><|content_thinking|>...<|end_message|>
<|message_model|><|content_text|>...<|end_message|>
<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
<|content_model_end_sampling|>
```

- **Token-ID parser (`serve/chat.rs`):** special markers are single token IDs and can never split
  across tokens. When the request declares `tools`, a tool block is buffered until `<|end_message|>`
  and emitted as a `tool_call` only when its JSON body is an object with non-empty string `name` and
  object `args` (preserving exact `args` key order and whitespace), while malformed or truncated
  blocks fall back cleanly to raw text content. When a request declares no `tools` (omitted or
  empty), any phantom `<|content_invoke_tool_json|>` block—valid, malformed, or truncated—is
  suppressed cleanly instead of leaking into `content` or `tool_calls`. Tested against recorded
  outputs (`crates/inkpot/fixtures/serve/outputs.json`) and `llama.cpp`'s Inkling 2 parser test
  cases (`NOTICE`).
- **No-tools decode-time prevention & `tool_choice: "none"`:** whenever `tool_choice` is `"none"`
  or `tools` is omitted/empty, tool declarations are omitted from the prompt, decode-time
  constraints ban `<|content_invoke_tool_json|>` and `<|content_invoke_tool_text|>` and restrict
  the token immediately after `<|message_model|>` to `[<|content_thinking|>, <|content_text|>]`,
  and the parser retains output-side suppression as defense-in-depth while still rendering prior
  tool history.

---

## State Reuse & KV Isolation (Metal)

Each session (`gpu::engine::Session`, `docs/MODEL.md §8`) holds:
- 8 full-attention KV caches (all positions) and 40 sliding-window 1,024-slot KV rings;
- 4 short-convolution states per visit stored in alternating parities.

When prefilling a prompt of length `n`, positions `at .. n - 1` run batched in `--chunk` slices, a
**checkpoint** is captured at `X = n - 1` (saving the convolution parity `3.8 MB` plus any ring
rows overwritten past position `X`, up to `160 MB` with half KV or `320 MB` with f32 KV), and the
final prompt token `X` runs as a single decode step to produce the first logits.

Resume modes (`serve/state.rs`):
- **`extend`:** new prompt extends the live state's exact token sequence and `VariantId`.
- **`back1`:** rewinds by one position when the previous last token ran as a single step.
- **`checkpoint`:** restores `X = n - 1` (bit-identical to a cold prefill; covers the common case
  where a client omits `reasoning_content` on subsequent turns or retries a prompt).
- **`cold`:** starts from position 0 (occurs when an early message, system prompt, tool list,
  `reasoning_effort`, character, or any knob value changes).

**Strict `VariantId` isolation:** every slot records `(character_id, base_scale_bits, active_knobs)`.
Prefix reuse succeeds only when both the token prefix **and** `VariantId` match verbatim. Moving a
live pad or switching characters always triggers a clean cold prefill under the new weights.

### Measured Reuse Verification (32 GiB Apple Silicon Mac)

| scenario | turn | prompt | reused (mode) | wall resumed | wall cold | same ids | top-2 logits | visit-routes differing |
|---|---:|---:|---|---:|---:|---|---|---|
| thinking dropped | 1 | 171 | 0 (cold) | 4.08 s | 4.18 s | yes (82) | bit-identical | 0 / 12,096 |
| | 2 | 244 | 170 (checkpoint) | 2.69 s | 3.10 s | yes (54) | bit-identical | 0 / 14,256 |
| | 3 | 273 | 243 (checkpoint) | 2.55 s | 3.20 s | yes (54) | bit-identical | 0 / 15,648 |
| thinking sent back, streamed | 1 | 171 | 0 (cold) | 4.17 s | 4.18 s | yes (82) | bit-identical | 0 |
| | 2 | 286 | 252 (extend) | 2.09 s | 2.77 s | yes (43) | within `7.6e-6` | 1 rank swap, 0 set flips |
| | 3 | 339 | 328 (extend) | 2.48 s | 3.42 s | yes (55) | within `2.3e-5` | 1 rank swap, 0 set flips |
| same, `--exact-resume` | 2 | 286 | 170 (checkpoint) | 2.32 s | 2.78 s | yes (43) | bit-identical | 0 |
| | 3 | 339 | 285 (checkpoint) | 2.64 s | 3.43 s | yes (55) | bit-identical | 0 |
| past window (2,664 tokens, f32 KV) | 1 | 2,664 | 0 (cold) | 12.44 s | 12.44 s | yes (84) | bit-identical | 0 / 131,856 |
| | 2 | 2,737 | 2,663 (checkpoint, 84 saved rows) | 2.74 s | 11.02 s | yes (51) | bit-identical | 0 / 133,776 |
| | 3 | 2,762 | 2,736 (checkpoint, 51 saved rows) | 2.80 s | 11.35 s | yes (56) | bit-identical | 0 / 135,216 |
| past window (`--kv half`) | 2 | 2,737 | 2,663 (checkpoint, 84 rows, 17.6 MB) | 2.68 s | 10.96 s | yes (51) | bit-identical | 0 |
| | 3 | 2,762 | 2,736 (checkpoint, 51 rows) | 2.74 s | 11.27 s | yes (56) | bit-identical | 0 |

---

## Multi-Slot Scheduling & Batching (Metal)

`--slots N` maintains `N` conversation states (`serve/sched.rs`; default `1`). Slot 0 allocates at
load; additional slots allocate on first use (`~0.44 GiB` each at 8k `--kv half`, `~0.88 GiB` at
`--kv f32`).
- **Slot selection:** picks the idle slot with the longest matching prefix and `VariantId` (ties to
  most recently used), else an empty allocated slot, else an unallocated slot, else LRU eviction.
- **`--batch B`** (default `N`): admits up to `B` concurrent streams; additional requests queue in
  arrival order.
- **Prefill/decode interleaving:** while streams decode, a newcomer's prefill chunks cap at
  `--mix-chunk` (default `256`), and after each chunk decoders get at least
  `chunk_wall × (1 - s) / s` (`--prefill-share`, default `0.5`).
- **Same-variant `B`-row steps:** when multiple streams decode concurrently with the **identical**
  `(variant_key, VariantId)`, `Engine::step_rows` (up to 8 rows/step) shares weight reads across
  rows (`42.83 tok/s` aggregate at `B=2`, `56.57 tok/s` at `B=4` on short `.inkpack` `--kv f32`
  prompts; bit-identical per row to solo decode). Streams with different characters or differing
  knob values (such as Studio's A/B Audition Split) interleave token by token (`~half` solo rate
  per lane). `--one-row-steps` forces sequential one-row steps for all streams.
- **Health & timing fields:** `/health` adds per-slot `slots`, `batch`, `decoding`, `prefilling`;
  `timings` adds `slot`, `batch` (`mean`/`max`), `stall_ms`, and `prefill.mix_chunk`.

---

## Idle Memory Behavior (Measured on 32 GiB Apple Silicon)

| when | `memory_pressure` free | wired (`vm_stat`) | weight mapping resident | `phys_footprint` |
|---|---:|---:|---:|---:|
| 0.3 s after request (unpacked) | 33% | 20.29 GiB | 17.59 GiB | 1.00 GiB |
| 5–90 s idle (unpacked) | **91–92%** | **1.82–1.84 GiB** | 17.59 GiB | 0.98–1.00 GiB |
| no `inkpot` process | 91% | 1.81 GiB | — | — |

Metal unwires the no-copy weight pages within ~5 s of the last command buffer; the mapping stays
resident as clean, reclaimable OS file cache. With batched prefill and `--kv half` at 8k context,
active `phys_footprint` peaks at `~0.96 GiB` (`~1.27 GiB` with `--kv f32`). With `.inkpack`, peak
wired memory during a request is `19.55 GiB` (`16.70 GiB` packed weights + session + OS).

---

## Limits
- Text only; no constrained decoding (`tool_choice: "required"` / named function and
  `response_format: json` return `400`; `strict: true` on tools is accepted without enforcement).
- Binds `127.0.0.1` only.
- `stop` applies to content only; `logprobs` is unsupported; `n` must be `1`.
- A trailing `assistant` message is rendered as a completed turn rather than continued in place.

---

## `--backend ref`: CPU Reference Server on Linux x86-64

```bash
inkpot serve ~/models/Inkling-2-Mini/model-00001-of-00001.safetensors --backend ref \
    [--port 18431] [--ckpt <dir>] [--max-ctx 8192] [--threads 16] [--chunk 64] \
    [--trunk auto|instruct|base] [--experimental-use-inkling-base] \
    [--edit <spec.json>] [--cartridge <dir>] [--characters <dir>] \
    [--model-id inkling-2-mini] [--max-lifetime <s>] [--pidfile <f>] \
    [--record <dir>] [--sampler f32|exact] [--keepalive <s>]
```

Implemented in `crates/inkpot/src/serve/refserver.rs` (compiled on non-macOS targets). It shares
the exact request/response, template, tokenizer, parser, character-routing, and
`POST /v1/characters/reload` layers with the Metal server, backed by `inkpot ref`'s exact `f32`
CPU forward pass (`f32` KV).

- **Execution model:** **every request is cold** (fresh session; no KV reuse, no checkpoints, no
  slots) and runs sequentially in arrival order. Neither `--chunk` nor `--threads` changes a single
  bit of output. `--chunk` defaults to `64`; `--chunk 256` prefills ~25% faster.
- **Metal-only flags refused:** `--kv half`, `--pack`, `--exact-resume`, `--idle-release`,
  `--force-routes`, `--abort-under`, `--start-min`, `--slots`, `--batch`, `--mix-chunk`,
  `--prefill-share`, and `--one-row-steps` exit with an explicit explanation. (`--no-reuse`,
  `--kv f32`, and `--no-pack` are accepted as no-ops.)
- `--edit <spec.json>`: applies replacement tensors, gate-row deletions, or pass counts in private
  memory at load (`reference/edit.rs`). A gate deletion across all 24 layers holds a 9.5 GB private
  copy of `w13` (~26.0 GiB RSS vs ~18.6 GiB baseline).
- `--keepalive S`: for non-streamed requests taking longer than `S` seconds, sends HTTP `200` with
  chunked transfer encoding and emits a whitespace keepalive byte every `S` seconds until the JSON
  payload is ready (preventing read timeouts on long CPU prompts).
- `/health`: reports `backend: "ref"`, `trunk` (`"instruct"` | `"base"`), `threads`, `chunk`,
  `max_ctx`, `kv: "f32"`, `characters`, `characters_count`, `rss_gib`, `rss_peak_gib`,
  `mem_available_gib`, and `weights_resident_gib`.
- **Measured throughput (Linux x86-64 with AVX-512):** `~29–54 tok/s` prefill (`--chunk 64..256`,
  16–32 threads) and `~7.4–14.3 tok/s` decode depending on host memory bandwidth; `~18.6 GiB` resident/mapped.

---

## Build & Test

```bash
cargo build --release --locked && cargo test --release --locked --all-targets
```
