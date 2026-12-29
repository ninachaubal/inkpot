# inkpot — Engine Design of Record

`inkpot` is a pure-Rust inference engine for Inkling 2 Mini, designed for Apple Silicon
(32 GiB unified memory) with a tight memory footprint alongside co-resident local services,
plus an exact pure-Rust CPU reference backend for Linux x86-64.
This document records the engine's design contract, memory budgets, exactness invariants, and
measured performance milestones.

## Design Decisions
1. **Pure Rust + runtime MSL.** Host code is written in stable Rust; GPU execution uses `objc2` +
   `objc2-metal`, with custom Metal Shading Language kernels compiled at load time from source
   embedded in the binary (macOS Xcode Command Line Tools only—no offline `metal` compiler is
   required). No MLX, no ggml, and no Python at run time.
2. **Native checkpoint precision.** Weights are read directly from the vendor's released safetensors
   file as released: NVFP4 experts (4-bit codes, two per byte, one E4M3 scale per 16 elements, one
   f32 scale per expert), MXFP8 experts in layers 20–23 (E4M3 values, one E8M0 scale per 32), and
   BF16 for all non-expert tensors. No lossy re-quantization is performed.
3. **Lossless weight packing (`.inkpack`).** `inkpot pack` compresses the text model's BF16
   matrices using `drinkme`'s exponent-radix BF16 codec (`sip`, 11.25 bits/weight on this model)
   and decodes them inside the Metal kernels that consume them. Every packed tensor decodes to the
   exact original bits and is verified tensor by tensor via SHA-256.
4. **Co-resident memory budget.** The engine is engineered to share a 32 GiB Apple Silicon host
   cleanly alongside co-resident local services (~1.6 GiB headroom). Memory is tracked as a
   first-class budget (see *Budgets* below).
5. **Text in, text out.** The vision tower (`model.visual.*`) is never mapped or wired into GPU
   memory.
6. **Licence hygiene.** All engine code is original or ported with explicit attribution from
   permissive (MIT / Apache-2.0) upstream references; see `NOTICE`.
7. **Served defaults (`inkpot serve`).** On Metal, the KV cache defaults to IEEE half precision
   (`--kv half`), mixed prefill chunks cap at 256 positions (`--mix-chunk 256`), a sibling
   `.inkpack` file is used automatically if it passes validation (`--no-pack` disables it), sampled
   requests default to `--sampler f32`, and requests that omit `reasoning_effort` use
   `--default-effort` (default `max`). Diagnostic commands (`inkpot run`, `inkpot ref`) retain f32
   KV and explicit flags.
8. **Optional Metal 4 tensor-op prefill.** Experimental tensor-op prefill modes
   (`INKPOT_PF_TENSOR=1..6`) are opt-in and output-changing; the exact f32 prefill remains the
   default.

## Model Summary
- See [`docs/MODEL.md`](MODEL.md) for the complete tensor layout and looped forward-pass
  specification.
- 24 physical layers; core layers 6–17 execute 3 passes (**48 layer visits**); per-visit KV and
  short-convolution state; top-8 of 128 MoE experts; 4 full-attention layers (`5, 11, 17, 23`) and
  20 sliding-window layers (window 1,024); vocab 201,024 (200,058 active logits).

## Budgets

### Per-Token Read Bandwidth
From the checkpoint header (`inkpot inspect`):
- **Unpacked:** **5.50 GB/token** = BF16 3.66 GB (attention 2.59 GB, re-read on each loop pass;
  unembed head 0.93 GB; controllers 0.11 GB) + NVFP4 1.58 GB + MXFP8 0.26 GB. BF16 accounts for
  two-thirds of decode traffic.
- **With `.inkpack` (`sip` at 11.25 bits/weight on BF16):** **4.414 GB/token** (`4,414,240,527` B),
  giving a bandwidth roofline of **36.4 tok/s** at 160.5 GB/s; text-only wired weights drop from
  `17.59 GiB` to **`16.70 GiB`**.
- **KV read overhead (half KV):** 192 MiB/token at 1k context, 472 MiB at 10k, 1,410 MiB at 40k.

### Memory Footprint (32 GiB Apple Silicon Reference Host)
The full checkpoint file is 19.53 GB (`18.19 GiB`); text-only tensors (excluding the vision tower)
total 18.89 GB (`17.59 GiB`).
- **Bounded transient memory:** prefill runs in fixed-size chunks (`--chunk 512` default; ~0.30 GiB
  arena), keeping total memory in use `<= weights + KV + 1 GiB` regardless of prompt length.
- **Residency telemetry:** because macOS `footprint -p` omits clean mmapped pages, the engine
  reports three figures: `phys_footprint`, resident weight pages via `mincore`, and
  `memory_pressure` lowest free percentage.
- **Zero-copy Metal buffers:** on the 32 GiB reference Mac (`maxBufferLength` 18.72 GiB,
  `recommendedMaxWorkingSetSize` 28.0 GiB), the text tensors are mmapped and wrapped directly as
  no-copy Metal buffers around the vision tower block (the vision tower is never wrapped).
- **Wiring behavior:** while GPU command buffers execute, the weight pages are wired
  (`memory_pressure` reads ~35% free on 32 GiB). Within ~5 s of becoming idle, Metal automatically
  unwires the pages (free memory returns to 91–92% with ~1.8 GiB wired, indistinguishable from no
  server running), while the clean file pages remain in the OS page cache.
- **Server process footprint:** ~0.96 GiB peak at 8k context with `--kv half` (~0.44 GiB session +
  ~0.30 GiB prefill arena); ~1.27 GiB with `--kv f32` (~0.88 GiB session + ~0.30 GiB arena).
- **Prefill compute bound:** prefill is FLOP-bound rather than bandwidth-bound. Measured f32 ALU
  throughput on the reference 32 GiB Apple Silicon GPU (`inkpot flops`) is **5.2 TFLOP/s**
  (~550 tok/s theoretical ceiling for this model).

## Verification & Measurement Rulers
1. **Correctness hierarchy:**
   - **Pure-Rust CPU reference (`inkpot ref`):** exact `f32`, deterministic, bit-identical across
     chunk sizes and thread counts. Serves as the reference for every Metal kernel. Because the
     8th and 9th MoE experts frequently score within `1e-3` to `1e-4` of each other, per-visit
     kernel comparisons force the reference's expert routes (`--load-routes`) so a single rounding
     tie-flip does not mask arithmetic checks. Between f32 decode on CPU and Metal, independent
     route flips are rare (1 flip across 175,248 visit-routes in teacher-forced verification).
     Chunked prefill sums GEMMs in a different order than decode and therefore flips near-ties
     more often on long prompts; checkpoint resume in `inkpot serve` is bit-identical to a cold
     prefill, while extend resume differs only at f32 summation-order level (`--exact-resume`
     eliminates even that difference for ~0.2 s/turn).
   - **Reference framework (`mlx-lm`):** checked via teacher-forced argmax across reference prompts
     (mismatches with top-2 margin `< 0.25` or where the reference's own prefill vs decode paths
     disagree are classified as ambiguous). The CPU reference matches 696 of 704 positions (all 8
     differences ambiguous) and matches 64/64 greedy tokens on short prompts; the Metal engine
     matches the CPU reference on 768 of 768 teacher-forced positions.
2. **Bandwidth roofline:** measured memory bandwidth ÷ bytes read per token. On the reference
   32 GiB Apple Silicon Mac, `inkpot bandwidth` measures **160.5 GB/s** (fused BF16 GEMV over
   8 GiB), yielding a roofline of **29.2 tok/s** unpacked (`5.50 GB/token`) and **36.4 tok/s**
   with `.inkpack` (`4.414 GB/token`).
3. **Measurement discipline:** throughput figures are reported with prompt length, KV format, and
   hardware bandwidth, taking the median of at least three runs.
4. **Output-changing optimizations:** any optimization that alters numerical output (e.g. Metal 4
   tensor-op prefill or speculative approximation) is opt-in and gated on full benchmark
   evaluations rather than token-agreement checks alone.

## Measured Engine Characteristics (32 GiB Apple Silicon Mac, 160.5 GB/s)
- **Unpacked Metal decode:** `24.9–25.2 tok/s` short (85% of unpacked roofline), `22.6 tok/s` at
  2.5k (`--kv f32`), `23.3 tok/s` at 2.5k (`--kv half`).
- **Packed Metal decode (`.inkpack`, bit-identical to unpacked across 768/768 positions):**
  - Short context: **`29.1–29.6 tok/s`** solo (80–81% of packed roofline).
  - 2.5k context: **`26.1 tok/s`** (`--kv f32`), **`26.9 tok/s`** (`--kv half`).
  - 10k context: **`21.0–21.3 tok/s`** (`--kv f32`).
  - 40k context: **`22.5 tok/s`** after pipelined decode-attention KV loads (up from `19.96 tok/s`).
  - Wired weights: **`16.70 GiB`** (down from `17.59 GiB`).
- **Batched Metal prefill (exact f32, bit-identical across chunk sizes):**
  - Unpacked: `316–332 tok/s` at 2.5k, `312 tok/s` at 10k (~7.85 s TTFT on cold 2.5k prompt).
  - With `.inkpack`: `~288–310 tok/s` at 2.5k (~8.71 s TTFT; unpack ALU trades ~10% prefill speed
    for +16% decode speed and −0.89 GiB wired weights).
  - Opt-in Metal 4 tensor-op prefill (`INKPOT_PF_TENSOR=6`): `~700 tok/s` at 2.5k, `~658 tok/s` at
    10k (output-changing, off by default).
- **Same-variant multi-row decode batching (`--slots N --batch B`, Metal, `.inkpack`, `--kv f32`):**
  - Grouped routed-expert kernels (`crates/inkpot/src/gpu/grouped.rs`) share weight reads across
    concurrent streams that share the same character and identical knob values (bit-identical per
    row to solo decode): **`29.19 / 42.83 / 56.57 tok/s`** aggregate at `B = 1 / 2 / 4` on short
    prompts (`×1.47` at `B=2`, `×1.94` at `B=4`).
  - Streams with distinct characters or differing knob values interleave token by token (no cross-variant
    batching).
- **Linux x86-64 CPU reference (`--backend ref`, AVX-512 fast paths, bit-identical f32):**
  - `29–41 tok/s` prefill (`--chunk 64..256`, 16–32 threads; up to `54 tok/s` on 32-thread AVX-512
    Zen 5), `7.4–14.3 tok/s` decode depending on host memory bandwidth and thread count; `~18.6 GiB`
    RSS. Every request runs cold and sequentially.
- **Weight edits (`--edit` / `inkpot edit-file`):** runtime tensor replacements in private memory
  on both CPU and Metal; derived safetensors files for expert gate-row deletions via copy-on-write
  cloning (`clonefile` on macOS).
- **Speculative drafting research components:** CPU and Metal reference ports for both the bundled
  multi-token predictor (`mtp.safetensors`, ~2.58/7 mean accepted tokens) and third-party Apache-2.0
  `incoai/Inkling-2-Mini-DFlash2` (~3.53/7 mean accepted tokens) with exact multi-row verification
  (`gpu/verify.rs`, `spec/`).

## Memory-Pressure Guards (macOS)
- Before mapping the model on macOS, `inkpot serve` checks `kern.memorystatus_level`
  (`--start-min 50` by default) and aborts if free memory drops below `--abort-under 15`%.
- Peak process footprint (`proc_pid_rusage`) and clean mmapped residency (`mincore`) are reported
  live via `GET /health`.
