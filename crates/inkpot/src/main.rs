use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage:
  inkpot init [--model <dir-or-model.safetensors>] [--uce-dir <dir>]
              [--characters <dir>] [--no-pack] [--no-starters] [--yes]
      idempotent first-time setup: download or register Inkling-2-Mini + uce-gemma, install
      basis bank, pack weights (macOS), synthesize starter characters, and write ~/.inkpot/config.json.

  inkpot synth (--spec <spec.json> | --import-card-v2 <card.json|card.png>) --out <char_dir>
               [--basis <inkpot-basis-v1.safetensors>] [--uce-dir <uce-gemma-dir>]
               [--harvest <model.safetensors> [--threads 12]]
               [--experimental-use-inkling-base [--trunk instruct|base]]
      0-step character cartridge & 3+1 2D XY live pad synthesizer (pure Rust + optional uce-gemma).

  inkpot studio [<model.safetensors>] [--characters <dir>] [--workspace <dir>] [--allow-bash]
                [--agent-workspace-tools]
                [--server http://127.0.0.1:18431]
                [--agent-server http://127.0.0.1:18432] [--agent-model inkling-2-mini]
                [--ckpt <dir>] [--pack <f>|--no-pack] [--kv half|f32] [--max-ctx <auto>]
                [--default-effort low|minimal|medium|high|max|<0..1>]
                [--backend metal|ref] [--threads 12] [--dump-screens <out_dir>]
                [--experimental-use-inkling-base [--trunk auto|instruct|base]]
      interactive ratatui character studio (Chat <-> Character, 3+1 2D XY pads, Inkblot ^W, A/B Split).

  inkpot serve [<file.safetensors>] [options]   (see `inkpot serve --help` and docs/SERVE.md)
      OpenAI-compatible chat endpoint on 127.0.0.1 with character routing, live knobs, and atomic reload.

  inkpot export --cartridge <dir> --out <path> --format peft-vllm|peft-hf|gguf|inkpot|v2-json
                [--knob <name=val> ...] [--base-model <hf_id>] [--include-tier-b] [--bf16|--f32] [--config <config.json>]
      export a character cartridge (base PEFT + live knobs) to vLLM PEFT, Hugging Face PEFT,
      llama.cpp GGUF v3 (inkling2_loop), inkpot cartridge directory, or Character Card V2 JSON.

  inkpot pack <file.safetensors> [--out <file.inkpack>] [--profile sip] [--json <out.json>]
  inkpot pack --verify <file.inkpack> <file.safetensors> [--json <out.json>]
  inkpot pack --measure <file.safetensors> [--only <name part>] [--json <out.json>]
      losslessly pack all BF16 text tensors into a sibling <stem>.inkpack file for Metal inference.

  inkpot inspect <file.safetensors> [--config <config.json>] [--tensors] [--json <out.json>]
                 [--expect-disk <bytes>] [--expect-read <bytes>] [--pack <file.inkpack>]
      mmap the file, parse its header, and print bytes on disk by role × dtype and bytes read per token.

  inkpot help dev
      show low-level engine, benchmark, verification, and diagnostic subcommands.
";

const DEV_USAGE: &str = "\
usage (developer & diagnostic subcommands):
  inkpot bandwidth [--gib 8] [--reps 5] [--warmup 2] [--file <path>] [--json <out.json>]
                   [--skip-cpu] [--quick] [--wrap-only]
      measure Metal memory bandwidth with decode-shaped BF16 GEMV and streaming read kernels (macOS).
  inkpot flops [--reps 5] [--json <out.json>] [--gemm M,N,K] [--experts ROWS,PER_EXPERT] [--tensor M,N,K]
      measure Metal GPU arithmetic throughput (scalar f32, simdgroup 8x8, Metal 4 tensor ops; macOS).
  inkpot ref <file.safetensors> (--prompt <record.json> | --ids <a,b,…>) [--config <config.json>]
             [--round none|bf16|oracle] [--threads 8] [--chunk 64] [--json <out.json>] [--out-dir <dir>]
             [--generate N] [--teacher-forced] [--stream-at POS [--activations <ref.json>]]
             [--logits-at POS[,POS…]] [--abort-under 15]
             [--dump-routes <routes.json>] [--load-routes <routes.json> [--routes-at POS,…]]
             [--force-routes <probe.json>] [--check-moe <probe dir>]
             [--attn-diag <dir> [--attn-diag-every 64] [--attn-diag-tail 256] [--attn-tiled]]
             [--dump-dist <dir>] [--edit <spec.json>]
             [--draft <mtp.safetensors> --draft-out <dir> [--draft-window 1023|all|1023,all]
              [--draft-batch 64] [--draft-set screen] [--draft-commit <sha>] [--draft-diag <dir>]
              [--draft-oracle <dir> --draft-oracle-at M,…]]
             [--paste <plan.json>] [--free-gen N]
      exact CPU reference forward pass (f32) and diagnostics.
  inkpot run <file.safetensors> (--prompt <record.json>[,…] | --ids <a,b,…>) [--config <config.json>]
             [--generate N] [--teacher-forced] [--logits-at POS[,POS…]] [--threads 8]
             [--stream-at POS [--activations <ref.json>] [--compare-stream <ref out-dir>]]
             [--dump-routes <f>] [--load-routes <f> [--routes-at POS,…]] [--check-kernels [--check-at POS]]
             [--profile N] [--json <out.json>] [--out-dir <dir>] [--abort-under 15]
             [--prefill batched|decode] [--chunk 512] [--head-rows 64] [--pf-profile] [--kv f32|half]
             [--pack <file.inkpack>] [--evict-bf16] [--dump-dist <dir>] [--edit <spec.json>]
             [--compare-prefill N[,N…] [--generate N]] [--gen-top2] [--state-digest <f>]
             [--spec oracle|none|wrong[:seed]|wrong-at:<k,…|mid|last|alternate>|wrong-mixed[:seed]
              [--spec-from <record>] [--spec-rows 4[,N…]] [--spec-attn a1|a2|a2-d128] [--spec-top2]
              [--spec-cost N[,N…] [--spec-cost-reps 20] [--spec-attn a1,a2,…]]]
      Metal GPU forward pass, kernel verification, profiling, and speculative verify runner (macOS).
  inkpot edit-file <model.safetensors> --edit <spec.json> --out <derived.safetensors> [--config <config.json>]
      create a derived model file with expert gate-row deletions applied.
  inkpot ref-dflash2 ...
      CPU reference DFlash2 drafter diagnostics.
  inkpot draft2 ...
      Metal GPU DFlash2 drafter runner (macOS).
  inkpot prompt-check --ckpt <dir> [--oracle <dir>] [--prompts <prompts.jsonl>] [--cases <cases.json>]
                      [--json <out.json>]
      verify chat template rendering and tokenization against saved prompt fixtures.
";

/// Hand-rolled flags: `--name value` pairs and bare `--switch`es after the positional arguments.
struct Flags {
    positional: Vec<String>,
    named: Vec<(String, Option<String>)>,
}

impl Flags {
    fn parse(args: &[String], switches: &[&str]) -> Result<Flags, String> {
        let mut f = Flags { positional: vec![], named: vec![] };
        let mut it = args.iter();
        while let Some(a) = it.next() {
            if let Some(name) = a.strip_prefix("--") {
                if switches.contains(&name) {
                    f.named.push((name.to_string(), None));
                } else {
                    let v = it.next().ok_or(format!("--{name} needs a value"))?;
                    f.named.push((name.to_string(), Some(v.clone())));
                }
            } else {
                f.positional.push(a.clone());
            }
        }
        Ok(f)
    }

    fn take(&mut self, name: &str) -> Option<String> {
        let i = self.named.iter().position(|(n, _)| n == name)?;
        self.named.remove(i).1
    }

    fn take_all(&mut self, name: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.named.len() {
            if self.named[i].0 == name {
                if let Some(v) = self.named.remove(i).1 {
                    out.push(v);
                }
            } else {
                i += 1;
            }
        }
        out
    }

    fn switch(&mut self, name: &str) -> bool {
        match self.named.iter().position(|(n, _)| n == name) {
            Some(i) => {
                self.named.remove(i);
                true
            }
            None => false,
        }
    }

    fn num<T: std::str::FromStr>(&mut self, name: &str) -> Result<Option<T>, String> {
        self.take(name).map(|v| v.replace(',', "").parse().map_err(|_| format!("--{name}: bad number {v:?}"))).transpose()
    }

    fn done(self) -> Result<(), String> {
        match self.named.first() {
            Some((n, _)) => Err(format!("unknown flag --{n}")),
            None => Ok(()),
        }
    }
}

fn inspect(args: &[String]) -> Result<bool, String> {
    let mut f = Flags::parse(args, &["tensors"])?;
    let file = match f.positional.as_slice() {
        [p] => PathBuf::from(p),
        _ => return Err("inspect takes one safetensors file".into()),
    };
    let a = inkpot::inspect::Args {
        file,
        config: f.take("config").map(PathBuf::from),
        tensors: f.switch("tensors"),
        json: f.take("json").map(PathBuf::from),
        expect_disk: f.num("expect-disk")?,
        expect_read: f.num("expect-read")?,
        pack: f.take("pack").map(PathBuf::from),
    };
    f.done()?;
    inkpot::inspect::run(&a)
}

#[cfg(target_os = "macos")]
fn bandwidth(args: &[String]) -> Result<bool, String> {
    let mut f = Flags::parse(args, &["skip-cpu", "quick", "wrap-only"])?;
    if !f.positional.is_empty() {
        return Err("bandwidth takes no positional arguments".into());
    }
    let a = inkpot::bandwidth::Args {
        gib: f.num("gib")?.unwrap_or(8.0),
        reps: f.num("reps")?.unwrap_or(5),
        warmup: f.num("warmup")?.unwrap_or(2),
        file: f.take("file").map(PathBuf::from),
        json: f.take("json").map(PathBuf::from),
        skip_cpu: f.switch("skip-cpu"),
        quick: f.switch("quick"),
        wrap_only: f.switch("wrap-only"),
    };
    f.done()?;
    if a.reps == 0 {
        return Err("--reps must be at least 1".into());
    }
    inkpot::bandwidth::run(&a)
}

#[cfg(target_os = "macos")]
fn flops(args: &[String]) -> Result<bool, String> {
    let mut f = Flags::parse(args, &[])?;
    let gemm = match id_list(f.take("gemm"))?.as_deref() {
        None => None,
        Some([m, n, k]) => Some((*m as usize, *n as usize, *k as usize)),
        Some(_) => return Err("--gemm takes M,N,K".into()),
    };
    let experts = match id_list(f.take("experts"))?.as_deref() {
        None => None,
        Some([t, per]) => Some((*t as usize, *per as usize)),
        Some(_) => return Err("--experts takes ROWS,PER_EXPERT".into()),
    };
    let tensor = match id_list(f.take("tensor"))?.as_deref() {
        None => None,
        Some([m, n, k]) => Some((*m as usize, *n as usize, *k as usize)),
        Some(_) => return Err("--tensor takes M,N,K".into()),
    };
    let a = inkpot::flops::Args { reps: f.num("reps")?.unwrap_or(5), json: f.take("json").map(PathBuf::from), gemm, experts, tensor };
    f.done()?;
    inkpot::flops::run(&a)
}

#[cfg(not(target_os = "macos"))]
fn flops(_args: &[String]) -> Result<bool, String> {
    Err("flops needs Metal (macOS)".into())
}

#[cfg(not(target_os = "macos"))]
fn bandwidth(_args: &[String]) -> Result<bool, String> {
    Err("bandwidth needs Metal (macOS)".into())
}

#[cfg(target_os = "macos")]
fn id_list(v: Option<String>) -> Result<Option<Vec<u64>>, String> {
    v.map(|s| s.split(',').map(|x| x.trim().parse().map_err(|_| format!("bad number {x:?} in {s:?}"))).collect()).transpose()
}

#[cfg(target_os = "macos")]
fn run_gpu(args: &[String]) -> Result<bool, String> {
    if args.iter().any(|a| a == "--batch") {
        return inkpot::gpu::batch::cli(args); // B1: the batched teacher-forced check
    }
    let mut f = Flags::parse(args, &["teacher-forced", "check-kernels", "pf-profile", "evict-bf16", "gen-top2", "spec-top2"])?;
    let model = match f.positional.as_slice() {
        [p] => PathBuf::from(p),
        _ => return Err("run takes one safetensors file".into()),
    };
    let prefill = match f.take("prefill").as_deref() {
        None | Some("batched") => inkpot::gpu::cmd::PrefillMode::Batched,
        Some("decode") => inkpot::gpu::cmd::PrefillMode::Decode,
        Some(m) => return Err(format!("--prefill takes batched or decode, not {m:?}")),
    };
    let a = inkpot::gpu::cmd::Args {
        model,
        config: f.take("config").map(PathBuf::from),
        prompts: f.take("prompt").map(|s| s.split(',').map(PathBuf::from).collect()).unwrap_or_default(),
        ids: id_list(f.take("ids"))?.map(|v| v.into_iter().map(|x| x as u32).collect()),
        threads: f.num("threads")?.unwrap_or(8),
        generate: f.num("generate")?,
        teacher_forced: f.switch("teacher-forced"),
        stream_at: f.num("stream-at")?,
        activations: f.take("activations").map(PathBuf::from),
        compare_stream: f.take("compare-stream").map(PathBuf::from),
        logits_at: id_list(f.take("logits-at"))?.unwrap_or_default().into_iter().map(|x| x as usize).collect(),
        dump_routes: f.take("dump-routes"),
        dump_dist: f.take("dump-dist").map(PathBuf::from),
        load_routes: f.take("load-routes"),
        routes_at: id_list(f.take("routes-at"))?.unwrap_or_default().into_iter().map(|x| x as usize).collect(),
        check_kernels: f.switch("check-kernels"),
        check_at: f.num("check-at")?,
        profile: f.num("profile")?,
        json: f.take("json"),
        out_dir: f.take("out-dir").map(PathBuf::from),
        abort_under: Some(f.num("abort-under")?.unwrap_or(15)),
        prefill,
        chunk: f.num("chunk")?.unwrap_or(512),
        head_rows: f.num("head-rows")?.unwrap_or(64),
        pf_profile: f.switch("pf-profile"),
        compare_prefill: id_list(f.take("compare-prefill"))?.unwrap_or_default().into_iter().map(|x| x as usize).collect(),
        kv: inkpot::gpu::engine::KvFormat::parse(f.take("kv").as_deref().unwrap_or("f32"))?,
        pack: f.take("pack").map(PathBuf::from),
        evict_bf16: f.switch("evict-bf16"),
        edit: f.take("edit").map(PathBuf::from),
        cartridge: f.take("cartridge").map(PathBuf::from),
        knobs: f.take_all("knob"),
        spec: None,
        gen_top2: f.switch("gen-top2"),
        state_digest: f.take("state-digest"),
    };
    let mut a = a;
    let spec_top2 = f.switch("spec-top2");
    let spec_cost = id_list(f.take("spec-cost"))?.map(|v| v.into_iter().map(|x| x as usize).collect::<Vec<_>>());
    if let Some(p) = f.take("spec") {
        let rows = id_list(f.take("spec-rows"))?.unwrap_or(vec![4]).into_iter().map(|x| x as usize).collect::<Vec<_>>();
        let arms: Vec<(String, usize)> = p.split('+').flat_map(|q| rows.iter().map(move |&n| (q.to_string(), n))).collect();
        a.spec = Some(inkpot::spec::run::SpecArgs {
            proposer: p.clone(),
            arms: arms.clone(),
            from: f.take("spec-from"),
            rows: rows.iter().copied().max().unwrap_or(4),
            attn: f.take("spec-attn").unwrap_or_else(|| "a2".into()),
            top2: spec_top2,
            cost: spec_cost,
            cost_reps: f.num("spec-cost-reps")?.unwrap_or(20),
        });
    } else if spec_cost.is_some() || spec_top2 {
        return Err("--spec-cost and --spec-top2 go with --spec".into());
    }
    f.done()?;
    if let Some(sp) = &a.spec {
        if sp.arms.iter().any(|x| !(1..=8).contains(&x.1)) || sp.cost.as_ref().is_some_and(|c| c.iter().any(|&n| !(1..=8).contains(&n))) {
            return Err("--spec-rows and --spec-cost take 1 to 8 rows".into());
        }
        if a.generate.is_none() || a.teacher_forced || a.profile.is_some() || !a.compare_prefill.is_empty() {
            return Err("--spec goes with --generate N (and not --teacher-forced, --profile or --compare-prefill)".into());
        }
    }
    inkpot::cartridge::validate_run_cartridge_flags(
        a.cartridge.is_some() || !a.knobs.is_empty(),
        a.spec.is_some(),
        a.spec.as_ref().is_some_and(|sp| sp.cost.is_some()),
        !a.compare_prefill.is_empty(),
        a.check_kernels,
    )?;
    if a.threads == 0 || a.generate == Some(0) || a.profile == Some(0) || a.chunk == 0 || a.head_rows == 0 || a.compare_prefill.contains(&0) {
        return Err("--threads, --generate, --profile, --chunk, --head-rows and --compare-prefill sizes must be at least 1".into());
    }
    if a.teacher_forced && a.generate.is_some() {
        return Err("--teacher-forced and --generate are separate runs".into());
    }
    if a.dump_dist.is_some() && !a.teacher_forced {
        return Err("--dump-dist needs --teacher-forced".into());
    }
    inkpot::gpu::cmd::run(&a)
}

#[cfg(not(target_os = "macos"))]
fn run_gpu(_args: &[String]) -> Result<bool, String> {
    Err("run needs Metal (macOS)".into())
}

fn reference(args: &[String]) -> Result<bool, String> {
    let mut f = Flags::parse(args, &["teacher-forced", "attn-tiled"])?;
    let model = match f.positional.as_slice() {
        [p] => PathBuf::from(p),
        _ => return Err("ref takes one safetensors file".into()),
    };
    let list = |v: Option<String>| -> Result<Option<Vec<u64>>, String> {
        v.map(|s| s.split(',').map(|x| x.trim().parse().map_err(|_| format!("bad number {x:?} in {s:?}"))).collect()).transpose()
    };
    let (round, oracle) = match f.take("round").as_deref() {
        None | Some("none") => (false, false),
        Some("bf16") => (true, false),
        Some("oracle") => (true, true),
        Some(r) => return Err(format!("--round takes none, bf16 or oracle, not {r:?}")),
    };
    let a = inkpot::reference::cmd::Args {
        model,
        config: f.take("config").map(PathBuf::from),
        prompts: f.take("prompt").map(|s| s.split(',').map(PathBuf::from).collect()).unwrap_or_default(),
        ids: list(f.take("ids"))?.map(|v| v.into_iter().map(|x| x as u32).collect()),
        round,
        oracle,
        threads: f.num("threads")?.unwrap_or(8),
        chunk: f.num("chunk")?.unwrap_or(64),
        generate: f.num("generate")?,
        teacher_forced: f.switch("teacher-forced"),
        stream_at: f.num("stream-at")?,
        activations: f.take("activations").map(PathBuf::from),
        logits_at: list(f.take("logits-at"))?.unwrap_or_default().into_iter().map(|x| x as usize).collect(),
        out_dir: f.take("out-dir").map(PathBuf::from),
        json: f.take("json").map(PathBuf::from),
        abort_under: Some(f.num("abort-under")?.unwrap_or(15)),
        force_routes: f.take("force-routes").map(PathBuf::from),
        check_moe: f.take("check-moe").map(PathBuf::from),
        dump_routes: f.take("dump-routes").map(PathBuf::from),
        load_routes: f.take("load-routes").map(PathBuf::from),
        routes_at: list(f.take("routes-at"))?.unwrap_or_default().into_iter().map(|x| x as usize).collect(),
        attn_diag: f.take("attn-diag").map(PathBuf::from),
        attn_diag_every: f.num("attn-diag-every")?.unwrap_or(64),
        attn_diag_tail: f.num("attn-diag-tail")?.unwrap_or(256),
        attn_tiled: f.switch("attn-tiled"),
        dump_dist: f.take("dump-dist").map(PathBuf::from),
        edit: f.take("edit").map(PathBuf::from),
        cartridge: f.take("cartridge").map(PathBuf::from),
        knobs: f.take_all("knob"),
        draft: f.take("draft").map(PathBuf::from),
        draft_out: f.take("draft-out").map(PathBuf::from),
        draft_window: f
            .take("draft-window")
            .unwrap_or("1023".into())
            .split(',')
            .map(|w| match w.trim() {
                "all" => Ok(None),
                n => n.parse().map(Some).map_err(|_| format!("--draft-window takes numbers and all, not {n:?}")),
            })
            .collect::<Result<_, _>>()?,
        draft_batch: f.num("draft-batch")?.unwrap_or(64),
        draft_set: f.take("draft-set").unwrap_or("screen".into()),
        draft_commit: f.take("draft-commit").unwrap_or_default(),
        draft_diag: f.take("draft-diag").map(PathBuf::from),
        draft_oracle: f.take("draft-oracle").map(PathBuf::from),
        draft_oracle_at: list(f.take("draft-oracle-at"))?.unwrap_or_default().into_iter().map(|x| x as usize).collect(),
        paste: f.take("paste").map(PathBuf::from),
        free_gen: f.num("free-gen")?,
    };
    f.done()?;
    if a.draft.is_none() && (a.draft_out.is_some() || a.draft_diag.is_some() || a.draft_oracle.is_some()) {
        return Err("--draft-out, --draft-diag and --draft-oracle go with --draft".into());
    }
    if a.draft_batch == 0 || a.draft_window.is_empty() || a.draft_window.contains(&Some(0)) {
        return Err("--draft-batch and --draft-window must be at least 1".into());
    }
    if a.chunk == 0 || a.threads == 0 || a.generate == Some(0) || a.attn_diag_every == 0 {
        return Err("--chunk, --threads, --generate and --attn-diag-every must be at least 1".into());
    }
    inkpot::reference::cmd::run(&a)
}

fn edit_file(args: &[String]) -> Result<bool, String> {
    let mut f = Flags::parse(args, &[])?;
    let model = match f.positional.as_slice() {
        [p] => PathBuf::from(p),
        _ => return Err("edit-file takes one safetensors file".into()),
    };
    let a = inkpot::edit_file::Args {
        model,
        edit: f.take("edit").map(PathBuf::from).ok_or("edit-file needs --edit <spec.json>")?,
        out: f.take("out").map(PathBuf::from).ok_or("edit-file needs --out <derived.safetensors>")?,
        config: f.take("config").map(PathBuf::from),
    };
    f.done()?;
    inkpot::edit_file::run(&a)
}

fn pack(args: &[String]) -> Result<bool, String> {
    let mut f = Flags::parse(args, &["measure"])?;
    let verify = f.take("verify").map(PathBuf::from);
    let model = match f.positional.as_slice() {
        [p] => PathBuf::from(p),
        _ => return Err("pack takes one safetensors file (and --verify <pack>)".into()),
    };
    let a = inkpot::pack::Args {
        model,
        out: f.take("out").map(PathBuf::from),
        profile: f.take("profile").unwrap_or_else(|| "sip".into()),
        verify,
        measure: f.switch("measure"),
        json: f.take("json").map(PathBuf::from),
        only: f.take("only"),
    };
    f.done()?;
    inkpot::pack::run(&a)
}

fn export_cmd(args: &[String]) -> Result<bool, String> {
    let mut f = Flags::parse(args, &["include-tier-b", "bf16", "f32"])?;
    if !f.positional.is_empty() {
        return Err("export takes named flags (--cartridge, --out, --format)".into());
    }
    let bf16 = f.switch("bf16");
    let f32_flag = f.switch("f32");
    if bf16 && f32_flag {
        return Err("export: specify at most one of --bf16 or --f32".into());
    }
    let dtype = if bf16 {
        Some(inkpot::export::OutDtype::Bf16)
    } else if f32_flag {
        Some(inkpot::export::OutDtype::F32)
    } else {
        None
    };
    let a = inkpot::export::Args {
        cartridge: f.take("cartridge").map(PathBuf::from).ok_or("export needs --cartridge <dir>")?,
        out: f.take("out").map(PathBuf::from).ok_or("export needs --out <path>")?,
        format: inkpot::export::Format::parse(&f.take("format").ok_or("export needs --format peft-vllm|peft-hf|gguf|inkpot|v2-json")?)?,
        knobs: f.take_all("knob"),
        base_model: f.take("base-model").unwrap_or_default(),
        include_tier_b: f.switch("include-tier-b"),
        dtype,
        config: f.take("config").map(PathBuf::from),
    };
    f.done()?;
    inkpot::export::run(&a)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("init") => inkpot::init::cli(&args[1..]),
        Some("inspect") => inspect(&args[1..]),
        Some("bandwidth") => bandwidth(&args[1..]),
        Some("flops") => flops(&args[1..]),
        Some("ref") => reference(&args[1..]),
        Some("ref-dflash2") => inkpot::reference::dflash2::cmd::cli(&args[1..]),
        Some("pack") => pack(&args[1..]),
        Some("export") => export_cmd(&args[1..]),
        Some("synth") => inkpot::synth::cli(&args[1..]),
        Some("edit-file") => edit_file(&args[1..]),
        Some("run") => run_gpu(&args[1..]),
        #[cfg(target_os = "macos")] Some("draft2") => inkpot::gpu::dflash2::cmd::cli(&args[1..]),
        Some("serve") => inkpot::serve::cli(&args[1..]),
        Some("studio") => inkpot::studio::cli(&args[1..]),
        Some("prompt-check") => inkpot::serve::prompt_check_cli(&args[1..]),
        Some("help") if args.get(1).map(String::as_str) == Some("dev") => {
            print!("{DEV_USAGE}");
            Ok(true)
        }
        Some("help" | "--help" | "-h") | None => {
            print!("{USAGE}");
            Ok(true)
        }
        Some(cmd) => Err(format!("unknown command {cmd:?}\n{USAGE}")),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("inkpot: {e}");
            ExitCode::from(2)
        }
    }
}
