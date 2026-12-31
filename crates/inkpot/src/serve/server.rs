//! `inkpot serve`: the HTTP side, the queue and the worker that owns the GPU (docs/SERVE.md).
//!
//! Threads: the main thread accepts on 127.0.0.1 and gives each connection a thread; a connection
//! thread checks the request, renders and tokenizes the prompt (so a bad request is a 400 before
//! it waits), queues a job and then writes what the worker sends back, as one JSON response or as
//! Server-Sent Events. One worker thread owns the engine and runs one job at a time, in arrival
//! order. A connection thread that sees its client gone (a failed write, or `peer_closed` while it
//! waits) sets the job's cancel flag; the worker checks it between tokens, and skips a job that was
//! cancelled while queued.
//!
//! The worker keeps the last sequence's state (the session, the tokens it holds and the one
//! checkpoint, `serve::state`) across requests. With `--idle-release S` it drops the engine (the
//! no-copy weight buffers, so the GPU's wiring of the weights' pages ends) after S seconds without a
//! request, keeps the session, and wraps the weights again on the next request.

use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use super::{Flags, Trunk};
use super::api::{self, ApiError, ChatRequest, DefaultEffort, ToolChoice, Usage};
use super::chat::{Event, Marks, Message, OutputDecoder, StopMatcher, ToolCall, base_stops};
use super::http::{self, HttpError};
use super::json::J;
use super::sample::{self, Params, Rng};
use super::sched::{self, Policy, Sched, SlotView, Tick};
use super::spec::{
    self, AdaptiveDraftK, DraftMode, MtpResolution, SpecMode, SpecScratch, SpecStats, VerifyDecision,
};
use super::state::{Checkpoint, Layout, Op, Resume, Store, VisitLayout};
use super::template::ChatTemplate;
use super::tokenizer::Tokenizer;
use crate::gpu::engine::{Engine, KvFormat, Session, TapsRing};
use crate::gpu::mtp::{Fold as MtpFold, MtpModel, MtpSlotState, Opts as MtpOpts, Store as MtpStore};
use crate::gpu::prefill::Prefill;
use crate::gpu::verify::Verifier;
use crate::meter::Meter;
use crate::metal;
use crate::reference::config::TextConfig;
use crate::reference::draft::DraftConfig;
use crate::reference::weights::Weights;
use crate::routes::{RouteMap, Routes};
use crate::safetensors::SafeTensors;

const USAGE: &str = "\
usage: inkpot serve [<model.safetensors>] [--ckpt <dir>] [--port 18431] [--max-ctx <auto>] [--chunk 512] [--kv half] [--pack <f>]
                    [--model-id inkling-2-mini] [--no-reuse] [--exact-resume] [--idle-release <s>] [--max-lifetime <s>]
                    [--pidfile <f>] [--record <dir>] [--abort-under 15] [--start-min 50] [--no-pack] [--sampler f32|exact]
                    [--spec auto|off] [--no-spec] [--mtp <mtp.safetensors>]
                    [--slots 1] [--batch <slots>] [--mix-chunk 256] [--prefill-share 0.5] [--one-row-steps]
                    [--default-effort max] [--trunk auto|instruct|base] [--experimental-use-inkling-base]
                    [--edit <spec.json>] [--cartridge <dir>] [--characters <dir>]
  An OpenAI-compatible chat endpoint on 127.0.0.1:<port> (never another address):
  POST /v1/chat/completions, GET /v1/models, GET /health, POST /v1/characters/reload.
  --ckpt: the directory with tokenizer.json, config.json, and (for Instruct) chat_template.jinja (default: the model's).
  --trunk auto|instruct|base: model trunk mode (default auto: instruct if chat_template.jinja exists, base otherwise).
  --experimental-use-inkling-base: opt in to experimental Inkling-2-Mini-Base (raw Base trunk) support (required for --trunk base or auto-detected Base checkpoints).
  --max-ctx: positions the session holds (prompt + generated; default auto-scales with physical RAM:
  16384 on <20 GiB, 32768 on >=20 GiB, 65536 on >=28 GiB, 131072 on >=48 GiB, fallback 8192). --chunk: positions a batched prefill chunk takes
  (default 512; its arena is about 0.58 MB a position). --kv half|f32: what the KV cache stores (half: half the
  bytes, default; f32: full precision). --no-reuse: every request starts cold. --exact-resume: resume only
  from the checkpoint (never extend the live state), so a resumed request computes exactly what a
  cold one does; it re-prefills the previous generation. --idle-release: drop the weights'
  GPU buffers after that many idle seconds (wrapped again on the next request). --max-lifetime: exit
  after that many seconds whatever happens (for tests). --record: write each request's prompt and
  generated ids (and each generated token's top-2 logits) to <dir>/<id>.json and the experts chosen at
  every position it computed to <dir>/<id>.routes.json. --force-routes <routes.json>: a debugging aid,
  force those experts at those positions in every request. --abort-under / --start-min: the memory
  rule (exit under 15 % free; refuse to start under 50 %). --pack <file.inkpack>: the BF16 tensors from
  the lossless pack (`inkpot pack`), decoded inside the kernels; the model file's BF16 region is
  then never wrapped. Default: the pack beside the model (<stem>.inkpack), if there is one and it
  passes the load-time checks (a default pack that fails them is left out, with a line saying why
  and `pack_rejected` in /health; a --pack that fails them is fatal). --no-pack: never use one.
  --sampler f32|exact: how a sampled request with top_p 1, no top_k and no banned id draws its token
  (default f32: f32 weights, about 4x less CPU a token; a seed may draw another token than with
  exact on near-flat distributions). Greedy requests never reach it.
  --slots N: N conversations' states at once, each request on the idle slot it resumes furthest
  into (sessions allocated on first use; default 1, one request at a time). --batch B: at most B
  requests at once (default N), interleaved token by token. While any decodes, a newcomer's prefill
  chunks take at most --mix-chunk positions, and after each chunk the decoders get at least its wall
  x (1 - s)/s (--prefill-share s, in (0, 1]). Streams decoding together on the same weights/knobs take
  one B-row step a token (up to 8 rows a step); --one-row-steps: one-row steps one after another.
  --default-effort <level|number|template>: the reasoning effort a request that names none is rendered at
  (default max). A request's own reasoning_effort wins. `template` passes nothing, so the template's
  own default (0.9, `high`) applies. A value the template refuses stops the server at startup.
  --edit <spec.json>: replacement tensors at load (reference/edit.rs; gate deletions are refused:
  serve a derived file from `inkpot edit-file`, with --ckpt and --pack of the original); /health
  and every response's timings then carry `edit`. Without it nothing changes.
  --spec auto|off / --no-spec / --mtp <path>: bundled MTP speculative decoding on Metal (default
  auto: loads mtp.safetensors beside the checkpoint on Instruct trunks, falls back cleanly if absent).
";

pub struct Args {
    pub model: PathBuf,
    pub ckpt: PathBuf,
    pub port: u16,
    pub max_ctx: usize,
    pub chunk: usize,
    pub kv: KvFormat,
    /// M3: the BF16 tensors from this pack (--pack: fatal if it fails its checks).
    pub pack: Option<PathBuf>,
    /// --no-pack: do not look for `<stem>.inkpack` beside the model.
    pub no_pack: bool,
    pub model_id: Option<String>,
    pub reuse: bool,
    pub exact_resume: bool,
    pub idle_release: Option<Duration>,
    pub max_lifetime: Option<Duration>,
    pub pidfile: Option<PathBuf>,
    pub record: Option<PathBuf>,
    pub force_routes: Option<PathBuf>,
    pub abort_under: i32,
    pub start_min: i32,
    pub max_body: usize,
    /// B1: --slots, --batch, --mix-chunk, --prefill-share.
    pub slots: usize,
    pub batch: usize,
    pub mix_chunk: usize,
    pub prefill_share: f64,
    /// --one-row-steps: streams decoding together take one-row steps one after another (stage A), not one
    /// B-row step.
    pub one_row_steps: bool,
    /// E1: --default-effort.
    pub default_effort: DefaultEffort,
    /// Native trunk mode (`"auto"` | `"instruct"` | `"base"`).
    pub trunk: String,
    /// Explicit opt-in flag (`--experimental-use-inkling-base`) for experimental Base trunk support.
    pub experimental_base: bool,
    /// A1: replacement tensors from this spec (--edit, gpu/edit.rs).
    pub edit: Option<PathBuf>,
    /// P1: single character cartridge (--cartridge) and/or multi-character root directory (--characters).
    pub cartridge: Option<PathBuf>,
    pub characters: Option<PathBuf>,
    pub f32_sampler: bool,
    /// Bundled MTP speculative decoding mode (`auto` | `off`) and optional explicit `mtp.safetensors` path.
    pub spec: SpecMode,
    pub mtp: Option<PathBuf>,
    /// Suppress per-request stderr logs (used when hosted in-process by `inkpot studio`).
    pub quiet: bool,
}

impl Args {
    pub fn resolved_model_id(&self, trunk: Trunk) -> String {
        self.model_id.clone().unwrap_or_else(|| match trunk {
            Trunk::Instruct => "inkling-2-mini".into(),
            Trunk::Base => "inkling-2-mini-base".into(),
        })
    }
}

pub fn cli(args: &[String]) -> Result<bool, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return Ok(true);
    }
    let mut f = Flags::parse(
        args,
        &[
            "no-reuse",
            "exact-resume",
            "no-pack",
            "one-row-steps",
            "no-spec",
            "experimental-use-inkling-base",
        ],
    )?;
    let model = match f.positional.as_slice() {
        [p] => PathBuf::from(p),
        [] => crate::init::resolve_default_model().ok_or_else(|| {
            format!(
                "serve takes one safetensors file — no model configured, run `inkpot init` (or pass <model.safetensors>)\n{USAGE}"
            )
        })?,
        _ => return Err(format!("serve takes one safetensors file\n{USAGE}")),
    };
    let secs = |v: Option<f64>| v.filter(|s| *s > 0.0).map(Duration::from_secs_f64);
    let cartridge = f.take("cartridge").map(PathBuf::from);
    let characters = f.take("characters").map(PathBuf::from).or_else(|| {
        if cartridge.is_none() {
            crate::init::resolve_default_characters_dir()
        } else {
            None
        }
    });
    let mut a = Args {
        ckpt: f.take("ckpt").map(PathBuf::from).unwrap_or_else(|| model.parent().unwrap_or(std::path::Path::new(".")).to_path_buf()),
        model,
        port: f.num("port")?.unwrap_or(18431),
        max_ctx: f.num("max-ctx")?.unwrap_or_else(crate::sys::default_metal_max_ctx),
        chunk: f.num("chunk")?.unwrap_or(512),
        kv: KvFormat::parse(f.take("kv").as_deref().unwrap_or("half"))?,
        pack: f.take("pack").map(PathBuf::from),
        no_pack: f.switch("no-pack"),
        model_id: f.take("model-id"),
        reuse: !f.switch("no-reuse"),
        exact_resume: f.switch("exact-resume"),
        idle_release: secs(f.num("idle-release")?),
        max_lifetime: secs(f.num("max-lifetime")?),
        pidfile: f.take("pidfile").map(PathBuf::from),
        record: f.take("record").map(PathBuf::from),
        force_routes: f.take("force-routes").map(PathBuf::from),
        abort_under: f.num("abort-under")?.unwrap_or(15),
        start_min: f.num("start-min")?.unwrap_or(50),
        max_body: 64 << 20,
        slots: f.num("slots")?.unwrap_or(1),
        batch: 0,
        mix_chunk: f.num("mix-chunk")?.unwrap_or(256),
        prefill_share: f.num("prefill-share")?.unwrap_or(0.5),
        one_row_steps: f.switch("one-row-steps"),
        default_effort: DefaultEffort::parse(f.take("default-effort").as_deref().unwrap_or("max"))?,
        trunk: f.take("trunk").unwrap_or_else(|| "auto".into()),
        experimental_base: f.switch("experimental-use-inkling-base"),
        edit: f.take("edit").map(PathBuf::from),
        cartridge,
        characters,
        f32_sampler: match f.take("sampler").as_deref() {
            None | Some("f32") => true,
            Some("exact") => false,
            Some(s) => return Err(format!("--sampler takes f32 or exact, not {s:?}")),
        },
        spec: {
            let no_spec = f.switch("no-spec");
            let spec_flag = f.take("spec");
            match (no_spec, spec_flag.as_deref()) {
                (true, Some(s)) if SpecMode::parse(s)? == SpecMode::Auto => {
                    return Err("--spec auto and --no-spec together".into());
                }
                (true, _) => SpecMode::Off,
                (false, Some(s)) => SpecMode::parse(s)?,
                (false, None) => SpecMode::Auto,
            }
        },
        mtp: f.take("mtp").map(PathBuf::from),
        quiet: false,
    };
    a.batch = f.num("batch")?.unwrap_or(a.slots);
    f.done()?;
    Trunk::validate_flag(&a.trunk)?;
    if a.trunk.trim().eq_ignore_ascii_case("base") {
        super::require_experimental_base(Trunk::Base, a.experimental_base)?;
    }
    if a.no_pack && a.pack.is_some() {
        return Err("--pack and --no-pack together".into());
    }
    if a.spec == SpecMode::Off && a.mtp.is_some() {
        return Err("--mtp and --no-spec / --spec off together".into());
    }
    if a.port < 1024 || a.max_ctx < 16 || a.chunk == 0 {
        return Err("--port must be at least 1024, --max-ctx at least 16 and --chunk at least 1".into());
    }
    if a.slots == 0 || a.batch == 0 || a.batch > a.slots || a.mix_chunk == 0 || !(a.prefill_share > 0.0 && a.prefill_share <= 1.0) {
        return Err("--slots and --mix-chunk must be at least 1, --batch from 1 to --slots, --prefill-share in (0, 1]".into());
    }
    run(a)
}

// ---------------------------------------------------------------------------------------------
// The engine side.

fn layout_of(s: &Session) -> Layout {
    Layout {
        kv_elem: s.kv_format.bytes(),
        visits: (0..s.kv_at.len())
            .map(|i| {
                let k = s.kv_at[i];
                VisitLayout {
                    k: k.k as usize,
                    v: k.v as usize,
                    cap: k.cap,
                    sliding: k.window.is_some(),
                    kvd: k.kvd,
                    conv_at: s.conv_at[i].map(|x| x as usize),
                    conv_c: s.conv_c[i],
                }
            })
            .collect(),
    }
}

/// One slot: a session, allocated on first use (slot 0 at load), its optional per-slot MTP context
/// store, the bookkeeping of what it holds (`Store`), and when it was last given a request.
struct Slot {
    sess: Option<Session>,
    mtp: Option<MtpSlotState>,
    store: Store,
    busy: bool,
    /// The admission counter at its last request (0: never), and when.
    last_used: u64,
    last_used_at: Option<Instant>,
}

struct Backend<'a> {
    st: &'a SafeTensors,
    rw: Weights<'a>,
    /// The engine and its batched-prefill arena (both dropped by an idle release).
    eng: Option<(Engine<'a>, Prefill)>,
    chunk: usize,
    kv: KvFormat,
    max_ctx: usize,
    slots: Vec<Slot>,
    /// The slot last given a request: the one `/health`'s `state_tokens` and `checkpoint` show.
    recent: usize,
    layout: Layout,
    /// A session's KV buffer in bytes, its convolution state in floats.
    kv_len: usize,
    conv_len: usize,
    msl_compile_s: f64,
    top_k: usize,
    pack: Option<&'a crate::pack::Pack>,
    /// --force-routes: set on every session.
    forced: RouteMap,
    /// B-row step buffers when MTP verifier is not present (`--slots >= 2`, unless `--one-row-steps`).
    /// When `verifier` is present, `step_rows` reuses `&verifier.rows` directly.
    rows: Option<crate::gpu::rows::Rows>,
    /// Bundled MTP speculative drafter source (borrowed from worker stack for `--idle-release` rewrap).
    mtp_src: Option<(&'a std::path::Path, &'a SafeTensors, DraftConfig)>,
    /// Shared MTP drafter weights, fold, pipelines, and scratch arena (dropped on idle release).
    mtp: Option<MtpModel>,
    /// Multi-row verifier (`nmax = 8`, `a2`); also reused by `step_rows` when present.
    verifier: Option<Verifier>,
    /// Shared `chunk.max(8)`-row prefill taps ring swapped onto the active slot during `chunk()`.
    prefill_taps: Option<TapsRing>,
    /// Reusable CPU scratch for Leviathan sampled speculative verification.
    spec_scratch: SpecScratch,
    /// Reason an auto-probed `mtp.safetensors` failed to load (surfaced in `/health`).
    spec_rejected: Option<String>,
    logits_src: LogitsSrc,
    /// Replacement tensors record (`--edit`), copied into every response's timings.
    edit: Option<Value>,
    /// GPU-uploaded character cartridges (re-uploaded on wrap after idle release).
    gpu_reg: Option<crate::gpu::cartridge::GpuRegistry>,
}

#[derive(Clone, Copy, Default)]
enum LogitsSrc {
    #[default]
    Arena,
    Prefill,
    Row(usize),
    Checkpoint(usize),
}

/// How a prompt was prefilled.
struct Prompt {
    reused: usize,
    how: Resume,
    /// The GPU's argmax after the last prompt token.
    argmax: u32,
    /// Batched chunks run, the positions in them and their wall time (the rest of `prompt_ms` is the
    /// last prompt token's decode step and the checkpoint).
    chunks: usize,
    batched: usize,
    batched_s: f64,
}

#[derive(Debug)]
enum GenError {
    Cancelled,
    Engine(String),
}

impl<'a> Backend<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        st: &'a SafeTensors,
        rw: Weights<'a>,
        max_ctx: usize,
        chunk: usize,
        kv: KvFormat,
        reuse: bool,
        slots: usize,
        pack: Option<&'a crate::pack::Pack>,
        reg: &crate::cartridge::Registry,
        mtp_src: Option<(&'a std::path::Path, &'a SafeTensors, DraftConfig)>,
        mtp_fatal: bool,
    ) -> Result<Backend<'a>, String> {
        let eng = Engine::with_pack(st, &rw, kv, pack)?;
        let gpu_reg = if reg.is_empty() { None } else { Some(crate::gpu::cartridge::GpuRegistry::upload(&eng.gpu, reg)?) };
        let eff_chunk = chunk.min(max_ctx);
        let mut pf = eng.prefiller(eff_chunk, 1)?;
        pf.head_gemv = true;

        let mtp_store = if kv == KvFormat::Half { MtpStore::Half } else { MtpStore::F32 };
        let mut active_mtp_src = mtp_src;
        let mut mtp: Option<MtpModel> = None;
        let mut verifier: Option<Verifier> = None;
        let mut prefill_taps: Option<TapsRing> = None;
        let mut spec_rejected: Option<String> = None;

        if let Some((path, dst, cfg)) = active_mtp_src.clone() {
            let opts = MtpOpts::for_server(&cfg, mtp_store, MtpFold::Bf16, max_ctx, eff_chunk);
            match MtpModel::load_gpu(&eng, dst, cfg, opts)
                .and_then(|m| Ok((m, eng.verifier(8, "a2")?, eng.taps_ring(eff_chunk.max(8))?)))
            {
                Ok((m, v, pt)) => {
                    mtp = Some(m);
                    verifier = Some(v);
                    prefill_taps = Some(pt);
                }
                Err(e) => {
                    if mtp_fatal {
                        return Err(format!("--mtp {}: {e}", path.display()));
                    }
                    spec_rejected = Some(format!("{}: {e}", path.display()));
                    active_mtp_src = None;
                }
            }
        }

        let (sess, slot0_mtp) = if let Some(ref m) = mtp {
            let mut s = eng.session_verify(max_ctx, 8)?;
            eng.taps_on(&mut s, 8)?;
            let ms = m.alloc_slot(&eng)?;
            (s, Some(ms))
        } else {
            (eng.session(max_ctx)?, None)
        };
        let layout = layout_of(&sess);
        let kv_len = layout.visits.iter().map(|v| v.v + v.cap * v.kvd).max().unwrap_or(0) * layout.kv_elem;
        let conv_len = layout.visits.iter().flat_map(|v| (0..4).map(move |j| v.conv_at[j] + 6 * v.conv_c[j])).max().unwrap_or(0);
        let msl_compile_s = eng.msl_compile_s;
        let top_k = eng.cfg.top_k;
        let mut first_sess = Some(sess);
        let mut first_mtp = slot0_mtp;
        let slots = (0..slots.max(1))
            .map(|_| Slot {
                sess: first_sess.take(),
                mtp: first_mtp.take(),
                store: Store::new(reuse),
                busy: false,
                last_used: 0,
                last_used_at: None,
            })
            .collect();
        Ok(Backend {
            st,
            rw,
            eng: Some((eng, pf)),
            chunk: eff_chunk,
            kv,
            max_ctx,
            slots,
            recent: 0,
            layout,
            kv_len,
            conv_len,
            msl_compile_s,
            top_k,
            pack,
            forced: RouteMap::new(),
            rows: None,
            mtp_src: active_mtp_src,
            mtp,
            verifier,
            prefill_taps,
            spec_scratch: SpecScratch::default(),
            spec_rejected,
            logits_src: LogitsSrc::Arena,
            edit: None,
            gpu_reg,
        })
    }

    fn active_rows(&self) -> Option<&crate::gpu::rows::Rows> {
        self.verifier.as_ref().map(|v| &v.rows).or(self.rows.as_ref())
    }

    fn spec_health_json(&self) -> Option<Value> {
        let (path, _, _) = self.mtp_src.as_ref()?;
        let m = self.mtp.as_ref();
        Some(json!({
            "enabled": true,
            "kind": "mtp",
            "path": path.display().to_string(),
            "draft_k": m.map_or(7, |x| x.cfg.k()),
            "model_bytes": m.map_or(0, |x| x.model_bytes()),
            "slot_bytes": m.map_or(0, |x| x.slot_bytes()),
        }))
    }

    /// The prefill arena's bytes.
    fn arena_bytes(&self) -> usize {
        self.eng.as_ref().map_or(0, |e| e.1.bytes())
    }

    /// The allocated sessions' KV and convolution bytes.
    fn session_bytes(&self) -> usize {
        self.slots.iter().filter_map(|s| s.sess.as_ref()).map(|s| s.kv_bytes().1 + self.conv_len * 4).sum()
    }

    /// Wrap the weights again if they were released; the seconds it took.
    fn wrap(&mut self, reg: &crate::cartridge::Registry) -> Result<Option<f64>, String> {
        if self.eng.is_some() {
            return Ok(None);
        }
        let t0 = Instant::now();
        let e = Engine::with_pack(self.st, &self.rw, self.kv, self.pack)?;
        let gpu_reg = if reg.is_empty() { None } else { Some(crate::gpu::cartridge::GpuRegistry::upload(&e.gpu, reg)?) };
        let mut pf = e.prefiller(self.chunk, 1)?;
        pf.head_gemv = true;
        if let Some((_, dst, ref cfg)) = self.mtp_src {
            let mtp_store = if self.kv == KvFormat::Half { MtpStore::Half } else { MtpStore::F32 };
            let opts = MtpOpts::for_server(cfg, mtp_store, MtpFold::Bf16, self.max_ctx, self.chunk);
            self.mtp = Some(MtpModel::load_gpu(&e, dst, cfg.clone(), opts)?);
            self.verifier = Some(e.verifier(8, "a2")?);
            self.prefill_taps = Some(e.taps_ring(self.chunk.max(8))?);
        }
        self.msl_compile_s = e.msl_compile_s;
        self.gpu_reg = gpu_reg;
        self.eng = Some((e, pf));
        Ok(Some(t0.elapsed().as_secs_f64()))
    }

    fn release(&mut self) {
        self.eng = None;
        self.gpu_reg = None;
        self.mtp = None;
        self.verifier = None;
        self.prefill_taps = None;
    }

    /// The idle slot a prompt goes to (`sched::choose`, matching `variant_key` and `variant_id`),
    /// or None when every slot is busy.
    fn choose(&self, prompt: &[u32], variant_key: u64, variant_id: &crate::cartridge::VariantId) -> Option<usize> {
        let views: Vec<SlotView> = self.slots.iter().map(|s| SlotView { store: &s.store, allocated: s.sess.is_some(), busy: s.busy, last_used: s.last_used }).collect();
        sched::choose(&views, prompt, variant_key, variant_id)
    }

    /// Slot i's session, allocated if it has none yet (the weights are wrapped).
    fn allocate(&mut self, i: usize) -> Result<(), String> {
        if self.slots[i].sess.is_none() {
            let (eng, _) = self.eng.as_ref().expect("the weights are wrapped before a job runs");
            if let Some(ref m) = self.mtp {
                let mut s = eng.session_verify(self.max_ctx, 8)?;
                eng.taps_on(&mut s, 8)?;
                s.forced = self.forced.clone();
                self.slots[i].sess = Some(s);
                self.slots[i].mtp = Some(m.alloc_slot(eng)?);
            } else {
                let mut s = eng.session(self.max_ctx)?;
                s.forced = self.forced.clone();
                self.slots[i].sess = Some(s);
            }
        }
        Ok(())
    }

    fn sess(&self, i: usize) -> &Session {
        self.slots[i].sess.as_ref().expect("an admitted slot's session is allocated")
    }

    /// Where slot i's state lets the prompt start (`Store::begin`), with its session and MTP state brought there.
    fn begin(&mut self, i: usize, prompt: &[u32], variant_key: u64, variant_id: &crate::cartridge::VariantId) -> (usize, Resume, bool) {
        let (layout, kv_len, conv_len) = (&self.layout, self.kv_len, self.conv_len);
        let slot = &mut self.slots[i];
        let sess = slot.sess.as_mut().expect("an admitted slot's session is allocated");
        let (at, how) = slot.store.begin(prompt, variant_key, variant_id);
        match how {
            Resume::Cold => metal::buffer_slice_mut::<f32>(&sess.conv, conv_len).fill(0.0),
            Resume::Checkpoint => {
                let kv = metal::buffer_slice_mut::<u8>(&sess.kv, kv_len);
                let conv = metal::buffer_slice_mut::<f32>(&sess.conv, conv_len);
                slot.store.ckpt.as_ref().expect("begin keeps the checkpoint it resumes from").restore(layout, kv, conv);
            }
            Resume::Extend | Resume::Back1 => {}
        }
        sess.pos = at;
        let spec_synced = slot.mtp.as_mut().is_some_and(|ms| ms.sync_resume(at, how));
        (at, how, spec_synced)
    }

    /// At `Op::Checkpoint(x)`: slot i's checkpoint (including `x - 1`'s logits & argmax), if wanted.
    fn checkpoint(&mut self, i: usize, x: usize, argmax: u32) {
        if !self.slots[i].store.wants_checkpoint(x) {
            return;
        }
        let logits = self.logits().to_vec();
        let slot = &mut self.slots[i];
        let sess = slot.sess.as_ref().expect("an admitted slot's session is allocated");
        let conv = metal::buffer_slice::<f32>(&sess.conv, self.conv_len);
        slot.store.ckpt = Some(Checkpoint::take_with_head(&self.layout, conv, x, logits, argmax));
        if let (Some((eng, _)), Some(mtp), Some(ms)) = (self.eng.as_ref(), self.mtp.as_mut(), slot.mtp.as_mut()) {
            let _ = mtp.flush_slot(eng, ms);
            if ms.ctx_hi() == x {
                let _ = ms.set_checkpoint(x);
            }
        }
    }

    /// The checkpoint's saves for positions pos..pos + n of slot i's session, before they run.
    fn save_rows(&mut self, i: usize, n: usize) {
        let slot = &mut self.slots[i];
        let sess = slot.sess.as_ref().expect("an admitted slot's session is allocated");
        if let Some(c) = slot.store.ckpt.as_mut() {
            let kv = metal::buffer_slice::<u8>(&sess.kv, self.kv_len);
            for p in sess.pos..sess.pos + n {
                c.before_step(&self.layout, kv, p);
            }
        }
    }

    /// One decode step of slot i's session. Its logits and argmax stay in the engine's arena only until
    /// the next step of any slot: the caller reads them first.
    fn step(&mut self, i: usize, tok: u32, head: bool, routes: Option<&mut Routes>, adapter: Option<&crate::gpu::cartridge::GpuActiveAdapter>) -> Result<Option<(u32, f32)>, GenError> {
        self.save_rows(i, 1);
        let (eng, _) = self.eng.as_ref().expect("the weights are wrapped before a job runs");
        let slot = &mut self.slots[i];
        let sess = slot.sess.as_mut().expect("an admitted slot's session is allocated");
        let st = match eng.step_with_adapter(sess, tok, head, false, adapter) {
            Ok(st) => st,
            Err(e) => {
                // The session's state is unknown after a failed step: start the next request cold.
                slot.store.forget();
                if let Some(ms) = slot.mtp.as_mut() {
                    ms.reset();
                }
                return Err(GenError::Engine(e));
            }
        };
        let p0 = sess.pos - 1;
        if let Some(r) = routes {
            for vi in 0..eng.plan.visits.len() {
                r.record(vi, p0, &eng.chosen(vi));
            }
        }
        if let Some(ms) = slot.mtp.as_mut() {
            if ms.hi() == p0 {
                if let Ok(taps) = sess.taps_rows(p0, 1) {
                    let _ = ms.stage(p0, &taps);
                }
            }
        }
        slot.store.ran(&[tok]);
        self.logits_src = LogitsSrc::Arena;
        Ok(st.argmax)
    }

    /// Positions pos..pos + toks.len() of slot i as one batched chunk (`head`: evaluate the head on its
    /// last row, when the chunk reaches the end of the prompt).
    fn chunk(&mut self, i: usize, toks: &[u32], head: bool, routes: Option<&mut Routes>, adapter: Option<&crate::gpu::cartridge::GpuActiveAdapter>) -> Result<Option<(u32, f32)>, GenError> {
        self.save_rows(i, toks.len());
        let (eng, pf) = self.eng.as_ref().expect("the weights are wrapped before a job runs");
        let slot = &mut self.slots[i];
        let sess = slot.sess.as_mut().expect("an admitted slot's session is allocated");
        // Temporarily attach the shared 512-row prefill taps ring (restoring the slot's 8-row ring after).
        let swapped = if let Some(pf_ring) = self.prefill_taps.take() {
            let prev = sess.taps.replace(pf_ring);
            Some(prev)
        } else {
            None
        };
        let hr = head.then(|| (toks.len() - 1)..toks.len());
        let res = eng.prefill_with_adapter(pf, sess, toks, hr, false, adapter);
        let taps_out = if res.is_ok() && slot.mtp.is_some() {
            let p0 = sess.pos - toks.len();
            sess.taps_rows(p0, toks.len()).ok().map(|t| (p0, t))
        } else {
            None
        };
        if let Some(prev) = swapped {
            self.prefill_taps = sess.taps.take();
            sess.taps = prev;
        }
        let st = match res {
            Ok(st) => st,
            Err(e) => {
                slot.store.forget();
                if let Some(ms) = slot.mtp.as_mut() {
                    ms.reset();
                }
                return Err(GenError::Engine(e));
            }
        };
        if let Some(r) = routes {
            let p0 = sess.pos - toks.len();
            for j in 0..toks.len() {
                for vi in 0..eng.plan.visits.len() {
                    r.record(vi, p0 + j, &eng.pf_chosen(pf, vi, j));
                }
            }
        }
        if let (Some((p0, taps)), Some(mtp), Some(ms)) = (taps_out, self.mtp.as_mut(), slot.mtp.as_mut()) {
            if ms.hi() == p0 {
                if ms.stage(p0, &taps).is_ok() {
                    let _ = mtp.flush_slot(eng, ms);
                }
            }
        }
        slot.store.ran(toks);
        if head {
            self.logits_src = LogitsSrc::Prefill;
        }
        Ok(st.argmax)
    }

    fn logits(&self) -> &[f32] {
        let (eng, pf) = self.eng.as_ref().unwrap();
        match self.logits_src {
            LogitsSrc::Arena => eng.logits(),
            LogitsSrc::Prefill => eng.pf_logits(pf, 0),
            LogitsSrc::Row(k) => self.active_rows().unwrap().logits(eng, k),
            LogitsSrc::Checkpoint(i) => &self.slots[i].store.ckpt.as_ref().unwrap().logits,
        }
    }

    /// One B-row decode step of these slots' sessions with these tokens (`Engine::step_rows`):
    /// each row the same computation as its one-row step. Also stages each slot's 1 tap row into
    /// its `MtpSlotState` so MTP stays warm when the batch returns to solo decode.
    fn step_rows(&mut self, slots: &[usize], toks: &[u32], adapter: Option<&crate::gpu::cartridge::GpuActiveAdapter>) -> Result<Vec<u32>, String> {
        for &i in slots {
            self.save_rows(i, 1);
        }
        let (eng, _) = self.eng.as_ref().expect("the weights are wrapped before a job runs");
        let rows = self.verifier.as_ref().map(|v| &v.rows).or(self.rows.as_ref()).expect("the B-row buffers");
        let mut by: Vec<Option<&mut Slot>> = self.slots.iter_mut().map(Some).collect();
        let mut picked: Vec<&mut Slot> = slots.iter().map(|&i| by[i].take().expect("distinct slots")).collect();
        let r = {
            let mut ss: Vec<&mut Session> = picked.iter_mut().map(|s| s.sess.as_mut().expect("an admitted slot's session is allocated")).collect();
            eng.step_rows_with_adapter(rows, &mut ss, toks, true, false, adapter)
        };
        match r {
            Ok((_, am)) => {
                for (s, &t) in picked.iter_mut().zip(toks) {
                    s.store.ran(&[t]);
                    if let (Some(sess), Some(ms)) = (s.sess.as_ref(), s.mtp.as_mut()) {
                        let p0 = sess.pos - 1;
                        if ms.hi() == p0 {
                            if let Ok(taps) = sess.taps_rows(p0, 1) {
                                let _ = ms.stage(p0, &taps);
                            }
                        }
                    }
                }
                Ok(am.iter().map(|a| a.expect("the head ran").0).collect())
            }
            Err(e) => {
                // The sessions' state is unknown after a failed step: their next requests start cold.
                for s in picked.iter_mut() {
                    s.store.forget();
                    if let Some(ms) = s.mtp.as_mut() {
                        ms.reset();
                    }
                }
                Err(e)
            }
        }
    }

    /// The experts row k chose at visit `vi` in the last B-row step.
    fn rows_chosen(&self, k: usize, vi: usize) -> Vec<usize> {
        self.active_rows().unwrap().chosen(&self.eng.as_ref().unwrap().0, k, vi)
    }
}

// ---------------------------------------------------------------------------------------------
// Jobs and what the worker sends back.

struct Job {
    id: String,
    req: ChatRequest,
    prompt: Vec<u32>,
    character_id: Option<String>,
    speaker_name: String,
    effective_knobs: BTreeMap<String, f32>,
    variant_key: u64,
    variant_id: crate::cartridge::VariantId,
    /// E1: the effort the prompt was rendered at (`template`: none passed) and whether the request or the default named it.
    effort: String,
    effort_from: &'static str,
    body: Option<String>,
    cancel: Arc<AtomicBool>,
    tx: Sender<Ev>,
    enqueued: Instant,
    /// What `chat` spent before the job was queued: parse, render, tokenize and the whole (G3: the worker's
    /// own timings start after this).
    admission: Value,
}

enum Ev {
    /// Prompt tokens processed so far (sent every few seconds during a long prefill).
    Progress(usize, usize),
    Reasoning(String),
    Content(String),
    Tool(usize, String, ToolCall),
    Done { finish: &'static str, usage: Usage, timings: Value },
    Error(ApiError),
}

#[derive(Default)]
struct Status {
    state: &'static str,
    error: Option<String>,
    busy: bool,
    wrapped: bool,
    map: (usize, usize),
    pack_map: (usize, usize),
    /// The pack in use, and why a pack found beside the model was not.
    pack: Option<String>,
    pack_rejected: Option<String>,
    /// Bundled MTP speculative decoding status and rejection reason (if auto-probe failed).
    spec: Option<Value>,
    spec_rejected: Option<String>,
    /// Replacement tensors record (`--edit`).
    edit: Option<Value>,
    tokens: usize,
    ckpt: Option<(usize, usize, usize)>,
    requests: u64,
    released: u64,
    rewrapped: u64,
    msl_compile_s: f64,
    kv_bytes: usize,
    arena_bytes: usize,
    /// B1: the slots, and the streams decoding and prefilling.
    slots: Vec<SlotStatus>,
    decoding: usize,
    prefilling: usize,
}

#[derive(Clone, Default)]
struct SlotStatus {
    busy: bool,
    tokens: usize,
    ckpt: Option<(usize, usize, usize)>,
    last_used: Option<Instant>,
    allocated: bool,
}

struct Shared {
    tok: Tokenizer,
    tpl: Option<ChatTemplate>,
    trunk: Trunk,
    model_id: String,
    marks: Option<Marks>,
    base_eos: u32,
    reg: RwLock<Arc<crate::cartridge::Registry>>,
    args: Args,
    status: Mutex<Status>,
    queued: AtomicUsize,
    active_conns: AtomicUsize,
    serial: AtomicUsize,
    started: u64,
}

impl Shared {
    #[inline]
    fn quiet(&self) -> bool {
        self.args.quiet || crate::is_tui_stderr_suppressed()
    }
}

const MAX_CONNS: usize = 64;

struct ConnGuard(Arc<Shared>);
impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.active_conns.fetch_sub(1, Ordering::Relaxed);
    }
}

fn now_s() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn ms(d: Duration) -> f64 {
    (d.as_secs_f64() * 1e6).round() / 1e3
}

fn rate(n: usize, d: Duration) -> Option<f64> {
    (n > 0 && d.as_secs_f64() > 0.0).then(|| (n as f64 / d.as_secs_f64() * 100.0).round() / 100.0)
}

/// One request on its slot (B1): what `generate` kept in locals, so that one worker can step several
/// requests in turn. Its ops are the ones it would run alone: the prompt's chunks (cut at `--mix-chunk`
/// while others decode, which changes no bit), the last prompt token as a decode step with the head,
/// then one decode step per generated token; each step's logits are read before any other step runs.
struct Stream {
    job: Job,
    slot: usize,
    t0: Instant,
    rewrap_s: Option<f64>,
    n: usize,
    max_new: usize,
    pre: Prompt,
    /// None while the prompt is prefilled; then the token the next decode step runs.
    next: Option<u32>,
    /// Set when the stream ended in the last tick.
    end: Option<Result<(), GenError>>,
    t_prefill: Duration,
    t_decode: Instant,
    params: Params,
    no_tools: bool,
    banned: Vec<u32>,
    eos_id: u32,
    rng: Rng,
    parser: OutputDecoder,
    stop: StopMatcher,
    msg: Message,
    generated: Vec<u32>,
    reasoning_tokens: usize,
    finish: &'static str,
    gpu_argmax: Option<u32>,
    ttft: Option<Duration>,
    /// --record: the top two logits before each generated token ([id, logit, id, logit]), and the experts
    /// chosen at each position the request computes.
    margins: Vec<[f64; 4]>,
    routes: Option<Routes>,
    stopped: bool,
    last_progress: Instant,
    /// B1: the wall of other streams' prefill ops run while this one decoded; the decode steps' B.
    stall_s: f64,
    batch_sum: usize,
    batch_max: usize,
    batch_steps: usize,
    /// The chunk cap used while others decoded, if it was.
    mix_chunk: Option<usize>,
    /// Active GPU low-rank adapter and its weight variant identity for this stream.
    variant_key: u64,
    variant_id: crate::cartridge::VariantId,
    adapter: Option<crate::gpu::cartridge::GpuActiveAdapter>,
    /// Speculative decoding state for this stream.
    spec_synced: bool,
    adaptive_k: AdaptiveDraftK,
    spec_stats: SpecStats,
}

impl Stream {
    /// Admitted to slot i: the weights wrapped, the slot's session allocated and brought to the resume point.
    fn admit(b: &mut Backend, sh: &Shared, job: Job, i: usize, clock: u64) -> Result<Stream, (Job, String)> {
        let t0 = Instant::now();
        let was_released = b.eng.is_none();
        let reg_snap = sh.reg.read().unwrap().clone();
        let rewrap_s = match b.wrap(&reg_snap) {
            Ok(r) => r,
            Err(e) => return Err((job, e)),
        };
        if was_released && b.eng.is_some() {
            sh.status.lock().unwrap().rewrapped += 1;
        }
        if let Err(e) = b.allocate(i) {
            return Err((job, e));
        }
        let adapter = match (&job.character_id, &b.gpu_reg) {
            (Some(cid), Some(greg)) => match greg.by_id.get(cid) {
                Some(gc) => match gc.activate(&job.effective_knobs) {
                    Ok(ad) => Some(ad),
                    Err(e) => return Err((job, e)),
                },
                None => {
                    let msg = format!("character {cid:?} not uploaded to GPU");
                    return Err((job, msg));
                }
            },
            _ => None,
        };
        let variant_key = job.variant_key;
        let variant_id = job.variant_id.clone();
        let (at, how, spec_synced) = b.begin(i, &job.prompt, variant_key, &variant_id);
        let slot = &mut b.slots[i];
        (slot.busy, slot.last_used, slot.last_used_at) = (true, clock, Some(Instant::now()));
        b.recent = i;
        let r = &job.req;
        let n = job.prompt.len();
        let max_new = r.max_tokens.unwrap_or(usize::MAX).min(sh.args.max_ctx - n);
        let params = Params { temperature: r.temperature, top_p: r.top_p, top_k: r.top_k, f32_sampler: sh.args.f32_sampler };
        // tool_choice "none" (the prompt declares no tools, see `chat`): right after a block header only
        // the thinking and text marks may follow, and the tool-call mark never comes: no call can start.
        // On Trunk::Base, tools are never parsed and generation runs as plain dialogue until <|endoftext|>
        // or a StopMatcher hit.
        let (no_tools, banned, eos_id, parser, stop) = match sh.trunk {
            Trunk::Instruct => {
                let m = sh.marks.expect("instruct marks");
                let allow_tools = r.tool_choice != ToolChoice::None && r.tools.as_ref().is_some_and(|t| !t.is_empty());
                let no_tools = !allow_tools;
                let banned = if no_tools { vec![m.tool_json, m.tool_text] } else { vec![] };
                (no_tools, banned, m.eos, OutputDecoder::instruct(m, allow_tools), StopMatcher::new(r.stop.clone()))
            }
            Trunk::Base => (
                false,
                vec![],
                sh.base_eos,
                OutputDecoder::base(),
                StopMatcher::for_base(base_stops(&job.speaker_name, &r.stop)),
            ),
        };
        let rng = r.seed.map(Rng::new).unwrap_or_else(Rng::from_clock);
        Ok(Stream {
            slot: i,
            t0,
            rewrap_s,
            n,
            max_new,
            pre: Prompt { reused: at, how, argmax: 0, chunks: 0, batched: 0, batched_s: 0.0 },
            next: None,
            end: None,
            t_prefill: Duration::ZERO,
            t_decode: t0,
            params,
            no_tools,
            banned,
            eos_id,
            rng,
            parser,
            stop,
            msg: Message::default(),
            generated: Vec::new(),
            reasoning_tokens: 0,
            finish: "length",
            gpu_argmax: None,
            ttft: None,
            margins: Vec::new(),
            routes: sh.args.record.is_some().then(Routes::default),
            stopped: false,
            last_progress: Instant::now(),
            stall_s: 0.0,
            batch_sum: 0,
            batch_max: 0,
            batch_steps: 0,
            mix_chunk: None,
            variant_key,
            variant_id,
            adapter,
            spec_synced,
            adaptive_k: AdaptiveDraftK::new(),
            spec_stats: SpecStats::default(),
            job,
        })
    }

    fn send(&self, e: Ev) {
        if self.job.tx.send(e).is_err() {
            self.job.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Prompt tokens processed so far, every few seconds during a long prefill.
    fn progress(&mut self, done: usize) {
        if self.last_progress.elapsed() > Duration::from_secs(5) {
            self.last_progress = Instant::now();
            self.send(Ev::Progress(done, self.n));
        }
    }

    fn emit(&mut self, e: Event) {
        match e {
            Event::Reasoning(s) => {
                self.msg.reasoning.push_str(&s);
                self.send(Ev::Reasoning(s));
            }
            Event::Content(s) => {
                if self.stopped {
                    return;
                }
                let (out, hit) = self.stop.push(&s);
                if !out.is_empty() {
                    self.msg.content.push_str(&out);
                    self.send(Ev::Content(out));
                }
                self.stopped |= hit;
            }
            Event::Tool(c) => {
                if !self.stopped {
                    let held = self.stop.finish();
                    if !held.is_empty() {
                        self.msg.content.push_str(&held);
                        self.send(Ev::Content(held));
                    }
                }
                let i = self.msg.tool_calls.len();
                self.msg.tool_calls.push(c.clone());
                self.send(Ev::Tool(i, format!("call_{}_{i}", &self.job.id[9..]), c));
                if !self.job.req.parallel_tool_calls {
                    self.stopped = true;
                }
            }
        }
    }

    /// One prefill op on this newcomer's slot: returns `(gpu_chunk_ran, prefill_done)`.
    /// When a chunk reaches `self.n`, it evaluates the head on its last row and takes `Checkpoint(n)`;
    /// when `pos == self.n` (`Op::Cached`), logits come directly from `Checkpoint(n)` with zero GPU work.
    fn prefill_op(&mut self, b: &mut Backend, sh: &Shared, cap: usize) -> Result<(bool, bool), GenError> {
        match sched::next_op(b.sess(self.slot).pos, self.n, cap) {
            Op::Chunk(a, e) => {
                if cap < b.chunk {
                    self.mix_chunk = Some(cap);
                }
                let done = e == self.n;
                let t = Instant::now();
                let am = b.chunk(self.slot, &self.job.prompt[a..e], done, self.routes.as_mut(), self.adapter.as_ref())?;
                self.pre.batched_s += t.elapsed().as_secs_f64();
                self.pre.chunks += 1;
                self.pre.batched += e - a;
                if done {
                    let am = am.expect("the last chunk ran the head").0;
                    b.checkpoint(self.slot, self.n, am);
                    self.after_last(b, sh, am)?;
                } else {
                    self.progress(e);
                }
                Ok((true, done))
            }
            Op::Cached(_) => {
                b.logits_src = LogitsSrc::Checkpoint(self.slot);
                let am = b.slots[self.slot].store.ckpt.as_ref().expect("cached checkpoint hit").argmax;
                self.after_last(b, sh, am)?;
                b.logits_src = LogitsSrc::Arena;
                Ok((false, true))
            }
            Op::Checkpoint(_) => unreachable!("next_op never returns the checkpoint"),
        }
    }

    /// After the last prompt token ran with the head (`argmax` its GPU argmax): the first token.
    fn after_last(&mut self, b: &mut Backend, sh: &Shared, argmax: u32) -> Result<(), GenError> {
        self.pre.argmax = argmax;
        self.progress(self.n);
        self.t_prefill = self.t0.elapsed();
        self.t_decode = Instant::now();
        self.gpu_argmax = Some(argmax);
        self.after_head(b, sh)
    }

    /// One decode step of this stream, in a tick where `batch` streams decode.
    fn decode(&mut self, b: &mut Backend, sh: &Shared, batch: usize) -> Result<(), GenError> {
        self.batch_sum += batch;
        self.batch_max = self.batch_max.max(batch);
        self.batch_steps += 1;
        let tok = self.next.take().expect("a decoding stream has its next token");
        self.gpu_argmax = b.step(self.slot, tok, true, self.routes.as_mut(), self.adapter.as_ref())?.map(|a| a.0);
        self.after_head(b, sh)
    }

    /// Speculative decode cycle for a solo stream (or size-1 variant group, e.g. A/B Split with
    /// distinct knobs/characters). Falls back to plain `decode` automatically when MTP is disabled,
    /// unsynced, near `max_tokens`/`max_ctx`, or during adaptive cooldown.
    fn decode_spec(&mut self, b: &mut Backend, sh: &Shared, batch: usize) -> Result<(), GenError> {
        let remaining = self.max_new.saturating_sub(self.generated.len());
        let pos = b.sess(self.slot).pos;
        let ctx_rem = sh.args.max_ctx.saturating_sub(pos);
        let mtp_ready = self.spec_synced
            && b.mtp.is_some()
            && b.verifier.is_some()
            && b.slots[self.slot].mtp.as_ref().is_some_and(|ms| ms.hi() == pos);
        let max_k = if mtp_ready && remaining >= 2 && ctx_rem >= 2 {
            7.min(remaining - 1).min(ctx_rem - 1)
        } else {
            0
        };
        let draft_k = if max_k > 0 { self.adaptive_k.next_k(max_k) } else { 0 };
        if draft_k == 0 {
            self.adaptive_k.on_plain_token();
            return self.decode(b, sh, batch);
        }

        let anchor = self.next.take().expect("a decoding stream has its next token");
        self.batch_sum += batch;
        self.batch_max = self.batch_max.max(batch);
        self.batch_steps += 1;

        let mode = spec::select_draft_mode(&self.params);
        let mut seeds = [0u64; 7];
        if matches!(mode, DraftMode::Sampled { .. }) {
            for s in seeds.iter_mut().take(draft_k) {
                *s = self.rng.next_u64();
            }
        }

        let prop = {
            let eng = &b.eng.as_ref().expect("the weights are wrapped before a job runs").0;
            let mtp = b.mtp.as_mut().unwrap();
            let ms = b.slots[self.slot].mtp.as_mut().unwrap();
            mtp.propose_slot(eng, ms, anchor, pos, draft_k, mode, &seeds[..draft_k], false)
        }
        .map_err(|e| {
            b.slots[self.slot].store.forget();
            if let Some(ms) = b.slots[self.slot].mtp.as_mut() {
                ms.reset();
            }
            GenError::Engine(e)
        })?;

        let mut toks = Vec::with_capacity(draft_k + 1);
        toks.push(anchor);
        toks.extend_from_slice(&prop.ids);

        // Save checkpoint sliding KV rows for ALL N rows BEFORE verify_rows overwrites them!
        b.save_rows(self.slot, toks.len());

        let outs = {
            let eng = &b.eng.as_ref().expect("the weights are wrapped before a job runs").0;
            let v = b.verifier.as_ref().unwrap();
            let sess = b.slots[self.slot].sess.as_mut().expect("an admitted slot's session is allocated");
            eng.verify_rows_with_adapter(v, sess, &toks, false, false, self.adapter.as_ref())
        }
        .map_err(|e| {
            b.slots[self.slot].store.forget();
            if let Some(ms) = b.slots[self.slot].mtp.as_mut() {
                ms.reset();
            }
            GenError::Engine(e)
        })?
        .1;

        let vocab = sh.tok.vocab_size();
        let record_margins = sh.args.record.is_some();
        let mut accepted = 0usize;
        let mut emitted = 0usize;
        let mut commit_a = 0usize;
        let mut last_tok = 0u32;
        let mut stream_ended = false;
        let mut verify_err: Option<String> = None;

        {
            let eng = &b.eng.as_ref().expect("wrapped").0;
            let v = b.verifier.as_ref().unwrap();
            let mtp = b.mtp.as_ref().unwrap();
            let scratch = &mut b.spec_scratch;

            let mut rejected = false;
            for j in 0..draft_k {
                let row_logits = v.logits(eng, j);
                if record_margins {
                    let ((i1, v1), (i2, v2)) = crate::reference::cmd::top2(row_logits);
                    self.margins.push([i1 as f64, v1 as f64, i2 as f64, v2 as f64]);
                }
                let only_pair: [u32; 2];
                let only = if self.no_tools && self.parser.after_header() {
                    let m = sh.marks.expect("instruct marks");
                    only_pair = [m.think, m.text];
                    Some(&only_pair[..])
                } else {
                    None
                };
                let dec = if self.params.greedy() {
                    spec::verify_greedy_row(row_logits, outs[j].argmax.0, prop.ids[j], &self.banned, only, vocab)
                } else {
                    spec::verify_sampled_row(
                        row_logits,
                        outs[j].argmax.0,
                        prop.ids[j],
                        prop.q[j],
                        mode,
                        || mtp.sampled_logits(j),
                        &self.banned,
                        only,
                        &self.params,
                        &mut self.rng,
                        scratch,
                        vocab,
                    )
                };
                let (tok, is_acc) = match dec {
                    Ok(VerifyDecision::Accept(t)) => (t, true),
                    Ok(VerifyDecision::Reject(t)) => (t, false),
                    Err(e) => {
                        v.abort();
                        verify_err = Some(e);
                        break;
                    }
                };
                commit_a = j;
                emitted += 1;
                if is_acc {
                    accepted += 1;
                }
                last_tok = tok;
                self.generated.push(tok);
                let t0 = self.t0;
                self.ttft.get_or_insert_with(|| t0.elapsed());
                if tok == self.eos_id {
                    self.finish = "stop";
                    stream_ended = true;
                    break;
                }
                for e in self.parser.push(tok, &sh.tok) {
                    self.emit(e);
                }
                if self.parser.in_reasoning() {
                    self.reasoning_tokens += 1;
                }
                if self.stopped {
                    self.finish = "stop";
                    stream_ended = true;
                    break;
                }
                if self.generated.len() >= self.max_new || pos + j + 1 >= sh.args.max_ctx {
                    stream_ended = true;
                    break;
                }
                if !is_acc {
                    rejected = true;
                    break;
                }
            }

            if verify_err.is_none() && !rejected && !stream_ended {
                let row_logits = v.logits(eng, draft_k);
                if record_margins {
                    let ((i1, v1), (i2, v2)) = crate::reference::cmd::top2(row_logits);
                    self.margins.push([i1 as f64, v1 as f64, i2 as f64, v2 as f64]);
                }
                let only_pair: [u32; 2];
                let only = if self.no_tools && self.parser.after_header() {
                    let m = sh.marks.expect("instruct marks");
                    only_pair = [m.think, m.text];
                    Some(&only_pair[..])
                } else {
                    None
                };
                match spec::sample_bonus_row(
                    row_logits,
                    outs[draft_k].argmax.0,
                    &self.banned,
                    only,
                    &self.params,
                    &mut self.rng,
                    vocab,
                ) {
                    Ok(bonus) => {
                        commit_a = draft_k;
                        emitted += 1;
                        last_tok = bonus;
                        self.generated.push(bonus);
                        let t0 = self.t0;
                        self.ttft.get_or_insert_with(|| t0.elapsed());
                        if bonus == self.eos_id {
                            self.finish = "stop";
                            stream_ended = true;
                        } else {
                            for e in self.parser.push(bonus, &sh.tok) {
                                self.emit(e);
                            }
                            if self.parser.in_reasoning() {
                                self.reasoning_tokens += 1;
                            }
                            if self.stopped {
                                self.finish = "stop";
                                stream_ended = true;
                            } else if self.generated.len() >= self.max_new || pos + draft_k + 1 >= sh.args.max_ctx {
                                stream_ended = true;
                            }
                        }
                    }
                    Err(e) => {
                        v.abort();
                        verify_err = Some(e);
                    }
                }
            }

            if verify_err.is_none() {
                if let Some(r) = self.routes.as_mut() {
                    let nv = eng.plan.visits.len();
                    for j in 0..=commit_a {
                        for vi in 0..nv {
                            r.record(vi, pos + j, &v.rows.chosen(eng, j, vi));
                        }
                    }
                }
            }
        }

        if let Some(e) = verify_err {
            b.slots[self.slot].store.forget();
            if let Some(ms) = b.slots[self.slot].mtp.as_mut() {
                ms.reset();
            }
            return Err(GenError::Engine(e));
        }

        // Commit accepted prefix on GPU, update target Store, and stage committed taps into MTP.
        {
            let eng = &b.eng.as_ref().expect("wrapped").0;
            let v = b.verifier.as_ref().unwrap();
            let slot = &mut b.slots[self.slot];
            let sess = slot.sess.as_mut().expect("allocated");
            if let Err(e) = eng.commit_rows(v, sess, commit_a) {
                v.abort();
                slot.store.forget();
                if let Some(ms) = slot.mtp.as_mut() {
                    ms.reset();
                }
                return Err(GenError::Engine(e));
            }
            slot.store.ran(&toks[..=commit_a]);
            if let Some(ms) = slot.mtp.as_mut() {
                if ms.hi() == pos {
                    if let Ok(taps) = sess.taps_rows(pos, commit_a + 1) {
                        let _ = ms.stage(pos, &taps);
                    }
                }
            }
        }

        self.spec_stats.record_cycle(draft_k, accepted, emitted);
        self.adaptive_k.on_spec_cycle(accepted, draft_k);

        if stream_ended {
            self.end = Some(Ok(()));
            return Ok(());
        }
        if self.job.cancel.load(Ordering::Relaxed) {
            return Err(GenError::Cancelled);
        }
        self.next = Some(last_tok);
        Ok(())
    }

    /// After a step with the head, from its logits (still in the arena): `generate`'s loop body. The next
    /// token is sampled and emitted; then either `next` is set (step again) or `end` (finished).
    fn after_head(&mut self, b: &mut Backend, sh: &Shared) -> Result<(), GenError> {
        if self.generated.len() >= self.max_new {
            self.end = Some(Ok(()));
            return Ok(());
        }
        if sh.args.record.is_some() {
            let ((i1, v1), (i2, v2)) = crate::reference::cmd::top2(b.logits());
            self.margins.push([i1 as f64, v1 as f64, i2 as f64, v2 as f64]);
        }
        // Greedy takes the GPU's argmax unless that id is banned: it is the first maximum of all the logits,
        // so when it is not banned it is also the first maximum of the allowed ones (what the CPU's argmax
        // that skips banned ids would pick).
        let tok = match (self.params.greedy(), self.gpu_argmax.take()) {
            _ if self.no_tools && self.parser.after_header() => {
                let m = sh.marks.expect("instruct marks");
                sample::sample_only(b.logits(), &[m.think, m.text], &self.params, &mut self.rng)
            }
            (true, Some(g)) if !self.banned.contains(&g) => match sample::checked_id(g, sh.tok.vocab_size()) {
                Ok(g) => g,
                Err(e) => {
                    // The session ran a step whose logits were not numbers: do not resume from it.
                    b.slots[self.slot].store.forget();
                    if let Some(ms) = b.slots[self.slot].mtp.as_mut() {
                        ms.reset();
                    }
                    return Err(GenError::Engine(e));
                }
            },
            _ => sample::sample(b.logits(), &self.banned, &self.params, &mut self.rng),
        };
        self.generated.push(tok);
        let t0 = self.t0;
        self.ttft.get_or_insert_with(|| t0.elapsed());
        if tok == self.eos_id {
            self.finish = "stop";
            self.end = Some(Ok(()));
            return Ok(());
        }
        for e in self.parser.push(tok, &sh.tok) {
            self.emit(e);
        }
        if self.parser.in_reasoning() {
            self.reasoning_tokens += 1;
        }
        if self.stopped {
            self.finish = "stop";
            self.end = Some(Ok(()));
            return Ok(());
        }
        if self.generated.len() == self.max_new || b.sess(self.slot).pos >= sh.args.max_ctx {
            self.end = Some(Ok(()));
            return Ok(());
        }
        if self.job.cancel.load(Ordering::Relaxed) {
            return Err(GenError::Cancelled);
        }
        self.next = Some(tok);
        Ok(())
    }

    /// The end of a finished stream: the parser's and stop matcher's tails, then its timings and usage.
    fn finish(&mut self, b: &Backend, sh: &Shared) -> (Value, Usage) {
        for e in self.parser.finish(&sh.tok) {
            self.emit(e);
        }
        let tail = self.stop.finish();
        if !tail.is_empty() && !self.stopped {
            self.msg.content.push_str(&tail);
            self.send(Ev::Content(tail));
        }
        if self.finish == "stop" && !self.msg.tool_calls.is_empty() {
            self.finish = "tool_calls";
        }
        let t_dec = self.t_decode.elapsed();
        let steps = self.generated.len().saturating_sub(1);
        let (n, pre) = (self.n, &self.pre);
        let ck = b.slots[self.slot].store.ckpt.as_ref();
        let timings = json!({
            "queue_ms": ms(self.t0 - self.job.enqueued),
            "admission": self.job.admission,
            "rewrap_ms": self.rewrap_s.map(|s| (s * 1e6).round() / 1e3),
            "resume": pre.how.name(),
            "cache_n": pre.reused,
            "prefix_reused": pre.reused,
            "prompt_n": n - pre.reused,
            "prompt_ms": ms(self.t_prefill),
            "prompt_per_second": rate(n - pre.reused, self.t_prefill),
            "prefill": json!({
                "chunk": b.chunk, "chunks": pre.chunks, "batched_n": pre.batched, "batched_ms": ms(Duration::from_secs_f64(pre.batched_s)),
                "batched_per_second": rate(pre.batched, Duration::from_secs_f64(pre.batched_s)), "steps": 0,
                "mix_chunk": self.mix_chunk,
            }),
            "ttft_ms": self.ttft.map(ms),
            "predicted_n": self.generated.len(),
            "predicted_ms": ms(t_dec),
            "predicted_per_second": rate(steps, t_dec),
            "checkpoint": ck.map(|c| json!({"pos": c.pos, "bytes": c.bytes(), "saved_rows": c.saved_rows()})),
            "slot": self.slot,
            "batch": (self.batch_steps > 0).then(|| json!({
                "mean": (self.batch_sum as f64 / self.batch_steps as f64 * 1000.0).round() / 1000.0, "max": self.batch_max,
            })),
            "stall_ms": ms(Duration::from_secs_f64(self.stall_s)),
        });
        let usage = Usage { prompt: n, completion: self.generated.len(), reasoning: self.reasoning_tokens, reused: pre.reused };
        let mut timings = timings;
        if let Some(e) = &b.edit {
            timings["edit"] = e.clone();
        }
        if let Some(cid) = &self.job.character_id {
            timings["character"] = json!(cid);
            timings["knobs"] = crate::cartridge::rounded_knobs_json(&self.job.effective_knobs);
            timings["variant_key"] = json!(format!("{:#018x}", self.variant_key));
        }
        if self.spec_stats.cycles > 0 {
            timings["spec"] = json!({
                "cycles": self.spec_stats.cycles,
                "drafted": self.spec_stats.drafted,
                "accepted": self.spec_stats.accepted,
                "accept_rate": (self.spec_stats.accept_rate() * 1000.0).round() / 1000.0,
                "tokens_per_cycle": (self.spec_stats.tokens_per_cycle() * 100.0).round() / 100.0,
            });
        }
        (timings, usage)
    }
}

/// [id, bytes, added] for each distinct id: enough to decode the output without the tokenizer.
fn pieces(t: &Tokenizer, ids: &[u32]) -> Value {
    let mut u: Vec<u32> = ids.to_vec();
    u.sort_unstable();
    u.dedup();
    Value::Array(u.iter().map(|&i| json!([i, t.token_bytes(i), t.is_added(i)])).collect())
}

fn update_status(sh: &Shared, b: &Backend, active: &[Stream]) {
    let mut s = sh.status.lock().unwrap();
    s.busy = !active.is_empty();
    s.wrapped = b.eng.is_some();
    let recent = &b.slots[b.recent].store;
    s.tokens = recent.tokens.len();
    s.ckpt = recent.ckpt.as_ref().map(|c| (c.pos, c.bytes(), c.saved_rows()));
    s.msl_compile_s = b.msl_compile_s;
    s.arena_bytes = b.arena_bytes();
    s.kv_bytes = b.session_bytes();
    s.decoding = active.iter().filter(|a| a.next.is_some()).count();
    s.prefilling = active.len() - s.decoding;
    s.slots = b
        .slots
        .iter()
        .map(|x| SlotStatus {
            busy: x.busy,
            tokens: x.store.tokens.len(),
            ckpt: x.store.ckpt.as_ref().map(|c| (c.pos, c.bytes(), c.saved_rows())),
            last_used: x.last_used_at,
            allocated: x.sess.is_some(),
        })
        .collect();
}

/// A stream that ended (finished, cancelled or failed): its slot is idle again and keeps what ran.
fn end(b: &mut Backend, sh: &Shared, mut s: Stream, res: Result<(), GenError>) {
    b.slots[s.slot].busy = false;
    match res {
        Ok(()) => {
            let (timings, usage) = s.finish(b, sh);
            let (job, generated, msg, finish) = (&s.job, &s.generated, &s.msg, s.finish);
            if !sh.quiet() {
                eprintln!(
                    "serve: {} prompt {} (reused {} via {}), generated {}, {finish}; prefill {} tok/s, decode {} tok/s; effort {} (from the {})",
                    job.id,
                    job.prompt.len(),
                    timings["cache_n"],
                    timings["resume"].as_str().unwrap_or(""),
                    generated.len(),
                    timings["prompt_per_second"],
                    timings["predicted_per_second"],
                    job.effort,
                    job.effort_from
                );
            }
            if let Some(dir) = &sh.args.record {
                let rec = json!({
                    "id": job.id, "request": job.body.as_deref().map(|b| J::parse(b).map(|j| j.to_value()).unwrap_or(Value::Null)),
                    "effort": job.effort, "effort_from": job.effort_from,
                    "prompt_ids": job.prompt, "generated_ids": generated, "finish": finish,
                    "pieces": pieces(&sh.tok, generated),
                    "top2": s.margins,
                    "message": api::message_json(msg, &(0..msg.tool_calls.len()).map(|i| format!("call_{}_{i}", &job.id[9..])).collect::<Vec<_>>()),
                    "timings": timings,
                });
                let _ = std::fs::create_dir_all(dir);
                let _ = std::fs::write(dir.join(format!("{}.json", job.id)), serde_json::to_string_pretty(&rec).unwrap());
                if let Some(r) = &s.routes {
                    let _ = r.save(&dir.join(format!("{}.routes.json", job.id)), &job.id, b.layout.visits.len(), b.top_k);
                }
            }
            // `Ev::Done` goes after the --record files, so a client that has its answer (a test script about
            // to stop the server) finds them complete.
            let _ = job.tx.send(Ev::Done { finish, usage, timings });
        }
        Err(GenError::Cancelled) => {
            if !sh.quiet() {
                eprintln!("serve: {} cancelled (client gone)", s.job.id);
            }
        }
        Err(GenError::Engine(e)) => {
            if !sh.quiet() {
                eprintln!("serve: {} failed: {e}", s.job.id);
            }
            let _ = s.job.tx.send(Ev::Error(ApiError::new(500, "server_error", e.clone())));
        }
    }
    sh.status.lock().unwrap().requests += 1;
}

/// The pack to use: `--pack <file>` (any failure is an error), else `<stem>.inkpack` beside the model unless
/// `--no-pack` (a failure there is returned as the reason, and the server starts without it). The
/// checks are the ones the engine makes at load: the file's format, its regions, the model it was made
/// from, the codec it holds.
fn resolve_pack(a: &Args, st: &SafeTensors) -> Result<(Option<crate::pack::Pack>, Option<String>), String> {
    let check = |path: &std::path::Path| -> Result<crate::pack::Pack, String> {
        let pk = crate::pack::Pack::open(path)?;
        pk.check_model(st)?;
        if pk.widths != crate::pack::codec::SIP {
            return Err(format!("{}: the packed kernels decode sip (3, 8), the pack is {:?}", path.display(), pk.widths));
        }
        Ok(pk)
    };
    if let Some(p) = &a.pack {
        return check(p).map(|pk| (Some(pk), None));
    }
    let beside = crate::pack::default_path(&a.model);
    if a.no_pack || !beside.is_file() {
        return Ok((None, None));
    }
    Ok(match check(&beside) {
        Ok(pk) => (Some(pk), None),
        Err(why) => (None, Some(why)),
    })
}

enum WorkerMsg {
    Chat(Job),
    Reload(Sender<Result<Value, String>>),
}

fn worker(sh: Arc<Shared>, rx: Receiver<WorkerMsg>, ready: Sender<Result<(), String>>) {
    let fail = |e: String| {
        let mut s = sh.status.lock().unwrap();
        s.state = "error";
        s.error = Some(e.clone());
        e
    };
    let st = match SafeTensors::open(&sh.args.model) {
        Ok(s) => s,
        Err(e) => return drop(ready.send(Err(fail(e.to_string())))),
    };
    let cfg = match TextConfig::load(&sh.args.ckpt.join("config.json")) {
        Ok(c) => c,
        Err(e) => return drop(ready.send(Err(fail(e)))),
    };
    if cfg.unpadded_vocab != sh.tok.vocab_size() {
        return drop(ready.send(Err(fail(format!("the tokenizer has {} ids, the model {}", sh.tok.vocab_size(), cfg.unpadded_vocab)))));
    }
    let _meter = Meter::start_with_pidfile(st.map.as_ptr(), st.map.len(), Some(sh.args.abort_under), sh.args.pidfile.clone());
    let (pack, pack_rejected) = match resolve_pack(&sh.args, &st) {
        Ok(r) => r,
        Err(e) => return drop(ready.send(Err(fail(e)))),
    };
    if !sh.quiet() {
        match (&pack, &pack_rejected) {
            (Some(p), _) => eprintln!("serve: using the pack {}", p.path.display()),
            (None, Some(why)) => eprintln!("serve: NOT using the pack found beside the model, starting without it: {why}"),
            (None, None) => {}
        }
    }
    let src = pack.as_ref().map(|p| p as &dyn crate::reference::weights::Bf16Source);
    let (edit, edit_rec) = match sh.args.edit.as_deref().map(|p| crate::gpu::edit::load(p, &st)).transpose() {
        Ok(e) => e.unzip(),
        Err(e) => return drop(ready.send(Err(fail(e)))),
    };
    if let Some(r) = &edit_rec {
        if !sh.quiet() {
            eprintln!("serve: --edit {}", crate::gpu::edit::describe(r));
        }
    }
    let rw = match Weights::with_source_edit(&st, cfg.clone(), src, edit.as_ref()) {
        Ok(w) => w,
        Err(e) => return drop(ready.send(Err(fail(e)))),
    };
    let a = &sh.args;
    let mtp_fatal = a.mtp.is_some();
    let mut spec_rejected: Option<String> = None;
    let mtp_owned: Option<(PathBuf, SafeTensors, DraftConfig)> = match spec::resolve_mtp(
        a.spec,
        a.mtp.as_deref(),
        &a.ckpt,
        &a.model,
        sh.trunk == Trunk::Base,
    ) {
        Ok(MtpResolution::Ready { path, cfg: dcfg }) => match SafeTensors::open(&path) {
            Ok(dst) => Some((path, dst, dcfg)),
            Err(e) => {
                if mtp_fatal {
                    return drop(ready.send(Err(fail(format!("--mtp {}: {e}", path.display())))));
                }
                spec_rejected = Some(format!("{}: {e}", path.display()));
                None
            }
        },
        Ok(MtpResolution::Rejected(why)) => {
            spec_rejected = Some(why);
            None
        }
        Ok(MtpResolution::Disabled | MtpResolution::SkippedBase | MtpResolution::NotFound) => None,
        Err(e) => return drop(ready.send(Err(fail(e)))),
    };
    let mtp_ref = mtp_owned
        .as_ref()
        .map(|(p, dst, dcfg)| (p.as_path(), dst, dcfg.clone()));
    let init_reg = sh.reg.read().unwrap().clone();
    let mut b = match Backend::new(&st, rw, a.max_ctx, a.chunk, a.kv, a.reuse, a.slots, pack.as_ref(), &init_reg, mtp_ref, mtp_fatal) {
        Ok(b) => b,
        Err(e) => return drop(ready.send(Err(fail(e)))),
    };
    if spec_rejected.is_none() {
        spec_rejected = b.spec_rejected.clone();
    }
    if !sh.quiet() {
        if let Some((path, _, _)) = &mtp_owned {
            if let Some(ref m) = b.mtp {
                eprintln!(
                    "serve: bundled MTP drafter enabled ({}, fold {:.0} ms, model {:.0} MiB, {:.0} MiB/slot)",
                    path.display(),
                    m.fold_s * 1e3,
                    m.model_bytes() as f64 / (1024.0 * 1024.0),
                    m.slot_bytes() as f64 / (1024.0 * 1024.0),
                );
            }
        }
        if let Some(ref why) = spec_rejected {
            eprintln!("serve: NOT using bundled MTP drafter, falling back to plain decode: {why}");
        }
    }
    drop(init_reg);
    for s in &mut b.slots {
        s.store.exact = a.exact_resume;
    }
    b.edit = edit_rec.clone();
    if a.slots >= 2 && !a.one_row_steps && b.verifier.is_none() {
        match b.eng.as_ref().expect("wrapped at load").0.rows(a.batch.min(8)) {
            Ok(r) => b.rows = Some(r),
            Err(e) => return drop(ready.send(Err(fail(e)))),
        }
    }
    if let Some(f) = &a.force_routes {
        match Routes::load(f, b.layout.visits.len(), b.top_k) {
            Ok(r) => {
                b.forced = r.to_map(None);
                b.slots[0].sess.as_mut().expect("slot 0 is allocated at load").forced = b.forced.clone();
                if !sh.quiet() {
                    eprintln!("serve: forcing the experts of {} at {} positions in every request (--force-routes)", f.display(), r.by_pos.len());
                }
            }
            Err(e) => return drop(ready.send(Err(fail(e)))),
        }
    }
    {
        let mut s = sh.status.lock().unwrap();
        s.state = "ok";
        s.map = (st.map.as_ptr() as usize, st.map.len());
        s.pack_map = pack.as_ref().map_or((0, 0), |p| (p.map.as_ptr() as usize, p.map.len()));
        s.pack = pack.as_ref().map(|p| p.path.display().to_string());
        s.pack_rejected = pack_rejected;
        s.spec = b.spec_health_json();
        s.spec_rejected = spec_rejected;
        s.edit = edit_rec;
        s.kv_bytes = b.session_bytes();
        s.arena_bytes = b.arena_bytes();
    }
    update_status(&sh, &b, &[]);
    let _ = ready.send(Ok(()));
    let mut last_end = Instant::now();
    // B1: jobs received and not yet admitted (arrival order), the streams on their slots (admission order),
    // and the scheduler. With --slots 1 one stream runs at a time, its ops back to back: today's worker.
    let mut pending: VecDeque<Job> = VecDeque::new();
    let mut pending_reloads: VecDeque<Sender<Result<Value, String>>> = VecDeque::new();
    let mut active: Vec<Stream> = Vec::new();
    let mut sch = Sched::new(Policy { chunk: b.chunk, mix_chunk: a.mix_chunk, share: a.prefill_share });
    let mut clock = 0u64;
    let mut closed = false;
    loop {
        if active.is_empty() && pending.is_empty() && pending_reloads.is_empty() {
            if closed {
                return;
            }
            let msg = match a.idle_release {
                Some(idle) if b.eng.is_some() => match rx.recv_timeout(idle.saturating_sub(last_end.elapsed())) {
                    Ok(m) => m,
                    Err(RecvTimeoutError::Timeout) => {
                        b.release();
                        sh.status.lock().unwrap().released += 1;
                        update_status(&sh, &b, &active);
                        if !sh.quiet() {
                            eprintln!("serve: idle {:.0} s: released the weights' GPU buffers", idle.as_secs_f64());
                        }
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => return,
                },
                _ => match rx.recv() {
                    Ok(m) => m,
                    Err(_) => return,
                },
            };
            match msg {
                WorkerMsg::Chat(j) => pending.push_back(j),
                WorkerMsg::Reload(r) => pending_reloads.push_back(r),
            }
        }
        loop {
            match rx.try_recv() {
                Ok(WorkerMsg::Chat(j)) => pending.push_back(j),
                Ok(WorkerMsg::Reload(r)) => pending_reloads.push_back(r),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    closed = true;
                    break;
                }
            }
        }
        pending.retain(|j| {
            if j.cancel.load(Ordering::Relaxed) {
                sh.queued.fetch_sub(1, Ordering::Relaxed);
                if !sh.quiet() {
                    eprintln!("serve: {} cancelled while queued", j.id);
                }
                return false;
            }
            true
        });
        // Process character reloads once no stream is active, so no GPU buffers or cached non-base KV
        // states survive across weight re-synthesis.
        if active.is_empty() && !pending_reloads.is_empty() {
            let quiet = sh.quiet();
            let res = crate::cartridge::Registry::load_quiet(
                &sh.model_id,
                sh.args.cartridge.as_deref(),
                sh.args.characters.as_deref(),
                &cfg,
                quiet,
            )
            .and_then(|new_reg| {
                new_reg.warn_trunk_mismatches_quiet(sh.trunk.as_str(), quiet);
                let new_gpu_reg = match (&b.eng, new_reg.is_empty()) {
                    (Some((eng, _)), false) => Some(crate::gpu::cartridge::GpuRegistry::upload(&eng.gpu, &new_reg)?),
                    _ => None,
                };
                let order = new_reg.order.clone();
                let count = order.len();
                *sh.reg.write().unwrap() = Arc::new(new_reg);
                b.gpu_reg = new_gpu_reg;
                for slot in &mut b.slots {
                    if slot.store.variant_key != 0 {
                        slot.store.forget();
                        if let Some(ms) = slot.mtp.as_mut() {
                            ms.reset();
                        }
                    }
                }
                update_status(&sh, &b, &active);
                if !quiet {
                    eprintln!("serve: reloaded {count} character(s): {order:?}");
                }
                Ok(json!({
                    "status": "ok",
                    "characters": order,
                    "characters_count": count,
                }))
            });
            while let Some(reply) = pending_reloads.pop_front() {
                let _ = reply.send(res.clone());
            }
        }
        // Admission, in arrival order, to the slot each prompt resumes furthest into (matching variant).
        // Pause admission while a reload is waiting for active streams to drain.
        let mut changed = false;
        while active.len() < a.batch && pending_reloads.is_empty() {
            let Some(i) = pending.front().and_then(|j| b.choose(&j.prompt, j.variant_key, &j.variant_id)) else { break };
            let job = pending.pop_front().expect("a front");
            sh.queued.fetch_sub(1, Ordering::Relaxed);
            clock += 1;
            match Stream::admit(&mut b, &sh, job, i, clock) {
                Ok(s) => active.push(s),
                Err((job, e)) => {
                    if !sh.quiet() {
                        eprintln!("serve: {} failed: {e}", job.id);
                    }
                    let _ = job.tx.send(Ev::Error(ApiError::new(500, "server_error", e)));
                    sh.status.lock().unwrap().requests += 1;
                }
            }
            changed = true;
        }
        // Streams whose client went, at every tick: the slot keeps what ran.
        let mut k = 0;
        while k < active.len() {
            if active[k].job.cancel.load(Ordering::Relaxed) {
                let s = active.remove(k);
                end(&mut b, &sh, s, Err(GenError::Cancelled));
                changed = true;
            } else {
                k += 1;
            }
        }
        // One tick: a prefill op of the head-of-line newcomer, or a decode step of every decoding stream.
        let decoding = active.iter().filter(|s| s.next.is_some()).count();
        let newcomer = active.iter().position(|s| s.next.is_none());
        let cached = newcomer.is_some_and(|k| b.sess(active[k].slot).pos == active[k].n);
        match sch.tick(newcomer.is_some(), cached, decoding) {
            None => {}
            Some(Tick::Prefill) => {
                let k = newcomer.expect("a newcomer");
                let t = Instant::now();
                match active[k].prefill_op(&mut b, &sh, sch.cap(decoding)) {
                    Ok((chunked, done)) => {
                        let wall = t.elapsed().as_secs_f64();
                        if chunked {
                            sch.ran_chunk(wall, decoding);
                            // The streams that were decoding waited on it.
                            for (j, s) in active.iter_mut().enumerate() {
                                if j != k && s.next.is_some() {
                                    s.stall_s += wall;
                                }
                            }
                        }
                        changed |= done;
                    }
                    Err(e) => active[k].end = Some(Err(e)),
                }
            }
            Some(Tick::Decode) if decoding >= 2 && !a.one_row_steps && b.active_rows().is_some() => {
                // Group decoding streams by `variant_key` so same-character/same-knob streams batch
                // in B-row steps while size-1 groups (including Studio A/B Split with distinct
                // knobs/characters) run speculative verify on their turn.
                let t = Instant::now();
                let nv = b.layout.visits.len();
                let idx: Vec<usize> = (0..active.len()).filter(|&j| active[j].next.is_some()).collect();
                let bmax = b.active_rows().map_or(1, |r| r.bmax);
                let mut vgroups: Vec<Vec<usize>> = Vec::new();
                for &j in &idx {
                    let vk = active[j].variant_key;
                    let vid = &active[j].variant_id;
                    if let Some(g) = vgroups
                        .iter_mut()
                        .find(|g| active[g[0]].variant_key == vk && &active[g[0]].variant_id == vid)
                    {
                        g.push(j);
                    } else {
                        vgroups.push(vec![j]);
                    }
                }
                for gidx in vgroups {
                    if gidx.len() == 1 {
                        let j = gidx[0];
                        if let Err(e) = active[j].decode_spec(&mut b, &sh, gidx.len()) {
                            active[j].end = Some(Err(e));
                        }
                        continue;
                    }
                    let adapter = active[gidx[0]].adapter.clone();
                    for group in gidx.chunks(bmax) {
                        let (mut slots, mut toks) = (Vec::new(), Vec::new());
                        for &j in group {
                            let s = &mut active[j];
                            let tok = s.next.take().expect("a decoding stream has its next token");
                            s.batch_sum += group.len();
                            s.batch_max = s.batch_max.max(group.len());
                            s.batch_steps += 1;
                            slots.push(s.slot);
                            toks.push(tok);
                        }
                        match b.step_rows(&slots, &toks, adapter.as_ref()) {
                            Ok(am) => {
                                for (k, &j) in group.iter().enumerate() {
                                    let s = &mut active[j];
                                    if let Some(r) = s.routes.as_mut() {
                                        let pos = b.sess(s.slot).pos;
                                        for vi in 0..nv {
                                            r.record(vi, pos - 1, &b.rows_chosen(k, vi));
                                        }
                                    }
                                    b.logits_src = LogitsSrc::Row(k);
                                    s.gpu_argmax = Some(am[k]);
                                    let res = s.after_head(&mut b, &sh);
                                    b.logits_src = LogitsSrc::Arena;
                                    if let Err(e) = res {
                                        s.end = Some(Err(e));
                                    }
                                }
                            }
                            Err(e) => {
                                for &j in group {
                                    active[j].end = Some(Err(GenError::Engine(e.clone())));
                                }
                            }
                        }
                    }
                }
                sch.ran_decode(t.elapsed().as_secs_f64());
            }
            Some(Tick::Decode) => {
                let t = Instant::now();
                for s in active.iter_mut() {
                    if s.next.is_some() {
                        if let Err(e) = s.decode_spec(&mut b, &sh, decoding) {
                            s.end = Some(Err(e));
                        }
                    }
                }
                sch.ran_decode(t.elapsed().as_secs_f64());
            }
        }
        let mut k = 0;
        while k < active.len() {
            if let Some(res) = active[k].end.take() {
                let s = active.remove(k);
                end(&mut b, &sh, s, res);
                changed = true;
                last_end = Instant::now();
            } else {
                k += 1;
            }
        }
        if changed {
            update_status(&sh, &b, &active);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The HTTP side.

fn health(sh: &Shared) -> Value {
    // The status lock is held only to copy the fields: `chat` and the worker take it too, and the two
    // calls below (a `mincore` over the whole mapping, the kernel's footprint) must not hold them up.
    let s = {
        let s = sh.status.lock().unwrap();
        Status {
            error: s.error.clone(),
            pack: s.pack.clone(),
            pack_rejected: s.pack_rejected.clone(),
            spec: s.spec.clone(),
            spec_rejected: s.spec_rejected.clone(),
            edit: s.edit.clone(),
            slots: s.slots.clone(),
            ..*s
        }
    };
    let gib = |b: u64| (b as f64 / (1u64 << 30) as f64 * 1000.0).round() / 1000.0;
    let resident = (s.map.1 > 0).then(|| crate::meter::resident_bytes(s.map.0 as *const u8, s.map.1)).flatten();
    let fp = crate::sys::footprint_self();
    let reg = sh.reg.read().unwrap().clone();
    let mut h = json!({
        "status": s.state,
        "error": s.error,
        "trunk": sh.trunk.as_str(),
        "model": sh.model_id,
        "busy": s.busy,
        "queued": sh.queued.load(Ordering::Relaxed),
        "requests": s.requests,
        "weights": if s.wrapped { "wrapped" } else { "released" },
        "released": s.released,
        "rewrapped": s.rewrapped,
        "max_ctx": sh.args.max_ctx,
        "reuse": sh.args.reuse,
        "exact_resume": sh.args.exact_resume,
        "kv": sh.args.kv.name(),
        "default_effort": sh.args.default_effort.name().to_value(),
        // T2: the prefill's tensor-op mode the engine was built with (it reads INKPOT_PF_TENSOR from this environment)
        "pf_tensor": std::env::var("INKPOT_PF_TENSOR").ok().filter(|v| !v.is_empty()),
        "state_tokens": s.tokens,
        "checkpoint": s.ckpt.map(|c| json!({"pos": c.0, "bytes": c.1, "saved_rows": c.2})),
        "session_bytes": s.kv_bytes,
        "prefill_arena_bytes": s.arena_bytes,
        "msl_compile_s": s.msl_compile_s,
        "memory_free_pct": crate::sys::memory_free_percent(),
        "weights_resident_gib": resident.map(gib),
        "pack": s.pack,
        "pack_rejected": s.pack_rejected,
        "spec": s.spec,
        "spec_rejected": s.spec_rejected,
        "sampler": if sh.args.f32_sampler { "f32" } else { "exact" },
        "pack_resident_gib": (s.pack_map.1 > 0).then(|| crate::meter::resident_bytes(s.pack_map.0 as *const u8, s.pack_map.1)).flatten().map(gib),
        "phys_footprint_gib": fp.map(|f| gib(f.0)),
        "phys_footprint_peak_gib": fp.map(|f| gib(f.1)),
        "slots": s.slots.iter().map(|x| json!({
            "busy": x.busy, "state_tokens": x.tokens, "allocated": x.allocated,
            "checkpoint": x.ckpt.map(|c| json!({"pos": c.0, "bytes": c.1, "saved_rows": c.2})),
            "last_used_s": x.last_used.map(|t| (t.elapsed().as_secs_f64() * 1000.0).round() / 1000.0),
        })).collect::<Vec<_>>(),
        "batch": s.decoding,
        "decoding": s.decoding,
        "prefilling": s.prefilling,
        "characters": reg.order,
        "characters_count": reg.order.len(),
    });
    if let Some(e) = s.edit {
        h["edit"] = e;
    }
    h
}

/// The next event for a waiting handler; None when the client has gone (the job is then cancelled)
/// or the worker dropped the job.
fn next_event(rx: &Receiver<Ev>, s: &TcpStream, cancel: &AtomicBool) -> Option<Ev> {
    loop {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(e) => return Some(e),
            Err(RecvTimeoutError::Timeout) => {
                if http::peer_closed(s) {
                    cancel.store(true, Ordering::Relaxed);
                    return None;
                }
            }
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
}

fn chat(sh: &Arc<Shared>, jobs: &Sender<WorkerMsg>, s: &mut TcpStream, body: &[u8]) -> io::Result<()> {
    let t_recv = Instant::now();
    let r = match api::parse_request(body) {
        Ok(r) => r,
        Err(e) => return http::respond_json(s, e.status, &e.body()),
    };
    let t_parsed = Instant::now();
    let state = sh.status.lock().unwrap().state;
    if state != "ok" {
        let e = ApiError::new(503, "server_error", format!("the model is not ready ({state})"));
        return http::respond_json(s, 503, &e.body());
    }
    let reg = sh.reg.read().unwrap().clone();
    let route = match super::resolve_chat_route(&reg, &r) {
        Ok(rt) => rt,
        Err(e) => return http::respond_json(s, e.status, &e.body()),
    };
    let msgs = super::maybe_prepend_system(&r.messages, route.system_prompt.as_deref(), r.ignore_character_system);
    let (effort_label, effort_from, text) = match sh.trunk {
        Trunk::Instruct => {
            // tool_choice "none": the tools are not declared. With them declared and calls forbidden this
            // model keeps trying to call (measured: 300 tokens of "Need call get_weather" thinking blocks);
            // the history's calls and results are still rendered. `generate` also makes a call impossible.
            let tools = if r.tool_choice == ToolChoice::None { None } else { r.tools.as_deref() };
            let (effort, effort_from) = sh.args.default_effort.resolve(r.reasoning_effort.as_ref());
            let effort_label = api::effort_label(effort);
            let tpl = sh.tpl.as_ref().expect("instruct template loaded");
            let text = match tpl.render(&msgs, tools, effort) {
                Ok(t) => t,
                Err(e) => {
                    let param = if e.contains("reasoning_effort") { "reasoning_effort" } else { "messages" };
                    return http::respond_json(s, 400, &ApiError::bad(param, format!("chat template: {e}")).body());
                }
            };
            (effort_label, effort_from, text)
        }
        Trunk::Base => (
            "none".to_string(),
            "base",
            super::format_base_prompt(&msgs, &route.speaker_name),
        ),
    };
    let t_rendered = Instant::now();
    let prompt = sh.tok.encode(&text);
    let t_encoded = Instant::now();
    if prompt.len() >= sh.args.max_ctx {
        let e = ApiError {
            status: 400,
            message: format!("the prompt is {} tokens; this server holds {} (prompt + completion)", prompt.len(), sh.args.max_ctx),
            param: Some("messages".into()),
            kind: "invalid_request_error",
            code: None,
        };
        return http::respond_json(s, 400, &e.body());
    }
    let serial = sh.serial.fetch_add(1, Ordering::Relaxed);
    let id = format!("chatcmpl-{:x}{:04x}", sh.started, serial);
    let created = now_s();
    let model = route.response_model;
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let stream = r.stream;
    let include_usage = r.include_usage;
    let job = Job {
        id: id.clone(),
        req: r,
        prompt,
        character_id: route.character_id,
        speaker_name: route.speaker_name,
        effective_knobs: route.effective_knobs,
        variant_key: route.variant_key,
        variant_id: route.variant_id,
        effort: effort_label,
        effort_from,
        body: sh.args.record.is_some().then(|| String::from_utf8_lossy(body).into_owned()),
        cancel: cancel.clone(),
        tx,
        enqueued: Instant::now(),
        admission: json!({
            "parse_ms": ms(t_parsed - t_recv), "render_ms": ms(t_rendered - t_parsed), "tokenize_ms": ms(t_encoded - t_rendered),
            "total_ms": ms(t_recv.elapsed()),
        }),
    };
    sh.queued.fetch_add(1, Ordering::Relaxed);
    if jobs.send(WorkerMsg::Chat(job)).is_err() {
        sh.queued.fetch_sub(1, Ordering::Relaxed);
        return http::respond_json(s, 503, &ApiError::new(503, "server_error", "the worker has stopped").body());
    }
    if !stream {
        let mut msg = Message::default();
        let mut ids = Vec::new();
        while let Some(ev) = next_event(&rx, s, &cancel) {
            match ev {
                Ev::Progress(..) => {}
                Ev::Reasoning(t) => msg.reasoning.push_str(&t),
                Ev::Content(t) => msg.content.push_str(&t),
                Ev::Tool(_, cid, c) => {
                    msg.tool_calls.push(c);
                    ids.push(cid);
                }
                Ev::Done { finish, usage, timings } => {
                    return http::respond_json(s, 200, &api::completion_json(&id, created, &model, &msg, &ids, finish, &usage, timings));
                }
                Ev::Error(e) => return http::respond_json(s, e.status, &e.body()),
            }
        }
        return Ok(());
    }
    http::sse_head(s)?;
    let chunk = |delta: Value, finish: Option<&str>| serde_json::to_string(&api::chunk_json(&id, created, &model, delta, finish)).unwrap();
    let write = |s: &mut TcpStream, data: &str| -> bool {
        if http::sse(s, data).is_err() {
            cancel.store(true, Ordering::Relaxed);
            return false;
        }
        true
    };
    if !write(s, &chunk(json!({"role": "assistant", "content": ""}), None)) {
        return Ok(());
    }
    while let Some(ev) = next_event(&rx, s, &cancel) {
        let ok = match ev {
            Ev::Progress(done, total) => {
                use std::io::Write;
                let r = s.write_all(format!(": prefill {done}/{total}\n\n").as_bytes()).and_then(|_| s.flush());
                if r.is_err() {
                    cancel.store(true, Ordering::Relaxed);
                }
                r.is_ok()
            }
            Ev::Reasoning(t) => write(s, &chunk(json!({"reasoning_content": t}), None)),
            Ev::Content(t) => write(s, &chunk(json!({"content": t}), None)),
            Ev::Tool(i, cid, c) => {
                write(s, &chunk(json!({"tool_calls": [{"index": i, "id": cid, "type": "function", "function": {"name": c.name, "arguments": ""}}]}), None))
                    && write(s, &chunk(json!({"tool_calls": [{"index": i, "function": {"arguments": c.arguments}}]}), None))
            }
            Ev::Done { finish, usage, timings } => {
                let mut last = api::chunk_json(&id, created, &model, json!({}), Some(finish));
                last["timings"] = timings;
                let mut ok = write(s, &serde_json::to_string(&last).unwrap());
                if ok && include_usage {
                    let u = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": usage.json()});
                    ok = write(s, &serde_json::to_string(&u).unwrap());
                }
                if ok {
                    write(s, "[DONE]");
                }
                return Ok(());
            }
            Ev::Error(e) => {
                write(s, &serde_json::to_string(&e.body()).unwrap());
                return Ok(());
            }
        };
        if !ok {
            return Ok(());
        }
    }
    Ok(())
}

fn reload_characters(sh: &Arc<Shared>, jobs: &Sender<WorkerMsg>, s: &mut TcpStream) -> io::Result<()> {
    let state = sh.status.lock().unwrap().state;
    if state != "ok" {
        let e = ApiError::new(503, "server_error", format!("the model is not ready ({state})"));
        return http::respond_json(s, 503, &e.body());
    }
    let (tx, rx) = mpsc::channel();
    if jobs.send(WorkerMsg::Reload(tx)).is_err() {
        return http::respond_json(s, 503, &ApiError::new(503, "server_error", "the worker has stopped").body());
    }
    match rx.recv() {
        Ok(Ok(v)) => http::respond_json(s, 200, &v),
        Ok(Err(e)) => http::respond_json(s, 400, &ApiError::new(400, "invalid_request_error", e).body()),
        Err(_) => http::respond_json(s, 503, &ApiError::new(503, "server_error", "the worker stopped during reload").body()),
    }
}

fn handle(sh: Arc<Shared>, jobs: Sender<WorkerMsg>, mut s: TcpStream) {
    let _guard = ConnGuard(sh.clone());
    let _ = s.set_nodelay(true);
    let _ = s.set_read_timeout(Some(Duration::from_secs(60)));
    let req = match http::read_request(&mut s, sh.args.max_body) {
        Ok(r) => r,
        Err(HttpError::Bad(code, msg)) => {
            let _ = http::respond_json(&mut s, code, &ApiError::new(code, "invalid_request_error", msg).body());
            return;
        }
        Err(_) => return,
    };
    let _ = s.set_read_timeout(None);
    let r = match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let h = health(&sh);
            let code = if h["status"] == "ok" { 200 } else { 503 };
            http::respond_json(&mut s, code, &h)
        }
        ("GET", "/v1/models") => {
            let reg = sh.reg.read().unwrap().clone();
            http::respond_json(
                &mut s,
                200,
                &super::models_list_json(&reg, sh.started, sh.args.max_ctx, &sh.args.model, None),
            )
        }
        ("POST", "/v1/chat/completions") => chat(&sh, &jobs, &mut s, &req.body),
        ("POST", "/v1/characters/reload") => reload_characters(&sh, &jobs, &mut s),
        (_, "/health" | "/v1/models" | "/v1/chat/completions" | "/v1/characters/reload") => {
            http::respond_json(&mut s, 405, &ApiError::new(405, "invalid_request_error", format!("{} is not allowed on {}", req.method, req.path)).body())
        }
        _ => http::respond_json(&mut s, 404, &ApiError::new(404, "invalid_request_error", format!("no route {} {}", req.method, req.path)).body()),
    };
    if let Err(e) = r {
        if !sh.quiet() {
            eprintln!("serve: writing to the client: {e}");
        }
    }
}

/// Start the Metal server in-process on an ephemeral `127.0.0.1:0` port (for `inkpot studio`).
pub fn start_ephemeral(mut a: Args) -> Result<std::net::SocketAddr, String> {
    let free = crate::sys::memory_free_percent();
    if let Some(f) = free {
        if f < a.start_min {
            return Err(format!("memory free is {f} %, under the {} % a run that maps the model needs (DESIGN.md)", a.start_min));
        }
    }
    a.quiet = true;
    let trunk = Trunk::resolve(&a.trunk, &a.ckpt)?;
    super::require_experimental_base(trunk, a.experimental_base)?;
    super::warn_if_base_trunk_quiet(trunk, a.quiet);
    let tok = Tokenizer::load(&a.ckpt.join("tokenizer.json"))?;
    let tpl = match trunk {
        Trunk::Instruct => Some(super::load_instruct_template(&a.ckpt)?),
        Trunk::Base => None,
    };
    let cfg = TextConfig::load(&a.ckpt.join("config.json"))?;
    let model_id = a.resolved_model_id(trunk);
    let reg = crate::cartridge::Registry::load_quiet(&model_id, a.cartridge.as_deref(), a.characters.as_deref(), &cfg, a.quiet)?;
    reg.warn_trunk_mismatches_quiet(trunk.as_str(), a.quiet);
    if let Some(ref t) = tpl {
        let probe = [J::Obj(vec![("role".into(), J::Str("user".into())), ("content".into(), J::Str("x".into()))])];
        if let Err(e) = t.render(&probe, None, a.default_effort.resolve(None).0) {
            return Err(format!("--default-effort {}: {e}", api::effort_label(Some(&a.default_effort.name()))));
        }
    }
    let marks = match trunk {
        Trunk::Instruct => Some(Marks::of(&tok)?),
        Trunk::Base => None,
    };
    let base_eos = super::base_eos_id(&tok);
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("127.0.0.1:0: {e}"))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    a.port = addr.port();
    let sh = Arc::new(Shared {
        tok,
        tpl,
        trunk,
        model_id,
        marks,
        base_eos,
        reg: RwLock::new(Arc::new(reg)),
        status: Mutex::new(Status { state: "loading", ..Default::default() }),
        queued: AtomicUsize::new(0),
        active_conns: AtomicUsize::new(0),
        serial: AtomicUsize::new(0),
        started: now_s(),
        args: a,
    });
    let (jtx, jrx) = mpsc::channel::<WorkerMsg>();
    let (rtx, rrx) = mpsc::channel();
    let sh2 = sh.clone();
    std::thread::spawn(move || worker(sh2, jrx, rtx));
    {
        let sh = sh.clone();
        std::thread::spawn(move || {
            for c in listener.incoming() {
                match c {
                    Ok(mut s) => {
                        if sh.active_conns.fetch_add(1, Ordering::Relaxed) >= MAX_CONNS {
                            sh.active_conns.fetch_sub(1, Ordering::Relaxed);
                            let _ = http::respond_json(&mut s, 503, &ApiError::new(503, "server_busy", "too many concurrent connections").body());
                            continue;
                        }
                        let (sh, jtx) = (sh.clone(), jtx.clone());
                        std::thread::spawn(move || handle(sh, jtx, s));
                    }
                    Err(e) => {
                        if !sh.quiet() {
                            eprintln!("serve: accept: {e}");
                        }
                    }
                }
            }
        });
    }
    match rrx.recv() {
        Ok(Ok(())) => Ok(addr),
        Ok(Err(e)) => Err(e),
        Err(_) => Err("the worker stopped while loading".into()),
    }
}

pub fn run(a: Args) -> Result<bool, String> {
    let free = crate::sys::memory_free_percent();
    if let Some(f) = free {
        if f < a.start_min {
            return Err(format!("memory free is {f} %, under the {} % a run that maps the model needs (DESIGN.md)", a.start_min));
        }
    }
    if let Some(limit) = a.max_lifetime {
        let pf = a.pidfile.clone();
        let quiet = a.quiet;
        std::thread::spawn(move || {
            std::thread::sleep(limit);
            if !quiet && !crate::is_tui_stderr_suppressed() {
                eprintln!("serve: --max-lifetime {:.0} s reached: exiting", limit.as_secs_f64());
            }
            if let Some(p) = &pf {
                let _ = std::fs::remove_file(p);
            }
            std::process::exit(0);
        });
    }
    let t_text = Instant::now();
    let trunk = Trunk::resolve(&a.trunk, &a.ckpt)?;
    super::require_experimental_base(trunk, a.experimental_base)?;
    super::warn_if_base_trunk_quiet(trunk, a.quiet);
    let tok = Tokenizer::load(&a.ckpt.join("tokenizer.json"))?;
    let tpl = match trunk {
        Trunk::Instruct => Some(super::load_instruct_template(&a.ckpt)?),
        Trunk::Base => None,
    };
    let cfg = TextConfig::load(&a.ckpt.join("config.json"))?;
    let model_id = a.resolved_model_id(trunk);
    let reg = crate::cartridge::Registry::load_quiet(&model_id, a.cartridge.as_deref(), a.characters.as_deref(), &cfg, a.quiet)?;
    reg.warn_trunk_mismatches_quiet(trunk.as_str(), a.quiet);
    if !reg.is_empty() && !a.quiet && !crate::is_tui_stderr_suppressed() {
        eprintln!("serve: loaded {} character(s): {:?}", reg.order.len(), reg.order);
    }
    // E1: the template judges the default effort (no second list of levels here): one probe prompt.
    if let Some(ref t) = tpl {
        let probe = [J::Obj(vec![("role".into(), J::Str("user".into())), ("content".into(), J::Str("x".into()))])];
        if let Err(e) = t.render(&probe, None, a.default_effort.resolve(None).0) {
            return Err(format!("--default-effort {}: {e}", api::effort_label(Some(&a.default_effort.name()))));
        }
    }
    let marks = match trunk {
        Trunk::Instruct => Some(Marks::of(&tok)?),
        Trunk::Base => None,
    };
    let base_eos = super::base_eos_id(&tok);
    let text_load_s = t_text.elapsed().as_secs_f64();
    let listener = TcpListener::bind(("127.0.0.1", a.port)).map_err(|e| format!("127.0.0.1:{}: {e}", a.port))?;
    if let Some(p) = &a.pidfile {
        std::fs::write(p, format!("{}\n", std::process::id())).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    let sh = Arc::new(Shared {
        tok,
        tpl,
        trunk,
        model_id,
        marks,
        base_eos,
        reg: RwLock::new(Arc::new(reg)),
        status: Mutex::new(Status { state: "loading", ..Default::default() }),
        queued: AtomicUsize::new(0),
        active_conns: AtomicUsize::new(0),
        serial: AtomicUsize::new(0),
        started: now_s(),
        args: a,
    });
    if !sh.quiet() {
        eprintln!("serve: listening on 127.0.0.1:{} (trunk {}; loading {})", sh.args.port, trunk.as_str(), sh.args.model.display());
    }
    let (jtx, jrx) = mpsc::channel::<WorkerMsg>();
    let (rtx, rrx) = mpsc::channel();
    let sh2 = sh.clone();
    let t_load = Instant::now();
    let w = std::thread::spawn(move || worker(sh2, jrx, rtx));
    let accept = {
        let sh = sh.clone();
        std::thread::spawn(move || {
            for c in listener.incoming() {
                match c {
                    Ok(mut s) => {
                        if sh.active_conns.fetch_add(1, Ordering::Relaxed) >= MAX_CONNS {
                            sh.active_conns.fetch_sub(1, Ordering::Relaxed);
                            let _ = http::respond_json(&mut s, 503, &ApiError::new(503, "server_busy", "too many concurrent connections").body());
                            continue;
                        }
                        let (sh, jtx) = (sh.clone(), jtx.clone());
                        std::thread::spawn(move || handle(sh, jtx, s));
                    }
                    Err(e) => {
                        if !sh.quiet() {
                            eprintln!("serve: accept: {e}");
                        }
                    }
                }
            }
        })
    };
    match rrx.recv() {
        Ok(Ok(())) => {
            if !sh.quiet() {
                let s = sh.status.lock().unwrap();
                eprintln!(
                    "serve: ready in {:.2} s after the tokenizer and template, which took {:.2} s before it (MSL compile {:.3} s; session {:.0} MB for {} positions, {} KV; prefill arena {:.0} MB for chunks of {}; reuse {})",
                    t_load.elapsed().as_secs_f64(),
                    text_load_s,
                    s.msl_compile_s,
                    s.kv_bytes as f64 / 1e6,
                    sh.args.max_ctx,
                    sh.args.kv.name(),
                    s.arena_bytes as f64 / 1e6,
                    sh.args.chunk.min(sh.args.max_ctx),
                    match (sh.args.reuse, sh.args.exact_resume) {
                        (false, _) => "off",
                        (true, false) => "on",
                        (true, true) => "on, exact (checkpoint only)",
                    }
                );
            }
        }
        Ok(Err(e)) => return Err(e),
        Err(_) => return Err("the worker stopped while loading".into()),
    }
    if sh.args.slots > 1 && !sh.quiet() {
        eprintln!(
            "serve: {} slots (sessions allocated on first use), at most {} requests at once; beside decoders, chunks of at most {} and a prefill share of {}; {}",
            sh.args.slots, sh.args.batch, sh.args.mix_chunk, sh.args.prefill_share,
            if sh.args.one_row_steps { "one-row steps (--one-row-steps)" } else { "B-row steps" }
        );
    }
    let _ = w.join();
    let _ = accept.join();
    if let Some(p) = &sh.args.pidfile {
        let _ = std::fs::remove_file(p);
    }
    Ok(true)
}
