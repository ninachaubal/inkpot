//! `inkpot studio`: minimalist `ratatui` character studio & live performance TUI.
//!
//! Two top-level flows (`Tab` switches between them):
//! - `Chat`: live streaming dialogue, collapsible `<think>` pill, inline `[+ pin gold]` /
//!   `[- pin anti-slop]` / `[r retake]`, side-by-side `A/B Audition Split` (`Ctrl+A`), and a slim
//!   right performance rail hosting the 3+1 tabbable 2D XY pad (keyboard + mouse drag).
//! - `Character`: resting identity & policy spark-sliders, world envelope, UCE tags, dialogue
//!   anchors, V2 character card import, live cartridge synthesis (`^S` → `POST /v1/characters/reload`),
//!   and interactive export modal (`^E` → `peft-vllm` / `peft-hf` / `gguf` / `inkpot` / `v2-json`).

pub mod app;
pub mod char_agent;
pub mod client;
pub mod dump;
pub mod spec;
pub mod theme;
pub mod tools;
pub mod ui;
#[cfg(test)]
mod tests;

use std::io;
use std::path::PathBuf;
use std::time::Duration;

use crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
    Event,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use self::app::App;
use self::client::Client;

const USAGE: &str = "\
usage:
  inkpot studio [<model.safetensors>] [--characters <dir>] [--workspace <dir>] [--allow-bash]
                [--agent-workspace-tools]
                [--server http://127.0.0.1:18431]
                [--agent-server http://127.0.0.1:18432] [--agent-model inkling-2-mini]
                [--ckpt <dir>] [--pack <f>|--no-pack] [--kv half|f32] [--max-ctx <auto>]
                [--no-spec] [--mtp <mtp.safetensors>]
                [--default-effort low|minimal|medium|high|max|<0..1>]
                [--backend metal|ref] [--threads 12]
                [--dump-screens <out_dir>]
                [--experimental-use-inkling-base [--trunk auto|instruct|base]]

  Launch the inkpot character studio TUI (Chat <-> Character, 3+1 2D XY pad,
  A/B Audition Split, Inkblot (^W) character creator agent, workspace coding tools,
  live cartridge synthesis & export).
  - With --experimental-use-inkling-base [--trunk auto|instruct|base]: opt in to experimental
    Inkling-2-Mini-Base (raw Base trunk) support, showing the Target Trunk editor in Character
    and enabling Base trunk in the embedded server and Inkblot.
  - With --agent-server <url> [--agent-model <id>]: routes Inkblot (^W) requests to a local
    OpenAI-compatible HTTP server (http://host:port or http://host:port/v1, plain HTTP /
    no auth; e.g. a second `inkpot serve`, `llama-server`, or `vLLM`). Without --agent-server
    (and without an explicit --agent-model override), Inkblot always runs on stock
    `inkling-2-mini` Instruct with `ignore_character_system: true` and its backstage
    dramaturge/wardrobe-keeper prompt.
  - With --agent-workspace-tools: grants Inkblot (^W) the 6 jailed --workspace file tools
    (read/write/edit/ls/find/grep, never bash) in addition to its 12 sculpting tools (OFF
    by default, including with --agent-server).
  - With --workspace <dir>: sets the root for workspace tools (defaults to current dir).
    File tools (read/write/edit/ls/find/grep) are strictly path-jailed inside --workspace.
  - With --allow-bash: enables the unsandboxed `bash` tool (disabled by default; runs `bash -c`
    in --workspace with a scrubbed environment, process-group timeout kill, and your user privileges;
    note that `setsid`/`nohup` grandchildren can outlive the process group even though the tool
    returns at the deadline).
  - With --server <url>: connects to a running `inkpot serve` instance.
  - With <model.safetensors> (or configured via `inkpot init`, when --server is omitted):
    starts `inkpot serve` in-process on an ephemeral 127.0.0.1:0 port (--slots 3 --batch 2
    --default-effort low and RAM-aware --max-ctx on Metal, --backend ref --max-ctx 8192 on Linux).
  - With --characters <dir>: character directory (defaults to ~/.inkpot/config.json characters_dir
    or ~/.inkpot/characters if present, falling back to ./characters).
  - With --dump-screens <out_dir>: renders the 4 demo screens headlessly via TestBackend
    (128x38) to <out_dir>/{chat_live,chat_ab_split,character_sheet,character_agent}.{svg,png} and exits.
";

#[derive(Clone, Debug)]
pub struct Args {
    pub model: Option<PathBuf>,
    pub characters: PathBuf,
    pub workspace: PathBuf,
    pub allow_bash: bool,
    pub agent_workspace_tools: bool,
    pub server: Option<String>,
    pub trunk: String,
    pub experimental_base: bool,
    pub agent_server: Option<String>,
    pub agent_model: String,
    pub agent_model_explicit: bool,
    pub ckpt: Option<PathBuf>,
    pub pack: Option<PathBuf>,
    pub no_pack: bool,
    pub no_spec: bool,
    pub mtp: Option<PathBuf>,
    pub kv: Option<String>,
    pub max_ctx: usize,
    pub default_effort: String,
    pub backend: Option<String>,
    pub threads: usize,
    pub dump_screens: Option<PathBuf>,
}

/// Default `--max-ctx` for `inkpot studio`: RAM-aware on macOS Metal, lightweight `8192` on
/// non-macOS (`--backend ref`). Explicit `--max-ctx <N>` always overrides this default.
pub fn default_studio_max_ctx() -> usize {
    #[cfg(target_os = "macos")]
    {
        crate::sys::default_metal_max_ctx()
    }
    #[cfg(not(target_os = "macos"))]
    {
        8192
    }
}

pub fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut f = crate::serve::Flags::parse(
        args,
        &[
            "no-pack",
            "no-spec",
            "allow-bash",
            "agent-workspace-tools",
            "experimental-use-inkling-base",
        ],
    )?;
    let model = match f.positional.as_slice() {
        [] => None,
        [p] => Some(PathBuf::from(p)),
        _ => return Err(format!("studio takes at most one model.safetensors path\n{USAGE}")),
    };
    let raw_agent_model = f.take("agent-model");
    let agent_model_explicit = raw_agent_model.is_some();
    let agent_model = raw_agent_model.unwrap_or_else(|| "inkling-2-mini".into());
    let server = f.take("server");
    let dump_screens = f.take("dump-screens").map(PathBuf::from);
    let model = model.or_else(|| {
        if server.is_none() && dump_screens.is_none() {
            crate::init::resolve_default_model()
        } else {
            None
        }
    });
    let characters = f
        .take("characters")
        .map(PathBuf::from)
        .or_else(crate::init::resolve_default_characters_dir)
        .unwrap_or_else(|| PathBuf::from("characters"));
    let a = Args {
        model,
        characters,
        workspace: f
            .take("workspace")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))),
        allow_bash: f.switch("allow-bash"),
        agent_workspace_tools: f.switch("agent-workspace-tools"),
        server,
        trunk: f.take("trunk").unwrap_or_else(|| "auto".into()),
        experimental_base: f.switch("experimental-use-inkling-base"),
        agent_server: f.take("agent-server"),
        agent_model,
        agent_model_explicit,
        ckpt: f.take("ckpt").map(PathBuf::from),
        pack: f.take("pack").map(PathBuf::from),
        no_pack: f.switch("no-pack"),
        no_spec: f.switch("no-spec"),
        mtp: f.take("mtp").map(PathBuf::from),
        kv: f.take("kv"),
        max_ctx: f.num("max-ctx")?.unwrap_or_else(default_studio_max_ctx),
        default_effort: f.take("default-effort").unwrap_or_else(|| "low".into()),
        backend: f.take("backend"),
        threads: f.num("threads")?.unwrap_or(12),
        dump_screens,
    };
    f.done()?;
    crate::serve::Trunk::validate_flag(&a.trunk)?;
    if a.trunk.trim().eq_ignore_ascii_case("base") {
        crate::serve::require_experimental_base(crate::serve::Trunk::Base, a.experimental_base)?;
    }
    if a.no_pack && a.pack.is_some() {
        return Err("--pack and --no-pack together".into());
    }
    if a.no_spec && a.mtp.is_some() {
        return Err("--mtp and --no-spec together".into());
    }
    if let Some(b) = a.backend.as_deref() {
        if !matches!(b, "metal" | "ref") {
            return Err(format!("--backend takes metal or ref, not {b:?}"));
        }
    }
    if a.max_ctx < 16 || a.threads == 0 {
        return Err("--max-ctx must be at least 16 and --threads at least 1".into());
    }
    Ok(a)
}

pub fn cli(args: &[String]) -> Result<bool, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return Ok(true);
    }
    let a = parse_args(args)?;
    run(&a)
}

pub fn run(a: &Args) -> Result<bool, String> {
    // 1. Headless visual verification mode (`--dump-screens <out_dir>`).
    if let Some(out_dir) = &a.dump_screens {
        let dumped = dump::dump_demo_screens(out_dir)?;
        for d in &dumped {
            println!(
                "studio: dumped {} -> {} and {}",
                d.name,
                d.svg_path.display(),
                d.png_path.display()
            );
        }
        return Ok(true);
    }

    // 2. Connect to existing server OR start in-process ephemeral `inkpot serve`.
    let client = if let Some(url) = &a.server {
        let c = Client::from_url_for("--server", url)?;
        eprintln!("studio: connecting to {}", c.base_url());
        let h = c.health()?;
        if h.trunk.trim().eq_ignore_ascii_case("base") {
            crate::serve::require_experimental_base(
                crate::serve::Trunk::Base,
                a.experimental_base,
            )?;
        }
        eprintln!(
            "studio: connected ({}, backend={}, {} character(s))",
            h.model,
            h.backend,
            h.characters.len()
        );
        Some(c)
    } else if let Some(model_path) = a.model.clone().or_else(crate::init::resolve_default_model) {
        if !a.characters.exists() {
            let _ = std::fs::create_dir_all(&a.characters);
        }
        let addr = launch_in_process_server(a, &model_path)?;
        let c = Client::from_addr(addr);
        eprintln!("studio: embedded server listening on {}", c.base_url());
        Some(c)
    } else {
        return Err(
            "no model configured — run `inkpot init` (or pass <model.safetensors> / --server <url>)"
                .into(),
        );
    };

    // Ensure `--characters` directory exists so `studio` can save new characters cleanly.
    if !a.characters.exists() {
        let _ = std::fs::create_dir_all(&a.characters);
    }

    let mut app = App::new(client, a.characters.clone(), a.workspace.clone())
        .with_max_ctx(a.max_ctx)
        .with_allow_bash(a.allow_bash)
        .with_agent_workspace_tools(a.agent_workspace_tools)
        .with_experimental_base(a.experimental_base);
    if let Some(ref url) = a.agent_server {
        let ac = Client::from_url_for("--agent-server", url)?;
        eprintln!(
            "studio: Inkblot (^W) routed to {} (model={})",
            ac.base_url(),
            a.agent_model
        );
        app = app.with_agent_server(ac, a.agent_model.clone());
    } else if a.agent_model_explicit {
        eprintln!("studio: Inkblot (^W) model override={}", a.agent_model);
        app = app.with_agent_model(a.agent_model.clone());
    }
    run_tui_loop(&mut app)?;
    Ok(true)
}

#[cfg(target_os = "macos")]
fn launch_in_process_server(a: &Args, model_path: &std::path::Path) -> Result<std::net::SocketAddr, String> {
    if a.backend.as_deref() == Some("ref") {
        return Err("--backend ref is only compiled on non-macOS builds; on macOS use --backend metal (default)".into());
    }
    let ckpt = a
        .ckpt
        .clone()
        .unwrap_or_else(|| model_path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf());
    let kv = crate::gpu::engine::KvFormat::parse(a.kv.as_deref().unwrap_or("half"))?;
    eprintln!(
        "studio: starting in-process Metal server (--slots 3 --batch 2, max-ctx {}, kv {})...",
        a.max_ctx,
        kv.name()
    );
    let sargs = crate::serve::server::Args {
        model: model_path.to_path_buf(),
        ckpt,
        port: 0,
        max_ctx: a.max_ctx,
        chunk: 512,
        kv,
        pack: a.pack.clone(),
        no_pack: a.no_pack,
        model_id: None,
        reuse: true,
        exact_resume: false,
        idle_release: None,
        max_lifetime: None,
        pidfile: None,
        record: None,
        force_routes: None,
        abort_under: 15,
        start_min: 50,
        max_body: 64 << 20,
        slots: 3,
        batch: 2,
        mix_chunk: 256,
        prefill_share: 0.5,
        one_row_steps: false,
        default_effort: crate::serve::api::DefaultEffort::parse(&a.default_effort)?,
        trunk: a.trunk.clone(),
        experimental_base: a.experimental_base,
        edit: None,
        cartridge: None,
        characters: Some(a.characters.clone()),
        f32_sampler: true,
        spec: if a.no_spec {
            crate::serve::spec::SpecMode::Off
        } else {
            crate::serve::spec::SpecMode::Auto
        },
        mtp: a.mtp.clone(),
        quiet: true,
    };
    crate::serve::server::start_ephemeral(sargs)
}

#[cfg(not(target_os = "macos"))]
fn launch_in_process_server(a: &Args, model_path: &std::path::Path) -> Result<std::net::SocketAddr, String> {
    if a.backend.as_deref() == Some("metal") {
        return Err("--backend metal needs macOS; on Linux use --backend ref (default)".into());
    }
    let ckpt = a
        .ckpt
        .clone()
        .unwrap_or_else(|| model_path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf());
    eprintln!(
        "studio: starting in-process CPU reference server (--backend ref, threads {}, max-ctx {})...",
        a.threads, a.max_ctx
    );
    let sargs = crate::serve::refserver::Args {
        model: model_path.to_path_buf(),
        ckpt,
        port: 0,
        max_ctx: a.max_ctx,
        threads: a.threads,
        chunk: 64,
        trunk: a.trunk.clone(),
        experimental_base: a.experimental_base,
        edit: None,
        cartridge: None,
        characters: Some(a.characters.clone()),
        model_id: None,
        max_lifetime: None,
        pidfile: None,
        record: None,
        f32_sampler: true,
        keepalive: None,
        profile: None,
        bandwidth: None,
        max_body: 64 << 20,
        quiet: true,
    };
    crate::serve::refserver::start_ephemeral(sargs)
}

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> io::Result<TerminalGuard> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        if let Err(e) = execute!(
            stdout,
            EnterAlternateScreen,
            EnableMouseCapture,
            EnableBracketedPaste
        ) {
            let _ = disable_raw_mode();
            return Err(e);
        }
        crate::set_tui_stderr_suppressed(true);
        Ok(TerminalGuard)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(
            io::stdout(),
            LeaveAlternateScreen,
            DisableMouseCapture,
            DisableBracketedPaste
        );
        crate::set_tui_stderr_suppressed(false);
    }
}

fn run_tui_loop(app: &mut App) -> Result<(), String> {
    let _guard = TerminalGuard::enter().map_err(|e| format!("terminal init: {e}"))?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend).map_err(|e| format!("ratatui init: {e}"))?;
    terminal.clear().map_err(|e| e.to_string())?;

    while !app.should_quit {
        app.poll_bg();
        terminal
            .draw(|f| ui::render(f, app))
            .map_err(|e| format!("render error: {e}"))?;

        let poll_ms = if app.is_streaming() || app.synthesizing { 33 } else { 100 };
        if event::poll(Duration::from_millis(poll_ms)).map_err(|e| e.to_string())? {
            match event::read().map_err(|e| e.to_string())? {
                Event::Key(k) => app.on_key(k),
                Event::Mouse(m) => app.on_mouse(m),
                Event::Paste(text) => app.on_paste(text),
                Event::Resize(_, _) => {}
                _ => {}
            }
        }
    }
    Ok(())
}
