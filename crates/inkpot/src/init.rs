//! `inkpot init`: idempotent onboarding flow and persistent `~/.inkpot/config.json`.
//!
//! Downloads or validates local paths for `thinkingmachines/Inkling-2-Mini` and
//! `klpeng/uce-gemma` via resumable `curl` (zero extra Cargo dependencies), copies the
//! Instruct basis bank into `~/.inkpot/`, creates lossless `.inkpack` weights on macOS,
//! synthesizes the four starter characters without overwriting existing edits, and
//! persists `~/.inkpot/config.json` so bare `inkpot studio` and `inkpot serve` launch
//! with zero positional arguments.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const DEFAULT_HF_BASE_URL: &str = "https://huggingface.co";
pub const MODEL_REPO: &str = "thinkingmachines/Inkling-2-Mini";
pub const UCE_REPO: &str = "klpeng/uce-gemma";
pub const MODEL_WEIGHT_FILENAME: &str = "model-00001-of-00001.safetensors";
pub const BASIS_FILENAME: &str = "inkpot-basis-v1.safetensors";

pub const STARTER_CHARACTERS: [&str; 4] = [
    "orbital_salvage_engineer",
    "wandering_bard",
    "wry_systems_peer",
    "noir_detective",
];

pub const MODEL_REQUIRED_FILES: [&str; 4] = [
    "model-00001-of-00001.safetensors",
    "config.json",
    "tokenizer.json",
    "chat_template.jinja",
];

pub const MODEL_CURATED_FILES: [&str; 9] = [
    "config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "model-00001-of-00001.safetensors",
    "mtp.safetensors",
];

pub const UCE_REQUIRED_FILES: [&str; 6] = [
    "config.json",
    "encoder.safetensors",
    "labels.csv",
    "gemma_embedder/config.json",
    "gemma_embedder/model.safetensors",
    "gemma_embedder/tokenizer.json",
];

pub const UCE_CURATED_FILES: [&str; 9] = [
    "config.json",
    "encoder.safetensors",
    "labels.csv",
    "LICENSE",
    "NOTICE",
    "gemma_embedder/config.json",
    "gemma_embedder/model.safetensors",
    "gemma_embedder/tokenizer.json",
    "gemma_embedder/tokenizer_config.json",
];

const USAGE: &str = "\
usage:
  inkpot init [--model <dir-or-model.safetensors>] [--uce-dir <dir>]
              [--characters <dir>] [--no-pack] [--no-starters] [--yes]

  Idempotent first-time setup for inkpot. Downloads (with resume) or records existing
  local paths for thinkingmachines/Inkling-2-Mini (~20.2 GB) and klpeng/uce-gemma
  (~0.80 GB), installs the Instruct basis bank, packs BF16 weights on macOS,
  synthesizes the 4 starter characters (never overwriting existing edits), and saves
  ~/.inkpot/config.json so `inkpot studio` and `inkpot serve` run with no arguments.

  --model <path>       Use an existing Inkling-2-Mini directory or .safetensors file (skip download).
  --uce-dir <dir>      Use an existing klpeng/uce-gemma directory (skip download).
  --characters <dir>   Destination directory for characters (default: ~/.inkpot/characters).
  --no-pack            Skip creating sibling .inkpack on macOS (skipped automatically on Linux).
  --no-starters        Skip synthesizing the 4 starter characters.
  --yes, -y            Non-interactive mode (accept defaults without prompting; auto-enabled if stdin is not a TTY).
  --help, -h           Show this help message.
";

/// Persistent configuration stored at `~/.inkpot/config.json` (or `$INKPOT_HOME/config.json`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uce_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub characters_dir: Option<PathBuf>,
}

/// Resolve the inkpot home directory: `$INKPOT_HOME` if set and non-empty, else `$HOME/.inkpot`.
pub fn inkpot_home() -> Option<PathBuf> {
    if let Some(v) = std::env::var_os("INKPOT_HOME") {
        if !v.is_empty() {
            return Some(PathBuf::from(v));
        }
    }
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".inkpot"))
}

/// Path to `~/.inkpot/config.json` (or `$INKPOT_HOME/config.json`).
pub fn config_path() -> Option<PathBuf> {
    inkpot_home().map(|h| h.join("config.json"))
}

/// Load `~/.inkpot/config.json`, returning `InitConfig::default()` if absent or unreadable.
pub fn load_config() -> InitConfig {
    let Some(path) = config_path() else {
        return InitConfig::default();
    };
    let Ok(bytes) = std::fs::read(&path) else {
        return InitConfig::default();
    };
    serde_json::from_slice(&bytes).unwrap_or_default()
}

/// Atomically persist `InitConfig` to `$INKPOT_HOME/config.json` via `.tmp` + rename.
pub fn save_config(cfg: &InitConfig) -> Result<(), String> {
    let home = inkpot_home()
        .ok_or_else(|| "cannot determine inkpot home directory (set HOME or INKPOT_HOME)".to_string())?;
    std::fs::create_dir_all(&home).map_err(|e| format!("{}: {e}", home.display()))?;
    let dst = home.join("config.json");
    let tmp = home.join("config.json.tmp");
    let body = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("serialize config.json: {e}"))?
        + "\n";
    std::fs::write(&tmp, body.as_bytes()).map_err(|e| format!("{}: {e}", tmp.display()))?;
    if let Err(e) = std::fs::rename(&tmp, &dst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{} -> {}: {e}", tmp.display(), dst.display()));
    }
    Ok(())
}

/// Resolve the default model `.safetensors` path:
/// 1. `config.model` (file, or directory containing `model-00001-of-00001.safetensors`)
/// 2. `$INKPOT_HOME/models/Inkling-2-Mini/model-00001-of-00001.safetensors`
pub fn resolve_default_model() -> Option<PathBuf> {
    let cfg = load_config();
    if let Some(m) = cfg.model {
        if m.is_file() {
            return Some(m);
        }
        if m.is_dir() {
            let cand = m.join(MODEL_WEIGHT_FILENAME);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Some(home) = inkpot_home() {
        let cand = home
            .join("models")
            .join("Inkling-2-Mini")
            .join(MODEL_WEIGHT_FILENAME);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Resolve the default `uce-gemma` directory containing `encoder.safetensors`:
/// 1. `INKPOT_UCE_DIR` env var
/// 2. `config.uce_dir`
/// 3. `$INKPOT_HOME/uce-gemma`
pub fn resolve_default_uce_dir() -> Option<PathBuf> {
    resolve_default_uce_dir_containing("encoder.safetensors")
}

/// Resolve a file (e.g. `labels.csv`) inside the configured `uce-gemma` directory using
/// the same priority order as `resolve_default_uce_dir()`.
pub fn resolve_default_uce_file(filename: &str) -> Option<PathBuf> {
    resolve_default_uce_dir_containing(filename).map(|d| d.join(filename))
}

fn resolve_default_uce_dir_containing(marker_file: &str) -> Option<PathBuf> {
    if let Some(env_p) = std::env::var_os("INKPOT_UCE_DIR") {
        if !env_p.is_empty() {
            let p = PathBuf::from(env_p);
            if p.join(marker_file).is_file() {
                return Some(p);
            }
        }
    }
    let cfg = load_config();
    if let Some(p) = cfg.uce_dir {
        if p.join(marker_file).is_file() {
            return Some(p);
        }
    }
    if let Some(home) = inkpot_home() {
        let p = home.join("uce-gemma");
        if p.join(marker_file).is_file() {
            return Some(p);
        }
    }
    None
}

/// Resolve the default characters directory (only if it already exists on disk):
/// 1. `config.characters_dir`
/// 2. `$INKPOT_HOME/characters`
pub fn resolve_default_characters_dir() -> Option<PathBuf> {
    let cfg = load_config();
    if let Some(p) = cfg.characters_dir {
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Some(home) = inkpot_home() {
        let p = home.join("characters");
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

/// Parsed CLI flags for `inkpot init`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Args {
    pub model: Option<PathBuf>,
    pub uce_dir: Option<PathBuf>,
    pub characters: Option<PathBuf>,
    pub no_pack: bool,
    pub no_starters: bool,
    pub yes: bool,
}

pub fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut out = Args::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let next_val = |flag: &str, it: &mut std::slice::Iter<'_, String>| -> Result<String, String> {
            it.next()
                .cloned()
                .ok_or_else(|| format!("init: {flag} needs a value"))
        };
        match a.as_str() {
            "--model" => out.model = Some(expand_tilde(&next_val("--model", &mut it)?)),
            "--uce-dir" => out.uce_dir = Some(expand_tilde(&next_val("--uce-dir", &mut it)?)),
            "--characters" => {
                out.characters = Some(expand_tilde(&next_val("--characters", &mut it)?));
            }
            "--no-pack" => out.no_pack = true,
            "--no-starters" => out.no_starters = true,
            "--yes" | "-y" => out.yes = true,
            other => return Err(format!("init: unknown argument {other:?}\n{USAGE}")),
        }
    }
    Ok(out)
}

pub fn cli(args: &[String]) -> Result<bool, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return Ok(true);
    }
    let parsed = parse_args(args)?;
    run(&parsed)
}

/// Expand a leading `~` or `~/` using `$HOME`.
pub fn expand_tilde(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" {
        if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = trimmed.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(trimmed)
}

/// Validate an existing local `Inkling-2-Mini` directory or `.safetensors` file and return
/// the canonicalized path to the `.safetensors` weights file.
pub fn validate_existing_model_path(path: &Path) -> Result<PathBuf, String> {
    if !path.exists() {
        return Err(format!("model path does not exist: {}", path.display()));
    }
    let (model_dir, model_file) = if path.is_dir() {
        (path.to_path_buf(), path.join(MODEL_WEIGHT_FILENAME))
    } else if path.is_file() {
        let is_st = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
        if !is_st {
            return Err(format!(
                "model path must be a directory or a .safetensors file, got: {}",
                path.display()
            ));
        }
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        (dir, path.to_path_buf())
    } else {
        return Err(format!(
            "model path is neither a file nor a directory: {}",
            path.display()
        ));
    };

    let mut missing: Vec<&str> = Vec::new();
    for req in MODEL_REQUIRED_FILES {
        if !model_dir.join(req).is_file() {
            missing.push(req);
        }
    }
    if !model_file.is_file() {
        return Err(format!(
            "model weights file not found: {}",
            model_file.display()
        ));
    }
    if !missing.is_empty() {
        return Err(format!(
            "incomplete Inkling-2-Mini directory {} (missing: {})",
            model_dir.display(),
            missing.join(", ")
        ));
    }
    std::fs::canonicalize(&model_file)
        .map_err(|e| format!("canonicalize {}: {e}", model_file.display()))
}

/// Validate an existing local `klpeng/uce-gemma` directory and return its canonicalized path.
pub fn validate_existing_uce_dir(path: &Path) -> Result<PathBuf, String> {
    if !path.is_dir() {
        return Err(format!(
            "uce-gemma directory does not exist or is not a directory: {}",
            path.display()
        ));
    }
    let mut missing: Vec<&str> = Vec::new();
    for req in UCE_REQUIRED_FILES {
        if !path.join(req).is_file() {
            missing.push(req);
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "incomplete uce-gemma directory {} (missing: {})",
            path.display(),
            missing.join(", ")
        ));
    }
    std::fs::canonicalize(path).map_err(|e| format!("canonicalize {}: {e}", path.display()))
}

/// Validate that a relative file path returned by a remote tree API cannot escape the target dir.
pub fn validate_safe_rel_path(rel: &str) -> Result<PathBuf, String> {
    if rel.is_empty() || rel.contains('\0') || rel.contains('\\') || rel.starts_with('/') {
        return Err(format!("unsafe remote file path: {rel:?}"));
    }
    for seg in rel.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(format!("unsafe remote file path (traversal): {rel:?}"));
        }
    }
    let pb = PathBuf::from(rel);
    let mut has_normal = false;
    for c in pb.components() {
        match c {
            Component::Normal(_) => has_normal = true,
            _ => return Err(format!("unsafe remote file path: {rel:?}")),
        }
    }
    if !has_normal {
        return Err(format!("unsafe remote file path: {rel:?}"));
    }
    Ok(pb)
}

fn hf_base_url() -> String {
    match std::env::var("INKPOT_HF_BASE_URL") {
        Ok(v) if !v.trim().is_empty() => v.trim().trim_end_matches('/').to_string(),
        _ => DEFAULT_HF_BASE_URL.to_string(),
    }
}

/// Read optional Hugging Face token from `HF_TOKEN` or `$HOME/.cache/huggingface/token`.
/// The token is never logged and is passed only over stdin to `curl --config -`.
fn read_hf_token() -> Option<String> {
    if let Ok(v) = std::env::var("HF_TOKEN") {
        let t = v.trim();
        if !t.is_empty() && !t.contains('\n') && !t.contains('\r') {
            return Some(t.to_string());
        }
    }
    let home = std::env::var_os("HOME")?;
    let tok_path = PathBuf::from(home)
        .join(".cache")
        .join("huggingface")
        .join("token");
    let raw = std::fs::read_to_string(tok_path).ok()?;
    let t = raw.trim();
    if !t.is_empty() && !t.contains('\n') && !t.contains('\r') {
        Some(t.to_string())
    } else {
        None
    }
}

fn format_curl_auth_config(token: &str) -> String {
    let escaped = token.replace('\\', "\\\\").replace('"', "\\\"");
    format!("header = \"Authorization: Bearer {escaped}\"\n")
}

fn part_path_for(target: &Path) -> PathBuf {
    let mut os: OsString = target.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn human_bytes(n: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    let nf = n as f64;
    if nf >= GIB {
        format!("{:.2} GiB", nf / GIB)
    } else if nf >= MIB {
        format!("{:.1} MiB", nf / MIB)
    } else if nf >= KIB {
        format!("{:.1} KiB", nf / KIB)
    } else {
        format!("{n} B")
    }
}

#[derive(Clone, Debug)]
struct HfFileEntry {
    size: Option<u64>,
    #[allow(dead_code)]
    lfs_sha256: Option<String>,
}

fn fetch_hf_tree(
    base: &str,
    repo: &str,
    token: Option<&str>,
) -> Result<BTreeMap<String, HfFileEntry>, String> {
    let url = format!("{base}/api/models/{repo}/tree/main?recursive=true");
    let mut cmd = Command::new("curl");
    cmd.args(["-fsSL", "--retry", "3", "--retry-delay", "2"]);
    if token.is_some() {
        cmd.args(["--config", "-"]);
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.arg(&url);
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch curl for {repo}: {e} (is `curl` installed?)"))?;
    if let Some(tok) = token {
        if let Some(mut stdin) = child.stdin.take() {
            let cfg_line = format_curl_auth_config(tok);
            let _ = stdin.write_all(cfg_line.as_bytes());
        }
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("curl wait failed for {repo}: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "failed to query Hugging Face tree for {repo} (status {}): {}",
            output.status,
            stderr.trim()
        ));
    }

    let root: Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("invalid JSON from HF tree API for {repo}: {e}"))?;
    let Some(items) = root.as_array() else {
        let err_msg = root
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("expected JSON array");
        return Err(format!("HF tree API error for {repo}: {err_msg}"));
    };

    let mut files = BTreeMap::new();
    for item in items {
        let Some(rel) = item.get("path").and_then(Value::as_str) else {
            continue;
        };
        // Validate EVERY path from the remote tree response before filtering.
        validate_safe_rel_path(rel)?;
        if item.get("type").and_then(Value::as_str) != Some("file") {
            continue;
        }
        let lfs = item.get("lfs");
        let size = lfs
            .and_then(|l| l.get("size"))
            .and_then(Value::as_u64)
            .or_else(|| item.get("size").and_then(Value::as_u64));
        let lfs_sha256 = lfs
            .and_then(|l| l.get("oid"))
            .and_then(Value::as_str)
            .map(str::to_string);
        files.insert(rel.to_string(), HfFileEntry { size, lfs_sha256 });
    }
    Ok(files)
}

fn curl_download_file(
    url: &str,
    part_path: &Path,
    token: Option<&str>,
    show_progress: bool,
) -> Result<(), String> {
    let mut cmd = Command::new("curl");
    cmd.args(["-fL", "-C", "-", "--retry", "3", "--retry-delay", "2"]);
    if show_progress {
        cmd.arg("--progress-bar");
    } else {
        cmd.arg("-sS");
    }
    cmd.arg("-o").arg(part_path);
    if token.is_some() {
        cmd.args(["--config", "-"]);
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.arg(url);
    cmd.stdout(Stdio::null());
    if show_progress {
        cmd.stderr(Stdio::inherit());
    } else {
        cmd.stderr(Stdio::piped());
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch curl: {e} (is `curl` installed?)"))?;
    if let Some(tok) = token {
        if let Some(mut stdin) = child.stdin.take() {
            let cfg_line = format_curl_auth_config(tok);
            let _ = stdin.write_all(cfg_line.as_bytes());
        }
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("curl wait failed: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        return if detail.is_empty() {
            Err(format!("curl failed downloading {url} (status {})", output.status))
        } else {
            Err(format!("curl failed downloading {url}: {detail}"))
        };
    }
    Ok(())
}

fn download_hf_repo(
    repo: &str,
    dest_dir: &Path,
    curated_files: &[&str],
    required_files: &[&str],
) -> Result<(), String> {
    let base = hf_base_url();
    let token = read_hf_token();
    let show_progress = io::stderr().is_terminal();

    println!("Fetching file list for {repo}...");
    let tree = fetch_hf_tree(&base, repo, token.as_deref())?;

    let missing_req: Vec<&str> = required_files
        .iter()
        .copied()
        .filter(|r| !tree.contains_key(*r))
        .collect();
    if !missing_req.is_empty() {
        return Err(format!(
            "{repo}: remote repository is missing required file(s): {}",
            missing_req.join(", ")
        ));
    }

    std::fs::create_dir_all(dest_dir).map_err(|e| format!("{}: {e}", dest_dir.display()))?;

    for &rel in curated_files {
        let Some(meta) = tree.get(rel) else {
            // Optional metadata file absent in repo/mock: skip gracefully.
            continue;
        };
        let safe_rel = validate_safe_rel_path(rel)?;
        let target = dest_dir.join(&safe_rel);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }

        if target.is_file() {
            let disk_len = std::fs::metadata(&target)
                .map_err(|e| format!("{}: {e}", target.display()))?
                .len();
            let matches = match meta.size {
                Some(exp) => disk_len == exp,
                None => disk_len > 0,
            };
            if matches {
                println!("  [ok] {rel} (already present)");
                continue;
            }
        }

        let part = part_path_for(&target);
        let mut already_complete_part = false;
        if part.is_file() {
            let part_len = std::fs::metadata(&part)
                .map_err(|e| format!("{}: {e}", part.display()))?
                .len();
            if let Some(exp) = meta.size {
                if part_len == exp && exp > 0 {
                    already_complete_part = true;
                } else if part_len > exp {
                    let _ = std::fs::remove_file(&part);
                }
            }
        }

        if !already_complete_part {
            let size_hint = meta
                .size
                .map(|s| format!(" ({})", human_bytes(s)))
                .unwrap_or_default();
            println!("  [dl] {rel}{size_hint}");
            let url = format!("{base}/{repo}/resolve/main/{rel}");
            curl_download_file(&url, &part, token.as_deref(), show_progress)?;
        }

        let got_len = std::fs::metadata(&part)
            .map_err(|e| format!("{}: {e}", part.display()))?
            .len();
        if let Some(exp) = meta.size {
            if got_len != exp {
                return Err(format!(
                    "{repo}/{rel}: size mismatch after download (got {got_len} B, expected {exp} B); \
                     partial file kept at {} for resume",
                    part.display()
                ));
            }
        }
        std::fs::rename(&part, &target)
            .map_err(|e| format!("{} -> {}: {e}", part.display(), target.display()))?;
        println!("  [ok] {rel} ({})", human_bytes(got_len));
    }

    Ok(())
}

fn prompt_line(prompt: &str) -> Result<String, String> {
    print!("{prompt}");
    io::stdout().flush().map_err(|e| format!("stdout flush: {e}"))?;
    let mut line = String::new();
    io::stdin()
        .lock()
        .read_line(&mut line)
        .map_err(|e| format!("stdin read: {e}"))?;
    Ok(line.trim().to_string())
}

fn find_repo_file(rel: &str) -> Option<PathBuf> {
    let cwd_cand = PathBuf::from(rel);
    if cwd_cand.exists() {
        return Some(cwd_cand);
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            let Some(dir) = cur else { break };
            let cand = dir.join(rel);
            if cand.exists() {
                return Some(cand);
            }
            cur = dir.parent();
        }
    }
    let manifest_cand = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel);
    if manifest_cand.exists() {
        return Some(manifest_cand);
    }
    None
}

fn install_basis_bank(home: &Path) -> Result<Option<PathBuf>, String> {
    let dst = home.join(BASIS_FILENAME);
    if dst.is_file() {
        println!("  [ok] {BASIS_FILENAME} (already present)");
        return Ok(Some(dst));
    }
    let rel = format!("artifacts/{BASIS_FILENAME}");
    let Some(src) = find_repo_file(&rel).filter(|p| p.is_file()) else {
        println!("  [note] {rel} not found locally; skipping basis bank copy");
        return Ok(None);
    };
    std::fs::create_dir_all(home).map_err(|e| format!("{}: {e}", home.display()))?;
    let tmp = home.join(format!("{BASIS_FILENAME}.tmp"));
    std::fs::copy(&src, &tmp)
        .map_err(|e| format!("copy {} -> {}: {e}", src.display(), tmp.display()))?;
    if let Err(e) = std::fs::rename(&tmp, &dst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{} -> {}: {e}", tmp.display(), dst.display()));
    }
    println!(
        "  [ok] copied {BASIS_FILENAME} -> {}",
        dst.display()
    );
    Ok(Some(dst))
}

fn synthesize_starters(
    characters_dir: &Path,
    uce_dir: &Path,
    basis_path: Option<&Path>,
) -> Result<(), String> {
    std::fs::create_dir_all(characters_dir)
        .map_err(|e| format!("{}: {e}", characters_dir.display()))?;

    let mut pending: Vec<&str> = Vec::new();
    for &id in &STARTER_CHARACTERS {
        let char_json = characters_dir.join(id).join("character.json");
        if char_json.is_file() {
            println!("  [ok] {id} (already present)");
        } else {
            pending.push(id);
        }
    }
    if pending.is_empty() {
        return Ok(());
    }

    let Some(examples_dir) = find_repo_file("examples/characters").filter(|p| p.is_dir()) else {
        println!("  [note] examples/characters/ not found; skipping starter synthesis");
        return Ok(());
    };

    let bpath = basis_path
        .map(Path::to_path_buf)
        .or_else(crate::synth::find_basis)
        .ok_or_else(|| {
            "cannot synthesize starter characters: inkpot-basis-v1.safetensors not found".to_string()
        })?;
    let cfg = crate::synth::compile::default_text_config();
    let basis = crate::synth::basis::BasisBank::load(&bpath, &cfg)?;

    let uce_loaded = match crate::synth::uce::UceGemma::load(uce_dir) {
        Ok(u) => Some(u),
        Err(e) => {
            eprintln!(
                "inkpot init: warning: could not load uce-gemma at {} ({e}); \
                 synthesizing starters in basis-only mode",
                uce_dir.display()
            );
            None
        }
    };

    for id in pending {
        let spec_path = examples_dir.join(id).join("spec.json");
        if !spec_path.is_file() {
            println!("  [skip] {id} (spec not found at {})", spec_path.display());
            continue;
        }
        let spec = crate::synth::spec::SynthSpec::load(&spec_path)?;
        let out_dir = characters_dir.join(id);
        let rep = crate::synth::compile::synthesize_cartridge_quiet(
            &spec,
            &basis,
            uce_loaded.as_ref(),
            None,
            None,
            8,
            &out_dir,
            true,
        )?;
        println!(
            "  [ok] synthesized {id} ({:.0} ms; {:.1} MiB adapter + {:.1} MiB knobs{})",
            rep.elapsed_ms,
            rep.adapter_bytes as f64 / (1024.0 * 1024.0),
            rep.knobs_bytes as f64 / (1024.0 * 1024.0),
            if rep.used_uce { " + UCE" } else { "" },
        );
    }
    Ok(())
}

pub fn run(args: &Args) -> Result<bool, String> {
    let home = inkpot_home()
        .ok_or_else(|| "cannot determine inkpot home directory (set HOME or INKPOT_HOME)".to_string())?;
    std::fs::create_dir_all(&home).map_err(|e| format!("{}: {e}", home.display()))?;

    let existing_cfg = load_config();
    let interactive = !args.yes && io::stdin().is_terminal();

    // -------------------------------------------------------------------------
    // Step 1: thinkingmachines/Inkling-2-Mini
    // -------------------------------------------------------------------------
    println!("[1/5] Model ({MODEL_REPO})");
    let default_model_dir = home.join("models").join("Inkling-2-Mini");
    let model_path = if let Some(ref user_path) = args.model {
        let p = validate_existing_model_path(user_path)?;
        println!("  [ok] using existing model: {}", p.display());
        p
    } else if let Some(ref cfg_model) = existing_cfg.model {
        if let Ok(p) = validate_existing_model_path(cfg_model) {
            println!("  [ok] model already configured: {}", p.display());
            p
        } else {
            resolve_or_download_model(&default_model_dir, interactive)?
        }
    } else if let Ok(p) = validate_existing_model_path(&default_model_dir) {
        println!("  [ok] model already present: {}", p.display());
        p
    } else {
        resolve_or_download_model(&default_model_dir, interactive)?
    };

    // -------------------------------------------------------------------------
    // Step 2: klpeng/uce-gemma
    // -------------------------------------------------------------------------
    println!("[2/5] Voice & concept compiler ({UCE_REPO})");
    let default_uce_dir = home.join("uce-gemma");
    let uce_dir = if let Some(ref user_uce) = args.uce_dir {
        let p = validate_existing_uce_dir(user_uce)?;
        println!("  [ok] using existing uce-gemma: {}", p.display());
        p
    } else if let Some(ref cfg_uce) = existing_cfg.uce_dir {
        if let Ok(p) = validate_existing_uce_dir(cfg_uce) {
            println!("  [ok] uce-gemma already configured: {}", p.display());
            p
        } else {
            resolve_or_download_uce(&default_uce_dir, interactive)?
        }
    } else if let Ok(p) = validate_existing_uce_dir(&default_uce_dir) {
        println!("  [ok] uce-gemma already present: {}", p.display());
        p
    } else {
        resolve_or_download_uce(&default_uce_dir, interactive)?
    };

    // Resolve & persist characters_dir + config.json right away so subsequent steps & tools see it.
    let raw_chars_dir = args
        .characters
        .clone()
        .or(existing_cfg.characters_dir.clone())
        .unwrap_or_else(|| home.join("characters"));
    std::fs::create_dir_all(&raw_chars_dir)
        .map_err(|e| format!("{}: {e}", raw_chars_dir.display()))?;
    let characters_dir = std::fs::canonicalize(&raw_chars_dir)
        .unwrap_or(raw_chars_dir);

    let cfg = InitConfig {
        model: Some(model_path.clone()),
        uce_dir: Some(uce_dir.clone()),
        characters_dir: Some(characters_dir.clone()),
    };
    save_config(&cfg)?;

    // -------------------------------------------------------------------------
    // Step 3: Basis Bank (`inkpot-basis-v1.safetensors`)
    // -------------------------------------------------------------------------
    println!("[3/5] Basis bank ({BASIS_FILENAME})");
    let basis_path = install_basis_bank(&home)?;

    // -------------------------------------------------------------------------
    // Step 4: Lossless `.inkpack` (macOS only)
    // -------------------------------------------------------------------------
    println!("[4/5] Lossless .inkpack weights");
    maybe_pack_weights(&model_path, args.no_pack)?;

    // -------------------------------------------------------------------------
    // Step 5: Starter Characters
    // -------------------------------------------------------------------------
    println!("[5/5] Starter characters ({})", characters_dir.display());
    if args.no_starters {
        println!("  [skip] starter characters (--no-starters)");
    } else {
        synthesize_starters(&characters_dir, &uce_dir, basis_path.as_deref())?;
    }

    // -------------------------------------------------------------------------
    // Step 6: Summary Banner
    // -------------------------------------------------------------------------
    let cfg_file = home.join("config.json");
    println!();
    println!("Saved configuration to {}:", cfg_file.display());
    println!("  model:          {}", model_path.display());
    println!("  uce_dir:        {}", uce_dir.display());
    println!("  characters_dir: {}", characters_dir.display());
    println!();
    println!("Ready! Launch Studio with:");
    println!("  inkpot studio");
    Ok(true)
}

fn resolve_or_download_model(default_dir: &Path, interactive: bool) -> Result<PathBuf, String> {
    if interactive {
        println!(
            "  Size: ~20.2 GB -> {}",
            default_dir.display()
        );
        let answer = prompt_line(
            "Model path [Enter to download thinkingmachines/Inkling-2-Mini (~20.2 GB), or paste existing path]: ",
        )?;
        if !answer.is_empty() {
            let p = validate_existing_model_path(&expand_tilde(&answer))?;
            println!("  [ok] using existing model: {}", p.display());
            return Ok(p);
        }
    }
    download_hf_repo(
        MODEL_REPO,
        default_dir,
        &MODEL_CURATED_FILES,
        &MODEL_REQUIRED_FILES,
    )?;
    validate_existing_model_path(default_dir)
}

fn resolve_or_download_uce(default_dir: &Path, interactive: bool) -> Result<PathBuf, String> {
    println!(
        "  Note: klpeng/uce-gemma concept heads & dictionary are Apache-2.0; its bundled"
    );
    println!(
        "        gemma_embedder is google/embeddinggemma (governed by the Gemma Terms of Use)."
    );
    if interactive {
        println!(
            "  Size: ~0.80 GB -> {}",
            default_dir.display()
        );
        let answer = prompt_line(
            "UCE path [Enter to download klpeng/uce-gemma (~0.80 GB), or paste existing path]: ",
        )?;
        if !answer.is_empty() {
            let p = validate_existing_uce_dir(&expand_tilde(&answer))?;
            println!("  [ok] using existing uce-gemma: {}", p.display());
            return Ok(p);
        }
    }
    download_hf_repo(
        UCE_REPO,
        default_dir,
        &UCE_CURATED_FILES,
        &UCE_REQUIRED_FILES,
    )?;
    validate_existing_uce_dir(default_dir)
}

#[cfg(target_os = "macos")]
fn maybe_pack_weights(model_path: &Path, no_pack: bool) -> Result<(), String> {
    if no_pack {
        println!("  [skip] .inkpack (--no-pack)");
        return Ok(());
    }
    let pack_path = crate::pack::default_path(model_path);
    if pack_path.is_file() {
        println!("  [ok] .inkpack already present ({})", pack_path.display());
        return Ok(());
    }
    println!("  Packing BF16 weights -> {} ...", pack_path.display());
    let pargs = crate::pack::Args {
        model: model_path.to_path_buf(),
        out: Some(pack_path),
        profile: "sip".into(),
        verify: None,
        measure: false,
        json: None,
        only: None,
    };
    crate::pack::run(&pargs)?;
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn maybe_pack_weights(_model_path: &Path, no_pack: bool) -> Result<(), String> {
    if no_pack {
        println!("  [skip] .inkpack (--no-pack)");
    } else {
        println!("  [skip] .inkpack (macOS Metal only; skipped on Linux)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{SystemTime, UNIX_EPOCH};

    const SUBPROC_ENV: &str = "INKPOT_INIT_TEST_SUBPROC";

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "inkpot-init-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn seed_valid_model_dir(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("model-00001-of-00001.safetensors"), b"fake-model-weights").unwrap();
        std::fs::write(dir.join("config.json"), b"{\"model_type\":\"inkling2\"}").unwrap();
        std::fs::write(dir.join("tokenizer.json"), b"{\"version\":\"1.0\"}").unwrap();
        std::fs::write(dir.join("chat_template.jinja"), b"{{ messages }}").unwrap();
    }

    fn seed_valid_uce_dir(dir: &Path) {
        std::fs::create_dir_all(dir.join("gemma_embedder")).unwrap();
        std::fs::write(dir.join("config.json"), b"{\"num_features\":62311}").unwrap();
        std::fs::write(dir.join("encoder.safetensors"), b"fake-encoder").unwrap();
        std::fs::write(dir.join("labels.csv"), b"concept_id,label\n58347,Test concept\n").unwrap();
        std::fs::write(dir.join("gemma_embedder/config.json"), b"{\"hidden_size\":768}").unwrap();
        std::fs::write(dir.join("gemma_embedder/model.safetensors"), b"fake-embedder").unwrap();
        std::fs::write(dir.join("gemma_embedder/tokenizer.json"), b"{\"model\":{}}").unwrap();
    }

    fn run_subproc_test(test_name: &str, envs: &[(&str, &str)], remove_envs: &[&str]) -> std::process::Output {
        let exe = std::env::current_exe().expect("current test binary");
        let mut cmd = Command::new(exe);
        cmd.args(["--exact", test_name, "--nocapture"]);
        cmd.env(SUBPROC_ENV, "1");
        for k in remove_envs {
            cmd.env_remove(k);
        }
        for (k, v) in envs {
            cmd.env(k, v);
        }
        cmd.output().expect("spawn test subprocess")
    }

    #[derive(Clone, Debug)]
    struct RecordedReq {
        path: String,
        range: Option<String>,
        auth: Option<String>,
    }

    struct MockHfServer {
        addr: std::net::SocketAddr,
        requests: Arc<Mutex<Vec<RecordedReq>>>,
        shutdown: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl MockHfServer {
        fn start(
            trees: BTreeMap<String, String>,
            files: BTreeMap<String, Vec<u8>>,
        ) -> MockHfServer {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let requests = Arc::new(Mutex::new(Vec::new()));
            let shutdown = Arc::new(AtomicBool::new(false));

            let reqs_c = Arc::clone(&requests);
            let sd_c = Arc::clone(&shutdown);
            let handle = std::thread::spawn(move || {
                while !sd_c.load(Ordering::SeqCst) {
                    let Ok((mut stream, _)) = listener.accept() else {
                        break;
                    };
                    if sd_c.load(Ordering::SeqCst) {
                        break;
                    }
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    loop {
                        let Ok(n) = stream.read(&mut tmp) else {
                            break;
                        };
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                            break;
                        }
                    }
                    let header_str = String::from_utf8_lossy(&buf);
                    let mut lines = header_str.split("\r\n");
                    let first = lines.next().unwrap_or("");
                    let raw_path = first.split_whitespace().nth(1).unwrap_or("/");
                    let path_only = raw_path.split('?').next().unwrap_or(raw_path).to_string();

                    let mut range = None;
                    let mut auth = None;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':') {
                            if k.eq_ignore_ascii_case("range") {
                                range = Some(v.trim().to_string());
                            } else if k.eq_ignore_ascii_case("authorization") {
                                auth = Some(v.trim().to_string());
                            }
                        }
                    }
                    reqs_c.lock().unwrap().push(RecordedReq {
                        path: path_only.clone(),
                        range: range.clone(),
                        auth,
                    });

                    if let Some(tree_json) = trees.get(&path_only) {
                        let body = tree_json.as_bytes();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.write_all(body);
                    } else if let Some(body) = files.get(&path_only) {
                        if let Some(ref r) = range {
                            let start: usize = r
                                .strip_prefix("bytes=")
                                .and_then(|s| s.split('-').next())
                                .and_then(|s| s.parse().ok())
                                .unwrap_or(0);
                            if start < body.len() {
                                let slice = &body[start..];
                                let end = body.len() - 1;
                                let resp = format!(
                                    "HTTP/1.1 206 Partial Content\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    body.len(),
                                    slice.len()
                                );
                                let _ = stream.write_all(resp.as_bytes());
                                let _ = stream.write_all(slice);
                            } else {
                                let resp = "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                                let _ = stream.write_all(resp.as_bytes());
                            }
                        } else {
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            let _ = stream.write_all(body);
                        }
                    } else {
                        let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot found";
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    let _ = stream.flush();
                }
            });

            MockHfServer {
                addr,
                requests,
                shutdown,
                handle: Some(handle),
            }
        }

        fn base_url(&self) -> String {
            format!("http://{}", self.addr)
        }

        fn stop(mut self) -> Vec<RecordedReq> {
            self.shutdown.store(true, Ordering::SeqCst);
            let _ = TcpStream::connect(self.addr);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
            self.requests.lock().unwrap().clone()
        }
    }

    #[test]
    fn init_config_roundtrip_and_auto_discovery() {
        let test_path = "init::tests::init_config_roundtrip_and_auto_discovery";
        if std::env::var_os(SUBPROC_ENV).is_none() {
            let tmp = unique_tmp_dir("cfg-roundtrip");
            let home = tmp.join("inkpot_home");
            let env_uce = tmp.join("env_uce");
            seed_valid_uce_dir(&env_uce);

            // Phase 1: without INKPOT_UCE_DIR -> config beats default.
            let out1 = run_subproc_test(
                test_path,
                &[
                    ("INKPOT_HOME", home.to_str().unwrap()),
                    ("INKPOT_TEST_PHASE", "1"),
                    ("INKPOT_TEST_ROOT", tmp.to_str().unwrap()),
                ],
                &["INKPOT_UCE_DIR"],
            );
            assert!(
                out1.status.success(),
                "phase 1 failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out1.stdout),
                String::from_utf8_lossy(&out1.stderr)
            );

            // Phase 2: with INKPOT_UCE_DIR set -> env override beats config & default.
            let out2 = run_subproc_test(
                test_path,
                &[
                    ("INKPOT_HOME", home.to_str().unwrap()),
                    ("INKPOT_UCE_DIR", env_uce.to_str().unwrap()),
                    ("INKPOT_TEST_PHASE", "2"),
                    ("INKPOT_TEST_ROOT", tmp.to_str().unwrap()),
                ],
                &[],
            );
            assert!(
                out2.status.success(),
                "phase 2 failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out2.stdout),
                String::from_utf8_lossy(&out2.stderr)
            );

            let _ = std::fs::remove_dir_all(&tmp);
            return;
        }

        let phase = std::env::var("INKPOT_TEST_PHASE").unwrap();
        let root = PathBuf::from(std::env::var("INKPOT_TEST_ROOT").unwrap());
        let home = inkpot_home().expect("INKPOT_HOME must resolve");
        assert_eq!(home, root.join("inkpot_home"));

        if phase == "1" {
            // Empty home -> nothing resolves yet.
            assert_eq!(load_config(), InitConfig::default());
            assert_eq!(resolve_default_model(), None);
            assert_eq!(resolve_default_uce_dir(), None);
            assert_eq!(resolve_default_characters_dir(), None);

            // Seed default fallback locations under $INKPOT_HOME.
            let def_model_dir = home.join("models/Inkling-2-Mini");
            let def_uce_dir = home.join("uce-gemma");
            let def_chars_dir = home.join("characters");
            seed_valid_model_dir(&def_model_dir);
            seed_valid_uce_dir(&def_uce_dir);
            std::fs::create_dir_all(&def_chars_dir).unwrap();

            assert_eq!(
                resolve_default_model(),
                Some(def_model_dir.join(MODEL_WEIGHT_FILENAME))
            );
            assert_eq!(resolve_default_uce_dir(), Some(def_uce_dir.clone()));
            assert_eq!(
                crate::synth::uce::resolve_labels_csv(),
                Some(def_uce_dir.join("labels.csv"))
            );
            assert_eq!(resolve_default_characters_dir(), Some(def_chars_dir));

            // Now save explicit custom paths into config.json -> config beats default.
            let custom_model_dir = root.join("custom_model");
            let custom_uce_dir = root.join("custom_uce");
            let custom_chars_dir = root.join("custom_chars");
            seed_valid_model_dir(&custom_model_dir);
            seed_valid_uce_dir(&custom_uce_dir);
            std::fs::create_dir_all(&custom_chars_dir).unwrap();

            let cfg = InitConfig {
                model: Some(custom_model_dir.join(MODEL_WEIGHT_FILENAME)),
                uce_dir: Some(custom_uce_dir.clone()),
                characters_dir: Some(custom_chars_dir.clone()),
            };
            save_config(&cfg).unwrap();
            assert!(!home.join("config.json.tmp").exists(), "temp file must be renamed away");
            assert_eq!(load_config(), cfg);
            assert_eq!(
                resolve_default_model(),
                Some(custom_model_dir.join(MODEL_WEIGHT_FILENAME))
            );
            assert_eq!(resolve_default_uce_dir(), Some(custom_uce_dir.clone()));
            assert_eq!(
                crate::synth::uce::resolve_labels_csv(),
                Some(custom_uce_dir.join("labels.csv"))
            );
            assert_eq!(resolve_default_characters_dir(), Some(custom_chars_dir));
        } else {
            // Phase 2: INKPOT_UCE_DIR overrides config.uce_dir and default!
            let env_uce = root.join("env_uce");
            assert_eq!(resolve_default_uce_dir(), Some(env_uce.clone()));
            assert_eq!(
                crate::synth::uce::resolve_labels_csv(),
                Some(env_uce.join("labels.csv"))
            );
        }
    }

    #[test]
    fn init_existing_paths_skips_downloads_and_is_idempotent() {
        let test_path = "init::tests::init_existing_paths_skips_downloads_and_is_idempotent";
        if std::env::var_os(SUBPROC_ENV).is_none() {
            let tmp = unique_tmp_dir("existing-idempotent");
            let home = tmp.join("home");
            let model_dir = tmp.join("existing_model");
            let uce_dir = tmp.join("existing_uce");
            let chars_dir = tmp.join("custom_chars");
            seed_valid_model_dir(&model_dir);
            seed_valid_uce_dir(&uce_dir);

            // Start a mock HF server to assert ZERO HTTP requests occur.
            let srv = MockHfServer::start(BTreeMap::new(), BTreeMap::new());
            let out = run_subproc_test(
                test_path,
                &[
                    ("INKPOT_HOME", home.to_str().unwrap()),
                    ("INKPOT_HF_BASE_URL", &srv.base_url()),
                    ("INKPOT_TEST_MODEL", model_dir.to_str().unwrap()),
                    ("INKPOT_TEST_UCE", uce_dir.to_str().unwrap()),
                    ("INKPOT_TEST_CHARS", chars_dir.to_str().unwrap()),
                ],
                &["INKPOT_UCE_DIR"],
            );
            let reqs = srv.stop();
            assert!(
                out.status.success(),
                "subprocess failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                reqs.is_empty(),
                "expected zero HTTP calls for existing paths, got: {reqs:?}"
            );
            let _ = std::fs::remove_dir_all(&tmp);
            return;
        }

        let model_dir = PathBuf::from(std::env::var("INKPOT_TEST_MODEL").unwrap());
        let uce_dir = PathBuf::from(std::env::var("INKPOT_TEST_UCE").unwrap());
        let chars_dir = PathBuf::from(std::env::var("INKPOT_TEST_CHARS").unwrap());
        let to_args = |xs: &[&str]| -> Vec<String> { xs.iter().map(|s| s.to_string()).collect() };

        // 1. Run with --no-starters first (passing the .safetensors file directly).
        let model_file = model_dir.join(MODEL_WEIGHT_FILENAME);
        assert!(
            cli(&to_args(&[
                "--model",
                model_file.to_str().unwrap(),
                "--uce-dir",
                uce_dir.to_str().unwrap(),
                "--characters",
                chars_dir.to_str().unwrap(),
                "--no-pack",
                "--no-starters",
                "--yes",
            ]))
            .unwrap()
        );
        let cfg = load_config();
        assert_eq!(cfg.model, Some(std::fs::canonicalize(&model_file).unwrap()));
        assert_eq!(cfg.uce_dir, Some(std::fs::canonicalize(&uce_dir).unwrap()));
        assert_eq!(
            cfg.characters_dir,
            Some(std::fs::canonicalize(&chars_dir).unwrap())
        );
        assert!(
            !chars_dir.join("noir_detective/character.json").exists(),
            "--no-starters must skip starter synthesis"
        );
        // Basis bank should have been installed in $INKPOT_HOME if repo artifacts exist.
        let home = inkpot_home().unwrap();
        assert!(home.join(BASIS_FILENAME).is_file());

        // 2. Run again with --model <dir> and starters enabled -> synthesizes all 4 starters.
        assert!(
            cli(&to_args(&[
                "--model",
                model_dir.to_str().unwrap(),
                "--uce-dir",
                uce_dir.to_str().unwrap(),
                "--no-pack",
                "--yes",
            ]))
            .unwrap()
        );
        for id in STARTER_CHARACTERS {
            assert!(
                chars_dir.join(id).join("character.json").is_file(),
                "expected starter {id} to be synthesized"
            );
        }

        // 3. Edit one starter's character.json and re-run bare `inkpot init --yes --no-pack` ->
        //    existing character must remain untouched and config stays intact!
        let edited_path = chars_dir.join("noir_detective/character.json");
        let sentinel = r#"{"id":"noir_detective","name":"User Edited Sentinel"}"#;
        std::fs::write(&edited_path, sentinel).unwrap();

        assert!(cli(&to_args(&["--yes", "--no-pack"])).unwrap());
        assert_eq!(
            std::fs::read_to_string(&edited_path).unwrap(),
            sentinel,
            "re-running init must never overwrite existing character edits"
        );
    }

    #[test]
    fn init_downloads_from_mock_hf_and_resumes_part_files() {
        let test_path = "init::tests::init_downloads_from_mock_hf_and_resumes_part_files";
        if std::env::var_os(SUBPROC_ENV).is_none() {
            let tmp = unique_tmp_dir("mock-hf");
            let home = tmp.join("home");

            let model_weights: Vec<u8> = (0..4096u32).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
            let model_cfg = b"{\"model_type\":\"inkling2\",\"mock\":true}".to_vec();
            let model_tok = b"{\"version\":\"1.0\",\"vocab\":{}}".to_vec();
            let model_tpl = b"{% for m in messages %}{{ m.content }}{% endfor %}".to_vec();
            let model_gen = b"{\"max_new_tokens\":512}".to_vec();

            let uce_cfg = b"{\"num_features\":62311}".to_vec();
            let uce_enc: Vec<u8> = (0..1024u32).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
            let uce_labels = b"concept_id,label\n58347,Crisp technical prose\n".to_vec();
            let uce_emb_cfg = b"{\"hidden_size\":768}".to_vec();
            let uce_emb_wt: Vec<u8> = (0..2048u32).map(|i| ((i * 13 + 5) & 0xff) as u8).collect();
            let uce_emb_tok = b"{\"model\":{\"vocab\":{},\"merges\":[]}}".to_vec();

            let model_tree = serde_json::json!([
                {"type": "file", "path": "config.json", "size": model_cfg.len()},
                {"type": "file", "path": "chat_template.jinja", "size": model_tpl.len()},
                {"type": "file", "path": "tokenizer.json", "size": model_tok.len()},
                {"type": "file", "path": "generation_config.json", "size": model_gen.len()},
                {"type": "file", "path": "model-00001-of-00001.safetensors", "size": model_weights.len(), "lfs": {"oid": "deadbeef", "size": model_weights.len()}},
                {"type": "file", "path": "README.md", "size": 9999}
            ])
            .to_string();

            let uce_tree = serde_json::json!([
                {"type": "file", "path": "config.json", "size": uce_cfg.len()},
                {"type": "file", "path": "encoder.safetensors", "size": uce_enc.len(), "lfs": {"oid": "cafebabe", "size": uce_enc.len()}},
                {"type": "file", "path": "labels.csv", "size": uce_labels.len()},
                {"type": "directory", "path": "gemma_embedder"},
                {"type": "file", "path": "gemma_embedder/config.json", "size": uce_emb_cfg.len()},
                {"type": "file", "path": "gemma_embedder/model.safetensors", "size": uce_emb_wt.len()},
                {"type": "file", "path": "gemma_embedder/tokenizer.json", "size": uce_emb_tok.len()}
            ])
            .to_string();

            let mut trees = BTreeMap::new();
            trees.insert(format!("/api/models/{MODEL_REPO}/tree/main"), model_tree);
            trees.insert(format!("/api/models/{UCE_REPO}/tree/main"), uce_tree);

            let mut files = BTreeMap::new();
            files.insert(format!("/{MODEL_REPO}/resolve/main/config.json"), model_cfg.clone());
            files.insert(format!("/{MODEL_REPO}/resolve/main/chat_template.jinja"), model_tpl.clone());
            files.insert(format!("/{MODEL_REPO}/resolve/main/tokenizer.json"), model_tok.clone());
            files.insert(format!("/{MODEL_REPO}/resolve/main/generation_config.json"), model_gen.clone());
            files.insert(
                format!("/{MODEL_REPO}/resolve/main/model-00001-of-00001.safetensors"),
                model_weights.clone(),
            );
            files.insert(format!("/{UCE_REPO}/resolve/main/config.json"), uce_cfg.clone());
            files.insert(format!("/{UCE_REPO}/resolve/main/encoder.safetensors"), uce_enc.clone());
            files.insert(format!("/{UCE_REPO}/resolve/main/labels.csv"), uce_labels.clone());
            files.insert(format!("/{UCE_REPO}/resolve/main/gemma_embedder/config.json"), uce_emb_cfg.clone());
            files.insert(format!("/{UCE_REPO}/resolve/main/gemma_embedder/model.safetensors"), uce_emb_wt.clone());
            files.insert(format!("/{UCE_REPO}/resolve/main/gemma_embedder/tokenizer.json"), uce_emb_tok.clone());

            // Pre-seed one already-complete file (`config.json`) and one partial `.part` file
            // (`model-00001-of-00001.safetensors.part` with first 1000 bytes).
            let model_dest = home.join("models/Inkling-2-Mini");
            std::fs::create_dir_all(&model_dest).unwrap();
            std::fs::write(model_dest.join("config.json"), &model_cfg).unwrap();
            std::fs::write(
                model_dest.join("model-00001-of-00001.safetensors.part"),
                &model_weights[..1000],
            )
            .unwrap();

            let srv = MockHfServer::start(trees, files);
            let out = run_subproc_test(
                test_path,
                &[
                    ("INKPOT_HOME", home.to_str().unwrap()),
                    ("INKPOT_HF_BASE_URL", &srv.base_url()),
                    ("HF_TOKEN", "hf_test_secret_token"),
                ],
                &["INKPOT_UCE_DIR"],
            );
            let reqs = srv.stop();
            assert!(
                out.status.success(),
                "mock HF init failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );

            // Verify exact bytes landed for every curated file, and non-curated README.md was NOT downloaded.
            assert_eq!(std::fs::read(model_dest.join("config.json")).unwrap(), model_cfg);
            assert_eq!(std::fs::read(model_dest.join("chat_template.jinja")).unwrap(), model_tpl);
            assert_eq!(std::fs::read(model_dest.join("tokenizer.json")).unwrap(), model_tok);
            assert_eq!(std::fs::read(model_dest.join("generation_config.json")).unwrap(), model_gen);
            assert_eq!(
                std::fs::read(model_dest.join("model-00001-of-00001.safetensors")).unwrap(),
                model_weights
            );
            assert!(!model_dest.join("model-00001-of-00001.safetensors.part").exists());
            assert!(!model_dest.join("README.md").exists(), "non-curated file must not be downloaded");

            let uce_dest = home.join("uce-gemma");
            assert_eq!(std::fs::read(uce_dest.join("config.json")).unwrap(), uce_cfg);
            assert_eq!(std::fs::read(uce_dest.join("encoder.safetensors")).unwrap(), uce_enc);
            assert_eq!(std::fs::read(uce_dest.join("labels.csv")).unwrap(), uce_labels);
            assert_eq!(std::fs::read(uce_dest.join("gemma_embedder/config.json")).unwrap(), uce_emb_cfg);
            assert_eq!(std::fs::read(uce_dest.join("gemma_embedder/model.safetensors")).unwrap(), uce_emb_wt);
            assert_eq!(std::fs::read(uce_dest.join("gemma_embedder/tokenizer.json")).unwrap(), uce_emb_tok);

            // Verify already-complete config.json was skipped (never requested via HTTP).
            let cfg_path = format!("/{MODEL_REPO}/resolve/main/config.json");
            assert!(
                !reqs.iter().any(|r| r.path == cfg_path),
                "already-complete config.json should not be re-downloaded: {reqs:?}"
            );

            // Verify model weights used HTTP Range resume starting at byte 1000!
            let wt_path = format!("/{MODEL_REPO}/resolve/main/model-00001-of-00001.safetensors");
            let wt_req = reqs
                .iter()
                .find(|r| r.path == wt_path)
                .expect("expected download request for model weights");
            assert_eq!(
                wt_req.range.as_deref(),
                Some("bytes=1000-"),
                "expected Range resume from pre-seeded 1000-byte .part file"
            );

            // Verify optional HF_TOKEN was passed via Authorization header and NOT leaked to stdout/stderr.
            assert!(
                reqs.iter().all(|r| r.auth.as_deref() == Some("Bearer hf_test_secret_token")),
                "expected Bearer token on all HF requests: {reqs:?}"
            );
            assert!(!String::from_utf8_lossy(&out.stdout).contains("hf_test_secret_token"));
            assert!(!String::from_utf8_lossy(&out.stderr).contains("hf_test_secret_token"));

            // Verify config.json was persisted with canonicalized paths.
            let cfg: InitConfig =
                serde_json::from_slice(&std::fs::read(home.join("config.json")).unwrap()).unwrap();
            assert_eq!(
                cfg.model,
                Some(std::fs::canonicalize(model_dest.join(MODEL_WEIGHT_FILENAME)).unwrap())
            );
            assert_eq!(cfg.uce_dir, Some(std::fs::canonicalize(&uce_dest).unwrap()));
            assert_eq!(
                cfg.characters_dir,
                Some(std::fs::canonicalize(home.join("characters")).unwrap())
            );

            let _ = std::fs::remove_dir_all(&tmp);
            return;
        }

        let args: Vec<String> = ["--yes", "--no-pack", "--no-starters"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(cli(&args).unwrap());
    }

    #[test]
    fn init_rejects_invalid_existing_paths_and_traversal() {
        let test_path = "init::tests::init_rejects_invalid_existing_paths_and_traversal";
        if std::env::var_os(SUBPROC_ENV).is_none() {
            let tmp = unique_tmp_dir("invalid-traversal");
            let home = tmp.join("home");

            // 1. Validate local path errors directly.
            let missing_dir = tmp.join("does_not_exist");
            assert!(validate_existing_model_path(&missing_dir).is_err());
            assert!(validate_existing_uce_dir(&missing_dir).is_err());

            // Incomplete model dir (missing chat_template.jinja & tokenizer.json).
            let partial_model = tmp.join("partial_model");
            std::fs::create_dir_all(&partial_model).unwrap();
            std::fs::write(partial_model.join(MODEL_WEIGHT_FILENAME), b"w").unwrap();
            std::fs::write(partial_model.join("config.json"), b"{}").unwrap();
            let err_m = validate_existing_model_path(&partial_model).unwrap_err();
            assert!(err_m.contains("chat_template.jinja"), "{err_m}");
            assert!(err_m.contains("tokenizer.json"), "{err_m}");

            // Non-safetensors file passed to --model.
            let err_ext = validate_existing_model_path(&partial_model.join("config.json")).unwrap_err();
            assert!(err_ext.contains(".safetensors"), "{err_ext}");

            // Incomplete uce-gemma dir (missing gemma_embedder/model.safetensors).
            let partial_uce = tmp.join("partial_uce");
            std::fs::create_dir_all(partial_uce.join("gemma_embedder")).unwrap();
            std::fs::write(partial_uce.join("config.json"), b"{}").unwrap();
            std::fs::write(partial_uce.join("encoder.safetensors"), b"e").unwrap();
            std::fs::write(partial_uce.join("labels.csv"), b"c,l\n").unwrap();
            let err_u = validate_existing_uce_dir(&partial_uce).unwrap_err();
            assert!(err_u.contains("gemma_embedder/model.safetensors"), "{err_u}");

            // Path traversal helper checks.
            for bad in ["../escape", "a/../../b", "/etc/passwd", "a\\b", "", "./foo"] {
                assert!(validate_safe_rel_path(bad).is_err(), "must reject {bad:?}");
            }
            assert!(validate_safe_rel_path("gemma_embedder/config.json").is_ok());

            // 2. Mock HF server returning a malicious `../escape` path in tree JSON -> must reject!
            let evil_tree = serde_json::json!([
                {"type": "file", "path": "../escape", "size": 5},
                {"type": "file", "path": "config.json", "size": 2}
            ])
            .to_string();
            let mut trees = BTreeMap::new();
            trees.insert(format!("/api/models/{MODEL_REPO}/tree/main"), evil_tree);
            let srv = MockHfServer::start(trees, BTreeMap::new());

            let out = run_subproc_test(
                test_path,
                &[
                    ("INKPOT_HOME", home.to_str().unwrap()),
                    ("INKPOT_HF_BASE_URL", &srv.base_url()),
                ],
                &["INKPOT_UCE_DIR"],
            );
            let _reqs = srv.stop();
            assert!(
                out.status.success(),
                "traversal subprocess check failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(!home.join("models/escape").exists());
            assert!(!home.join("escape").exists());

            let _ = std::fs::remove_dir_all(&tmp);
            return;
        }

        let args: Vec<String> = ["--yes", "--no-pack", "--no-starters"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let err = cli(&args).unwrap_err();
        assert!(
            err.contains("unsafe remote file path") || err.contains("traversal"),
            "expected traversal error, got: {err}"
        );
    }

    #[test]
    fn studio_and_serve_auto_discover_model_from_init_config() {
        let test_path = "init::tests::studio_and_serve_auto_discover_model_from_init_config";
        if std::env::var_os(SUBPROC_ENV).is_none() {
            let tmp = unique_tmp_dir("auto-discover");
            let home = tmp.join("home");
            let out = run_subproc_test(
                test_path,
                &[
                    ("INKPOT_HOME", home.to_str().unwrap()),
                    ("INKPOT_TEST_ROOT", tmp.to_str().unwrap()),
                ],
                &["INKPOT_UCE_DIR"],
            );
            assert!(
                out.status.success(),
                "auto-discover subprocess failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let _ = std::fs::remove_dir_all(&tmp);
            return;
        }

        let root = PathBuf::from(std::env::var("INKPOT_TEST_ROOT").unwrap());
        let to_args = |xs: &[&str]| -> Vec<String> { xs.iter().map(|s| s.to_string()).collect() };

        // 1. Before init config exists: studio::parse_args(&[]) yields model=None, characters="./characters",
        //    and studio::run returns the crisp `inkpot init` error!
        let bare_before = crate::studio::parse_args(&[]).unwrap();
        assert_eq!(bare_before.model, None);
        assert_eq!(bare_before.characters, PathBuf::from("characters"));
        let run_err = crate::studio::run(&bare_before).unwrap_err();
        assert_eq!(
            run_err,
            "no model configured — run `inkpot init` (or pass <model.safetensors> / --server <url>)"
        );

        #[cfg(not(target_os = "macos"))]
        {
            let serve_err = crate::serve::refserver::parse_args(&to_args(&["--backend", "ref"]))
                .unwrap_err();
            assert!(serve_err.contains("inkpot init"), "{serve_err}");
            assert!(serve_err.contains("one safetensors file"), "{serve_err}");
        }

        // 2. Write InitConfig pointing at synthetic model & characters dir.
        let model_dir = root.join("cfg_model");
        let chars_dir = root.join("cfg_chars");
        seed_valid_model_dir(&model_dir);
        std::fs::create_dir_all(&chars_dir).unwrap();
        let cfg_model = model_dir.join(MODEL_WEIGHT_FILENAME);

        save_config(&InitConfig {
            model: Some(cfg_model.clone()),
            uce_dir: None,
            characters_dir: Some(chars_dir.clone()),
        })
        .unwrap();

        // 3. Bare `inkpot studio` picks up both model & characters_dir from config!
        let studio_auto = crate::studio::parse_args(&[]).unwrap();
        assert_eq!(studio_auto.model, Some(cfg_model.clone()));
        assert_eq!(studio_auto.characters, chars_dir);

        // 4. Explicit positional model & --characters override config.
        let explicit_model = root.join("other/explicit.safetensors");
        let explicit_chars = root.join("other_chars");
        let studio_explicit = crate::studio::parse_args(&to_args(&[
            explicit_model.to_str().unwrap(),
            "--characters",
            explicit_chars.to_str().unwrap(),
        ]))
        .unwrap();
        assert_eq!(studio_explicit.model, Some(explicit_model.clone()));
        assert_eq!(studio_explicit.characters, explicit_chars);

        // Passing --server keeps model = None (does not auto-launch embedded server).
        let studio_remote =
            crate::studio::parse_args(&to_args(&["--server", "http://127.0.0.1:18431"])).unwrap();
        assert_eq!(studio_remote.model, None);

        // 5. `inkpot serve --backend ref` omits positional arg -> picks up config model & characters!
        #[cfg(not(target_os = "macos"))]
        {
            let serve_auto =
                crate::serve::refserver::parse_args(&to_args(&["--backend", "ref"])).unwrap();
            assert_eq!(serve_auto.model, cfg_model);
            assert_eq!(serve_auto.ckpt, model_dir);
            assert_eq!(serve_auto.characters, Some(chars_dir.clone()));

            // Explicit positional arg & --characters override config.
            let serve_explicit = crate::serve::refserver::parse_args(&to_args(&[
                explicit_model.to_str().unwrap(),
                "--backend",
                "ref",
                "--characters",
                explicit_chars.to_str().unwrap(),
            ]))
            .unwrap();
            assert_eq!(serve_explicit.model, explicit_model);
            assert_eq!(serve_explicit.characters, Some(explicit_chars));
        }
    }
}
