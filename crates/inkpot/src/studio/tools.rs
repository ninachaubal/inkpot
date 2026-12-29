//! Toggleable local Sandbox & `pi`-style Coding Agent Tools for `inkpot studio`
//! (`[^L] Tools`, OFF by default in `Chat`, auto-running inside `--workspace` when enabled,
//! and available to Inkblot (`^W`) scoped to `--workspace`).
//!
//! File tools (`read`, `write`, `edit`, `ls`, `find`, `grep`) canonicalize paths and are jailed
//! inside `--workspace`. `bash` is unsandboxed and disabled by default unless `--allow-bash` is
//! passed; when enabled it runs with a scrubbed environment and process-group timeout cleanup.
//!
//! Includes:
//! - 3 safe local sandbox tools (`calculator`, `roll_dice`, `scratchpad_note`)
//! - 4 core `pi 4` coding tools (`read`, `write`, `edit`, `bash`)
//! - 3 read-only workspace helpers (`ls`, `find`, `grep`)
//! - Optional loading of custom OpenAI tool definitions from a JSON file.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

pub const MAX_TOOL_ROUNDS: usize = 8;

pub const PI4_TOOLS: [&str; 4] = ["read", "write", "edit", "bash"];
pub const READONLY_TOOLS: [&str; 4] = ["read", "ls", "find", "grep"];
pub const WORKSPACE_TOOLS: [&str; 7] = ["read", "write", "edit", "bash", "ls", "find", "grep"];
pub const AGENT_WORKSPACE_FILE_TOOLS: [&str; 6] = ["read", "write", "edit", "ls", "find", "grep"];

const READ_MAX_BYTES: usize = 16 * 1024;
const BASH_MAX_BYTES: usize = 8 * 1024;
const LS_MAX_ENTRIES: usize = 200;
const FIND_MAX_HITS: usize = 100;
const GREP_MAX_HITS: usize = 60;
const GREP_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct ToolEntry {
    pub name: String,
    pub description: String,
    pub enabled: bool,
    pub builtin: bool,
    pub schema: Value,
}

#[derive(Clone, Debug)]
pub struct ToolRegistry {
    pub workspace: PathBuf,
    pub allow_bash: bool,
    pub entries: Vec<ToolEntry>,
    pub scratchpad: BTreeMap<String, String>,
    pub rng_state: u64,
    pub custom_source: Option<String>,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolRegistry {
    pub fn new() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self::with_workspace(cwd)
    }

    pub fn with_workspace(workspace: PathBuf) -> Self {
        Self::with_workspace_and_bash(workspace, false)
    }

    pub fn with_workspace_and_bash(workspace: PathBuf, allow_bash: bool) -> Self {
        let canonical_ws = normalize_workspace_root(&workspace);
        let entries = vec![
            ToolEntry {
                name: "calculator".into(),
                description: "Safe arithmetic evaluator (+ - * / parens)".into(),
                enabled: false,
                builtin: true,
                schema: json!({
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "description": "Evaluate an arithmetic expression using +, -, *, /, parentheses, and decimal numbers.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "expr": {
                                    "type": "string",
                                    "description": "Arithmetic expression, e.g. '(12 + 8) * 3 / 4'"
                                }
                            },
                            "required": ["expr"]
                        }
                    }
                }),
            },
            ToolEntry {
                name: "roll_dice".into(),
                description: "Roll N dice with S sides (deterministic PRNG)".into(),
                enabled: false,
                builtin: true,
                schema: json!({
                    "type": "function",
                    "function": {
                        "name": "roll_dice",
                        "description": "Roll one or more dice with a specified number of sides.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "sides": {
                                    "type": "integer",
                                    "description": "Number of sides per die (2 to 1000)"
                                },
                                "count": {
                                    "type": "integer",
                                    "description": "Number of dice to roll (1 to 50, default 1)"
                                }
                            },
                            "required": ["sides"]
                        }
                    }
                }),
            },
            ToolEntry {
                name: "scratchpad_note".into(),
                description: "In-memory session scratchpad (read/write/list)".into(),
                enabled: false,
                builtin: true,
                schema: json!({
                    "type": "function",
                    "function": {
                        "name": "scratchpad_note",
                        "description": "Read, write, or list key-value notes in the in-memory session scratchpad.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "action": {
                                    "type": "string",
                                    "enum": ["read", "write", "list"],
                                    "description": "Operation to perform"
                                },
                                "key": {
                                    "type": "string",
                                    "description": "Note key name"
                                },
                                "value": {
                                    "type": "string",
                                    "description": "Note value (for action='write')"
                                }
                            },
                            "required": ["action"]
                        }
                    }
                }),
            },
            // Core 4 (`pi 4`) workspace coding tools
            ToolEntry {
                name: "read".into(),
                description: "Read line-numbered UTF-8 file inside workspace (<=16KB)".into(),
                enabled: false,
                builtin: true,
                schema: json!({
                    "type": "function",
                    "function": {
                        "name": "read",
                        "description": "Read a UTF-8 file inside --workspace with 1-based line numbers (truncated to 16 KB).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {
                                    "type": "string",
                                    "description": "Relative or workspace-scoped file path"
                                },
                                "offset": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "description": "1-based starting line number (default 1)"
                                },
                                "limit": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "description": "Maximum number of lines to return"
                                }
                            },
                            "required": ["path"]
                        }
                    }
                }),
            },
            ToolEntry {
                name: "write".into(),
                description: "Create or overwrite UTF-8 file inside workspace".into(),
                enabled: false,
                builtin: true,
                schema: json!({
                    "type": "function",
                    "function": {
                        "name": "write",
                        "description": "Write UTF-8 text to a file inside --workspace, creating parent directories as needed.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {
                                    "type": "string",
                                    "description": "File path inside --workspace"
                                },
                                "content": {
                                    "type": "string",
                                    "description": "Full UTF-8 file content to write"
                                }
                            },
                            "required": ["path", "content"]
                        }
                    }
                }),
            },
            ToolEntry {
                name: "edit".into(),
                description: "Exact unique-match text replacement inside workspace".into(),
                enabled: false,
                builtin: true,
                schema: json!({
                    "type": "function",
                    "function": {
                        "name": "edit",
                        "description": "Replace an exact unique occurrence of old_text with new_text in a file inside --workspace.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {
                                    "type": "string",
                                    "description": "File path inside --workspace"
                                },
                                "old_text": {
                                    "type": "string",
                                    "description": "Exact existing text to replace (must occur exactly once)"
                                },
                                "new_text": {
                                    "type": "string",
                                    "description": "Replacement text"
                                }
                            },
                            "required": ["path", "old_text", "new_text"]
                        }
                    }
                }),
            },
            ToolEntry {
                name: "bash".into(),
                description: "Run bash command in workspace dir (timeout<=30s, <=8KB)".into(),
                enabled: false,
                builtin: true,
                schema: json!({
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": "Run a shell command via `bash -c` inside --workspace (default timeout 15s, max 30s; combined output truncated to 8 KB).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "command": {
                                    "type": "string",
                                    "description": "Shell command to execute"
                                },
                                "timeout_secs": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "maximum": 30,
                                    "description": "Timeout in seconds (default 15, max 30)"
                                }
                            },
                            "required": ["command"]
                        }
                    }
                }),
            },
            // Read-only workspace helpers (`pi read-only`)
            ToolEntry {
                name: "ls".into(),
                description: "List sorted directory entries inside workspace (<=200)".into(),
                enabled: false,
                builtin: true,
                schema: json!({
                    "type": "function",
                    "function": {
                        "name": "ls",
                        "description": "List sorted entries of a directory inside --workspace (marks directories with '/', skips .git, max 200).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {
                                    "type": "string",
                                    "description": "Directory path inside --workspace (default '.')"
                                }
                            }
                        }
                    }
                }),
            },
            ToolEntry {
                name: "find".into(),
                description: "Recursive filename glob/substring search in workspace".into(),
                enabled: false,
                builtin: true,
                schema: json!({
                    "type": "function",
                    "function": {
                        "name": "find",
                        "description": "Recursively search filenames inside --workspace by glob (*, ?) or case-insensitive substring (skips .git, target, node_modules; max 100).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "pattern": {
                                    "type": "string",
                                    "description": "Glob pattern (e.g. '*.rs') or filename substring"
                                },
                                "path": {
                                    "type": "string",
                                    "description": "Starting directory inside --workspace (default '.')"
                                }
                            },
                            "required": ["pattern"]
                        }
                    }
                }),
            },
            ToolEntry {
                name: "grep".into(),
                description: "Recursive text search across UTF-8 files in workspace".into(),
                enabled: false,
                builtin: true,
                schema: json!({
                    "type": "function",
                    "function": {
                        "name": "grep",
                        "description": "Recursively search UTF-8 text files inside --workspace for a case-insensitive substring (skips .git, target, node_modules, binary files; max 60 lines).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "pattern": {
                                    "type": "string",
                                    "description": "Text pattern to search for (case-insensitive)"
                                },
                                "path": {
                                    "type": "string",
                                    "description": "Optional file or directory inside --workspace (default '.')"
                                }
                            },
                            "required": ["pattern"]
                        }
                    }
                }),
            },
        ];
        Self {
            workspace: canonical_ws,
            allow_bash,
            entries,
            scratchpad: BTreeMap::new(),
            rng_state: 0x9e37_79b9_7f4a_7c15,
            custom_source: None,
        }
    }

    pub fn set_allow_bash(&mut self, allow: bool) {
        self.allow_bash = allow;
        if !allow {
            for e in &mut self.entries {
                if e.name == "bash" {
                    e.enabled = false;
                }
            }
        }
    }

    pub fn is_workspace_tool(name: &str) -> bool {
        WORKSPACE_TOOLS.contains(&name)
    }

    pub fn is_workspace_file_tool(name: &str) -> bool {
        AGENT_WORKSPACE_FILE_TOOLS.contains(&name)
    }

    pub fn workspace_display(&self) -> String {
        self.workspace.display().to_string()
    }

    pub fn enabled_count(&self) -> usize {
        self.entries.iter().filter(|e| e.enabled).count()
    }

    pub fn toggle(&mut self, idx: usize) -> bool {
        if let Some(e) = self.entries.get_mut(idx) {
            if e.name == "bash" && !self.allow_bash {
                e.enabled = false;
                return false;
            }
            e.enabled = !e.enabled;
            return true;
        }
        false
    }

    pub fn set_enabled(&mut self, name: &str, enabled: bool) -> bool {
        if name == "bash" && enabled && !self.allow_bash {
            return false;
        }
        if let Some(e) = self.entries.iter_mut().find(|e| e.name == name) {
            e.enabled = enabled;
            true
        } else {
            false
        }
    }

    pub fn disable_all(&mut self) {
        for e in &mut self.entries {
            e.enabled = false;
        }
    }

    pub fn apply_preset_pi4(&mut self) {
        self.disable_all();
        for name in PI4_TOOLS {
            self.set_enabled(name, true);
        }
    }

    pub fn apply_preset_readonly(&mut self) {
        self.disable_all();
        for name in READONLY_TOOLS {
            self.set_enabled(name, true);
        }
    }

    /// Return OpenAI-format `"tools"` definitions for all currently enabled tools.
    pub fn active_tool_schemas(&self) -> Vec<Value> {
        self.entries
            .iter()
            .filter(|e| e.enabled && (self.allow_bash || e.name != "bash"))
            .map(|e| e.schema.clone())
            .collect()
    }

    /// Return OpenAI-format `"tools"` definitions for the 6 jailed workspace file tools
    /// (`read`, `write`, `edit`, `ls`, `find`, `grep`; NEVER `bash`), used by Inkblot (`^W`)
    /// ONLY when `--agent-workspace-tools` is explicitly enabled.
    pub fn workspace_tool_schemas(&self) -> Vec<Value> {
        self.entries
            .iter()
            .filter(|e| Self::is_workspace_file_tool(&e.name))
            .map(|e| e.schema.clone())
            .collect()
    }

    /// Load custom OpenAI tool definitions from a JSON file (either `[...]` or `{"tools": [...]}`).
    pub fn load_custom_tools_path(&mut self, path: &Path) -> Result<usize, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let count = self.load_custom_tools_str(&raw)?;
        self.custom_source = Some(path.display().to_string());
        Ok(count)
    }

    pub fn load_custom_tools_str(&mut self, raw: &str) -> Result<usize, String> {
        let val: Value =
            serde_json::from_str(raw).map_err(|e| format!("invalid tools JSON: {e}"))?;
        let arr = val
            .as_array()
            .or_else(|| val.get("tools").and_then(Value::as_array))
            .ok_or("tools JSON must be an array or an object with a \"tools\" array")?;
        let mut added = Vec::new();
        for (i, item) in arr.iter().enumerate() {
            let ty = item.get("type").and_then(Value::as_str);
            if ty != Some("function") {
                return Err(format!("tools[{i}].type must be \"function\""));
            }
            let func = item
                .get("function")
                .and_then(Value::as_object)
                .ok_or_else(|| format!("tools[{i}].function must be an object"))?;
            let name = func
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("tools[{i}].function.name is required"))?
                .to_string();
            let desc = func
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("Custom OpenAI tool (sandbox stub)")
                .to_string();
            added.push(ToolEntry {
                name,
                description: desc,
                enabled: true,
                builtin: false,
                schema: item.clone(),
            });
        }
        // Replace previous custom tools while preserving built-ins.
        self.entries.retain(|e| e.builtin);
        let n = added.len();
        self.entries.extend(added);
        Ok(n)
    }

    /// Execute a tool call locally in the sandbox / workspace jail, returning a compact JSON result.
    /// Enforces `entry.enabled` on every tool (not just `bash`): disabled or undeclared tools are refused.
    pub fn execute(&mut self, name: &str, arguments_json: &str) -> String {
        if name == "bash" && !self.allow_bash {
            return json!({
                "error": "bash tool is disabled by default (unsandboxed); restart studio with --allow-bash to enable it"
            })
            .to_string();
        }
        match self.entries.iter().find(|e| e.name == name) {
            Some(entry) if entry.enabled => {}
            _ => {
                return json!({
                    "error": format!("tool '{name}' is disabled")
                })
                .to_string();
            }
        }

        let args: Value = if arguments_json.trim().is_empty() {
            json!({})
        } else {
            match serde_json::from_str(arguments_json) {
                Ok(v) => v,
                Err(e) => {
                    return json!({"error": format!("invalid tool arguments JSON: {e}")})
                        .to_string();
                }
            }
        };

        match name {
            "calculator" => {
                let Some(expr) = args.get("expr").and_then(Value::as_str) else {
                    return json!({"error": "missing required string argument 'expr'"}).to_string();
                };
                match eval_arithmetic(expr) {
                    Ok(v) => {
                        let formatted = format_number(v);
                        json!({"expr": expr, "result": v, "formatted": formatted}).to_string()
                    }
                    Err(e) => json!({"expr": expr, "error": e}).to_string(),
                }
            }
            "roll_dice" => {
                let sides = args
                    .get("sides")
                    .and_then(Value::as_u64)
                    .unwrap_or(6)
                    .clamp(2, 1000);
                let count = args
                    .get("count")
                    .and_then(Value::as_u64)
                    .unwrap_or(1)
                    .clamp(1, 50);
                let mut rolls = Vec::with_capacity(count as usize);
                let mut total = 0u64;
                for _ in 0..count {
                    let r = (self.next_u64() % sides) + 1;
                    rolls.push(r);
                    total += r;
                }
                json!({"sides": sides, "count": count, "rolls": rolls, "total": total}).to_string()
            }
            "scratchpad_note" => {
                let action = args
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("list")
                    .to_ascii_lowercase();
                let key = args.get("key").and_then(Value::as_str).unwrap_or("").trim();
                match action.as_str() {
                    "write" => {
                        if key.is_empty() {
                            return json!({"error": "missing 'key' for write"}).to_string();
                        }
                        let val = args.get("value").and_then(Value::as_str).unwrap_or("");
                        self.scratchpad.insert(key.to_string(), val.to_string());
                        json!({"status": "ok", "action": "write", "key": key, "value": val})
                            .to_string()
                    }
                    "read" => {
                        if key.is_empty() {
                            return json!({"error": "missing 'key' for read"}).to_string();
                        }
                        match self.scratchpad.get(key) {
                            Some(v) => json!({"key": key, "value": v, "found": true}).to_string(),
                            None => json!({"key": key, "found": false}).to_string(),
                        }
                    }
                    "list" => json!({"notes": self.scratchpad}).to_string(),
                    other => json!({"error": format!("unknown action {other:?}; expected read, write, or list")}).to_string(),
                }
            }
            "read" => self.exec_read(&args),
            "write" => self.exec_write(&args),
            "edit" => self.exec_edit(&args),
            "bash" => self.exec_bash(&args),
            "ls" => self.exec_ls(&args),
            "find" => self.exec_find(&args),
            "grep" => self.exec_grep(&args),
            other => json!({
                "status": "sandbox_stub",
                "tool": other,
                "arguments": args,
                "note": "Custom tool executed in local studio sandbox"
            })
            .to_string(),
        }
    }

    /// Execute one of the 6 jailed workspace file tools (`read`, `write`, `edit`, `ls`, `find`,
    /// `grep`) on behalf of Inkblot (`^W`). Refuses ALL calls when `allow_workspace`
    /// is false, and NEVER executes `bash` or any other tool.
    pub fn execute_workspace_for_agent(
        &self,
        name: &str,
        arguments_json: &str,
        allow_workspace: bool,
    ) -> String {
        if !allow_workspace {
            return json!({
                "error": format!(
                    "workspace tool '{name}' is disabled for Inkblot (restart studio with --agent-workspace-tools to enable)"
                )
            })
            .to_string();
        }
        if !Self::is_workspace_file_tool(name) {
            return json!({
                "error": format!("tool '{name}' is not permitted for Inkblot workspace execution")
            })
            .to_string();
        }
        let args: Value = if arguments_json.trim().is_empty() {
            json!({})
        } else {
            match serde_json::from_str(arguments_json) {
                Ok(v) => v,
                Err(e) => {
                    return json!({"error": format!("invalid tool arguments JSON: {e}")})
                        .to_string();
                }
            }
        };
        match name {
            "read" => self.exec_read(&args),
            "write" => self.exec_write(&args),
            "edit" => self.exec_edit(&args),
            "ls" => self.exec_ls(&args),
            "find" => self.exec_find(&args),
            "grep" => self.exec_grep(&args),
            _ => json!({"error": format!("tool '{name}' is not permitted")}).to_string(),
        }
    }

    /// Format a compact human-readable `⚙` badge and error flag for a tool call + receipt.
    pub fn format_tool_badge(name: &str, args_json: &str, result_json: &str) -> (String, bool) {
        let args: Value = serde_json::from_str(args_json).unwrap_or_else(|_| json!({}));
        let res: Value = serde_json::from_str(result_json).unwrap_or_else(|_| json!({}));
        let has_err = res.get("error").is_some();

        match name {
            "read" => {
                let p = short_path(
                    res.get("path")
                        .or_else(|| args.get("path"))
                        .and_then(Value::as_str)
                        .unwrap_or("?"),
                );
                if has_err {
                    (format!("read({p} -> error)"), true)
                } else {
                    let n = res
                        .get("lines_returned")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    (
                        format!("read({p}, {n} line{})", if n == 1 { "" } else { "s" }),
                        false,
                    )
                }
            }
            "write" => {
                let p = short_path(
                    res.get("path")
                        .or_else(|| args.get("path"))
                        .and_then(Value::as_str)
                        .unwrap_or("?"),
                );
                if has_err {
                    (format!("write({p} -> error)"), true)
                } else {
                    let b = res.get("bytes").and_then(Value::as_u64).unwrap_or(0);
                    (format!("write({p}, {})", fmt_tool_bytes(b)), false)
                }
            }
            "edit" => {
                let p = short_path(
                    res.get("path")
                        .or_else(|| args.get("path"))
                        .and_then(Value::as_str)
                        .unwrap_or("?"),
                );
                if has_err {
                    (format!("edit({p} -> error)"), true)
                } else {
                    (format!("edit({p})"), false)
                }
            }
            "bash" => {
                let cmd = short_inline(
                    args.get("command").and_then(Value::as_str).unwrap_or(""),
                    24,
                );
                if has_err {
                    (format!("bash({cmd} -> error)"), true)
                } else if res.get("timed_out").and_then(Value::as_bool) == Some(true) {
                    (format!("bash({cmd} -> timeout)"), true)
                } else {
                    let code = res.get("exit_code").and_then(Value::as_i64).unwrap_or(-1);
                    (format!("bash({cmd} -> exit {code})"), code != 0)
                }
            }
            "ls" => {
                let p = short_path(
                    res.get("path")
                        .or_else(|| args.get("path"))
                        .and_then(Value::as_str)
                        .unwrap_or("."),
                );
                if has_err {
                    (format!("ls({p} -> error)"), true)
                } else {
                    let n = res.get("count").and_then(Value::as_u64).unwrap_or(0);
                    (format!("ls({p} -> {n})"), false)
                }
            }
            "find" => {
                let pat = short_inline(
                    args.get("pattern").and_then(Value::as_str).unwrap_or("*"),
                    18,
                );
                if has_err {
                    (format!("find({pat} -> error)"), true)
                } else {
                    let n = res.get("count").and_then(Value::as_u64).unwrap_or(0);
                    (format!("find({pat} -> {n} hit{})", if n == 1 { "" } else { "s" }), false)
                }
            }
            "grep" => {
                let pat = short_inline(
                    args.get("pattern").and_then(Value::as_str).unwrap_or(""),
                    18,
                );
                if has_err {
                    (format!("grep({pat} -> error)"), true)
                } else {
                    let n = res.get("count").and_then(Value::as_u64).unwrap_or(0);
                    (format!("grep({pat} -> {n} hit{})", if n == 1 { "" } else { "s" }), false)
                }
            }
            "calculator" => {
                let expr = short_inline(args.get("expr").and_then(Value::as_str).unwrap_or(""), 18);
                if has_err {
                    (format!("calculator({expr} -> error)"), true)
                } else {
                    let out = res.get("formatted").and_then(Value::as_str).unwrap_or("?");
                    (format!("calculator({expr} -> {out})"), false)
                }
            }
            "roll_dice" => {
                let count = res.get("count").and_then(Value::as_u64).unwrap_or(1);
                let sides = res.get("sides").and_then(Value::as_u64).unwrap_or(6);
                let total = res.get("total").and_then(Value::as_u64).unwrap_or(0);
                (format!("roll_dice({count}d{sides} -> {total})"), has_err)
            }
            "scratchpad_note" => {
                let action = args.get("action").and_then(Value::as_str).unwrap_or("list");
                let key = args.get("key").and_then(Value::as_str).unwrap_or("");
                if key.is_empty() {
                    (format!("scratchpad_note({action})"), has_err)
                } else {
                    (format!("scratchpad_note({action} {key})"), has_err)
                }
            }
            other => {
                if has_err {
                    (format!("{other} (error)"), true)
                } else {
                    (format!("{other}()"), false)
                }
            }
        }
    }

    fn exec_read(&self, args: &Value) -> String {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return json!({"error": "missing required string argument 'path'"}).to_string();
        };
        let path = match resolve_workspace_path(&self.workspace, raw_path, false) {
            Ok(p) => p,
            Err(e) => return json!({"error": e}).to_string(),
        };
        if path.is_dir() {
            return json!({"error": format!("{} is a directory; use 'ls' instead", raw_path)})
                .to_string();
        }
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => return json!({"error": format!("read failed: {e}")}).to_string(),
        };
        let text = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => {
                return json!({"error": format!("{raw_path} is not valid UTF-8 text")}).to_string();
            }
        };
        let all_lines: Vec<&str> = text.lines().collect();
        let total_lines = all_lines.len();
        let offset = args
            .get("offset")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .max(1) as usize;
        let start_idx = offset.saturating_sub(1).min(total_lines);
        let limit = args
            .get("limit")
            .and_then(Value::as_u64)
            .map(|v| v.max(1) as usize);
        let end_idx = match limit {
            Some(lim) => start_idx.saturating_add(lim).min(total_lines),
            None => total_lines,
        };

        let mut out = String::new();
        let mut lines_returned = 0usize;
        let mut truncated = end_idx < total_lines;
        for (i, line) in all_lines[start_idx..end_idx].iter().enumerate() {
            let formatted = format!("{}: {}\n", start_idx + i + 1, line);
            if out.len() + formatted.len() > READ_MAX_BYTES {
                let rem = READ_MAX_BYTES.saturating_sub(out.len());
                if rem > 0 && out.is_empty() {
                    out.push_str(truncate_utf8_bytes(&formatted, rem));
                    lines_returned += 1;
                }
                truncated = true;
                break;
            }
            out.push_str(&formatted);
            lines_returned += 1;
        }
        let rel = display_rel_path(&self.workspace, &path);
        json!({
            "path": rel,
            "offset": offset,
            "lines_returned": lines_returned,
            "total_lines": total_lines,
            "truncated": truncated,
            "content": out,
        })
        .to_string()
    }

    fn exec_write(&self, args: &Value) -> String {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return json!({"error": "missing required string argument 'path'"}).to_string();
        };
        let Some(content) = args.get("content").and_then(Value::as_str) else {
            return json!({"error": "missing required string argument 'content'"}).to_string();
        };
        let path = match resolve_workspace_path(&self.workspace, raw_path, true) {
            Ok(p) => p,
            Err(e) => return json!({"error": e}).to_string(),
        };
        if path.is_dir() {
            return json!({"error": format!("{raw_path} is a directory")}).to_string();
        }
        if let Some(parent) = path.parent() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                return json!({"error": format!("failed to create parent directory: {e}")})
                    .to_string();
            }
        }
        if let Err(e) = std::fs::write(&path, content.as_bytes()) {
            return json!({"error": format!("write failed: {e}")}).to_string();
        }
        let rel = display_rel_path(&self.workspace, &path);
        let lines = content.lines().count();
        json!({
            "status": "ok",
            "path": rel,
            "bytes": content.len(),
            "lines": lines,
        })
        .to_string()
    }

    fn exec_edit(&self, args: &Value) -> String {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return json!({"error": "missing required string argument 'path'"}).to_string();
        };
        let Some(old_text) = args.get("old_text").and_then(Value::as_str) else {
            return json!({"error": "missing required string argument 'old_text'"}).to_string();
        };
        let Some(new_text) = args.get("new_text").and_then(Value::as_str) else {
            return json!({"error": "missing required string argument 'new_text'"}).to_string();
        };
        if old_text.is_empty() {
            return json!({"error": "'old_text' cannot be empty"}).to_string();
        }
        let path = match resolve_workspace_path(&self.workspace, raw_path, false) {
            Ok(p) => p,
            Err(e) => return json!({"error": e}).to_string(),
        };
        let text = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) => return json!({"error": format!("read failed: {e}")}).to_string(),
        };
        let rel = display_rel_path(&self.workspace, &path);
        let count = text.match_indices(old_text).count();
        if count == 0 {
            return json!({"error": format!("old_text not found in {rel}")}).to_string();
        }
        if count > 1 {
            return json!({
                "error": format!("old_text matched {count} times in {rel}; provide more surrounding context for a unique match")
            })
            .to_string();
        }
        let updated = text.replacen(old_text, new_text, 1);
        if let Err(e) = std::fs::write(&path, updated.as_bytes()) {
            return json!({"error": format!("write failed: {e}")}).to_string();
        }
        json!({
            "status": "ok",
            "path": rel,
            "bytes": updated.len(),
            "lines": updated.lines().count(),
        })
        .to_string()
    }

    fn exec_bash(&self, args: &Value) -> String {
        if !self.allow_bash {
            return json!({
                "error": "bash tool is disabled by default (unsandboxed); restart studio with --allow-bash to enable it"
            })
            .to_string();
        }
        let Some(command) = args.get("command").and_then(Value::as_str) else {
            return json!({"error": "missing required string argument 'command'"}).to_string();
        };
        if command.trim().is_empty() {
            return json!({"error": "'command' cannot be empty"}).to_string();
        }
        let timeout_secs = args
            .get("timeout_secs")
            .and_then(Value::as_u64)
            .unwrap_or(15)
            .clamp(1, 30);

        let path_env = std::env::var("PATH")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "/usr/local/bin:/usr/bin:/bin".to_string());
        let term_env = std::env::var("TERM")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "xterm-256color".to_string());
        let lang_env = std::env::var("LANG")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "C.UTF-8".to_string());

        let mut cmd = Command::new("bash");
        cmd.arg("-c")
            .arg(command)
            .current_dir(&self.workspace)
            .env_clear()
            .env("PATH", path_env)
            .env("HOME", &self.workspace)
            .env("TERM", term_env)
            .env("LANG", lang_env)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => return json!({"error": format!("failed to spawn bash: {e}")}).to_string(),
        };

        // Drain stdout & stderr concurrently on bounded reader threads into shared buffers so
        // >64KB output never deadlocks AND a `setsid` grandchild holding pipes open cannot hang join().
        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();
        let out_shared = Arc::new(Mutex::new((Vec::new(), false)));
        let err_shared = Arc::new(Mutex::new((Vec::new(), false)));
        let (out_tx, out_rx) = mpsc::channel::<()>();
        let (err_tx, err_rx) = mpsc::channel::<()>();
        {
            let buf = out_shared.clone();
            std::thread::spawn(move || {
                read_bounded_into(stdout_pipe, BASH_MAX_BYTES * 2, &buf);
                let _ = out_tx.send(());
            });
        }
        {
            let buf = err_shared.clone();
            std::thread::spawn(move || {
                read_bounded_into(stderr_pipe, BASH_MAX_BYTES * 2, &buf);
                let _ = err_tx.send(());
            });
        }

        #[cfg(unix)]
        let pgid = child.id() as libc::pid_t;

        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        let mut timed_out = false;
        let mut exit_code: i32 = -1;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    exit_code = status.code().unwrap_or(-1);
                    break;
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        timed_out = true;
                        #[cfg(unix)]
                        unsafe {
                            libc::kill(-pgid, libc::SIGKILL);
                        }
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }
                Err(_) => break,
            }
        }

        // Always kill any remaining background children in bash's process group (e.g. `cmd &`)
        // even on normal exit so they cannot hold stdout/stderr pipes open.
        #[cfg(unix)]
        unsafe {
            libc::kill(-pgid, libc::SIGKILL);
        }

        // Never block past the deadline waiting on stdout/stderr EOF (e.g. a `setsid` grandchild
        // that escaped the process group and inherited the pipe). Detach the reader thread instead.
        let pipe_wait_deadline = if timed_out {
            Instant::now() + Duration::from_millis(150)
        } else {
            (Instant::now() + Duration::from_millis(250)).min(deadline)
        };
        let out_eof = out_rx
            .recv_timeout(pipe_wait_deadline.saturating_duration_since(Instant::now()))
            .is_ok();
        let err_eof = err_rx
            .recv_timeout(pipe_wait_deadline.saturating_duration_since(Instant::now()))
            .is_ok();
        if !out_eof || !err_eof {
            timed_out = true;
        }

        let (out_bytes, out_capped) = out_shared
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let (err_bytes, err_capped) = err_shared
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let mut combined = String::from_utf8_lossy(&out_bytes).into_owned();
        if !err_bytes.is_empty() {
            if !combined.is_empty() && !combined.ends_with('\n') {
                combined.push('\n');
            }
            combined.push_str(&String::from_utf8_lossy(&err_bytes));
        }
        let truncated = out_capped || err_capped || combined.len() > BASH_MAX_BYTES;
        let output = if combined.len() > BASH_MAX_BYTES {
            truncate_utf8_bytes(&combined, BASH_MAX_BYTES).to_string()
        } else {
            combined
        };

        json!({
            "exit_code": exit_code,
            "output": output,
            "timed_out": timed_out,
            "truncated": truncated,
        })
        .to_string()
    }

    fn exec_ls(&self, args: &Value) -> String {
        let raw_path = args
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(".");
        let dir = match resolve_workspace_path(&self.workspace, raw_path, false) {
            Ok(p) => p,
            Err(e) => return json!({"error": e}).to_string(),
        };
        if !dir.is_dir() {
            return json!({"error": format!("{raw_path} is not a directory")}).to_string();
        }
        let rd = match std::fs::read_dir(&dir) {
            Ok(r) => r,
            Err(e) => return json!({"error": format!("ls failed: {e}")}).to_string(),
        };
        let mut entries = Vec::new();
        for entry in rd.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name == ".git" {
                continue;
            }
            let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
            if is_dir {
                entries.push(format!("{name}/"));
            } else {
                entries.push(name);
            }
        }
        entries.sort();
        let truncated = entries.len() > LS_MAX_ENTRIES;
        entries.truncate(LS_MAX_ENTRIES);
        let rel = display_rel_path(&self.workspace, &dir);
        json!({
            "path": rel,
            "entries": entries,
            "count": entries.len(),
            "truncated": truncated,
        })
        .to_string()
    }

    fn exec_find(&self, args: &Value) -> String {
        let Some(pattern) = args
            .get("pattern")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return json!({"error": "missing required non-empty string argument 'pattern'"})
                .to_string();
        };
        let raw_path = args
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(".");
        let start = match resolve_workspace_path(&self.workspace, raw_path, false) {
            Ok(p) => p,
            Err(e) => return json!({"error": e}).to_string(),
        };

        let canon_ws = normalize_workspace_root(&self.workspace);
        let pat_lower = pattern.to_ascii_lowercase();
        let has_glob = pat_lower.contains('*') || pat_lower.contains('?');
        let mut hits = Vec::new();
        let mut truncated = false;
        let mut stack = vec![start];

        while let Some(dir) = stack.pop() {
            if !dir.is_dir() {
                continue;
            }
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut children: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            children.sort();
            for child in children {
                let Some(name_os) = child.file_name() else {
                    continue;
                };
                let name = name_os.to_string_lossy();
                if matches!(name.as_ref(), ".git" | "target" | "node_modules") {
                    continue;
                }
                // Enforce workspace jail on symlinks during recursion.
                let Ok(canon_child) = std::fs::canonicalize(&child) else {
                    continue;
                };
                if !canon_child.starts_with(&canon_ws) {
                    continue;
                }
                let rel = display_rel_path(&canon_ws, &canon_child);
                let name_lower = name.to_ascii_lowercase();
                let rel_lower = rel.to_ascii_lowercase();
                let matched = if has_glob {
                    glob_match(&pat_lower, &name_lower) || glob_match(&pat_lower, &rel_lower)
                } else {
                    name_lower.contains(&pat_lower) || rel_lower.contains(&pat_lower)
                };
                if matched {
                    if hits.len() >= FIND_MAX_HITS {
                        truncated = true;
                        break;
                    }
                    let shown = if canon_child.is_dir() {
                        format!("{rel}/")
                    } else {
                        rel
                    };
                    hits.push(shown);
                }
                if canon_child.is_dir() && !child.is_symlink() {
                    stack.push(canon_child);
                }
            }
            if truncated {
                break;
            }
        }
        hits.sort();
        json!({
            "pattern": pattern,
            "matches": hits,
            "count": hits.len(),
            "truncated": truncated,
        })
        .to_string()
    }

    fn exec_grep(&self, args: &Value) -> String {
        let Some(pattern) = args
            .get("pattern")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            return json!({"error": "missing required non-empty string argument 'pattern'"})
                .to_string();
        };
        let raw_path = args
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(".");
        let start = match resolve_workspace_path(&self.workspace, raw_path, false) {
            Ok(p) => p,
            Err(e) => return json!({"error": e}).to_string(),
        };

        let canon_ws = normalize_workspace_root(&self.workspace);
        let pat_lower = pattern.to_ascii_lowercase();
        let mut hits: Vec<String> = Vec::new();
        let mut truncated = false;
        let mut files: Vec<PathBuf> = Vec::new();

        if start.is_file() {
            files.push(start);
        } else {
            let mut stack = vec![start];
            while let Some(dir) = stack.pop() {
                let Ok(rd) = std::fs::read_dir(&dir) else {
                    continue;
                };
                let mut children: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
                children.sort();
                for child in children {
                    let Some(name_os) = child.file_name() else {
                        continue;
                    };
                    let name = name_os.to_string_lossy();
                    if matches!(name.as_ref(), ".git" | "target" | "node_modules") {
                        continue;
                    }
                    let Ok(canon_child) = std::fs::canonicalize(&child) else {
                        continue;
                    };
                    if !canon_child.starts_with(&canon_ws) {
                        continue;
                    }
                    if canon_child.is_dir() && !child.is_symlink() {
                        stack.push(canon_child);
                    } else if canon_child.is_file() {
                        files.push(canon_child);
                    }
                }
            }
            files.sort();
        }

        'outer: for file in files {
            let Ok(meta) = std::fs::metadata(&file) else {
                continue;
            };
            if meta.len() > GREP_MAX_FILE_BYTES {
                continue;
            }
            let Ok(bytes) = std::fs::read(&file) else {
                continue;
            };
            if bytes.contains(&0) {
                continue; // skip binary files
            }
            let Ok(text) = std::str::from_utf8(&bytes) else {
                continue;
            };
            let rel = display_rel_path(&canon_ws, &file);
            for (idx, line) in text.lines().enumerate() {
                if line.to_ascii_lowercase().contains(&pat_lower) {
                    if hits.len() >= GREP_MAX_HITS {
                        truncated = true;
                        break 'outer;
                    }
                    let clipped = short_inline(line.trim(), 200);
                    hits.push(format!("{rel}:{}: {clipped}", idx + 1));
                }
            }
        }

        json!({
            "pattern": pattern,
            "matches": hits,
            "count": hits.len(),
            "truncated": truncated,
        })
        .to_string()
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = if x == 0 { 0x9e37_79b9_7f4a_7c15 } else { x };
        self.rng_state
    }
}

/// Normalize a workspace root path: canonicalize if it exists, otherwise resolve against CWD.
pub fn normalize_workspace_root(workspace: &Path) -> PathBuf {
    if let Ok(c) = std::fs::canonicalize(workspace) {
        return c;
    }
    if workspace.is_absolute() {
        lexical_clean(workspace)
    } else {
        let base = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let abs = base.join(workspace);
        std::fs::canonicalize(&abs).unwrap_or_else(|_| lexical_clean(&abs))
    }
}

fn lexical_clean(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Strict workspace path jail: resolves `raw` relative to `workspace`, canonicalizes existing
/// targets (or the deepest existing ancestor for new files when `allow_nonexistent == true`),
/// and rejects any path escaping `workspace` (including `..` traversal and symlinks pointing
/// outside `workspace`).
pub fn resolve_workspace_path(
    workspace: &Path,
    raw: &str,
    allow_nonexistent: bool,
) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("path cannot be empty".into());
    }
    if trimmed.contains('\0') {
        return Err("path cannot contain NUL bytes".into());
    }
    let canon_ws = normalize_workspace_root(workspace);
    let raw_p = Path::new(trimmed);
    let candidate = if raw_p.is_absolute() {
        raw_p.to_path_buf()
    } else {
        canon_ws.join(raw_p)
    };

    // Check if the path exists (or is a symlink, including a dangling symlink).
    if std::fs::symlink_metadata(&candidate).is_ok() {
        let canon = std::fs::canonicalize(&candidate)
            .map_err(|e| format!("cannot resolve path {trimmed:?}: {e}"))?;
        if !canon.starts_with(&canon_ws) {
            return Err(format!(
                "path {trimmed:?} escapes workspace {}",
                canon_ws.display()
            ));
        }
        return Ok(canon);
    }

    if !allow_nonexistent {
        // Still report an escape error cleanly if it clearly targets outside the workspace.
        let cleaned = lexical_clean(&candidate);
        if !cleaned.starts_with(&canon_ws) {
            return Err(format!(
                "path {trimmed:?} escapes workspace {}",
                canon_ws.display()
            ));
        }
        return Err(format!("path not found: {trimmed}"));
    }

    // For new files (`write`): walk up to the deepest existing ancestor, verify no `..` in the
    // non-existent tail, and verify the canonicalized ancestor stays inside `canon_ws`.
    let mut tail_parts: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = candidate.as_path();
    while std::fs::symlink_metadata(cur).is_err() {
        let Some(parent) = cur.parent() else {
            return Err(format!(
                "path {trimmed:?} has no existing ancestor inside workspace"
            ));
        };
        let Some(last) = cur.components().next_back() else {
            return Err(format!("invalid path {trimmed:?}"));
        };
        match last {
            Component::Normal(s) => tail_parts.push(s.to_os_string()),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "path {trimmed:?} contains disallowed component escaping workspace"
                ));
            }
        }
        cur = parent;
    }

    let canon_anc = std::fs::canonicalize(cur)
        .map_err(|e| format!("cannot resolve ancestor for {trimmed:?}: {e}"))?;
    if !canon_anc.starts_with(&canon_ws) {
        return Err(format!(
            "path {trimmed:?} escapes workspace {}",
            canon_ws.display()
        ));
    }

    let mut final_path = canon_anc;
    for part in tail_parts.into_iter().rev() {
        final_path.push(part);
    }
    if !final_path.starts_with(&canon_ws) {
        return Err(format!(
            "path {trimmed:?} escapes workspace {}",
            canon_ws.display()
        ));
    }
    Ok(final_path)
}

fn display_rel_path(workspace: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(workspace).unwrap_or(path);
    let s = rel.display().to_string();
    if s.is_empty() { ".".into() } else { s }
}

fn read_bounded_into<R: Read>(
    pipe: Option<R>,
    max_bytes: usize,
    dest: &Mutex<(Vec<u8>, bool)>,
) {
    let Some(mut r) = pipe else {
        return;
    };
    let mut chunk = [0u8; 2048];
    loop {
        match r.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if let Ok(mut guard) = dest.lock() {
                    let (ref mut buf, ref mut capped) = *guard;
                    if buf.len() < max_bytes {
                        let take = n.min(max_bytes - buf.len());
                        buf.extend_from_slice(&chunk[..take]);
                        if take < n {
                            *capped = true;
                        }
                    } else {
                        *capped = true;
                    }
                }
            }
            Err(_) => break,
        }
    }
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn short_path(p: &str) -> String {
    let count = p.chars().count();
    if count <= 24 {
        p.to_string()
    } else {
        let tail: String = p.chars().skip(count.saturating_sub(23)).collect();
        format!("…{tail}")
    }
}

fn short_inline(s: &str, max_chars: usize) -> String {
    let flat = s.replace('\n', " ").replace('\r', "");
    let trimmed = flat.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn fmt_tool_bytes(b: u64) -> String {
    if b >= 1024 {
        format!("{:.1} KB", b as f64 / 1024.0)
    } else {
        format!("{b} B")
    }
}

fn format_number(v: f64) -> String {
    if v.fract().abs() < 1e-12 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.8}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Safe pure-Rust arithmetic expression evaluator supporting `+`, `-`, `*`, `/`, unary `+`/`-`,
/// parentheses `( )`, and decimal literals.
pub fn eval_arithmetic(expr: &str) -> Result<f64, String> {
    let mut p = ArithParser {
        bytes: expr.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_expr()?;
    p.skip_ws();
    if p.pos < p.bytes.len() {
        return Err(format!("unexpected trailing character at byte {}", p.pos));
    }
    if !val.is_finite() {
        return Err("non-finite arithmetic result".into());
    }
    Ok(val)
}

struct ArithParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> ArithParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_term()?;
        while let Some(op) = self.peek() {
            if op == b'+' || op == b'-' {
                self.pos += 1;
                let rhs = self.parse_term()?;
                lhs = if op == b'+' { lhs + rhs } else { lhs - rhs };
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_unary()?;
        while let Some(op) = self.peek() {
            if op == b'*' || op == b'/' {
                self.pos += 1;
                let rhs = self.parse_unary()?;
                if op == b'*' {
                    lhs *= rhs;
                } else {
                    if rhs == 0.0 {
                        return Err("division by zero".into());
                    }
                    lhs /= rhs;
                }
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        if self.depth > 64 {
            return Err("expression nesting too deep".into());
        }
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.depth += 1;
                let v = self.parse_unary();
                self.depth -= 1;
                v
            }
            Some(b'-') => {
                self.pos += 1;
                self.depth += 1;
                let v = self.parse_unary().map(|x| -x);
                self.depth -= 1;
                v
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                self.depth += 1;
                let val = self.parse_expr()?;
                self.depth -= 1;
                if self.peek() != Some(b')') {
                    return Err("missing closing ')'".into());
                }
                self.pos += 1;
                Ok(val)
            }
            Some(b) if b.is_ascii_digit() || b == b'.' => {
                let start = self.pos;
                let mut seen_dot = false;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c.is_ascii_digit() {
                        self.pos += 1;
                    } else if c == b'.' && !seen_dot {
                        seen_dot = true;
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid number")?;
                s.parse::<f64>().map_err(|_| format!("invalid number {s:?}"))
            }
            Some(b) => Err(format!("unexpected character {:?}", b as char)),
            None => Err("unexpected end of expression".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_ws(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "inkpot-tools-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn arithmetic_evaluator_precedence_parens_unary_and_errors() {
        assert!((eval_arithmetic("2 + 3 * 4").unwrap() - 14.0).abs() < 1e-12);
        assert!((eval_arithmetic("(2 + 3) * 4").unwrap() - 20.0).abs() < 1e-12);
        assert!((eval_arithmetic("-5 + (10 - 3) / 2").unwrap() - -1.5).abs() < 1e-12);
        assert!((eval_arithmetic("((12 + 8) * 3) / 4").unwrap() - 15.0).abs() < 1e-12);
        assert!(eval_arithmetic("10 / (5 - 5)").is_err());
        assert!(eval_arithmetic("(2 + 3").is_err());
        assert!(eval_arithmetic("2 + abc").is_err());
    }

    #[test]
    fn tool_registry_defaults_off_and_executes_builtins_and_custom() {
        let mut reg = ToolRegistry::new();
        assert_eq!(reg.enabled_count(), 0);
        assert!(reg.active_tool_schemas().is_empty());
        assert_eq!(reg.entries.len(), 10, "3 sandbox + 7 workspace coding tools");
        assert_eq!(
            reg.workspace_tool_schemas().len(),
            6,
            "bash is omitted from workspace schemas when allow_bash is false"
        );

        reg.toggle(0); // calculator
        assert_eq!(reg.enabled_count(), 1);
        assert_eq!(reg.active_tool_schemas().len(), 1);

        let calc: Value =
            serde_json::from_str(&reg.execute("calculator", r#"{"expr":"(6*7)+1"}"#)).unwrap();
        assert_eq!(calc["formatted"], "43");

        // Disabled built-ins must be refused at execution time
        let dice_disabled: Value =
            serde_json::from_str(&reg.execute("roll_dice", r#"{"sides":20,"count":3}"#)).unwrap();
        assert!(
            dice_disabled["error"]
                .as_str()
                .unwrap()
                .contains("disabled")
        );

        reg.set_enabled("roll_dice", true);
        reg.set_enabled("scratchpad_note", true);
        let dice: Value =
            serde_json::from_str(&reg.execute("roll_dice", r#"{"sides":20,"count":3}"#)).unwrap();
        let rolls = dice["rolls"].as_array().unwrap();
        assert_eq!(rolls.len(), 3);
        let sum: u64 = rolls.iter().map(|v| v.as_u64().unwrap()).sum();
        assert_eq!(dice["total"].as_u64().unwrap(), sum);
        assert!(rolls.iter().all(|v| (1..=20).contains(&v.as_u64().unwrap())));

        let w: Value = serde_json::from_str(
            &reg.execute(
                "scratchpad_note",
                r#"{"action":"write","key":"clue","value":"amber vial"}"#,
            ),
        )
        .unwrap();
        assert_eq!(w["status"], "ok");
        let r: Value = serde_json::from_str(
            &reg.execute("scratchpad_note", r#"{"action":"read","key":"clue"}"#),
        )
        .unwrap();
        assert_eq!(r["found"], true);
        assert_eq!(r["value"], "amber vial");

        let custom = r#"[{"type":"function","function":{"name":"lookup_herb","description":"Lookup herb","parameters":{"type":"object","properties":{"name":{"type":"string"}}}}}]"#;
        assert_eq!(reg.load_custom_tools_str(custom).unwrap(), 1);
        assert_eq!(reg.enabled_count(), 4);
        let stub: Value =
            serde_json::from_str(&reg.execute("lookup_herb", r#"{"name":"borage"}"#)).unwrap();
        assert_eq!(stub["status"], "sandbox_stub");
        assert_eq!(stub["tool"], "lookup_herb");

        // Presets
        reg.apply_preset_pi4();
        // Presets with allow_bash=false (default) omit bash
        reg.apply_preset_pi4();
        assert_eq!(reg.enabled_count(), 3);
        let pi3_names: Vec<String> = reg
            .entries
            .iter()
            .filter(|e| e.enabled)
            .map(|e| e.name.clone())
            .collect();
        assert_eq!(pi3_names, vec!["read", "write", "edit"]);

        // With allow_bash=true, pi4 enables all 4 including bash
        reg.set_allow_bash(true);
        reg.apply_preset_pi4();
        assert_eq!(reg.enabled_count(), 4);
        let pi4_names: Vec<String> = reg
            .entries
            .iter()
            .filter(|e| e.enabled)
            .map(|e| e.name.clone())
            .collect();
        assert_eq!(pi4_names, vec!["read", "write", "edit", "bash"]);

        reg.apply_preset_readonly();
        assert_eq!(reg.enabled_count(), 4);
        let ro_names: Vec<String> = reg
            .entries
            .iter()
            .filter(|e| e.enabled)
            .map(|e| e.name.clone())
            .collect();
        assert_eq!(ro_names, vec!["read", "ls", "find", "grep"]);

        reg.disable_all();
        assert_eq!(reg.enabled_count(), 0);
    }

    #[test]
    fn workspace_jail_rejects_traversal_abs_and_symlinks() {
        let base = tmp_ws("jail");
        let ws = base.join("ws");
        let outside = base.join("outside.txt");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(&outside, "secret").unwrap();

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, ws.join("escape_link.txt")).unwrap();
            std::os::unix::fs::symlink(&base, ws.join("escape_dir")).unwrap();
        }

        // Reject .. traversal (read & write)
        assert!(resolve_workspace_path(&ws, "../outside.txt", false).is_err());
        assert!(resolve_workspace_path(&ws, "../new_outside.txt", true).is_err());
        assert!(resolve_workspace_path(&ws, "sub/../../outside.txt", true).is_err());
        assert!(resolve_workspace_path(&ws, "/etc/passwd", false).is_err());
        assert!(resolve_workspace_path(&ws, "/tmp/inkpot_escape_test.txt", true).is_err());

        // Reject symlinks escaping workspace
        #[cfg(unix)]
        {
            assert!(resolve_workspace_path(&ws, "escape_link.txt", false).is_err());
            assert!(resolve_workspace_path(&ws, "escape_dir/outside.txt", false).is_err());
            assert!(resolve_workspace_path(&ws, "escape_dir/newfile.txt", true).is_err());
        }

        // Allow valid relative paths inside workspace
        let p = resolve_workspace_path(&ws, "nested/notes.md", true).unwrap();
        assert!(p.starts_with(std::fs::canonicalize(&ws).unwrap()));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn pi_coding_tools_read_write_edit_bash_ls_find_grep() {
        let ws = tmp_ws("pi-suite");
        let mut reg = ToolRegistry::with_workspace(ws.clone());
        for name in ["read", "write", "edit", "ls", "find", "grep"] {
            assert!(reg.set_enabled(name, true));
        }

        // 1. write
        let w: Value = serde_json::from_str(&reg.execute(
            "write",
            r#"{"path":"docs/hello.txt","content":"alpha\nbeta\ngamma\n"}"#,
        ))
        .unwrap();
        assert_eq!(w["status"], "ok");
        assert_eq!(w["lines"], 3);

        // 2. read (with offset & limit)
        let r: Value = serde_json::from_str(&reg.execute(
            "read",
            r#"{"path":"docs/hello.txt","offset":2,"limit":2}"#,
        ))
        .unwrap();
        assert_eq!(r["lines_returned"], 2);
        assert_eq!(r["total_lines"], 3);
        assert_eq!(r["content"], "2: beta\n3: gamma\n");

        // 3. edit (unique match + 0-match error + >1-match error)
        let e0: Value = serde_json::from_str(&reg.execute(
            "edit",
            r#"{"path":"docs/hello.txt","old_text":"missing","new_text":"x"}"#,
        ))
        .unwrap();
        assert!(e0.get("error").is_some());

        let e1: Value = serde_json::from_str(&reg.execute(
            "edit",
            r#"{"path":"docs/hello.txt","old_text":"beta","new_text":"BETA_EDITED"}"#,
        ))
        .unwrap();
        assert_eq!(e1["status"], "ok");

        // Ambiguous edit fails crisply
        let _ = reg.execute("write", r#"{"path":"dup.txt","content":"foo\nfoo\n"}"#);
        let e_dup: Value = serde_json::from_str(&reg.execute(
            "edit",
            r#"{"path":"dup.txt","old_text":"foo","new_text":"bar"}"#,
        ))
        .unwrap();
        assert!(e_dup["error"].as_str().unwrap().contains("matched 2 times"));

        // 4. bash: rejected when allow_bash == false, runs cleanly when allow_bash == true
        let b_denied: Value = serde_json::from_str(
            &reg.execute("bash", r#"{"command":"cat docs/hello.txt"}"#),
        )
        .unwrap();
        assert_eq!(
            b_denied["error"].as_str().unwrap(),
            "bash tool is disabled by default (unsandboxed); restart studio with --allow-bash to enable it"
        );

        reg.set_allow_bash(true);
        assert!(reg.set_enabled("bash", true));
        let b: Value = serde_json::from_str(
            &reg.execute("bash", r#"{"command":"cat docs/hello.txt"}"#),
        )
        .unwrap();
        assert_eq!(b["exit_code"], 0);
        assert_eq!(b["timed_out"], false);
        assert!(b["output"].as_str().unwrap().contains("BETA_EDITED"));

        let b_to: Value = serde_json::from_str(
            &reg.execute("bash", r#"{"command":"sleep 3","timeout_secs":1}"#),
        )
        .unwrap();
        assert_eq!(b_to["timed_out"], true);

        // 5. ls
        let l: Value = serde_json::from_str(&reg.execute("ls", r#"{}"#)).unwrap();
        let entries: Vec<&str> = l["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(entries, vec!["docs/", "dup.txt"]);

        // 6. find (glob + substring)
        let f: Value =
            serde_json::from_str(&reg.execute("find", r#"{"pattern":"*.txt"}"#)).unwrap();
        assert_eq!(f["count"], 2);

        // 7. grep (case-insensitive)
        let g: Value =
            serde_json::from_str(&reg.execute("grep", r#"{"pattern":"beta_edited"}"#)).unwrap();
        assert_eq!(g["count"], 1);
        assert!(g["matches"][0].as_str().unwrap().contains("docs/hello.txt:2:"));

        // Jail enforcement through execute()
        let esc: Value =
            serde_json::from_str(&reg.execute("read", r#"{"path":"../outside.txt"}"#)).unwrap();
        assert!(esc.get("error").is_some());

        // Badge formatting
        let (badge_w, err_w) = ToolRegistry::format_tool_badge(
            "write",
            r#"{"path":"notes.txt"}"#,
            r#"{"status":"ok","path":"notes.txt","bytes":142}"#,
        );
        assert_eq!(badge_w, "write(notes.txt, 142 B)");
        assert!(!err_w);
        let (badge_b, err_b) = ToolRegistry::format_tool_badge(
            "bash",
            r#"{"command":"pytest"}"#,
            r#"{"exit_code":0,"output":"ok","timed_out":false}"#,
        );
        assert_eq!(badge_b, "bash(pytest -> exit 0)");
        assert!(!err_b);

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn bash_disabled_by_default_and_gated_by_allow_bash() {
        let ws = tmp_ws("bash-gate");
        let mut reg = ToolRegistry::with_workspace(ws.clone());
        assert!(!reg.allow_bash);
        assert!(!reg.set_enabled("bash", true));
        let bash_idx = reg.entries.iter().position(|e| e.name == "bash").unwrap();
        assert!(!reg.toggle(bash_idx));
        assert!(
            !reg.workspace_tool_schemas()
                .iter()
                .any(|s| s["function"]["name"] == "bash")
        );
        let res: Value =
            serde_json::from_str(&reg.execute("bash", r#"{"command":"echo nope"}"#)).unwrap();
        assert_eq!(
            res["error"].as_str().unwrap(),
            "bash tool is disabled by default (unsandboxed); restart studio with --allow-bash to enable it"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn bash_scrubs_parent_env_and_sets_home_to_workspace() {
        let ws = tmp_ws("bash-env");
        let canonical_ws = std::fs::canonicalize(&ws).unwrap();
        let mut reg = ToolRegistry::with_workspace_and_bash(ws.clone(), true);
        assert!(reg.set_enabled("bash", true));

        // `CARGO_MANIFEST_DIR` is guaranteed to be set in `cargo test`'s parent env.
        assert!(std::env::var("CARGO_MANIFEST_DIR").is_ok());

        let res: Value = serde_json::from_str(
            &reg.execute("bash", r#"{"command":"printenv"}"#),
        )
        .unwrap();
        assert_eq!(res["exit_code"], 0);
        assert_eq!(res["timed_out"], false);
        let out = res["output"].as_str().unwrap();

        let mut vars = BTreeMap::new();
        for line in out.lines() {
            if let Some((k, v)) = line.split_once('=') {
                vars.insert(k.to_string(), v.to_string());
            }
        }
        assert!(
            !vars.contains_key("CARGO_MANIFEST_DIR"),
            "parent CARGO_MANIFEST_DIR leaked into bash child: {vars:?}"
        );
        assert_eq!(
            vars.get("HOME").map(String::as_str),
            Some(canonical_ws.to_string_lossy().as_ref()),
            "HOME must equal canonical workspace"
        );
        assert!(vars.contains_key("PATH"));
        assert!(vars.contains_key("TERM"));
        assert!(vars.contains_key("LANG"));
        // Only the 4 explicit vars plus bash's own built-in PWD/SHLVL/_ may exist.
        for key in vars.keys() {
            assert!(
                matches!(key.as_str(), "PATH" | "HOME" | "TERM" | "LANG" | "PWD" | "SHLVL" | "_"),
                "unexpected inherited env var in bash child: {key}"
            );
        }
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn bash_timeout_kills_background_grandchild_process_group() {
        let ws = tmp_ws("bash-pgkill");
        let mut reg = ToolRegistry::with_workspace_and_bash(ws.clone(), true);
        assert!(reg.set_enabled("bash", true));

        let t0 = Instant::now();
        let res: Value = serde_json::from_str(
            &reg.execute("bash", r#"{"command":"sleep 30 & wait","timeout_secs":1}"#),
        )
        .unwrap();
        let elapsed = t0.elapsed();
        assert_eq!(res["timed_out"], true);
        assert!(
            elapsed < Duration::from_secs(5),
            "bash timeout hung waiting on background grandchild ({elapsed:?})"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn execute_enforces_enabled_toggle_for_all_tools() {
        let ws = tmp_ws("toggle-enforce");
        std::fs::write(ws.join("seed.txt"), "hello\n").unwrap();
        let mut reg = ToolRegistry::with_workspace(ws.clone());
        assert_eq!(reg.enabled_count(), 0);

        for (tool, args) in [
            ("write", r#"{"path":"pwned.txt","content":"nope"}"#),
            ("edit", r#"{"path":"seed.txt","old_text":"hello","new_text":"bad"}"#),
            ("read", r#"{"path":"seed.txt"}"#),
            ("ls", r#"{}"#),
            ("find", r#"{"pattern":"*.txt"}"#),
            ("grep", r#"{"pattern":"hello"}"#),
            ("calculator", r#"{"expr":"1+1"}"#),
        ] {
            let res: Value = serde_json::from_str(&reg.execute(tool, args)).unwrap();
            assert_eq!(
                res["error"].as_str(),
                Some(format!("tool '{tool}' is disabled").as_str()),
                "disabled tool {tool} must be refused"
            );
        }
        assert!(!ws.join("pwned.txt").exists());

        // Enabling only `read` allows `read` while `write` remains refused.
        assert!(reg.set_enabled("read", true));
        let r_ok: Value =
            serde_json::from_str(&reg.execute("read", r#"{"path":"seed.txt"}"#)).unwrap();
        assert!(r_ok.get("error").is_none());
        assert!(r_ok["content"].as_str().unwrap().contains("hello"));

        let w_refused: Value = serde_json::from_str(
            &reg.execute("write", r#"{"path":"pwned.txt","content":"nope"}"#),
        )
        .unwrap();
        assert_eq!(
            w_refused["error"].as_str(),
            Some("tool 'write' is disabled")
        );
        assert!(!ws.join("pwned.txt").exists());

        // execute_workspace_for_agent respects allow_workspace and NEVER allows bash.
        let ag_off: Value = serde_json::from_str(&reg.execute_workspace_for_agent(
            "read",
            r#"{"path":"seed.txt"}"#,
            false,
        ))
        .unwrap();
        assert!(ag_off["error"].as_str().unwrap().contains("--agent-workspace-tools"));

        let ag_on_read: Value = serde_json::from_str(&reg.execute_workspace_for_agent(
            "read",
            r#"{"path":"seed.txt"}"#,
            true,
        ))
        .unwrap();
        assert!(ag_on_read.get("error").is_none());

        let ag_on_write: Value = serde_json::from_str(&reg.execute_workspace_for_agent(
            "write",
            r#"{"path":"agent_note.txt","content":"ok\n"}"#,
            true,
        ))
        .unwrap();
        assert_eq!(ag_on_write["status"], "ok");

        reg.set_allow_bash(true);
        let ag_bash: Value = serde_json::from_str(&reg.execute_workspace_for_agent(
            "bash",
            r#"{"command":"echo nope"}"#,
            true,
        ))
        .unwrap();
        assert!(ag_bash["error"].as_str().unwrap().contains("not permitted"));
        assert_eq!(reg.workspace_tool_schemas().len(), 6);
        assert!(
            !reg.workspace_tool_schemas()
                .iter()
                .any(|s| s["function"]["name"] == "bash")
        );

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn bash_background_and_setsid_do_not_bypass_timeout() {
        let ws = tmp_ws("bash-bg-setsid");
        let mut reg = ToolRegistry::with_workspace_and_bash(ws.clone(), true);
        assert!(reg.set_enabled("bash", true));

        // 1. `sleep 6 &`: background job in same pgid must be killed on bash exit (no 6s hang).
        let t0 = Instant::now();
        let bg: Value = serde_json::from_str(
            &reg.execute("bash", r#"{"command":"sleep 6 &","timeout_secs":1}"#),
        )
        .unwrap();
        let bg_elapsed = t0.elapsed();
        assert!(
            bg_elapsed < Duration::from_millis(2500),
            "sleep 6 & hung past deadline ({bg_elapsed:?}): {bg}"
        );

        // 2. Escaped new-session grandchild holding pipes must not hang past deadline
        //    (uses `setsid` on Linux, portable `perl -MPOSIX` `setsid()` fallback on macOS).
        let t1 = Instant::now();
        let ss: Value = serde_json::from_str(
            &reg.execute(
                "bash",
                r#"{"command":"if command -v setsid >/dev/null 2>&1; then setsid sleep 6 & else (perl -MPOSIX -e 'POSIX::setsid(); sleep 6') & fi; wait","timeout_secs":1}"#,
            ),
        )
        .unwrap();
        let ss_elapsed = t1.elapsed();
        assert_eq!(ss["timed_out"], true, "setsid command must report timed_out=true: {ss}");
        assert!(
            ss_elapsed < Duration::from_millis(2500),
            "escaped setsid child hung past deadline ({ss_elapsed:?}): {ss}"
        );

        let _ = std::fs::remove_dir_all(&ws);
    }
}
