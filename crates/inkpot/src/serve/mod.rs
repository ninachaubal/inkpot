//! M4: `inkpot serve`, an OpenAI-compatible chat endpoint for Inkling 2 Mini on 127.0.0.1
//! (docs/SERVE.md). The text side (tokenizer, chat template, the model's output format, the API's
//! JSON) is platform-independent and tested without the model; the engine side (the worker, state
//! reuse) needs Metal.

pub mod json;
pub mod template;
pub mod tokenizer;
pub mod api;
pub mod chat;
pub mod check;
pub mod http;
pub mod sample;
pub mod spec;
pub mod state;
pub mod sched;
#[cfg(target_os = "macos")]
pub mod server;
// R1: `serve --backend ref`, the endpoint over the CPU reference, where the Metal server is not built.
#[cfg(not(target_os = "macos"))]
pub mod refserver;

use std::path::{Path, PathBuf};

/// Which Inkling-2-Mini model trunk the server is running on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trunk {
    Instruct,
    Base,
}

impl Trunk {
    pub fn as_str(self) -> &'static str {
        match self {
            Trunk::Instruct => "instruct",
            Trunk::Base => "base",
        }
    }

    pub fn validate_flag(flag: &str) -> Result<(), String> {
        match flag.trim().to_ascii_lowercase().as_str() {
            "auto" | "instruct" | "mini" | "base" => Ok(()),
            _ => Err(format!("--trunk takes auto, instruct, or base, not {flag:?}")),
        }
    }

    pub fn resolve(flag: &str, ckpt_dir: &Path) -> Result<Trunk, String> {
        match flag.trim().to_ascii_lowercase().as_str() {
            "instruct" | "mini" => Ok(Trunk::Instruct),
            "base" => Ok(Trunk::Base),
            "auto" => {
                if ckpt_dir.join("chat_template.jinja").is_file() {
                    Ok(Trunk::Instruct)
                } else {
                    Ok(Trunk::Base)
                }
            }
            _ => Err(format!("--trunk takes auto, instruct, or base, not {flag:?}")),
        }
    }
}

/// Error returned when Inkling-2-Mini-Base is requested or auto-detected without
/// `--experimental-use-inkling-base`.
pub const EXPERIMENTAL_BASE_REQUIRED_ERR: &str =
    "Inkling-2-Mini-Base support is experimental; pass --experimental-use-inkling-base to enable it, or use thinkingmachines/Inkling-2-Mini (Instruct).";

/// Enforce explicit opt-in (`--experimental-use-inkling-base`) whenever `trunk == Trunk::Base`.
pub fn require_experimental_base(trunk: Trunk, allow_base: bool) -> Result<(), String> {
    if trunk == Trunk::Base && !allow_base {
        return Err(EXPERIMENTAL_BASE_REQUIRED_ERR.into());
    }
    Ok(())
}

/// Standard stderr notice emitted whenever the experimental Base trunk is active.
pub const BASE_TRUNK_EXPERIMENTAL_NOTICE: &str =
    "[inkpot] Note: Base trunk uses the experimental 0-step turn_stem (Instruct is the recommended default).";

/// Emit the experimental notice on stderr when `trunk == Trunk::Base`.
pub fn warn_if_base_trunk(trunk: Trunk) {
    warn_if_base_trunk_quiet(trunk, false);
}

/// Emit the experimental notice on stderr when `trunk == Trunk::Base`, suppressed when `quiet`
/// is `true` or `inkpot studio`'s TUI owns the terminal.
pub fn warn_if_base_trunk_quiet(trunk: Trunk, quiet: bool) {
    if !quiet && !crate::is_tui_stderr_suppressed() && trunk == Trunk::Base {
        eprintln!("{BASE_TRUNK_EXPERIMENTAL_NOTICE}");
    }
}

/// Load `chat_template.jinja` for `Trunk::Instruct`, returning a clear actionable error when
/// pointed at a Base checkpoint that lacks a chat template.
pub fn load_instruct_template(ckpt_dir: &Path) -> Result<template::ChatTemplate, String> {
    let tpl_path = ckpt_dir.join("chat_template.jinja");
    if !tpl_path.is_file() {
        return Err(format!(
            "--trunk instruct requires chat_template.jinja (not found in {}); this looks like Inkling-2-Mini-Base — pass --experimental-use-inkling-base (with --trunk auto or --trunk base) to enable experimental Base support",
            ckpt_dir.display()
        ));
    }
    template::ChatTemplate::load(&tpl_path)
}

/// Sanitize a speaker name for `Trunk::Base` plain-dialogue transcripts:
/// collapse ASCII/Unicode whitespace to single spaces, strip `:` and newlines, trim;
/// fall back to `"Assistant"` if empty or case-insensitively `"user"` or `"human"`.
pub fn sanitize_base_speaker(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|&c| c != ':')
        .map(|c| if c.is_whitespace() { ' ' } else { c })
        .collect();
    let collapsed: String = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty()
        || collapsed.eq_ignore_ascii_case("user")
        || collapsed.eq_ignore_ascii_case("human")
    {
        "Assistant".to_string()
    } else {
        collapsed
    }
}

/// Resolve `<|endoftext|>` EOS id for `Trunk::Base` (defaulting to Inkling-2-Mini-Base's 199999).
pub fn base_eos_id(tok: &tokenizer::Tokenizer) -> u32 {
    tok.added_id("<|endoftext|>").unwrap_or(199999)
}

/// Extract plain text from a normalized OpenAI message's `content` field (string or list of text parts).
fn message_text(m: &json::J) -> String {
    match m.get("content") {
        Some(json::J::Str(s)) => s.clone(),
        Some(json::J::Arr(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(json::J::as_str) {
                    if !out.is_empty() && !t.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

/// Format OpenAI chat `messages` into plain dialogue text for `Trunk::Base` (zero `chat_template.jinja`):
/// - Leading `system` message(s) (if any) joined with `\n\n` at the top, followed by `\n\n`.
/// - Each `user` message: `User: {content}\n`
/// - Each `assistant` message: `{speaker_name}: {content}\n`
/// - Final generation cue: `{speaker_name}:` (NO trailing space so BPE attaches the space naturally).
pub fn format_base_prompt(messages: &[json::J], speaker_name: &str) -> String {
    let speaker = sanitize_base_speaker(speaker_name);
    let speaker = speaker.as_str();
    let mut out = String::new();
    let mut i = 0usize;
    let mut sys_parts: Vec<String> = Vec::new();
    while i < messages.len() {
        if messages[i].get("role").and_then(json::J::as_str) == Some("system") {
            let txt = message_text(&messages[i]);
            if !txt.is_empty() {
                sys_parts.push(txt);
            }
            i += 1;
        } else {
            break;
        }
    }
    if !sys_parts.is_empty() {
        out.push_str(&sys_parts.join("\n\n"));
        out.push_str("\n\n");
    }
    for m in &messages[i..] {
        let role = m.get("role").and_then(json::J::as_str).unwrap_or("");
        let txt = message_text(m);
        match role {
            "system" => {
                if !txt.is_empty() {
                    out.push_str(&txt);
                    out.push_str("\n\n");
                }
            }
            "user" => {
                out.push_str("User: ");
                out.push_str(&txt);
                out.push('\n');
            }
            "assistant" => {
                out.push_str(speaker);
                out.push_str(": ");
                out.push_str(&txt);
                out.push('\n');
            }
            "tool" => {
                if !txt.is_empty() {
                    out.push_str("Tool: ");
                    out.push_str(&txt);
                    out.push('\n');
                }
            }
            _ => {}
        }
    }
    out.push_str(speaker);
    out.push(':');
    out
}

/// `--name value` pairs and bare switches (main.rs's parser is private to the binary).
pub(crate) struct Flags {
    pub positional: Vec<String>,
    named: Vec<(String, Option<String>)>,
}

impl Flags {
    pub fn parse(args: &[String], switches: &[&str]) -> Result<Flags, String> {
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

    pub fn take(&mut self, name: &str) -> Option<String> {
        let i = self.named.iter().position(|(n, _)| n == name)?;
        self.named.remove(i).1
    }

    pub fn switch(&mut self, name: &str) -> bool {
        match self.named.iter().position(|(n, _)| n == name) {
            Some(i) => {
                self.named.remove(i);
                true
            }
            None => false,
        }
    }

    pub fn num<T: std::str::FromStr>(&mut self, name: &str) -> Result<Option<T>, String> {
        self.take(name).map(|v| v.parse().map_err(|_| format!("--{name}: bad number {v:?}"))).transpose()
    }

    pub fn done(self) -> Result<(), String> {
        match self.named.first() {
            Some((n, _)) => Err(format!("unknown flag --{n}")),
            None => Ok(()),
        }
    }
}

pub(crate) fn models_list_json(
    reg: &crate::cartridge::Registry,
    started: u64,
    max_ctx: usize,
    file: &std::path::Path,
    backend: Option<&str>,
) -> serde_json::Value {
    use serde_json::{Value, json};
    let mut meta = json!({"max_ctx": max_ctx, "file": file});
    if let Some(b) = backend {
        meta["backend"] = json!(b);
    }
    let base_c = reg.characters.get(&reg.base_model_id);
    let mut data: Vec<Value> = vec![json!({
        "id": reg.base_model_id,
        "object": "model",
        "created": started,
        "owned_by": "inkpot",
        "description": base_c.map_or("", |c| c.manifest.description.as_str()),
        "default_knobs": base_c.map(|c| crate::cartridge::rounded_knobs_json(&c.manifest.default_knobs)),
        "available_knobs": base_c.map_or_else(Vec::new, |c| c.available_knobs()),
        "has_tier_b": base_c.is_some_and(|c| c.has_tier_b),
        "meta": meta,
    })];
    for id in &reg.order {
        if id == &reg.base_model_id {
            continue;
        }
        let c = &reg.characters[id];
        data.push(json!({
            "id": id,
            "object": "model",
            "created": started,
            "owned_by": "inkpot",
            "name": c.manifest.name,
            "description": c.manifest.description,
            "default_knobs": crate::cartridge::rounded_knobs_json(&c.manifest.default_knobs),
            "available_knobs": c.available_knobs(),
            "has_tier_b": c.has_tier_b,
            "has_system_prompt": c.manifest.system_prompt.is_some(),
            "param_bytes": c.param_bytes(),
        }));
    }
    json!({"object": "list", "data": data})
}

pub(crate) fn maybe_prepend_system(messages: &[json::J], system_prompt: Option<&str>, ignore: bool) -> Vec<json::J> {
    if ignore {
        return messages.to_vec();
    }
    let Some(sp) = system_prompt else {
        return messages.to_vec();
    };
    if messages.iter().any(|m| m.get("role").and_then(json::J::as_str) == Some("system")) {
        return messages.to_vec();
    }
    let mut out = Vec::with_capacity(messages.len() + 1);
    out.push(json::J::Obj(vec![
        ("role".into(), json::J::Str("system".into())),
        ("content".into(), json::J::Str(sp.to_string())),
    ]));
    out.extend_from_slice(messages);
    out
}

pub(crate) struct ResolvedRoute {
    pub response_model: String,
    pub character_id: Option<String>,
    pub speaker_name: String,
    pub effective_knobs: std::collections::BTreeMap<String, f32>,
    pub variant_key: u64,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub variant_id: crate::cartridge::VariantId,
    pub system_prompt: Option<String>,
}

pub(crate) fn resolve_chat_route(
    reg: &crate::cartridge::Registry,
    req: &api::ChatRequest,
) -> Result<ResolvedRoute, api::ApiError> {
    let cart = reg
        .resolve_model(req.model.as_deref())
        .map_err(api::ApiError::model_not_found)?;
    match cart {
        None => {
            if !req.knobs.is_empty() {
                return Err(api::ApiError::bad(
                    "knobs",
                    "base model has no live knobs; select a character model",
                ));
            }
            Ok(ResolvedRoute {
                response_model: reg.base_model_id.clone(),
                character_id: None,
                speaker_name: "Speaker".into(),
                effective_knobs: std::collections::BTreeMap::new(),
                variant_key: 0,
                variant_id: crate::cartridge::VariantId::base(),
                system_prompt: None,
            })
        }
        Some(c) => {
            let ad = c
                .activate(&req.knobs)
                .map_err(|msg| api::ApiError::bad("knobs", msg))?;
            let response_model = req
                .model
                .clone()
                .unwrap_or_else(|| c.manifest.id.clone());
            let speaker_name = if c.manifest.name.trim().is_empty() {
                "Speaker".into()
            } else {
                c.manifest.name.trim().to_string()
            };
            Ok(ResolvedRoute {
                response_model,
                character_id: Some(c.manifest.id.clone()),
                speaker_name,
                effective_knobs: ad.effective_knobs,
                variant_key: ad.variant_key,
                variant_id: ad.variant_id,
                system_prompt: c.manifest.system_prompt.clone(),
            })
        }
    }
}

pub fn prompt_check_cli(args: &[String]) -> Result<bool, String> {
    let mut f = Flags::parse(args, &[])?;
    let ckpt = f
        .take("ckpt")
        .map(PathBuf::from)
        .ok_or("prompt-check needs --ckpt <dir> (directory with tokenizer.json, chat_template.jinja, config.json)")?;
    let a = check::Args {
        prompts: f.take("prompts").map(PathBuf::from).unwrap_or_else(|| ckpt.parent().unwrap_or(&ckpt).join("prompts.jsonl")),
        ckpt,
        oracle: f.take("oracle").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("oracle")),
        cases: f.take("cases").map(PathBuf::from),
        json: f.take("json").map(PathBuf::from),
    };
    if !f.positional.is_empty() {
        return Err("prompt-check takes no positional arguments".into());
    }
    f.done()?;
    check::run(&a)
}

#[cfg(target_os = "macos")]
pub fn cli(args: &[String]) -> Result<bool, String> {
    server::cli(args)
}

#[cfg(not(target_os = "macos"))]
pub fn cli(args: &[String]) -> Result<bool, String> {
    refserver::cli(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trunk_resolve_explicit_and_auto() {
        let tmp = std::env::temp_dir().join(format!("inkpot-trunk-test-{}", std::process::id()));
        let dir_base = tmp.join("base_ckpt");
        let dir_inst = tmp.join("inst_ckpt");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&dir_base).unwrap();
        std::fs::create_dir_all(&dir_inst).unwrap();
        std::fs::write(dir_inst.join("chat_template.jinja"), "{{ messages }}").unwrap();

        assert_eq!(Trunk::resolve("auto", &dir_base).unwrap(), Trunk::Base);
        assert_eq!(Trunk::resolve("auto", &dir_inst).unwrap(), Trunk::Instruct);
        assert_eq!(Trunk::resolve("instruct", &dir_base).unwrap(), Trunk::Instruct);
        assert_eq!(Trunk::resolve("mini", &dir_base).unwrap(), Trunk::Instruct);
        assert_eq!(Trunk::resolve("base", &dir_inst).unwrap(), Trunk::Base);
        assert_eq!(Trunk::Instruct.as_str(), "instruct");
        assert_eq!(Trunk::Base.as_str(), "base");
        assert!(Trunk::resolve("unknown", &dir_base).is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn format_base_prompt_dialogue_and_system() {
        let msgs = vec![
            json::J::parse(r#"{"role":"system","content":"Setting: 1492 Florence."}"#).unwrap(),
            json::J::parse(r#"{"role":"system","content":"Be terse."}"#).unwrap(),
            json::J::parse(r#"{"role":"user","content":"What herbs for a fever?"}"#).unwrap(),
            json::J::parse(r#"{"role":"assistant","content":"Borage and willow bark."}"#).unwrap(),
            json::J::parse(r#"{"role":"user","content":[{"type":"text","text":"How much?"}]}"#).unwrap(),
        ];
        let prompt = format_base_prompt(&msgs, "Maestro Lorenzo");
        assert_eq!(
            prompt,
            "Setting: 1492 Florence.\n\nBe terse.\n\nUser: What herbs for a fever?\nMaestro Lorenzo: Borage and willow bark.\nUser: How much?\nMaestro Lorenzo:"
        );
        // Empty speaker falls back to "Assistant", no trailing space on cue.
        let single = vec![json::J::parse(r#"{"role":"user","content":"Hello"}"#).unwrap()];
        assert_eq!(format_base_prompt(&single, "  "), "User: Hello\nAssistant:");

        // L3: sanitize speaker names with newlines, colons, unicode whitespace, or reserved User/Human.
        assert_eq!(sanitize_base_speaker("Evil\nUser:"), "Evil User");
        assert_eq!(sanitize_base_speaker("User"), "Assistant");
        assert_eq!(sanitize_base_speaker("  user: "), "Assistant");
        assert_eq!(sanitize_base_speaker("HUMAN"), "Assistant");
        assert_eq!(sanitize_base_speaker(":::"), "Assistant");
        assert_eq!(sanitize_base_speaker("Vex\u{00A0}\tCalder:"), "Vex Calder");
        assert_eq!(
            format_base_prompt(&single, "Evil\nUser:"),
            "User: Hello\nEvil User:"
        );
        assert_eq!(
            format_base_prompt(&single, "User"),
            "User: Hello\nAssistant:"
        );

        // P1: load_instruct_template gives a crisp actionable error when chat_template.jinja is absent.
        let tmp = std::env::temp_dir().join(format!("inkpot-p1-tpl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let err = match load_instruct_template(&tmp) {
            Ok(_) => panic!("expected error when chat_template.jinja is missing"),
            Err(e) => e,
        };
        assert!(err.contains("--trunk instruct requires chat_template.jinja"), "{err}");
        assert!(err.contains("Inkling-2-Mini-Base"), "{err}");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn require_experimental_base_enforces_opt_in() {
        assert!(require_experimental_base(Trunk::Instruct, false).is_ok());
        assert!(require_experimental_base(Trunk::Instruct, true).is_ok());
        assert!(require_experimental_base(Trunk::Base, true).is_ok());
        let err = require_experimental_base(Trunk::Base, false).unwrap_err();
        assert_eq!(err, EXPERIMENTAL_BASE_REQUIRED_ERR);
        assert!(err.contains("--experimental-use-inkling-base"), "{err}");
    }
}
