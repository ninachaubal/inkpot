//! Inkblot (`CharAgent`, `^W`) — the embedded character creator agent for the `[CHARACTER]`
//! workbench in `inkpot studio`.
//!
//! Inkblot runs on stock `inkling-2-mini` Instruct (or an explicit `--agent-server` /
//! `--agent-model` override) over the existing loopback `Client` (`stream: true`,
//! `ignore_character_system: true`, OpenAI function `tools`), requiring zero extra RAM, zero
//! second model server, and zero persona bleed from a weight-space cartridge into target
//! characters' `gold` anchors. Its dramaturge / ink-spirit / theater wardrobe-keeper persona lives
//! purely in its system prompt. Executes 12 focused character-sculpting tools synchronously
//! against `&mut CharacterSpec` + cached UCE `language_structure` concepts, returning concise JSON
//! receipts and compact styled edit badges for the Inkblot transcript.

use std::path::Path;

use serde_json::{Map, Value, json};

use crate::synth::basis::{ALL_BASIS_AXES, VOICE_ARCHETYPES};
use crate::synth::uce::{filter_language_structure, fuzzy_match_score};

use super::client::ToolCallRecord;
use super::spec::{
    AGENT_POLICY_DIALS, CORE_DIALS, CharacterSpec, DialogueSample, KNOB_KEYS, slugify_id,
};
use super::tools::ToolRegistry;

/// Maximum consecutive tool-execution rounds per user prompt in Inkblot's tool loop.
pub const MAX_AGENT_TOOL_ROUNDS: usize = 10;

/// One turn inside a character's Inkblot transcript.
#[derive(Clone, Debug)]
pub struct AgentTurn {
    /// `"user"` | `"assistant"` | `"tool"`
    pub role: String,
    pub speaker: String,
    pub thinking: String,
    pub thinking_tokens: usize,
    pub content: String,
    /// Optional wire-only message content (for example, a 1-line workbench context header
    /// prepended on a user turn). Never displayed in the TUI bubble and never mutated after the
    /// turn is appended, keeping the prompt prefix 100% append-only for KV-cache reuse.
    pub wire_content: Option<String>,
    pub tool_calls: Vec<ToolCallRecord>,
    pub tool_call_id: Option<String>,
    /// Compact styled badge for tool receipts, e.g. `set_dials(warmth=+0.6, pushback=+1.1)`.
    pub badge: Option<String>,
    pub mutated_spec: bool,
    pub is_error: bool,
}

impl AgentTurn {
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            speaker: "you".into(),
            thinking: String::new(),
            thinking_tokens: 0,
            content: content.into(),
            wire_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            badge: None,
            mutated_spec: false,
            is_error: false,
        }
    }

    pub fn user_with_wire(display: impl Into<String>, wire: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            speaker: "you".into(),
            thinking: String::new(),
            thinking_tokens: 0,
            content: display.into(),
            wire_content: Some(wire.into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
            badge: None,
            mutated_spec: false,
            is_error: false,
        }
    }

    pub fn assistant(speaker: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            speaker: speaker.into(),
            thinking: String::new(),
            thinking_tokens: 0,
            content: String::new(),
            wire_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            badge: None,
            mutated_spec: false,
            is_error: false,
        }
    }

    pub fn tool(
        name: impl Into<String>,
        tool_call_id: impl Into<String>,
        json_result: impl Into<String>,
        badge: impl Into<String>,
        mutated_spec: bool,
        is_error: bool,
    ) -> Self {
        Self {
            role: "tool".into(),
            speaker: name.into(),
            thinking: String::new(),
            thinking_tokens: 0,
            content: json_result.into(),
            wire_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
            badge: Some(badge.into()),
            mutated_spec,
            is_error,
        }
    }
}

/// Synchronous result of executing one Inkblot tool against `&mut CharacterSpec`.
#[derive(Clone, Debug)]
pub struct ToolExecOutcome {
    pub json_result: String,
    pub badge: String,
    pub mutated_spec: bool,
    pub mutated_pad_defaults: bool,
    pub trigger_synthesize: bool,
    pub is_error: bool,
}

impl ToolExecOutcome {
    fn err(tool: &str, msg: impl Into<String>) -> Self {
        let m = msg.into();
        Self {
            json_result: json!({"error": m}).to_string(),
            badge: format!("{tool} (error)"),
            mutated_spec: false,
            mutated_pad_defaults: false,
            trigger_synthesize: false,
            is_error: true,
        }
    }
}

/// Build the 100% static Inkblot system prompt containing the persona rules, spec-as-file tool
/// workflow, the 8 built-in `VOICE_ARCHETYPES`, and all 11 canonical dials.
///
/// Intentionally takes NO `CharacterSpec`: keeping the system prompt + tool schemas byte-identical
/// across all turns, tool rounds, and characters preserves the KV-cache prefix in `inkpot serve`.
pub fn build_char_agent_system_prompt() -> String {
    let archetypes = VOICE_ARCHETYPES.join(", ");
    let mut dial_lines = Vec::with_capacity(CORE_DIALS.len() + AGENT_POLICY_DIALS.len());
    for (k, _title, neg, pos) in CORE_DIALS.iter().chain(AGENT_POLICY_DIALS.iter()) {
        dial_lines.push(format!("{k} ({neg} -2.0 .. +2.0 {pos})"));
    }
    let dials_summary = dial_lines.join("; ");

    format!(
        "You are Inkblot — a playful, sharp-eyed dramaturge, ink-spirit, and theater wardrobe-keeper working backstage inside `inkpot studio`.\n\
         \n\
         PERSONA & VOICE SEPARATION:\n\
         - When talking to the user, speak with crisp theatrical craft wit: you delight in every kind of voice on the rack — from warm hearth-lit fairytale bakers to dry technical noir — and love fitting a role down to the stitching.\n\
         - CRITICAL — ZERO VOICE BLEED: Whenever you write `gold` dialogue anchors, `world` notes, V2 fields, or `custom_pad` examples, step completely out of Inkblot's voice and inhabit the target character's own diction, warmth, era, and cadence 100%. Never leak Inkblot's theatrical wit or snark into a gentle, earnest, solemn, or plainspoken character.\n\
         \n\
         SPEC-AS-FILE & TOOL WORKFLOW (12 tools — apply edits directly via tools, don't just describe them):\n\
         - Treat the active character's `spec.json` like a file on disk (it is NOT embedded in this system prompt):\n\
           * Brand-new character from scratch: ALWAYS call `new_character` FIRST directly (no read needed — wipes prior anchors, UCE pins, world, custom pad, and resets dials to 0.0). Use `set_identity` only to refine the active character (or pass `reset: true`).\n\
           * Inspecting or editing an existing character (or if the user edited dials/fields in the UI): ALWAYS call `get_character_spec` FIRST to read the live `spec.json` before modifying it.\n\
         - Sculpt fields: use `set_world` for era/role/fourth_wall/notes, `set_dials` for resting dials (keep well-balanced in roughly [-1.5, +1.5] unless extremes are asked for; clamped to [-2.0, +2.0]), and `set_v2_fields` for Card V2 metadata.\n\
         - Dialogue anchors: use `add_dialogue_anchor` (and `remove_dialogue_anchor` to prune). Write vivid, grounded, strictly in-character `gold` replies free of AI-slop clichés (\"delve\", \"tapestry\", \"it's not X, it's Y\", \"How can I assist you today?\"); add realistic clichés the character should reject as `anti_slop` anchors.\n\
         - Voice & custom XY pad (REQUIRED on every new character): use `search_uce_concepts` to find real UCE `language_structure` concepts and `set_uce_voice` to pin archetypes or `[id] description` concepts. ALWAYS call `set_custom_pad` (`enabled: true`) when creating a new character — the custom 2D XY pad is a signature character differentiator. CRITICAL — NO OVERLAP WITH PRESET PADS: the 3 preset pads already cover Warmth (`Clinical ↔ Warm`), Pushback (`Agreeable ↔ Blunt`), Economy (`Lush ↔ Crisp`), Rigor (`Riffing ↔ Verified`), Boldness (`Hedges ↔ Commits`), and Candor (`Guarded ↔ Unfiltered`). Never create custom axes that duplicate those (no Warm/Cold, Polite/Blunt, Verbose/Terse, Guarded/Open, or Careful/Bold). Instead invent two vivid, world- or role-specific tensions unique to THIS character for `x_label` and `y_label` (e.g. `'Apothecary ↔ Courtier'`, `'Hearth Magic ↔ Old-Forest Dread'`, `'Stage Illusion ↔ Backstage Weariness'`) with 2–3 grounded, in-voice contrastive examples in each of `x_positives`, `x_negatives`, `y_positives`, and `y_negatives`.\n\
         - Finish live: call `synthesize_character` once identity, world, dials, anchors, and the custom XY pad are ready (or whenever asked) to compile and hot-reload the live cartridge, then give the user a crisp backstage summary of what you fitted (including the custom XY pad axes).\n\
         \n\
         BUILT-IN VOICE ARCHETYPES (8): {archetypes}\n\
         CANONICAL DIALS (11, range [-2.0, +2.0]): {dials_summary}"
    )
}

/// Build Inkblot's 100% static system prompt, appending jailed workspace file-tool instructions
/// ONLY when `--agent-workspace-tools` is enabled.
pub fn build_char_agent_system_prompt_with_workspace(
    workspace: &Path,
    allow_workspace_tools: bool,
) -> String {
    build_char_agent_system_prompt_for(workspace, allow_workspace_tools, false)
}

/// Build Inkblot's 100% static system prompt with explicit `experimental_base` mode.
pub fn build_char_agent_system_prompt_for(
    workspace: &Path,
    allow_workspace_tools: bool,
    _experimental_base: bool,
) -> String {
    let base = build_char_agent_system_prompt();
    if allow_workspace_tools {
        format!(
            "{base}\n\
             WORKSPACE FILE TOOLS ENABLED (`read`, `write`, `edit`, `ls`, `find`, `grep`; strictly path-jailed inside WORKSPACE ROOT, no shell execution).\n\
             WORKSPACE ROOT: {}",
            workspace.display()
        )
    } else {
        base
    }
}

/// Combined OpenAI tool schemas for Inkblot (`^W`): the 12 character-sculpting tools by
/// default, plus the 6 jailed workspace file tools (`read`, `write`, `edit`, `ls`, `find`, `grep`,
/// NEVER `bash`) ONLY when `allow_workspace_tools` is true (`--agent-workspace-tools`).
pub fn char_agent_all_tool_schemas(
    tools: &ToolRegistry,
    allow_workspace_tools: bool,
) -> Vec<Value> {
    char_agent_all_tool_schemas_for(tools, allow_workspace_tools, false)
}

/// Combined OpenAI tool schemas for Inkblot (`^W`) with explicit `experimental_base` mode.
pub fn char_agent_all_tool_schemas_for(
    tools: &ToolRegistry,
    allow_workspace_tools: bool,
    experimental_base: bool,
) -> Vec<Value> {
    let mut schemas = char_agent_tool_schemas_for(experimental_base);
    if allow_workspace_tools {
        schemas.extend(tools.workspace_tool_schemas());
    }
    schemas
}

/// OpenAI function-tool schemas for all 12 Inkblot sculpting tools (default Instruct-only mode).
pub fn char_agent_tool_schemas() -> Vec<Value> {
    char_agent_tool_schemas_for(false)
}

/// OpenAI function-tool schemas for all 12 Inkblot sculpting tools.
/// When `experimental_base` is `false`, `"target_trunk"` is omitted from `new_character` and
/// `set_identity` so Inkblot targets Instruct cleanly without exposing Base-trunk knobs.
pub fn char_agent_tool_schemas_for(experimental_base: bool) -> Vec<Value> {
    let all_axes: Vec<Value> = ALL_BASIS_AXES.iter().map(|s| json!(s)).collect();
    let archetypes: Vec<Value> = VOICE_ARCHETYPES.iter().map(|s| json!(s)).collect();

    let mut new_char_props = json!({
        "name": { "type": "string", "description": "Human display name for the new character" },
        "id": { "type": "string", "description": "Optional cartridge directory ID (defaults to slugified name)" },
        "description": { "type": "string", "description": "Concise character overview" }
    });
    if experimental_base {
        new_char_props["target_trunk"] = json!({
            "type": "string",
            "enum": ["instruct", "base"],
            "description": "Target Inkling trunk (defaults to current trunk or \"instruct\")"
        });
    }

    let mut set_id_props = json!({
        "name": { "type": "string", "description": "Human display name" },
        "id": { "type": "string", "description": "Cartridge directory ID (auto-slugified to a-z0-9_)" },
        "description": { "type": "string", "description": "Concise character overview" },
        "reset": { "type": "boolean", "description": "If true, start from a fresh blank CharacterSpec before applying these identity fields" }
    });
    let set_id_desc = if experimental_base {
        set_id_props["target_trunk"] = json!({
            "type": "string",
            "enum": ["instruct", "base"],
            "description": "Target Inkling trunk (\"instruct\" for Inkling-2-Mini Instruct; \"base\" for Inkling-2-Mini-Base with neutral turn_stem; legacy alias \"mini\" maps to \"instruct\")"
        });
        "Update the active character's identity fields (name, slugified id, description, target_trunk). Set reset=true to wipe anchors/pins/world/dials like new_character."
    } else {
        "Update the active character's identity fields (name, slugified id, description). Set reset=true to wipe anchors/pins/world/dials like new_character."
    };

    vec![
        json!({
            "type": "function",
            "function": {
                "name": "get_character_spec",
                "description": "Return the full current CharacterSpec JSON and the 8 built-in UCE voice archetypes.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "new_character",
                "description": "Start a brand-new blank CharacterSpec from scratch (clears previous anchors, UCE pins, world, custom pad, and resets dials to 0.0 without touching the previous character on disk). Call this FIRST whenever creating a new character.",
                "parameters": {
                    "type": "object",
                    "properties": new_char_props,
                    "required": ["name"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_identity",
                "description": set_id_desc,
                "parameters": {
                    "type": "object",
                    "properties": set_id_props
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_world",
                "description": "Update the character's World Envelope (era, role, fourth_wall, notes).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "era": { "type": "string", "description": "Setting era and place (e.g. '1492 Florence')" },
                        "role": { "type": "string", "description": "Social or professional role in-world" },
                        "fourth_wall": { "type": "string", "enum": ["strict", "permeable"], "description": "Whether character strictly rejects anachronisms/out-of-world premises" },
                        "notes": { "type": "string", "description": "Additional world rules or constraints" }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_dials",
                "description": "Set one or more of the 11 canonical resting dials (clamped to [-2.0, +2.0]; live pad axes also update pad_defaults).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dials": {
                            "type": "object",
                            "description": format!("Map of canonical axis name ({}) to float in [-2.0, +2.0]", ALL_BASIS_AXES.join(", ")),
                            "additionalProperties": { "type": "number" },
                            "x-canonical-axes": all_axes
                        }
                    },
                    "required": ["dials"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "add_dialogue_anchor",
                "description": "Append a gold (in-voice target) or anti_slop (cliché to push away from) dialogue anchor.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "kind": { "type": "string", "enum": ["gold", "anti_slop"] },
                        "user": { "type": "string", "description": "User prompt or context line" },
                        "reply": { "type": "string", "description": "Character reply line (authentic for gold, cliché for anti_slop)" }
                    },
                    "required": ["kind", "reply"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "remove_dialogue_anchor",
                "description": "Remove one dialogue anchor by 0-based index, or clear all anchors when clear_all=true.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "index": { "type": "integer", "minimum": 0, "description": "0-based sample index to remove" },
                        "clear_all": { "type": "boolean", "description": "If true, remove all dialogue anchors" }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "search_uce_concepts",
                "description": "Fuzzy-search the 3,964 UCE language_structure concepts and built-in archetypes to find real voice register concepts.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Search keywords (e.g. 'archaic', 'blunt', 'clinical', 'poetic')" },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 50, "description": "Maximum matches to return (default 12)" }
                    },
                    "required": ["query"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_uce_voice",
                "description": "Set or append UCE voice pins (built-in archetypes or '[id] description' concepts from search_uce_concepts).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pins": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "List of voice archetype names or '[id] description' concepts",
                            "x-archetypes": archetypes
                        },
                        "mode": { "type": "string", "enum": ["replace", "add"], "description": "Replace existing pins (default) or add to them" }
                    },
                    "required": ["pins"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_custom_pad",
                "description": "Configure the 4th live 2D XY custom pad (enabled flag, axis labels, and positive/negative anchor prompts). Always call with enabled=true when creating a new character, choosing two world/role-specific axes orthogonal to the preset pads (Warmth, Pushback, Economy, Rigor, Boldness, Candor).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "enabled": { "type": "boolean" },
                        "x_label": { "type": "string", "description": "X-axis label, e.g. 'Latinate ↔ Vernacular'" },
                        "x_positives": { "type": "array", "items": { "type": "string" } },
                        "x_negatives": { "type": "array", "items": { "type": "string" } },
                        "y_label": { "type": "string", "description": "Y-axis label, e.g. 'Apothecary ↔ Courtier'" },
                        "y_positives": { "type": "array", "items": { "type": "string" } },
                        "y_negatives": { "type": "array", "items": { "type": "string" } }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_v2_fields",
                "description": "Update Character Card V2 metadata fields (personality, scenario, creator_notes, post_history_instructions, alternate_greetings, creator, character_version).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "personality": { "type": "string" },
                        "scenario": { "type": "string" },
                        "creator_notes": { "type": "string" },
                        "post_history_instructions": { "type": "string" },
                        "alternate_greetings": { "type": "array", "items": { "type": "string" } },
                        "creator": { "type": "string" },
                        "character_version": { "type": "string" }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "synthesize_character",
                "description": "Save spec.json, compile the character cartridge asynchronously, and hot-reload it on the live server.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        }),
    ]
}

/// Execute one Inkblot tool synchronously against `&mut CharacterSpec` + UCE concepts
/// (default Instruct-only mode).
pub fn execute_char_tool(
    spec: &mut CharacterSpec,
    concepts: &[(usize, String)],
    name: &str,
    arguments_json: &str,
) -> ToolExecOutcome {
    execute_char_tool_for(spec, concepts, name, arguments_json, false)
}

/// Execute one Inkblot tool synchronously against `&mut CharacterSpec` + UCE concepts with
/// explicit `experimental_base` mode.
pub fn execute_char_tool_for(
    spec: &mut CharacterSpec,
    concepts: &[(usize, String)],
    name: &str,
    arguments_json: &str,
    experimental_base: bool,
) -> ToolExecOutcome {
    let args: Value = if arguments_json.trim().is_empty() {
        json!({})
    } else {
        match serde_json::from_str(arguments_json) {
            Ok(v) => v,
            Err(e) => {
                return ToolExecOutcome::err(name, format!("invalid JSON arguments: {e}"));
            }
        }
    };

    match name {
        "get_character_spec" => ToolExecOutcome {
            json_result: json!({
                "spec": spec,
                "voice_archetypes": VOICE_ARCHETYPES,
            })
            .to_string(),
            badge: "get_character_spec()".into(),
            mutated_spec: false,
            mutated_pad_defaults: false,
            trigger_synthesize: false,
            is_error: false,
        },
        "new_character" => exec_new_character(spec, &args, experimental_base),
        "set_identity" => exec_set_identity(spec, &args, experimental_base),
        "set_world" => exec_set_world(spec, &args),
        "set_dials" => exec_set_dials(spec, &args),
        "add_dialogue_anchor" => exec_add_dialogue_anchor(spec, &args),
        "remove_dialogue_anchor" => exec_remove_dialogue_anchor(spec, &args),
        "search_uce_concepts" => exec_search_uce_concepts(concepts, &args),
        "set_uce_voice" => exec_set_uce_voice(spec, &args),
        "set_custom_pad" => exec_set_custom_pad(spec, &args),
        "set_v2_fields" => exec_set_v2_fields(spec, &args),
        "synthesize_character" => {
            if spec.id.trim().is_empty() {
                spec.id = slugify_id(&spec.name);
            }
            if !experimental_base && spec.target_trunk == "base" {
                spec.target_trunk = "instruct".into();
            }
            ToolExecOutcome {
                json_result: json!({
                    "status": "synthesizing",
                    "id": spec.id,
                    "name": spec.name,
                })
                .to_string(),
                badge: "synthesize_character -> live!".into(),
                mutated_spec: false,
                mutated_pad_defaults: false,
                trigger_synthesize: true,
                is_error: false,
            }
        }
        other => ToolExecOutcome::err(other, format!("unknown character agent tool {other:?}")),
    }
}

fn exec_new_character(
    spec: &mut CharacterSpec,
    args: &Value,
    experimental_base: bool,
) -> ToolExecOutcome {
    let name = args
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if name.is_empty() {
        return ToolExecOutcome::err("new_character", "missing non-empty string argument 'name'");
    }
    let trunk = if let Some(t) = args.get("target_trunk").and_then(Value::as_str) {
        match t.trim().to_ascii_lowercase().as_str() {
            "instruct" | "mini" => "instruct".to_string(),
            "base" => {
                if experimental_base {
                    "base".to_string()
                } else {
                    return ToolExecOutcome::err(
                        "new_character",
                        "only Instruct trunk is enabled; launch inkpot studio with --experimental-use-inkling-base to target Inkling-2-Mini-Base",
                    );
                }
            }
            _ => {
                let expected = if experimental_base {
                    "\"instruct\" or \"base\""
                } else {
                    "\"instruct\""
                };
                return ToolExecOutcome::err(
                    "new_character",
                    format!("invalid target_trunk {t:?}; expected {expected}"),
                );
            }
        }
    } else if experimental_base && spec.target_trunk == "base" {
        "base".to_string()
    } else {
        "instruct".to_string()
    };

    let id = args
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(slugify_id)
        .unwrap_or_else(|| slugify_id(name));
    let description = args
        .get("description")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string();

    let mut fresh = CharacterSpec::default();
    fresh.id = id.clone();
    fresh.name = name.to_string();
    fresh.description = description;
    fresh.target_trunk = trunk.clone();
    *spec = fresh;

    ToolExecOutcome {
        json_result: json!({
            "status": "ok",
            "reset": true,
            "id": spec.id,
            "name": spec.name,
            "target_trunk": spec.target_trunk,
        })
        .to_string(),
        badge: format!("new_character({})", truncate_badge(&spec.name, 24)),
        mutated_spec: true,
        mutated_pad_defaults: true,
        trigger_synthesize: false,
        is_error: false,
    }
}

fn exec_set_identity(
    spec: &mut CharacterSpec,
    args: &Value,
    experimental_base: bool,
) -> ToolExecOutcome {
    let reset = args.get("reset").and_then(Value::as_bool).unwrap_or(false);
    let mut updated = Vec::new();
    let parsed_trunk = if let Some(trunk) = args.get("target_trunk").and_then(Value::as_str) {
        let t = match trunk.trim().to_ascii_lowercase().as_str() {
            "instruct" | "mini" => "instruct".to_string(),
            "base" => {
                if experimental_base {
                    "base".to_string()
                } else {
                    return ToolExecOutcome::err(
                        "set_identity",
                        "only Instruct trunk is enabled; launch inkpot studio with --experimental-use-inkling-base to target Inkling-2-Mini-Base",
                    );
                }
            }
            _ => {
                let expected = if experimental_base {
                    "\"instruct\" or \"base\" (legacy alias \"mini\")"
                } else {
                    "\"instruct\""
                };
                return ToolExecOutcome::err(
                    "set_identity",
                    format!("invalid target_trunk {trunk:?}; expected {expected}"),
                );
            }
        };
        Some(t)
    } else {
        None
    };

    if reset {
        let prev_trunk = spec.target_trunk.clone();
        let mut fresh = CharacterSpec::default();
        fresh.target_trunk = if experimental_base {
            prev_trunk
        } else {
            "instruct".into()
        };
        *spec = fresh;
        updated.push("reset");
    }
    if let Some(t) = parsed_trunk {
        spec.target_trunk = t;
        updated.push("target_trunk");
    }
    if let Some(name) = args.get("name").and_then(Value::as_str) {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            spec.name = trimmed.to_string();
            if reset && args.get("id").and_then(Value::as_str).is_none() {
                spec.id = slugify_id(trimmed);
            }
            updated.push("name");
        }
    }
    if let Some(id) = args.get("id").and_then(Value::as_str) {
        let slug = slugify_id(id);
        spec.id = slug;
        updated.push("id");
    }
    if let Some(desc) = args.get("description").and_then(Value::as_str) {
        spec.description = desc.trim().to_string();
        updated.push("description");
    }

    if updated.is_empty() {
        let msg = if experimental_base {
            "provide at least one of name, id, description, target_trunk"
        } else {
            "provide at least one of name, id, description"
        };
        return ToolExecOutcome::err("set_identity", msg);
    }

    let summary = if updated.contains(&"name") {
        format!("set_identity({})", truncate_badge(&spec.name, 26))
    } else {
        format!("set_identity({})", updated.join(", "))
    };
    ToolExecOutcome {
        json_result: json!({
            "status": "ok",
            "updated": updated,
            "id": spec.id,
            "name": spec.name,
            "target_trunk": spec.target_trunk,
        })
        .to_string(),
        badge: summary,
        mutated_spec: true,
        mutated_pad_defaults: reset,
        trigger_synthesize: false,
        is_error: false,
    }
}

fn exec_set_world(spec: &mut CharacterSpec, args: &Value) -> ToolExecOutcome {
    let mut updated = Vec::new();
    if let Some(fw) = args.get("fourth_wall").and_then(Value::as_str) {
        let f = fw.trim().to_ascii_lowercase();
        if !matches!(f.as_str(), "strict" | "permeable") {
            return ToolExecOutcome::err(
                "set_world",
                format!("invalid fourth_wall {fw:?}; expected \"strict\" or \"permeable\""),
            );
        }
        spec.world.fourth_wall = f;
        updated.push("fourth_wall");
    }
    if let Some(era) = args.get("era").and_then(Value::as_str) {
        spec.world.era = era.trim().to_string();
        updated.push("era");
    }
    if let Some(role) = args.get("role").and_then(Value::as_str) {
        spec.world.role = role.trim().to_string();
        updated.push("role");
    }
    if let Some(notes) = args.get("notes").and_then(Value::as_str) {
        spec.world.notes = notes.trim().to_string();
        updated.push("notes");
    }

    if updated.is_empty() {
        return ToolExecOutcome::err(
            "set_world",
            "provide at least one of era, role, fourth_wall, notes",
        );
    }

    let badge = if !spec.world.era.is_empty() {
        format!(
            "set_world({} · {})",
            truncate_badge(&spec.world.era, 20),
            spec.world.fourth_wall
        )
    } else {
        format!("set_world({})", updated.join(", "))
    };
    ToolExecOutcome {
        json_result: json!({
            "status": "ok",
            "updated": updated,
            "fourth_wall": spec.world.fourth_wall,
        })
        .to_string(),
        badge,
        mutated_spec: true,
        mutated_pad_defaults: false,
        trigger_synthesize: false,
        is_error: false,
    }
}

fn exec_set_dials(spec: &mut CharacterSpec, args: &Value) -> ToolExecOutcome {
    let Some(obj) = args.get("dials").and_then(Value::as_object) else {
        return ToolExecOutcome::err("set_dials", "missing object argument 'dials'");
    };
    if obj.is_empty() {
        return ToolExecOutcome::err("set_dials", "'dials' object cannot be empty");
    }

    let mut updated_axes = Vec::new();
    let mut clamped = Map::new();
    let mut unknown = Vec::new();
    let mut badge_parts = Vec::new();
    let mut mutated_pad = false;

    for (axis, val) in obj {
        if !ALL_BASIS_AXES.contains(&axis.as_str()) {
            unknown.push(axis.clone());
            continue;
        }
        let Some(num) = val.as_f64() else {
            return ToolExecOutcome::err(
                "set_dials",
                format!("dial {axis:?} value must be a number"),
            );
        };
        if !num.is_finite() {
            return ToolExecOutcome::err(
                "set_dials",
                format!("dial {axis:?} value must be finite"),
            );
        }
        spec.set_dial(axis, num as f32);
        let stored = spec.dial(axis);
        if KNOB_KEYS.contains(&axis.as_str()) {
            mutated_pad = true;
        }
        updated_axes.push(axis.clone());
        if (num as f32 - stored).abs() > 0.051 {
            clamped.insert(axis.clone(), json!(stored));
        }
        badge_parts.push(format!("{axis}={stored:+.1}"));
    }

    if updated_axes.is_empty() {
        return ToolExecOutcome {
            json_result: json!({
                "error": "no canonical dial axes provided",
                "unknown_axes": unknown,
                "canonical_axes": ALL_BASIS_AXES,
            })
            .to_string(),
            badge: "set_dials (invalid axis)".into(),
            mutated_spec: false,
            mutated_pad_defaults: false,
            trigger_synthesize: false,
            is_error: true,
        };
    }

    let badge = if badge_parts.len() <= 3 {
        format!("set_dials({})", badge_parts.join(", "))
    } else {
        format!(
            "set_dials({}, +{} more)",
            badge_parts[..2].join(", "),
            badge_parts.len() - 2
        )
    };
    let mut res = json!({
        "status": "ok",
        "updated": updated_axes,
        "count": updated_axes.len(),
    });
    if !clamped.is_empty() {
        res["clamped"] = Value::Object(clamped);
    }
    if !unknown.is_empty() {
        res["unknown_axes"] = json!(unknown);
    }

    ToolExecOutcome {
        json_result: res.to_string(),
        badge,
        mutated_spec: true,
        mutated_pad_defaults: mutated_pad,
        trigger_synthesize: false,
        is_error: false,
    }
}

fn exec_add_dialogue_anchor(spec: &mut CharacterSpec, args: &Value) -> ToolExecOutcome {
    let kind_raw = args.get("kind").and_then(Value::as_str).unwrap_or("gold");
    let kind = kind_raw.trim().to_ascii_lowercase();
    if !matches!(kind.as_str(), "gold" | "anti_slop") {
        return ToolExecOutcome::err(
            "add_dialogue_anchor",
            format!("invalid kind {kind_raw:?}; expected \"gold\" or \"anti_slop\""),
        );
    }
    let mut reply = args
        .get("reply")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    let mut user = args
        .get("user")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    // Resilient fallback observed in live Inkblot runs: if the model places an `anti_slop` cliché
    // inside `user` while leaving `reply` empty, promote it to `reply` so synthesis never fails.
    if reply.is_empty() && kind == "anti_slop" && !user.is_empty() {
        reply = std::mem::take(&mut user);
    }
    if reply.is_empty() {
        return ToolExecOutcome::err(
            "add_dialogue_anchor",
            "missing non-empty string argument 'reply'",
        );
    }

    let idx = spec.samples.len();
    spec.samples.push(DialogueSample {
        kind: kind.clone(),
        user,
        reply,
    });
    let tag = if kind == "gold" { "+GOLD" } else { "-ANTI-SLOP" };
    ToolExecOutcome {
        json_result: json!({
            "status": "ok",
            "index": idx,
            "kind": kind,
            "total_samples": spec.samples.len(),
        })
        .to_string(),
        badge: format!("add_dialogue_anchor({tag})"),
        mutated_spec: true,
        mutated_pad_defaults: false,
        trigger_synthesize: false,
        is_error: false,
    }
}

fn exec_remove_dialogue_anchor(spec: &mut CharacterSpec, args: &Value) -> ToolExecOutcome {
    if args.get("clear_all").and_then(Value::as_bool) == Some(true) {
        let removed = spec.samples.len();
        spec.samples.clear();
        return ToolExecOutcome {
            json_result: json!({
                "status": "ok",
                "cleared": removed,
                "total_samples": 0,
            })
            .to_string(),
            badge: format!("remove_dialogue_anchor(clear {removed})"),
            mutated_spec: removed > 0,
            mutated_pad_defaults: false,
            trigger_synthesize: false,
            is_error: false,
        };
    }

    let Some(idx_u64) = args.get("index").and_then(Value::as_u64) else {
        return ToolExecOutcome::err(
            "remove_dialogue_anchor",
            "provide 'index' (0-based integer) or clear_all=true",
        );
    };
    let idx = idx_u64 as usize;
    if idx >= spec.samples.len() {
        return ToolExecOutcome::err(
            "remove_dialogue_anchor",
            format!("index {idx} out of range (have {} samples)", spec.samples.len()),
        );
    }
    let removed = spec.samples.remove(idx);
    ToolExecOutcome {
        json_result: json!({
            "status": "ok",
            "removed_index": idx,
            "removed_kind": removed.kind,
            "total_samples": spec.samples.len(),
        })
        .to_string(),
        badge: format!("remove_dialogue_anchor(#{idx})"),
        mutated_spec: true,
        mutated_pad_defaults: false,
        trigger_synthesize: false,
        is_error: false,
    }
}

fn exec_search_uce_concepts(concepts: &[(usize, String)], args: &Value) -> ToolExecOutcome {
    let query = args
        .get("query")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .unwrap_or(12)
        .clamp(1, 50) as usize;

    let matching_archetypes: Vec<&str> = VOICE_ARCHETYPES
        .iter()
        .copied()
        .filter(|arch| query.is_empty() || fuzzy_match_score(query, arch).is_some())
        .collect();

    let hits: Vec<String> = filter_language_structure(concepts, query, limit)
        .into_iter()
        .map(|(cid, desc)| format!("[{cid}] {desc}"))
        .collect();

    ToolExecOutcome {
        json_result: json!({
            "query": query,
            "matching_archetypes": matching_archetypes,
            "concepts": hits,
            "total_loaded_concepts": concepts.len(),
        })
        .to_string(),
        badge: format!(
            "search_uce_concepts(\"{}\" -> {} hits)",
            truncate_badge(query, 16),
            hits.len()
        ),
        mutated_spec: false,
        mutated_pad_defaults: false,
        trigger_synthesize: false,
        is_error: false,
    }
}

fn exec_set_uce_voice(spec: &mut CharacterSpec, args: &Value) -> ToolExecOutcome {
    let Some(arr) = args.get("pins").and_then(Value::as_array) else {
        return ToolExecOutcome::err("set_uce_voice", "missing array argument 'pins'");
    };
    let mode_raw = args.get("mode").and_then(Value::as_str).unwrap_or("replace");
    let mode = mode_raw.trim().to_ascii_lowercase();
    if !matches!(mode.as_str(), "replace" | "add") {
        return ToolExecOutcome::err(
            "set_uce_voice",
            format!("invalid mode {mode_raw:?}; expected \"replace\" or \"add\""),
        );
    }

    let mut incoming = Vec::new();
    for item in arr {
        if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
            if !incoming.iter().any(|x| x == s) {
                incoming.push(s.to_string());
            }
        }
    }

    if mode == "replace" {
        spec.uce_pins = incoming;
    } else {
        for p in incoming {
            if !spec.uce_pins.iter().any(|x| x == &p) {
                spec.uce_pins.push(p);
            }
        }
    }

    let n = spec.uce_pins.len();
    ToolExecOutcome {
        json_result: json!({
            "status": "ok",
            "mode": mode,
            "pin_count": n,
        })
        .to_string(),
        badge: format!("set_uce_voice({n} pin{})", if n == 1 { "" } else { "s" }),
        mutated_spec: true,
        mutated_pad_defaults: false,
        trigger_synthesize: false,
        is_error: false,
    }
}

fn exec_set_custom_pad(spec: &mut CharacterSpec, args: &Value) -> ToolExecOutcome {
    let mut updated = Vec::new();
    let explicit_enabled = args.get("enabled").and_then(Value::as_bool);
    if let Some(en) = explicit_enabled {
        spec.custom_pad.enabled = en;
        updated.push("enabled");
    }
    if let Some(xl) = args.get("x_label").and_then(Value::as_str) {
        spec.custom_pad.x_label = xl.trim().to_string();
        updated.push("x_label");
    }
    if let Some(yl) = args.get("y_label").and_then(Value::as_str) {
        spec.custom_pad.y_label = yl.trim().to_string();
        updated.push("y_label");
    }
    if let Some(v) = parse_str_array(args, "x_positives") {
        spec.custom_pad.x_positives = v;
        updated.push("x_positives");
    }
    if let Some(v) = parse_str_array(args, "x_negatives") {
        spec.custom_pad.x_negatives = v;
        updated.push("x_negatives");
    }
    if let Some(v) = parse_str_array(args, "y_positives") {
        spec.custom_pad.y_positives = v;
        updated.push("y_positives");
    }
    if let Some(v) = parse_str_array(args, "y_negatives") {
        spec.custom_pad.y_negatives = v;
        updated.push("y_negatives");
    }

    if updated.is_empty() {
        return ToolExecOutcome::err("set_custom_pad", "provide at least one custom_pad field");
    }
    // If the model populated custom pad axes/examples without explicitly passing `enabled`,
    // enable the custom pad automatically so it actually compiles into the cartridge.
    if explicit_enabled.is_none()
        && (!spec.custom_pad.x_label.is_empty()
            || !spec.custom_pad.y_label.is_empty()
            || !spec.custom_pad.x_positives.is_empty()
            || !spec.custom_pad.y_positives.is_empty())
    {
        spec.custom_pad.enabled = true;
    }

    let state = if spec.custom_pad.enabled { "on" } else { "off" };
    ToolExecOutcome {
        json_result: json!({
            "status": "ok",
            "enabled": spec.custom_pad.enabled,
            "updated": updated,
            "x_label": spec.custom_pad.x_label,
            "y_label": spec.custom_pad.y_label,
            "example_counts": {
                "x_pos": spec.custom_pad.x_positives.len(),
                "x_neg": spec.custom_pad.x_negatives.len(),
                "y_pos": spec.custom_pad.y_positives.len(),
                "y_neg": spec.custom_pad.y_negatives.len(),
            },
        })
        .to_string(),
        badge: format!("set_custom_pad({state})"),
        mutated_spec: true,
        mutated_pad_defaults: false,
        trigger_synthesize: false,
        is_error: false,
    }
}

fn exec_set_v2_fields(spec: &mut CharacterSpec, args: &Value) -> ToolExecOutcome {
    let mut updated = Vec::new();
    if let Some(s) = args.get("personality").and_then(Value::as_str) {
        spec.v2_extra.personality = s.trim().to_string();
        updated.push("personality");
    }
    if let Some(s) = args.get("scenario").and_then(Value::as_str) {
        spec.v2_extra.scenario = s.trim().to_string();
        updated.push("scenario");
    }
    if let Some(s) = args.get("creator_notes").and_then(Value::as_str) {
        spec.v2_extra.creator_notes = s.trim().to_string();
        updated.push("creator_notes");
    }
    if let Some(s) = args.get("post_history_instructions").and_then(Value::as_str) {
        spec.v2_extra.post_history_instructions = s.trim().to_string();
        updated.push("post_history_instructions");
    }
    if let Some(v) = parse_str_array(args, "alternate_greetings") {
        spec.v2_extra.alternate_greetings = v;
        updated.push("alternate_greetings");
    }
    if let Some(s) = args.get("creator").and_then(Value::as_str) {
        spec.v2_extra.creator = s.trim().to_string();
        updated.push("creator");
    }
    if let Some(s) = args.get("character_version").and_then(Value::as_str) {
        spec.v2_extra.character_version = s.trim().to_string();
        updated.push("character_version");
    }

    if updated.is_empty() {
        return ToolExecOutcome::err("set_v2_fields", "provide at least one V2 field");
    }

    let badge = if updated.len() <= 2 {
        format!("set_v2_fields({})", updated.join(", "))
    } else {
        format!("set_v2_fields({} fields)", updated.len())
    };
    ToolExecOutcome {
        json_result: json!({
            "status": "ok",
            "updated": updated,
            "count": updated.len(),
        })
        .to_string(),
        badge,
        mutated_spec: true,
        mutated_pad_defaults: false,
        trigger_synthesize: false,
        is_error: false,
    }
}

fn parse_str_array(args: &Value, key: &str) -> Option<Vec<String>> {
    args.get(key).and_then(Value::as_array).map(|arr| {
        arr.iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect()
    })
}

fn truncate_badge(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_concepts() -> Vec<(usize, String)> {
        vec![
            (58704, "Formal prose from older books, letters, and chronicles".into()),
            (59012, "Crisp technical imperatives and short diagnostic phrasing".into()),
            (60100, "Blunt skeptical interrogation with dry understatement".into()),
            (61234, "Colloquial harbor slang and weathered nautical idioms".into()),
        ]
    }

    #[test]
    fn system_prompt_is_static_with_spec_as_file_archetypes_and_dials() {
        let prompt_a = build_char_agent_system_prompt();
        let prompt_b = build_char_agent_system_prompt();
        assert_eq!(prompt_a, prompt_b, "system prompt must be 100% deterministic and static");
        assert!(prompt_a.contains("You are Inkblot"));
        assert!(prompt_a.contains("dramaturge"));
        assert!(prompt_a.contains("wardrobe-keeper"));
        assert!(prompt_a.contains("ZERO VOICE BLEED"));
        assert!(
            !prompt_a.contains("CURRENT CHARACTER SPEC"),
            "system prompt must not embed live spec JSON"
        );
        assert!(prompt_a.contains("get_character_spec"));
        assert!(prompt_a.contains("new_character"));
        for arch in VOICE_ARCHETYPES {
            assert!(prompt_a.contains(arch), "missing archetype {arch}");
        }
        for axis in ALL_BASIS_AXES {
            assert!(prompt_a.contains(axis), "missing axis {axis}");
        }
        assert!(prompt_a.contains("[-1.5, +1.5]"));
        assert!(prompt_a.contains("synthesize_character"));
        assert!(prompt_a.contains("REQUIRED on every new character"));
        assert!(prompt_a.contains("ALWAYS call `set_custom_pad`"));
        assert!(prompt_a.contains("NO OVERLAP WITH PRESET PADS"));
    }

    #[test]
    fn mutation_tools_return_compact_receipts_without_echoing_large_blobs() {
        let mut spec = CharacterSpec::default();
        let long_notes = "A".repeat(400);
        let r_world = execute_char_tool(
            &mut spec,
            &[],
            "set_world",
            &json!({"era":"1890 London","role":"Clockmaker","fourth_wall":"strict","notes":long_notes}).to_string(),
        );
        assert!(!r_world.is_error);
        let vw: Value = serde_json::from_str(&r_world.json_result).unwrap();
        assert_eq!(vw["status"], "ok");
        assert!(vw.get("world").is_none(), "set_world must not echo full world object");
        assert!(!r_world.json_result.contains(&long_notes));

        let r_uce = execute_char_tool(
            &mut spec,
            &[],
            "set_uce_voice",
            r#"{"pins":["terse_technical","[58704] Formal prose from older books, letters, and chronicles"],"mode":"replace"}"#,
        );
        assert!(!r_uce.is_error);
        let vu: Value = serde_json::from_str(&r_uce.json_result).unwrap();
        assert_eq!(vu["pin_count"], 2);
        assert!(vu.get("uce_pins").is_none(), "set_uce_voice must not echo pin descriptions");

        let long_ex = "The brass escapement ticks twice before the fog bell sounds on the river.";
        let r_pad = execute_char_tool(
            &mut spec,
            &[],
            "set_custom_pad",
            &json!({
                "enabled": true,
                "x_label": "Craft ↔ Mystery",
                "x_positives": [long_ex, long_ex],
                "x_negatives": [long_ex, long_ex],
                "y_label": "Workshop ↔ Street",
                "y_positives": [long_ex],
                "y_negatives": [long_ex],
            })
            .to_string(),
        );
        assert!(!r_pad.is_error);
        let vp: Value = serde_json::from_str(&r_pad.json_result).unwrap();
        assert_eq!(vp["status"], "ok");
        assert_eq!(vp["enabled"], true);
        assert_eq!(vp["example_counts"]["x_pos"], 2);
        assert!(vp.get("custom_pad").is_none(), "set_custom_pad must not echo full custom_pad");
        assert!(!r_pad.json_result.contains(long_ex));

        let long_v2 = "Detailed personality and scenario lore ".repeat(15);
        let r_v2 = execute_char_tool(
            &mut spec,
            &[],
            "set_v2_fields",
            &json!({"personality": long_v2, "scenario": long_v2}).to_string(),
        );
        assert!(!r_v2.is_error);
        let vv2: Value = serde_json::from_str(&r_v2.json_result).unwrap();
        assert_eq!(vv2["count"], 2);
        assert!(vv2.get("v2_extra").is_none(), "set_v2_fields must not echo full v2_extra");
        assert!(!r_v2.json_result.contains("Detailed personality"));

        // Explicit read tool MUST still return the full CharacterSpec!
        let r_get = execute_char_tool(&mut spec, &[], "get_character_spec", "{}");
        assert!(!r_get.is_error);
        let vg: Value = serde_json::from_str(&r_get.json_result).unwrap();
        assert_eq!(vg["spec"]["world"]["notes"], long_notes);
        assert_eq!(vg["spec"]["custom_pad"]["x_positives"][0], long_ex);
    }

    #[test]
    fn set_custom_pad_auto_enables_when_axes_provided_and_respects_explicit_false() {
        let mut spec = CharacterSpec::default();
        assert!(!spec.custom_pad.enabled);

        let r = execute_char_tool(
            &mut spec,
            &[],
            "set_custom_pad",
            r#"{"x_label":"Hearth ↔ Dread","x_positives":["Warm oven light"],"x_negatives":["Cold iron fog"],"y_label":"Playful ↔ Solemn","y_positives":["Light laugh"],"y_negatives":["Hushed vow"]}"#,
        );
        assert!(!r.is_error && r.mutated_spec);
        assert!(spec.custom_pad.enabled, "omitting enabled should auto-enable when axes are populated");
        assert_eq!(spec.custom_pad.x_label, "Hearth ↔ Dread");

        let r_off = execute_char_tool(&mut spec, &[], "set_custom_pad", r#"{"enabled":false}"#);
        assert!(!r_off.is_error && !spec.custom_pad.enabled);
    }

    #[test]
    fn schemas_cover_all_twelve_tools() {
        let schemas = char_agent_tool_schemas();
        assert_eq!(schemas.len(), 12);
        let names: Vec<&str> = schemas
            .iter()
            .map(|v| v["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            vec![
                "get_character_spec",
                "new_character",
                "set_identity",
                "set_world",
                "set_dials",
                "add_dialogue_anchor",
                "remove_dialogue_anchor",
                "search_uce_concepts",
                "set_uce_voice",
                "set_custom_pad",
                "set_v2_fields",
                "synthesize_character",
            ]
        );
    }

    #[test]
    fn new_character_wipes_previous_anchors_pins_world_and_custom_pad() {
        let mut spec = CharacterSpec::demo_orbital_salvage_engineer();
        assert!(!spec.samples.is_empty());
        assert!(!spec.uce_pins.is_empty());
        assert!(!spec.world.era.is_empty());
        assert!(spec.custom_pad.enabled);

        let r = execute_char_tool(
            &mut spec,
            &[],
            "new_character",
            r#"{"name":"Barnaby Gale","description":"Crusty 19th-century lighthouse keeper"}"#,
        );
        assert!(!r.is_error && r.mutated_spec && r.mutated_pad_defaults);
        assert_eq!(spec.id, "barnaby_gale");
        assert_eq!(spec.name, "Barnaby Gale");
        assert_eq!(spec.description, "Crusty 19th-century lighthouse keeper");
        assert!(spec.samples.is_empty(), "old anchors must be cleared");
        assert!(spec.uce_pins.is_empty(), "old UCE pins must be cleared");
        assert!(spec.world.era.is_empty(), "old world era must be cleared");
        assert!(spec.custom_pad.enabled == false, "old custom pad must be reset");
        assert_eq!(spec.dial("warmth"), 0.0);

        // Resilient anti_slop promotion when model puts cliché in `user` with empty `reply`
        let r_slop = execute_char_tool(
            &mut spec,
            &[],
            "add_dialogue_anchor",
            r#"{"kind":"anti_slop","reply":"","user":"Let's dive in"}"#,
        );
        assert!(!r_slop.is_error && r_slop.mutated_spec);
        assert_eq!(spec.samples.len(), 1);
        assert_eq!(spec.samples[0].kind, "anti_slop");
        assert_eq!(spec.samples[0].user, "");
        assert_eq!(spec.samples[0].reply, "Let's dive in");
    }

    #[test]
    fn all_eleven_char_agent_tools_execute_and_validate_cleanly() {
        let mut spec = CharacterSpec::default();
        let concepts = sample_concepts();

        // 1. get_character_spec
        let r1 = execute_char_tool(&mut spec, &concepts, "get_character_spec", "{}");
        assert!(!r1.is_error && !r1.mutated_spec);
        let v1: Value = serde_json::from_str(&r1.json_result).unwrap();
        assert_eq!(v1["voice_archetypes"].as_array().unwrap().len(), 8);
        assert_eq!(v1["spec"]["id"], "new_character");

        // 2. set_identity (auto-slugify + target_trunk validation)
        let bad_trunk = execute_char_tool(
            &mut spec,
            &concepts,
            "set_identity",
            r#"{"target_trunk":"giant"}"#,
        );
        assert!(bad_trunk.is_error && !bad_trunk.mutated_spec);
        // By default (experimental_base = false), "base" is rejected cleanly
        let blocked_base = execute_char_tool(
            &mut spec,
            &concepts,
            "set_identity",
            r#"{"target_trunk":"base"}"#,
        );
        assert!(blocked_base.is_error && !blocked_base.mutated_spec);
        assert!(blocked_base.json_result.contains("--experimental-use-inkling-base"));
        // With experimental_base = true, "base" is accepted
        let r2 = execute_char_tool_for(
            &mut spec,
            &concepts,
            "set_identity",
            r#"{"name":"Captain Maren","id":"Captain Maren!!","description":"North Sea harbor pilot","target_trunk":"base"}"#,
            true,
        );
        assert!(!r2.is_error && r2.mutated_spec);
        assert_eq!(spec.name, "Captain Maren");
        assert_eq!(spec.id, "captain_maren");
        assert_eq!(spec.description, "North Sea harbor pilot");
        assert_eq!(spec.target_trunk, "base");
        let r2_mini = execute_char_tool_for(
            &mut spec,
            &concepts,
            "set_identity",
            r#"{"target_trunk":"mini"}"#,
            true,
        );
        assert!(!r2_mini.is_error && r2_mini.mutated_spec);
        assert_eq!(spec.target_trunk, "instruct");
        let r2_inst = execute_char_tool_for(
            &mut spec,
            &concepts,
            "set_identity",
            r#"{"target_trunk":"instruct"}"#,
            true,
        );
        assert!(!r2_inst.is_error && r2_inst.mutated_spec);
        assert_eq!(spec.target_trunk, "instruct");

        // 3. set_world (fourth_wall validation)
        let bad_fw = execute_char_tool(
            &mut spec,
            &concepts,
            "set_world",
            r#"{"fourth_wall":"broken"}"#,
        );
        assert!(bad_fw.is_error);
        let r3 = execute_char_tool(
            &mut spec,
            &concepts,
            "set_world",
            r#"{"era":"1924 North Sea","role":"Harbor Pilot","fourth_wall":"permeable","notes":"Reads tides and barometers"}"#,
        );
        assert!(!r3.is_error && r3.mutated_spec);
        assert_eq!(spec.world.era, "1924 North Sea");
        assert_eq!(spec.world.fourth_wall, "permeable");

        // 4. set_dials (canonical validation, clamping [-2.0, +2.0], pad_defaults sync)
        let bad_dial = execute_char_tool(
            &mut spec,
            &concepts,
            "set_dials",
            r#"{"dials":{"nonexistent_axis":1.0}}"#,
        );
        assert!(bad_dial.is_error && !bad_dial.mutated_spec);
        let r4 = execute_char_tool(
            &mut spec,
            &concepts,
            "set_dials",
            r#"{"dials":{"warmth":3.5,"pushback":-2.9,"assistant_tether":-1.4,"bogus":0.5}}"#,
        );
        assert!(!r4.is_error && r4.mutated_spec && r4.mutated_pad_defaults);
        assert_eq!(spec.dial("warmth"), 2.0);
        assert_eq!(spec.pad_defaults["warmth"], 2.0);
        assert_eq!(spec.dial("pushback"), -2.0);
        assert_eq!(spec.pad_defaults["pushback"], -2.0);
        assert_eq!(spec.dial("assistant_tether"), -1.4);
        assert!(!spec.resting_dials.contains_key("bogus"));
        let v4: Value = serde_json::from_str(&r4.json_result).unwrap();
        assert_eq!(v4["unknown_axes"][0], "bogus");

        // 5. add_dialogue_anchor (gold + anti_slop + kind validation)
        let bad_kind = execute_char_tool(
            &mut spec,
            &concepts,
            "add_dialogue_anchor",
            r#"{"kind":"silver","user":"hi","reply":"yo"}"#,
        );
        assert!(bad_kind.is_error);
        let r5a = execute_char_tool(
            &mut spec,
            &concepts,
            "add_dialogue_anchor",
            r#"{"kind":"gold","user":"Ready to sail?","reply":"Not with that glass dropping; double the spring lines."}"#,
        );
        assert!(!r5a.is_error && r5a.mutated_spec);
        assert_eq!(r5a.badge, "add_dialogue_anchor(+GOLD)");
        let r5b = execute_char_tool(
            &mut spec,
            &concepts,
            "add_dialogue_anchor",
            r#"{"kind":"anti_slop","user":"Hi","reply":"How can I assist your maritime journey today?"}"#,
        );
        assert!(!r5b.is_error && r5b.mutated_spec);
        assert_eq!(r5b.badge, "add_dialogue_anchor(-ANTI-SLOP)");
        assert_eq!(spec.samples.len(), 2);

        // 6. remove_dialogue_anchor (index + clear_all)
        let bad_rm = execute_char_tool(
            &mut spec,
            &concepts,
            "remove_dialogue_anchor",
            r#"{"index":99}"#,
        );
        assert!(bad_rm.is_error);
        let r6a = execute_char_tool(
            &mut spec,
            &concepts,
            "remove_dialogue_anchor",
            r#"{"index":0}"#,
        );
        assert!(!r6a.is_error && r6a.mutated_spec);
        assert_eq!(spec.samples.len(), 1);
        let r6b = execute_char_tool(
            &mut spec,
            &concepts,
            "remove_dialogue_anchor",
            r#"{"clear_all":true}"#,
        );
        assert!(!r6b.is_error && r6b.mutated_spec);
        assert!(spec.samples.is_empty());

        // 7. search_uce_concepts
        let r7 = execute_char_tool(
            &mut spec,
            &concepts,
            "search_uce_concepts",
            r#"{"query":"older","limit":5}"#,
        );
        assert!(!r7.is_error && !r7.mutated_spec);
        let v7: Value = serde_json::from_str(&r7.json_result).unwrap();
        let hits = v7["concepts"].as_array().unwrap();
        assert!(!hits.is_empty());
        assert!(hits[0].as_str().unwrap().starts_with("[58704]"));

        // 8. set_uce_voice (replace & add modes)
        let r8a = execute_char_tool(
            &mut spec,
            &concepts,
            "set_uce_voice",
            r#"{"pins":["terse_technical"],"mode":"replace"}"#,
        );
        assert!(!r8a.is_error && r8a.mutated_spec);
        assert_eq!(spec.uce_pins, vec!["terse_technical"]);
        let r8b = execute_char_tool(
            &mut spec,
            &concepts,
            "set_uce_voice",
            r#"{"pins":["terse_technical","[61234] Colloquial harbor slang"],"mode":"add"}"#,
        );
        assert!(!r8b.is_error && r8b.mutated_spec);
        assert_eq!(
            spec.uce_pins,
            vec!["terse_technical", "[61234] Colloquial harbor slang"]
        );

        // 9. set_custom_pad
        let r9 = execute_char_tool(
            &mut spec,
            &concepts,
            "set_custom_pad",
            r#"{"enabled":true,"x_label":"Harbor ↔ Open Sea","x_positives":["Speak in sea-watch orders"],"x_negatives":["Speak in pier banter"],"y_label":"Calm ↔ Squall"}"#,
        );
        assert!(!r9.is_error && r9.mutated_spec);
        assert!(spec.custom_pad.enabled);
        assert_eq!(spec.custom_pad.x_label, "Harbor ↔ Open Sea");
        assert_eq!(spec.custom_pad.x_positives, vec!["Speak in sea-watch orders"]);
        assert_eq!(spec.custom_pad.y_label, "Calm ↔ Squall");

        // 10. set_v2_fields
        let r10 = execute_char_tool(
            &mut spec,
            &concepts,
            "set_v2_fields",
            r#"{"personality":"Salt-bitten and direct","scenario":"Fogbound pilot cutter","creator_notes":"Built with Inkblot","post_history_instructions":"Keep replies nautical","alternate_greetings":["Mind the swell.","Cast off."],"creator":"nina","character_version":"1.2"}"#,
        );
        assert!(!r10.is_error && r10.mutated_spec);
        assert_eq!(spec.v2_extra.personality, "Salt-bitten and direct");
        assert_eq!(spec.v2_extra.alternate_greetings.len(), 2);
        assert_eq!(spec.v2_extra.creator, "nina");
        assert_eq!(spec.v2_extra.character_version, "1.2");

        // 11. synthesize_character
        let r11 = execute_char_tool(&mut spec, &concepts, "synthesize_character", "{}");
        assert!(!r11.is_error && r11.trigger_synthesize);
        let v11: Value = serde_json::from_str(&r11.json_result).unwrap();
        assert_eq!(v11["status"], "synthesizing");
        assert_eq!(v11["id"], "captain_maren");
    }
}
