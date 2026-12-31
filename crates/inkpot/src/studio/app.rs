//! Application state, mouse-first & keyboard event handling, parallel A/B streaming modes,
//! searchable UCE voice picker, Character Switcher, Sandbox Tools drawer, synthesis, and export
//! modals for `inkpot studio`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{SystemTime, UNIX_EPOCH};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Rect;

use crate::synth::basis::VOICE_ARCHETYPES;
use crate::synth::uce::{
    filter_language_structure, fuzzy_match_score, load_language_structure_labels,
};

use super::char_agent::{
    AgentTurn, MAX_AGENT_TOOL_ROUNDS, build_char_agent_system_prompt_for,
    char_agent_all_tool_schemas_for, execute_char_tool_for,
};
use super::client::{
    ChatMsg, Client, ModelInfo, StreamChatReq, StreamEvent, StreamLane, ToolCallRecord,
};
use super::spec::{
    AGENT_POLICY_DIALS, CORE_DIALS, CharacterSpec, DialogueSample, KNOB_KEYS, PadTab,
    SynthOutcome, existing_knob_names, import_v2_card_path, load_or_init_spec, round_tenth,
    slugify_id, synthesize_character,
};
use super::tools::{MAX_TOOL_ROUNDS, ToolRegistry};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopFlow {
    Chat,
    Character,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatFocus {
    Composer,
    PadRail,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CharPane {
    Left,
    Right,
    Agent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbMode {
    BaseVsLive,
    SnapAVsLiveB,
    CharAVsCharB,
}

impl AbMode {
    pub const ALL: [AbMode; 3] = [
        AbMode::BaseVsLive,
        AbMode::SnapAVsLiveB,
        AbMode::CharAVsCharB,
    ];

    pub fn label(self) -> &'static str {
        match self {
            AbMode::BaseVsLive => "Unsteered vs Live",
            AbMode::SnapAVsLiveB => "Snap A vs Live B",
            AbMode::CharAVsCharB => "Char A vs Char B",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct KnobSnapshot {
    pub char_id: String,
    pub knobs: BTreeMap<String, f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportFmt {
    PeftVllm,
    PeftHf,
    Gguf,
    Inkpot,
    V2Json,
}

impl ExportFmt {
    pub const ALL: [ExportFmt; 5] = [
        ExportFmt::PeftVllm,
        ExportFmt::PeftHf,
        ExportFmt::Gguf,
        ExportFmt::Inkpot,
        ExportFmt::V2Json,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ExportFmt::PeftVllm => "peft-vllm",
            ExportFmt::PeftHf => "peft-hf",
            ExportFmt::Gguf => "gguf",
            ExportFmt::Inkpot => "inkpot",
            ExportFmt::V2Json => "v2-json",
        }
    }

    pub fn to_export_format(self) -> crate::export::Format {
        match self {
            ExportFmt::PeftVllm => crate::export::Format::PeftVllm,
            ExportFmt::PeftHf => crate::export::Format::PeftHf,
            ExportFmt::Gguf => crate::export::Format::Gguf,
            ExportFmt::Inkpot => crate::export::Format::Inkpot,
            ExportFmt::V2Json => crate::export::Format::V2Json,
        }
    }

    pub fn default_out(self, id: &str) -> String {
        match self {
            ExportFmt::PeftVllm => format!("exports/{id}-peft-vllm"),
            ExportFmt::PeftHf => format!("exports/{id}-peft-hf"),
            ExportFmt::Gguf => format!("exports/{id}.gguf"),
            ExportFmt::Inkpot => format!("exports/{id}-inkpot"),
            ExportFmt::V2Json => format!("exports/{id}.card.v2.json"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExportModal {
    pub format_idx: usize,
    pub out_path: String,
    pub include_tier_b: bool,
    pub editing_path: bool,
    pub result_msg: Option<Result<String, String>>,
}

#[derive(Clone, Debug)]
pub struct PromptModal {
    pub title: String,
    pub hint: String,
    pub input: String,
    pub cursor: usize,
    pub kind: PromptKind,
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptKind {
    ImportV2Card,
    NewCharacter,
    LoadCustomTools,
    EditField(EditTarget),
    AddAnchor { is_gold: bool },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EditTarget {
    Name,
    Id,
    Description,
    Era,
    Role,
    Notes,
    UceTags,
    CustomXLabel,
    CustomYLabel,
    SampleReply(usize),
    V2Personality,
    V2Scenario,
    V2CreatorNotes,
    V2PostHistory,
    V2Creator,
    V2Version,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CharSwitcherRow {
    Model(usize),
    NewCharacter,
}

#[derive(Clone, Debug)]
pub struct CharSwitcherModal {
    pub cursor: usize,
    pub rows: Vec<CharSwitcherRow>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UcePickerRow {
    Archetype(String),
    Concept {
        id: usize,
        label: String,
        pin: String,
    },
}

impl UcePickerRow {
    pub fn pin_value(&self) -> &str {
        match self {
            UcePickerRow::Archetype(s) => s.as_str(),
            UcePickerRow::Concept { pin, .. } => pin.as_str(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct UcePickerModal {
    pub query: String,
    pub cursor: usize,
    pub scroll: usize,
    pub all_concepts: Vec<(usize, String)>,
    pub filtered: Vec<UcePickerRow>,
}

impl UcePickerModal {
    pub fn new(all_concepts: Vec<(usize, String)>) -> Self {
        let mut m = Self {
            query: String::new(),
            cursor: 0,
            scroll: 0,
            all_concepts,
            filtered: Vec::new(),
        };
        m.rebuild_filter();
        m
    }

    pub fn rebuild_filter(&mut self) {
        let q = self.query.trim();
        let mut rows = Vec::new();
        for &arch in &VOICE_ARCHETYPES {
            if q.is_empty() || fuzzy_match_score(q, arch).is_some() {
                rows.push(UcePickerRow::Archetype(arch.to_string()));
            }
        }
        for (cid, desc) in filter_language_structure(&self.all_concepts, q, 200) {
            let pin = format!("[{cid}] {desc}");
            rows.push(UcePickerRow::Concept {
                id: cid,
                label: desc,
                pin,
            });
        }
        self.filtered = rows;
        if self.cursor >= self.filtered.len() {
            self.cursor = self.filtered.len().saturating_sub(1);
        }
        if self.scroll > self.cursor {
            self.scroll = self.cursor;
        }
    }
}

#[derive(Clone, Debug)]
pub struct ToolsModal {
    pub cursor: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdChangeModal {
    pub old_id: String,
    pub new_id: String,
    pub target_exists: bool,
    pub from_synth: bool,
    pub stay_in_char: bool,
}

#[derive(Clone, Debug)]
pub enum Modal {
    Export(ExportModal),
    Prompt(PromptModal),
    CharSwitcher(CharSwitcherModal),
    ConfirmDeleteCharacter { id: String, name: String },
    UcePicker(UcePickerModal),
    Tools(ToolsModal),
    IdChange(IdChangeModal),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModalAction {
    Close,
    Confirm,
    ExportFormat(usize),
    ExportToggleTierB,
    ExportEditPath,
    SelectCharRow(usize),
    RequestDeleteCharRow(usize),
    ConfirmDeleteChar,
    ToggleUceRow(usize),
    ToggleToolRow(usize),
    ToolPresetPi4,
    ToolPresetReadOnly,
    ToolPresetOffAll,
    LoadCustomTools,
    IdChangeRename,
    IdChangeCopy,
}

#[derive(Clone, Debug)]
pub struct ChatTurn {
    pub role: String, // "user" | "assistant" | "tool"
    pub speaker: String,
    pub thinking: String,
    pub thinking_tokens: usize,
    pub content: String,
    pub pinned: Option<&'static str>, // Some("gold") | Some("anti_slop")
    pub tool_calls: Vec<ToolCallRecord>,
    pub tool_call_id: Option<String>,
    pub badge: Option<String>,
    pub is_error: bool,
}

#[derive(Clone, Debug, Default)]
pub struct SplitCandidate {
    pub label: String,
    pub speaker_id: String,
    pub thinking: String,
    pub thinking_tokens: usize,
    pub content: String,
    pub streaming: bool,
    pub done: bool,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct SplitState {
    pub prompt: String,
    pub a: SplitCandidate,
    pub b: SplitCandidate,
}

/// One isolated conversation thread belonging to a single character.
#[derive(Clone, Debug, Default)]
pub struct Thread {
    pub id: u64,
    pub title: String,
    pub turns: Vec<ChatTurn>,
    pub compacted_from: usize,
    pub last_prompt_tokens: usize,
    pub last_usage_prompt_chars: usize,
    pub chat_scroll: u16,
    pub composer: String,
    pub composer_cursor: usize,
    pub split: Option<SplitState>,
}

impl Thread {
    pub fn new(id: u64, title: impl Into<String>) -> Self {
        Self {
            id,
            title: title.into(),
            ..Default::default()
        }
    }

    pub fn message_count(&self) -> usize {
        self.turns
            .iter()
            .filter(|t| t.role == "user" || t.role == "assistant")
            .count()
    }

    pub fn display_title(&self, slot_idx: usize) -> String {
        if !self.title.trim().is_empty() {
            return self.title.clone();
        }
        if let Some(first_user) = self.turns.iter().find(|t| t.role == "user") {
            let first_line = first_user
                .content
                .lines()
                .next()
                .unwrap_or("")
                .trim();
            if !first_line.is_empty() {
                return first_line.to_string();
            }
        }
        format!("Thread {}", slot_idx + 1)
    }
}

#[derive(Clone, Debug)]
pub struct Telemetry {
    pub cartridge_mb: f64,
    pub tok_per_sec: f64,
    pub spec_tpc: Option<f64>,
    pub kv_tokens: usize,
    pub drift: f64,
    pub slop_pct: u32,
}

impl Default for Telemetry {
    fn default() -> Self {
        Self {
            cartridge_mb: 0.0,
            tok_per_sec: 0.0,
            spec_tpc: None,
            kv_tokens: 0,
            drift: 0.0,
            slop_pct: 0,
        }
    }
}

/// Items on the Left pane of `[CHARACTER]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LeftItem {
    Name,
    Id,
    Description,
    Trunk,
    Dial(&'static str),
    ToggleAgentPolicy,
    Era,
    Role,
    FourthWall,
    Notes,
    ToggleV2Fields,
    V2Personality,
    V2Scenario,
    V2CreatorNotes,
    V2PostHistory,
    V2Creator,
    V2Version,
    V2CountsInfo,
}

/// Items on the Right pane of `[CHARACTER]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RightItem {
    UceVoice,
    Sample(usize),
    AddGold,
    AddAntiSlop,
    CustomEnabled,
    CustomXLabel,
    CustomYLabel,
}

/// Interactive hit-test rectangles recorded during each `ui::render` frame for full mouse-first support.
#[derive(Clone, Debug, Default)]
pub struct LayoutHits {
    pub tab_chat: Rect,
    pub tab_character: Rect,
    pub threads_rail_area: Rect,
    pub thread_char_rows: Vec<(Rect, usize)>,
    pub thread_rows: Vec<(Rect, usize)>,
    pub btn_new_thread: Rect,
    pub btn_clear_thread: Rect,
    pub composer: Rect,
    pub chat_area: Rect,
    pub think_pills: Vec<Rect>,
    pub pad_rect: Rect,
    pub pad_tabs: [Rect; 4],
    pub char_selector: Rect,
    pub btn_new_char: Rect,
    pub btn_pin_gold: Rect,
    pub btn_pin_slop: Rect,
    pub btn_retake: Rect,
    pub btn_keep_a: Rect,
    pub btn_keep_b: Rect,
    pub btn_ab_modes: [Rect; 3],
    pub btn_ab_action: Rect,
    pub btn_ab_toggle: Rect,
    pub btn_tools: Rect,
    pub btn_export: Rect,
    pub btn_eco_lush: Rect,
    pub btn_eco_crisp: Rect,
    pub btn_eco_terse: Rect,
    pub btn_synth: Rect,
    pub btn_import: Rect,
    pub btn_char_agent_toggle: Rect,
    pub btn_agent_chat_jump: Rect,
    pub btn_agent_synth_chat: Rect,
    pub char_tab_anchors: Rect,
    pub char_tab_agent: Rect,
    pub char_left_pane: Rect,
    pub char_right_pane: Rect,
    pub char_agent_pane: Rect,
    pub char_agent_composer: Rect,
    pub char_left_rows: Vec<(Rect, LeftItem)>,
    pub char_sliders: Vec<(Rect, &'static str)>,
    pub char_right_rows: Vec<(Rect, RightItem)>,
    pub char_anchor_deletes: Vec<(Rect, usize)>,
    pub modal_rect: Rect,
    pub modal_hits: Vec<(Rect, ModalAction)>,
}

pub enum BgMsg {
    Stream(StreamEvent),
    SynthDone(Result<(SynthOutcome, Vec<ModelInfo>), String>),
    CharactersReloaded(Result<Vec<ModelInfo>, String>),
}

/// Combined L2 norm threshold across all active pad knobs above which multi-pad stacking enters
/// the `HOT` overdrive zone (beyond the calibrated linear operating envelope).
pub const MULTI_PAD_HOT_NORM: f32 = 2.2;

/// Returns true when the 2D pad position is in the subtle overdrive (`HOT`) zone.
pub fn is_pad_overdrive(x: f32, y: f32) -> bool {
    (x * x + y * y).sqrt() > 1.45 || x.abs() > 1.5 || y.abs() > 1.5
}

/// Saved per-character Inkblot conversation state.
#[derive(Clone, Debug, Default)]
pub struct AgentThreadState {
    pub turns: Vec<AgentTurn>,
    pub compacted_from: usize,
    pub last_prompt_tokens: usize,
    pub last_usage_prompt_chars: usize,
    pub last_spec_id: String,
    pub last_spec_hash: u64,
}

/// Chunked compaction policy: stay 100% append-only until estimated prompt tokens cross 85% of
/// `max_ctx` (or `max_ctx - 2048`, whichever is tighter), then compact in one chunk down to ~40%
/// at clean user-turn boundaries so KV-cache prefixes stay intact between compactions.
pub const COMPACT_TRIGGER_PCT: usize = 85;
pub const COMPACT_TARGET_PCT: usize = 40;
pub const COMPACT_HEADROOM_RESERVE: usize = 2048;
pub const INKBLOT_COMPACT_NOTE: &str =
    "[Earlier sculpting turns compacted — call get_character_spec if you need the full live spec.]";

/// Conservative char-to-token estimator (`ceil(chars / 3)`) so compaction always fires BEFORE
/// the server's `prompt.len() >= max_ctx` HTTP 400 check.
pub(crate) fn estimate_tokens_from_chars(chars: usize) -> usize {
    chars.saturating_add(2) / 3
}

/// Prompt-token threshold at which chunked compaction triggers (`min(85% of max_ctx, max_ctx - 2048)`).
pub(crate) fn compaction_threshold(max_ctx: usize) -> usize {
    let pct85 = (max_ctx.saturating_mul(COMPACT_TRIGGER_PCT)) / 100;
    let reserve = COMPACT_HEADROOM_RESERVE.min(max_ctx / 2);
    pct85.min(max_ctx.saturating_sub(reserve))
}

/// Target prompt-token budget after a chunked compaction (`~40% of max_ctx`).
pub(crate) fn compaction_target(max_ctx: usize) -> usize {
    (max_ctx.saturating_mul(COMPACT_TARGET_PCT)) / 100
}

fn tool_calls_wire_chars(tool_calls: &[ToolCallRecord]) -> usize {
    tool_calls
        .iter()
        .map(|tc| tc.id.len() + tc.name.len() + tc.arguments.len() + 32)
        .sum()
}

fn chat_turn_wire_chars(t: &ChatTurn) -> usize {
    if t.role == "assistant" && t.content.is_empty() && t.tool_calls.is_empty() {
        return 0;
    }
    let name_len = if t.role == "tool" {
        t.speaker.len() + 8
    } else {
        0
    };
    t.content.len() + 24 + name_len + tool_calls_wire_chars(&t.tool_calls)
}

fn agent_turn_wire_chars(t: &AgentTurn) -> usize {
    if t.role == "assistant" && t.content.is_empty() && t.tool_calls.is_empty() {
        return 0;
    }
    let content_len = if t.role == "user" {
        t.wire_content.as_deref().unwrap_or(&t.content).len()
    } else {
        t.content.len()
    };
    let name_len = if t.role == "tool" {
        t.speaker.len() + 8
    } else {
        0
    };
    content_len + 24 + name_len + tool_calls_wire_chars(&t.tool_calls)
}

/// Decide whether to advance `compacted_from` to a clean `"user"` turn-group boundary.
/// Returns `None` while estimated prompt tokens remain below `compaction_threshold(max_ctx)`
/// (keeping the wire payload 100% append-only for KV-cache prefix reuse).
#[allow(clippy::too_many_arguments)]
fn plan_chunked_compaction<F, G>(
    len: usize,
    role_of: F,
    wire_chars_of: G,
    compacted_from: usize,
    fixed_overhead_chars: usize,
    boundary_note_chars: usize,
    max_ctx: usize,
    last_prompt_tokens: usize,
    last_usage_prompt_chars: usize,
) -> Option<usize>
where
    F: Fn(usize) -> &'static str,
    G: Fn(usize) -> usize,
{
    if max_ctx < 16 || len == 0 {
        return None;
    }
    let start = compacted_from.min(len);
    let mut active_chars = fixed_overhead_chars;
    if start > 0 {
        active_chars = active_chars.saturating_add(boundary_note_chars);
    }
    for i in start..len {
        active_chars = active_chars.saturating_add(wire_chars_of(i));
    }

    let est_tokens = if last_prompt_tokens > 0 && active_chars >= last_usage_prompt_chars {
        last_prompt_tokens.saturating_add(estimate_tokens_from_chars(
            active_chars - last_usage_prompt_chars,
        ))
    } else {
        estimate_tokens_from_chars(active_chars)
    };

    if est_tokens < compaction_threshold(max_ctx) {
        return None;
    }

    let last_user_idx = (start..len).rev().find(|&i| role_of(i) == "user")?;
    if last_user_idx <= start {
        return None;
    }

    // Build suffix character totals so each candidate user-turn boundary is evaluated in O(1).
    let mut suffix_chars = vec![0usize; len + 1];
    for i in (start..len).rev() {
        suffix_chars[i] = suffix_chars[i + 1].saturating_add(wire_chars_of(i));
    }

    let target = compaction_target(max_ctx);
    let mut chosen = last_user_idx;
    for cand in (start + 1)..=last_user_idx {
        if role_of(cand) != "user" {
            continue;
        }
        let kept_chars = fixed_overhead_chars
            .saturating_add(boundary_note_chars)
            .saturating_add(suffix_chars[cand]);
        let heur = estimate_tokens_from_chars(kept_chars);
        let scaled = if last_prompt_tokens > 0 && last_usage_prompt_chars > 0 {
            ((kept_chars as u128).saturating_mul(last_prompt_tokens as u128)
                / (last_usage_prompt_chars as u128)) as usize
        } else {
            0
        };
        if heur.max(scaled) <= target {
            chosen = cand;
            break;
        }
    }

    (chosen > start).then_some(chosen)
}

pub(crate) const MRU_FILENAME: &str = ".inkpot-mru.json";

/// Load persisted `<characters_dir>/.inkpot-mru.json` mapping `character_id -> unix_timestamp_ms`.
/// Returns an empty map if the file is missing, unreadable, or malformed.
pub(crate) fn load_mru_map(characters_dir: &Path) -> BTreeMap<String, u64> {
    let path = characters_dir.join(MRU_FILENAME);
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return BTreeMap::new();
    };
    serde_json::from_str::<BTreeMap<String, u64>>(&raw).unwrap_or_default()
}

/// Best-effort atomic write of `<characters_dir>/.inkpot-mru.json`.
/// Silently ignores errors (such as missing or read-only directories).
pub(crate) fn save_mru_map(characters_dir: &Path, map: &BTreeMap<String, u64>) {
    if !characters_dir.is_dir() {
        return;
    }
    let Ok(mut body) = serde_json::to_string_pretty(map) else {
        return;
    };
    body.push('\n');
    let tmp = characters_dir.join(format!("{MRU_FILENAME}.tmp"));
    let dst = characters_dir.join(MRU_FILENAME);
    if std::fs::write(&tmp, body).is_ok() && std::fs::rename(&tmp, &dst).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

fn path_mtime_ms(p: &Path) -> u64 {
    std::fs::metadata(p)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
}

/// Return the newest mtime (unix epoch ms) among `characters_dir/<id>/spec.json`,
/// `characters_dir/<id>/character.json`, and `characters_dir/<id>` itself (0 if unreadable).
pub(crate) fn character_disk_mtime_ms(characters_dir: &Path, id: &str) -> u64 {
    if id.is_empty() {
        return 0;
    }
    let dir = characters_dir.join(id);
    path_mtime_ms(&dir)
        .max(path_mtime_ms(&dir.join("spec.json")))
        .max(path_mtime_ms(&dir.join("character.json")))
}

/// Deterministic FNV-1a 64-bit fingerprint of a `CharacterSpec` JSON serialization so Inkblot can
/// detect UI-side spec edits without embedding the live spec into the system prompt.
pub(crate) fn spec_fingerprint(spec: &CharacterSpec) -> u64 {
    let bytes = serde_json::to_vec(spec).unwrap_or_default();
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Complete `inkpot studio` application state.
pub struct App {
    pub should_quit: bool,
    pub flow: TopFlow,
    pub chat_focus: ChatFocus,
    pub ab_split: bool,
    pub ab_mode: AbMode,
    pub ab_snap_a: Option<KnobSnapshot>,
    pub ab_char_a_idx: usize,
    pub show_thinking: bool,

    // Server & characters
    pub client: Option<Client>,
    pub server_trunk: String,
    pub experimental_base: bool,
    pub server_max_ctx: usize,
    pub health_characters: Vec<String>,
    pub agent_client: Option<Client>,
    pub agent_model: String,
    pub agent_model_override: Option<String>,
    pub agent_workspace_tools: bool,
    pub characters_dir: PathBuf,
    pub base_model_id: String,
    pub models: Vec<ModelInfo>,
    pub mru_map: BTreeMap<String, u64>,
    pub last_mru_ms: u64,
    pub active_char_idx: usize,
    pub char_version: u32,

    // Live pad state (all 8 canonical knobs in [-2.0, +2.0])
    pub active_pad: PadTab,
    pub knobs: BTreeMap<String, f32>,
    pub pad_dragging: bool,

    // Conversation, isolated per-character threads, tools, & A/B split state
    pub show_threads_rail: bool,
    pub char_threads: BTreeMap<String, Vec<Thread>>,
    pub active_thread_char_id: String,
    pub active_thread_idx: BTreeMap<String, usize>,
    pub next_thread_id: u64,
    pub turns: Vec<ChatTurn>,
    pub chat_compacted_from: usize,
    pub chat_last_prompt_tokens: usize,
    pub chat_last_usage_prompt_chars: usize,
    pub chat_pending_wire_chars: usize,
    pub split: Option<SplitState>,
    pub tools: ToolRegistry,
    pub tool_rounds_used: usize,
    pub composer: String,
    pub composer_cursor: usize,
    pub last_chat_composer_width: usize,
    pub last_agent_composer_width: usize,
    pub last_prompt_input_width: usize,
    pub chat_scroll: u16,
    pub streaming_single: bool,
    pub active_cancel: Option<Arc<AtomicBool>>,

    // Character workbench state
    pub spec: CharacterSpec,
    pub loaded_char_id: Option<String>,
    pub dirty: bool,
    pub char_pane: CharPane,
    pub left_cursor: usize,
    pub right_cursor: usize,
    pub left_scroll: u16,
    pub right_scroll: u16,
    pub show_agent_policy: bool,
    pub show_v2_fields: bool,
    pub show_char_agent: bool,
    pub char_agent_tab_open: bool,
    pub last_char_width: u16,
    pub agent_turns: Vec<AgentTurn>,
    pub agent_compacted_from: usize,
    pub agent_last_prompt_tokens: usize,
    pub agent_last_usage_prompt_chars: usize,
    pub agent_pending_wire_chars: usize,
    pub agent_histories: BTreeMap<String, AgentThreadState>,
    pub agent_history_char_id: String,
    pub agent_last_spec_id: String,
    pub agent_last_spec_hash: u64,
    pub agent_composer: String,
    pub agent_composer_cursor: usize,
    pub agent_scroll: u16,
    pub agent_streaming: bool,
    pub agent_cancel: Option<Arc<AtomicBool>>,
    pub agent_tool_rounds_used: usize,
    pub agent_pending_after_synth: bool,
    pub just_synthesized_id: Option<String>,
    pub synth_stay_in_char: bool,
    pub cached_uce_concepts: Option<Vec<(usize, String)>>,
    pub slider_dragging: Option<(&'static str, Rect)>,
    pub synthesizing: bool,
    pub spinner_tick: usize,

    // Telemetry, toast status, modal, mouse hit rects
    pub telemetry: Telemetry,
    pub status_msg: Option<String>,
    pub modal: Option<Modal>,
    pub hits: LayoutHits,

    // Background channel for streaming SSE & async synthesis
    pub bg_tx: Sender<BgMsg>,
    pub bg_rx: Receiver<BgMsg>,
}

impl App {
    pub fn with_allow_bash(mut self, allow_bash: bool) -> Self {
        self.tools.set_allow_bash(allow_bash);
        self
    }

    pub fn with_agent_workspace_tools(mut self, allow: bool) -> Self {
        self.agent_workspace_tools = allow;
        self
    }

    pub fn with_experimental_base(mut self, allow: bool) -> Self {
        self.experimental_base = allow;
        self.clamp_char_cursors();
        self
    }

    pub fn with_agent_server(mut self, client: Client, model: String) -> Self {
        self.agent_client = Some(client);
        self.agent_model = if model.trim().is_empty() {
            "inkling-2-mini".into()
        } else {
            model
        };
        self
    }

    pub fn with_agent_model(mut self, model: String) -> Self {
        let trimmed = model.trim();
        if !trimmed.is_empty() {
            self.agent_model_override = Some(trimmed.to_string());
        }
        self
    }

    pub fn with_max_ctx(mut self, max_ctx: usize) -> Self {
        if self.client.is_none() && max_ctx >= 16 {
            self.server_max_ctx = max_ctx;
        }
        self
    }

    pub fn set_server_max_ctx(&mut self, max_ctx: usize) {
        if max_ctx >= 16 {
            self.server_max_ctx = max_ctx;
        }
    }

    pub fn is_agent_blocked_on_base(&self) -> bool {
        self.server_trunk == "base" && self.agent_client.is_none()
    }

    /// Resolved model ID sent for Inkblot (`^W`) completions: always stock `inkling-2-mini`
    /// Instruct on the local server unless explicitly overridden via `--agent-server` or
    /// `--agent-model`.
    pub fn char_agent_model_label(&self) -> &str {
        if self.agent_client.is_some() {
            &self.agent_model
        } else if let Some(ref ov) = self.agent_model_override {
            ov.as_str()
        } else {
            &self.base_model_id
        }
    }

    /// Compact status tag rendered beside `✦ Inkblot` in the UI (`inkling-2-mini`,
    /// `external · <model>`, or an explicit custom local `--agent-model` override).
    pub fn char_agent_status_tag(&self) -> String {
        if self.agent_client.is_some() {
            format!("external · {}", self.agent_model)
        } else if let Some(ref ov) = self.agent_model_override {
            ov.clone()
        } else {
            self.base_model_id.clone()
        }
    }

    pub fn new(client: Option<Client>, characters_dir: PathBuf, workspace: PathBuf) -> App {
        let (bg_tx, bg_rx) = mpsc::channel();
        let mut knobs = BTreeMap::new();
        for k in KNOB_KEYS {
            knobs.insert(k.to_string(), 0.0);
        }
        let mru_map = load_mru_map(&characters_dir);
        let last_mru_ms = mru_map.values().copied().max().unwrap_or(0);
        let mut app = App {
            should_quit: false,
            flow: TopFlow::Chat,
            chat_focus: ChatFocus::Composer,
            ab_split: false,
            ab_mode: AbMode::BaseVsLive,
            ab_snap_a: None,
            ab_char_a_idx: 0,
            show_thinking: false,
            client,
            server_trunk: "instruct".into(),
            experimental_base: false,
            server_max_ctx: 8192,
            health_characters: Vec::new(),
            agent_client: None,
            agent_model: "inkling-2-mini".into(),
            agent_model_override: None,
            agent_workspace_tools: false,
            characters_dir,
            base_model_id: "inkling-2-mini".into(),
            models: Vec::new(),
            mru_map,
            last_mru_ms,
            active_char_idx: 0,
            char_version: 1,
            active_pad: PadTab::Tone,
            knobs,
            pad_dragging: false,
            show_threads_rail: true,
            char_threads: BTreeMap::new(),
            active_thread_char_id: String::new(),
            active_thread_idx: BTreeMap::new(),
            next_thread_id: 1,
            turns: Vec::new(),
            chat_compacted_from: 0,
            chat_last_prompt_tokens: 0,
            chat_last_usage_prompt_chars: 0,
            chat_pending_wire_chars: 0,
            split: None,
            tools: ToolRegistry::with_workspace(workspace),
            tool_rounds_used: 0,
            composer: String::new(),
            composer_cursor: 0,
            last_chat_composer_width: 72,
            last_agent_composer_width: 50,
            last_prompt_input_width: 64,
            chat_scroll: 0,
            streaming_single: false,
            active_cancel: None,
            spec: CharacterSpec::default(),
            loaded_char_id: None,
            dirty: false,
            char_pane: CharPane::Left,
            left_cursor: 0,
            right_cursor: 0,
            left_scroll: 0,
            right_scroll: 0,
            show_agent_policy: false,
            show_v2_fields: false,
            show_char_agent: true,
            char_agent_tab_open: false,
            last_char_width: 128,
            agent_turns: Vec::new(),
            agent_compacted_from: 0,
            agent_last_prompt_tokens: 0,
            agent_last_usage_prompt_chars: 0,
            agent_pending_wire_chars: 0,
            agent_histories: BTreeMap::new(),
            agent_history_char_id: String::new(),
            agent_last_spec_id: String::new(),
            agent_last_spec_hash: 0,
            agent_composer: String::new(),
            agent_composer_cursor: 0,
            agent_scroll: 0,
            agent_streaming: false,
            agent_cancel: None,
            agent_tool_rounds_used: 0,
            agent_pending_after_synth: false,
            just_synthesized_id: None,
            synth_stay_in_char: false,
            cached_uce_concepts: None,
            slider_dragging: None,
            synthesizing: false,
            spinner_tick: 0,
            telemetry: Telemetry::default(),
            status_msg: None,
            modal: None,
            hits: LayoutHits::default(),
            bg_tx,
            bg_rx,
        };
        app.refresh_from_server_and_disk();
        app
    }

    /// Build a rich, populated Orbital Salvage Engineer ("Vex Calder") demo `App` for `--dump-screens` and visual tests.
    pub fn demo_live_chat() -> App {
        let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let mut app = App::new(None, PathBuf::from("characters"), ws);
        app.spec = CharacterSpec::demo_orbital_salvage_engineer();
        app.base_model_id = "inkling-2-mini".into();
        app.mru_map.clear();
        app.last_mru_ms = 0;
        app.models = vec![
            ModelInfo {
                id: "inkling-2-mini".into(),
                name: "Inkling 2 Mini (Unsteered)".into(),
                is_base: true,
                ..Default::default()
            },
            ModelInfo {
                id: app.spec.id.clone(),
                name: app.spec.name.clone(),
                description: app.spec.description.clone(),
                default_knobs: app.spec.pad_defaults.clone(),
                available_knobs: KNOB_KEYS.iter().map(|s| s.to_string()).collect(),
                has_tier_b: true,
                param_bytes: 5_770_000,
                is_base: false,
            },
            ModelInfo {
                id: "wandering_bard".into(),
                name: "Sylvienne".into(),
                description: "Wandering elven bard across quiet border towns".into(),
                available_knobs: KNOB_KEYS.iter().map(|s| s.to_string()).collect(),
                param_bytes: 5_770_000,
                is_base: false,
                ..Default::default()
            },
        ];
        app.active_char_idx = 1;
        app.ab_char_a_idx = 2;
        app.char_version = 4;
        app.knobs.insert("warmth".into(), -0.2);
        app.knobs.insert("pushback".into(), 0.9);
        app.knobs.insert("thinking_economy".into(), 0.0);
        app.knobs.insert("rigor".into(), 0.6);
        app.knobs.insert("boldness".into(), 0.4);
        app.knobs.insert("candor".into(), 0.5);
        app.knobs.insert("custom_x".into(), 0.3);
        app.knobs.insert("custom_y".into(), -0.1);
        app.telemetry = Telemetry {
            cartridge_mb: 5.5,
            tok_per_sec: 29.1,
            spec_tpc: None,
            kv_tokens: 3800,
            drift: 0.02,
            slop_pct: 0,
        };
        app.turns = vec![
            ChatTurn {
                role: "user".into(),
                speaker: "you".into(),
                thinking: String::new(),
                thinking_tokens: 0,
                content: "Vex, that derelict cargo barge is tumbling at 1.4 rpm—should we fire the main grapple now before it clears L4 shadow?".into(),
                pinned: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                badge: None,
                is_error: false,
            },
            ChatTurn {
                role: "assistant".into(),
                speaker: "orbital_salvage_engineer".into(),
                thinking: "1.4 rpm off-axis spin on a cargo hull will shear Bay 7's winch drum past 4 kN; push back cleanly with real delta-v and tether telemetry.".into(),
                thinking_tokens: 29,
                content: "Only if you want to explain to station insurance why Bay 7's winch drum sheared off at four kilonewtons. Off-axis roll at 1.4 rpm turns a dead cable into a guillotine. Send the cold-gas tug out to null the spin rate first, check the strain-gauge trace on rail two, and if the delta-v budget burns past our copper payout we let the hulk drift.".into(),
                pinned: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                badge: None,
                is_error: false,
            },
        ];
        app.active_thread_char_id = "orbital_salvage_engineer".into();
        app.char_threads.clear();
        app.char_threads.insert(
            "orbital_salvage_engineer".into(),
            vec![Thread::new(1, "")],
        );
        app.active_thread_idx
            .insert("orbital_salvage_engineer".into(), 0);
        app.next_thread_id = 2;
        app
    }

    pub fn demo_ab_split() -> App {
        let mut app = App::demo_live_chat();
        app.ab_split = true;
        app.ab_mode = AbMode::BaseVsLive;
        app.turns = vec![ChatTurn {
            role: "user".into(),
            speaker: "you".into(),
            thinking: String::new(),
            thinking_tokens: 0,
            content: "Let's override the interlocks and pull a heroic full-thrust capture right now—fortune favors the bold, right?".into(),
            pinned: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            badge: None,
            is_error: false,
        }];
        app.split = Some(SplitState {
            prompt: "Let's override the interlocks and pull a heroic full-thrust capture right now—fortune favors the bold, right?".into(),
            a: SplitCandidate {
                label: "A · UNSTEERED (inkling-2-mini)".into(),
                speaker_id: "inkling-2-mini".into(),
                thinking: String::new(),
                thinking_tokens: 0,
                content: "What an exciting high-stakes maneuver! While bold action can certainly pay off in space salvage, here are five key safety considerations to keep in mind before overriding the interlocks...".into(),
                streaming: false,
                done: true,
                error: None,
            },
            b: SplitCandidate {
                label: "B · LIVE (-0.2, +0.9)".into(),
                speaker_id: "orbital_salvage_engineer".into(),
                thinking: "Reject dramatic heroics and interlock bypass; keep it dry, telemetry-first, zero AI-slop checklist.".into(),
                thinking_tokens: 24,
                content: "Fortune favors whoever still has an intact airlock at shift change. Overriding the winch interlock on a spinning hull isn't bold—it's how Bay 4 lost a gantry crane in '81. Lock the breaker, pull transducer C-4's tension log, and wait ninety seconds for the cold-gas tug to kill the roll.".into(),
                streaming: false,
                done: true,
                error: None,
            },
        });
        app
    }

    pub fn demo_character_sheet() -> App {
        let mut app = App::demo_live_chat();
        app.flow = TopFlow::Character;
        app.dirty = true;
        app
    }

    pub fn demo_character_agent() -> App {
        let mut app = App::demo_character_sheet();
        app.dirty = false;
        app.just_synthesized_id = Some(app.spec.id.clone());
        app.health_characters = vec![
            app.spec.id.clone(),
            "wandering_bard".into(),
        ];
        app.show_char_agent = true;
        app.char_agent_tab_open = true;
        app.char_pane = CharPane::Agent;
        app.agent_history_char_id = app.spec.id.clone();
        let mut tool_turn = AgentTurn::assistant("inkblot");
        tool_turn.tool_calls = vec![
            ToolCallRecord {
                id: "call_demo_1".into(),
                name: "set_dials".into(),
                arguments: r#"{"dials":{"warmth":-0.2,"pushback":0.9,"candor":1.2}}"#.into(),
            },
            ToolCallRecord {
                id: "call_demo_2".into(),
                name: "add_dialogue_anchor".into(),
                arguments: r#"{"kind":"gold","user":"The bulkhead seal in corridor C is humming again.","reply":"Humming is bearing wear; hissing is an emergency. Pull transducer C-4 first."}"#.into(),
            },
            ToolCallRecord {
                id: "call_demo_3".into(),
                name: "set_uce_voice".into(),
                arguments: r#"{"pins":["terse_technical","anti_corporate_slop"],"mode":"replace"}"#.into(),
            },
            ToolCallRecord {
                id: "call_demo_4".into(),
                name: "synthesize_character".into(),
                arguments: "{}".into(),
            },
        ];
        let mut final_reply = AgentTurn::assistant("inkblot");
        final_reply.content = "Dialed Vex Calder's pushback (+0.9) and candor (+1.2), added a grounded gold anchor contrasting bearing hum against pressure leaks, pinned terse_technical + anti_corporate_slop, and queued live cartridge synthesis. Press Tab to audition in Chat.".into();
        app.agent_turns = vec![
            AgentTurn::user(
                "Make Vex Calder sharper and more skeptical of dramatic heroics, add a bulkhead telemetry anchor, and synthesize.",
            ),
            tool_turn,
            AgentTurn::tool(
                "set_dials",
                "call_demo_1",
                r#"{"status":"ok"}"#,
                "set_dials(warmth=-0.2, pushback=+0.9, +1 more)",
                true,
                false,
            ),
            AgentTurn::tool(
                "add_dialogue_anchor",
                "call_demo_2",
                r#"{"status":"ok"}"#,
                "add_dialogue_anchor(+GOLD)",
                true,
                false,
            ),
            AgentTurn::tool(
                "set_uce_voice",
                "call_demo_3",
                r#"{"status":"ok"}"#,
                "set_uce_voice(2 pins)",
                true,
                false,
            ),
            AgentTurn::tool(
                "synthesize_character",
                "call_demo_4",
                r#"{"status":"synthesizing"}"#,
                "synthesize_character -> live!",
                false,
                false,
            ),
            final_reply,
        ];
        app
    }

    fn pick_default_char_idx(models: &[ModelInfo]) -> usize {
        if let Some(pos) = models.iter().position(|m| !m.is_base) {
            return pos;
        }
        0
    }

    fn now_mru_ms(&mut self) -> u64 {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis().min(u64::MAX as u128) as u64)
            .unwrap_or(0);
        let max_map = self.mru_map.values().copied().max().unwrap_or(0);
        let max_disk = self
            .models
            .iter()
            .filter(|m| !m.is_base)
            .map(|m| character_disk_mtime_ms(&self.characters_dir, &m.id))
            .max()
            .unwrap_or(0);
        let prev_max = self.last_mru_ms.max(max_map).max(max_disk);
        let ts = now_ms.max(prev_max.saturating_add(1));
        self.last_mru_ms = ts;
        ts
    }

    /// Sort `self.models` so `is_base` models stay at index 0 and non-base characters are ordered
    /// by Most Recently Used / Modified descending (with `id` ascending as tie-breaker).
    /// Preserves both `active_char_idx` and `ab_char_a_idx` by character ID across the re-sort.
    pub fn sort_models_mru(&mut self) {
        if self.models.len() <= 1 {
            return;
        }
        let active_id = self.models.get(self.active_char_idx).map(|m| m.id.clone());
        let ab_a_id = self.models.get(self.ab_char_a_idx).map(|m| m.id.clone());

        let mut base_models: Vec<ModelInfo> = Vec::new();
        let mut char_models: Vec<ModelInfo> = Vec::new();
        for m in self.models.drain(..) {
            if m.is_base {
                base_models.push(m);
            } else {
                char_models.push(m);
            }
        }

        let mut scored: Vec<(u64, ModelInfo)> = char_models
            .into_iter()
            .map(|m| {
                let mru = self.mru_map.get(&m.id).copied().unwrap_or(0);
                let disk = character_disk_mtime_ms(&self.characters_dir, &m.id);
                (mru.max(disk), m)
            })
            .collect();
        scored.sort_by(|(sa, a), (sb, b)| sb.cmp(sa).then_with(|| a.id.cmp(&b.id)));

        self.models = base_models;
        self.models.extend(scored.into_iter().map(|(_, m)| m));

        if let Some(id) = active_id {
            if let Some(pos) = self.models.iter().position(|m| m.id == id) {
                self.active_char_idx = pos;
            }
        }
        if let Some(id) = ab_a_id {
            if let Some(pos) = self.models.iter().position(|m| m.id == id) {
                self.ab_char_a_idx = pos;
            }
        }
        self.clamp_ab_char_a();
    }

    /// Record a monotonic MRU timestamp for `id` and persist `.inkpot-mru.json` without re-sorting
    /// `self.models`. Returns `true` if `id` was a non-base character and was recorded.
    fn touch_character_mru_only(&mut self, id: &str) -> bool {
        let id = id.trim();
        if id.is_empty()
            || id == self.base_model_id
            || id == "base"
            || id == "__base__"
            || self.models.iter().any(|m| m.id == id && m.is_base)
        {
            return false;
        }
        let ts = self.now_mru_ms();
        self.mru_map.insert(id.to_string(), ts);
        save_mru_map(&self.characters_dir, &self.mru_map);
        true
    }

    /// Record a monotonic MRU timestamp for `id`, persist `.inkpot-mru.json`, and re-sort
    /// `self.models` so `id` moves to the top non-base slot without jumping active/A/B indices.
    pub fn touch_character_mru(&mut self, id: &str) {
        if self.touch_character_mru_only(id) {
            self.sort_models_mru();
        }
    }

    fn mark_spec_dirty(&mut self) {
        self.dirty = true;
        if let Some(id) = self.loaded_char_id.clone() {
            self.touch_character_mru(&id);
        }
    }

    pub fn refresh_from_server_and_disk(&mut self) {
        if let Some(c) = &self.client {
            if let Ok(h) = c.health() {
                if !h.model.is_empty() {
                    self.base_model_id = h.model;
                }
                self.server_trunk = if h.trunk.trim().eq_ignore_ascii_case("base") {
                    "base".into()
                } else {
                    "instruct".into()
                };
                if h.max_ctx >= 16 {
                    self.server_max_ctx = h.max_ctx;
                }
                self.health_characters = h.characters;
            }
            if let Ok(ms) = c.list_models() {
                if !ms.is_empty() {
                    let prev_had_non_base = self.models.iter().any(|m| !m.is_base);
                    let prev_active_id = if prev_had_non_base {
                        self.models.get(self.active_char_idx).map(|m| m.id.clone())
                    } else {
                        None
                    };
                    let prev_ab_a_id = self.models.get(self.ab_char_a_idx).map(|m| m.id.clone());
                    self.models = ms;
                    self.sort_models_mru();
                    if let Some(id) = prev_active_id {
                        if let Some(pos) = self.models.iter().position(|m| m.id == id) {
                            self.active_char_idx = pos;
                        } else {
                            self.active_char_idx = Self::pick_default_char_idx(&self.models);
                        }
                    } else if (self.models.len() > 1 && self.active_char_idx == 0)
                        || self.active_char_idx >= self.models.len()
                    {
                        self.active_char_idx = Self::pick_default_char_idx(&self.models);
                    }
                    if let Some(id) = prev_ab_a_id {
                        if let Some(pos) = self.models.iter().position(|m| m.id == id) {
                            self.ab_char_a_idx = pos;
                        }
                    }
                    self.clamp_ab_char_a();
                    self.sync_active_character();
                    return;
                }
            }
        }
        if self.models.is_empty() {
            self.models.push(ModelInfo {
                id: self.base_model_id.clone(),
                name: format!("{} (Base)", self.base_model_id),
                is_base: true,
                ..Default::default()
            });
            if let Ok(rd) = std::fs::read_dir(&self.characters_dir) {
                let mut dirs: Vec<PathBuf> = rd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_dir()
                            && !p
                                .file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.starts_with('.'))
                    })
                    .collect();
                dirs.sort();
                for d in dirs {
                    if let Some(id) = d.file_name().and_then(|n| n.to_str()) {
                        let sp = load_or_init_spec(&d, id);
                        let avail: Vec<String> = existing_knob_names(&d).into_iter().collect();
                        self.models.push(ModelInfo {
                            id: sp.id.clone(),
                            name: sp.name.clone(),
                            description: sp.description.clone(),
                            default_knobs: sp.pad_defaults.clone(),
                            available_knobs: avail,
                            has_tier_b: false,
                            param_bytes: 0,
                            is_base: false,
                        });
                    }
                }
            }
            self.sort_models_mru();
            if self.models.len() > 1 {
                self.active_char_idx = Self::pick_default_char_idx(&self.models);
            }
        } else {
            self.sort_models_mru();
        }
        self.clamp_ab_char_a();
        self.sync_active_character();
    }

    fn clamp_ab_char_a(&mut self) {
        if self.models.is_empty() {
            self.ab_char_a_idx = 0;
        } else if self.ab_char_a_idx >= self.models.len() {
            self.ab_char_a_idx = 0;
        }
    }

    pub fn active_model(&self) -> Option<&ModelInfo> {
        self.models.get(self.active_char_idx)
    }

    pub fn active_character_id(&self) -> &str {
        self.active_model()
            .map(|m| m.id.as_str())
            .unwrap_or(&self.base_model_id)
    }

    pub fn active_character_dir(&self) -> PathBuf {
        self.characters_dir.join(self.active_character_id())
    }

    fn ensure_threads_for(&mut self, char_id: &str) -> usize {
        let entry = self.char_threads.entry(char_id.to_string()).or_default();
        if entry.is_empty() {
            let tid = self.next_thread_id;
            self.next_thread_id += 1;
            entry.push(Thread::new(tid, ""));
        }
        let max_idx = entry.len() - 1;
        let idx = self
            .active_thread_idx
            .entry(char_id.to_string())
            .or_insert(0);
        if *idx > max_idx {
            *idx = max_idx;
        }
        *idx
    }

    /// Persist the currently live chat fields (`turns`, `chat_scroll`, `composer`, `split`)
    /// back into the active character's active `Thread` slot.
    pub fn save_active_thread(&mut self) {
        if self.active_thread_char_id.is_empty() {
            return;
        }
        let cid = self.active_thread_char_id.clone();
        let idx = self.ensure_threads_for(&cid);
        if let Some(list) = self.char_threads.get_mut(&cid) {
            if let Some(th) = list.get_mut(idx) {
                th.turns = std::mem::take(&mut self.turns);
                th.compacted_from = self.chat_compacted_from;
                th.last_prompt_tokens = self.chat_last_prompt_tokens;
                th.last_usage_prompt_chars = self.chat_last_usage_prompt_chars;
                th.chat_scroll = self.chat_scroll;
                th.composer = std::mem::take(&mut self.composer);
                th.composer_cursor = self.composer_cursor;
                th.split = self.split.take();
            }
        }
        self.chat_compacted_from = 0;
        self.chat_last_prompt_tokens = 0;
        self.chat_last_usage_prompt_chars = 0;
        self.chat_pending_wire_chars = 0;
        self.chat_scroll = 0;
        self.composer_cursor = 0;
        self.tool_rounds_used = 0;
    }

    /// Restore a character's active (or explicitly selected) isolated `Thread` into live fields.
    fn restore_active_thread(&mut self, char_id: &str, thread_idx: Option<usize>) {
        let default_idx = self.ensure_threads_for(char_id);
        let list_len = self
            .char_threads
            .get(char_id)
            .map(Vec::len)
            .unwrap_or(1);
        let idx = thread_idx.unwrap_or(default_idx).min(list_len.saturating_sub(1));
        self.active_thread_idx.insert(char_id.to_string(), idx);
        self.active_thread_char_id = char_id.to_string();
        if let Some(th) = self.char_threads.get_mut(char_id).and_then(|v| v.get_mut(idx)) {
            self.turns = std::mem::take(&mut th.turns);
            self.chat_compacted_from = th.compacted_from.min(self.turns.len());
            self.chat_last_prompt_tokens = th.last_prompt_tokens;
            self.chat_last_usage_prompt_chars = th.last_usage_prompt_chars;
            self.chat_pending_wire_chars = 0;
            self.chat_scroll = th.chat_scroll;
            self.composer = std::mem::take(&mut th.composer);
            self.composer_cursor = th.composer_cursor.min(self.composer.len());
            self.split = th.split.take();
        } else {
            self.turns.clear();
            self.chat_compacted_from = 0;
            self.chat_last_prompt_tokens = 0;
            self.chat_last_usage_prompt_chars = 0;
            self.chat_pending_wire_chars = 0;
            self.chat_scroll = 0;
            self.composer.clear();
            self.composer_cursor = 0;
            self.split = None;
        }
        self.tool_rounds_used = 0;
    }

    /// Switch live Chat state cleanly to `new_char_id`'s isolated thread list without ever
    /// leaking messages or split candidates across characters.
    pub fn switch_character_thread(&mut self, new_char_id: &str) {
        if new_char_id.is_empty() {
            return;
        }
        if self.active_thread_char_id == new_char_id {
            self.ensure_threads_for(new_char_id);
            return;
        }
        if self.streaming_single
            || self
                .split
                .as_ref()
                .is_some_and(|s| s.a.streaming || s.b.streaming)
        {
            self.cancel_streaming();
        }
        if !self.active_thread_char_id.is_empty() {
            self.save_active_thread();
        }
        self.restore_active_thread(new_char_id, None);
    }

    /// Append and activate a fresh empty thread for the active character ONLY.
    pub fn new_thread_for_active_character(&mut self) {
        let cid = self.active_character_id().to_string();
        if self.active_thread_char_id.is_empty() {
            self.active_thread_char_id = cid.clone();
            self.ensure_threads_for(&cid);
        } else if self.active_thread_char_id != cid {
            self.switch_character_thread(&cid);
        }
        if self.streaming_single
            || self
                .split
                .as_ref()
                .is_some_and(|s| s.a.streaming || s.b.streaming)
        {
            self.cancel_streaming();
        }
        self.save_active_thread();
        let tid = self.next_thread_id;
        self.next_thread_id += 1;
        let list = self.char_threads.entry(cid.clone()).or_default();
        list.push(Thread::new(tid, ""));
        let new_idx = list.len() - 1;
        self.restore_active_thread(&cid, Some(new_idx));
        self.chat_focus = ChatFocus::Composer;
        self.status_msg = Some(format!(
            "New thread #{} for {}",
            new_idx + 1,
            self.active_character_id()
        ));
    }

    /// Switch to thread `idx` belonging to the active character.
    pub fn select_thread_idx(&mut self, idx: usize) {
        let cid = self.active_character_id().to_string();
        if self.active_thread_char_id != cid {
            self.switch_character_thread(&cid);
        }
        let cur = self.active_thread_idx.get(&cid).copied().unwrap_or(0);
        let len = self.char_threads.get(&cid).map(Vec::len).unwrap_or(1);
        if idx >= len || idx == cur {
            return;
        }
        if self.streaming_single
            || self
                .split
                .as_ref()
                .is_some_and(|s| s.a.streaming || s.b.streaming)
        {
            self.cancel_streaming();
        }
        self.save_active_thread();
        self.restore_active_thread(&cid, Some(idx));
        self.chat_focus = ChatFocus::Composer;
        self.status_msg = Some(format!("Switched to Thread {}", idx + 1));
    }

    /// Cycle through threads of the active character (`delta = -1` prev, `+1` next).
    pub fn cycle_active_thread(&mut self, delta: isize) {
        let cid = self.active_character_id().to_string();
        let len = self.char_threads.get(&cid).map(Vec::len).unwrap_or(1);
        if len <= 1 {
            return;
        }
        let cur = self.active_thread_idx.get(&cid).copied().unwrap_or(0) as isize;
        let next = (cur + delta).rem_euclid(len as isize) as usize;
        self.select_thread_idx(next);
    }

    /// Clear ONLY the active thread of the active character (never touches other threads/characters).
    pub fn clear_active_thread(&mut self) {
        if self.streaming_single
            || self
                .split
                .as_ref()
                .is_some_and(|s| s.a.streaming || s.b.streaming)
        {
            self.cancel_streaming();
        }
        self.turns.clear();
        self.chat_compacted_from = 0;
        self.chat_last_prompt_tokens = 0;
        self.chat_last_usage_prompt_chars = 0;
        self.chat_pending_wire_chars = 0;
        self.split = None;
        self.chat_scroll = 0;
        self.tool_rounds_used = 0;
        self.status_msg = Some(format!("Cleared thread ({})", self.active_character_id()));
    }

    /// Delete the active thread if the active character has multiple threads; otherwise clear it.
    pub fn delete_or_clear_active_thread(&mut self) {
        let cid = self.active_character_id().to_string();
        if self.active_thread_char_id != cid {
            self.switch_character_thread(&cid);
        }
        let len = self.char_threads.get(&cid).map(Vec::len).unwrap_or(1);
        if len <= 1 {
            self.clear_active_thread();
            return;
        }
        if self.streaming_single
            || self
                .split
                .as_ref()
                .is_some_and(|s| s.a.streaming || s.b.streaming)
        {
            self.cancel_streaming();
        }
        let cur = self.active_thread_idx.get(&cid).copied().unwrap_or(0);
        if let Some(list) = self.char_threads.get_mut(&cid) {
            if cur < list.len() {
                list.remove(cur);
            }
        }
        let next_idx = cur.saturating_sub(1);
        self.turns.clear();
        self.chat_compacted_from = 0;
        self.chat_last_prompt_tokens = 0;
        self.chat_last_usage_prompt_chars = 0;
        self.chat_pending_wire_chars = 0;
        self.composer.clear();
        self.composer_cursor = 0;
        self.split = None;
        self.restore_active_thread(&cid, Some(next_idx));
        self.status_msg = Some(format!("Removed thread ({cid})"));
    }

    /// Total user + assistant messages across all threads of `char_id`.
    pub fn character_message_count(&self, char_id: &str) -> usize {
        let live_idx = self.active_thread_idx.get(char_id).copied().unwrap_or(0);
        let live_count = |turns: &[ChatTurn]| -> usize {
            turns
                .iter()
                .filter(|t| t.role == "user" || t.role == "assistant")
                .count()
        };
        let Some(list) = self.char_threads.get(char_id) else {
            return if self.active_thread_char_id == char_id {
                live_count(&self.turns)
            } else {
                0
            };
        };
        let mut total = 0usize;
        for (i, th) in list.iter().enumerate() {
            if self.active_thread_char_id == char_id && i == live_idx {
                total += live_count(&self.turns);
            } else {
                total += th.message_count();
            }
        }
        total
    }

    /// Summary rows `(idx, title, msg_count, is_active)` for the active character's threads.
    pub fn active_character_threads_summary(&self) -> Vec<(usize, String, usize, bool)> {
        let cid = self.active_character_id();
        let cur_idx = self.active_thread_idx.get(cid).copied().unwrap_or(0);
        let live_turns_count = self
            .turns
            .iter()
            .filter(|t| t.role == "user" || t.role == "assistant")
            .count();
        let live_title = |slot: usize| -> String {
            if let Some(first_user) = self.turns.iter().find(|t| t.role == "user") {
                let first_line = first_user.content.lines().next().unwrap_or("").trim();
                if !first_line.is_empty() {
                    return first_line.to_string();
                }
            }
            format!("Thread {}", slot + 1)
        };
        let Some(list) = self.char_threads.get(cid) else {
            return vec![(0, live_title(0), live_turns_count, true)];
        };
        if list.is_empty() {
            return vec![(0, live_title(0), live_turns_count, true)];
        }
        list.iter()
            .enumerate()
            .map(|(i, th)| {
                let is_active = self.active_thread_char_id == cid && i == cur_idx;
                if is_active {
                    let title = if !th.title.trim().is_empty() {
                        th.title.clone()
                    } else {
                        live_title(i)
                    };
                    (i, title, live_turns_count, true)
                } else {
                    (i, th.display_title(i), th.message_count(), false)
                }
            })
            .collect()
    }

    pub fn select_character_idx(&mut self, idx: usize) {
        if idx < self.models.len() {
            let target_id = self.models[idx].id.clone();
            self.switch_character_thread(&target_id);
            self.active_char_idx = idx;
            self.touch_character_mru(&target_id);
            self.sync_active_character();
            self.status_msg = Some(format!("Switched character → {}", self.active_character_id()));
        }
    }

    pub fn sync_active_character(&mut self) {
        let Some(m) = self.active_model().cloned() else {
            return;
        };
        if self.active_thread_char_id.is_empty() {
            self.active_thread_char_id = m.id.clone();
            self.ensure_threads_for(&m.id);
        } else if self.active_thread_char_id != m.id {
            self.switch_character_thread(&m.id);
        }
        let char_dir = self.characters_dir.join(&m.id);
        self.spec = load_or_init_spec(&char_dir, &m.id);
        if self.spec.name == self.spec.id && !m.name.is_empty() {
            self.spec.name = m.name.clone();
        }
        if self.spec.description.is_empty() && !m.description.is_empty() {
            self.spec.description = m.description.clone();
        }
        for k in KNOB_KEYS {
            let v = m
                .default_knobs
                .get(k)
                .copied()
                .or_else(|| self.spec.pad_defaults.get(k).copied())
                .unwrap_or(0.0);
            self.knobs.insert(k.to_string(), round_tenth(v.clamp(-2.0, 2.0)));
        }
        self.telemetry.cartridge_mb = m.param_bytes as f64 / (1024.0 * 1024.0);
        self.loaded_char_id = if !m.is_base && char_dir.is_dir() {
            Some(m.id.clone())
        } else {
            None
        };
        self.dirty = false;
        self.switch_agent_history_to(&self.spec.id.clone());
        self.clamp_char_cursors();
    }

    pub fn agent_edit_count(&self) -> usize {
        self.agent_turns
            .iter()
            .filter(|t| t.role == "tool" && t.mutated_spec)
            .count()
    }

    pub fn switch_agent_history_to(&mut self, new_char_id: &str) {
        if self.agent_history_char_id == new_char_id {
            return;
        }
        self.cancel_agent_streaming();
        if !self.agent_history_char_id.is_empty() {
            let old_turns = std::mem::take(&mut self.agent_turns);
            let old_compacted_from = std::mem::replace(&mut self.agent_compacted_from, 0);
            let old_last_prompt_tokens = std::mem::replace(&mut self.agent_last_prompt_tokens, 0);
            let old_last_usage_chars = std::mem::replace(&mut self.agent_last_usage_prompt_chars, 0);
            let old_spec_id = std::mem::take(&mut self.agent_last_spec_id);
            let old_spec_hash = std::mem::replace(&mut self.agent_last_spec_hash, 0);
            if old_turns.is_empty() {
                self.agent_histories.remove(&self.agent_history_char_id);
            } else {
                self.agent_histories.insert(
                    self.agent_history_char_id.clone(),
                    AgentThreadState {
                        turns: old_turns,
                        compacted_from: old_compacted_from,
                        last_prompt_tokens: old_last_prompt_tokens,
                        last_usage_prompt_chars: old_last_usage_chars,
                        last_spec_id: old_spec_id,
                        last_spec_hash: old_spec_hash,
                    },
                );
            }
        }
        if let Some(saved) = self.agent_histories.get(new_char_id).cloned() {
            self.agent_turns = saved.turns;
            self.agent_compacted_from = saved.compacted_from.min(self.agent_turns.len());
            self.agent_last_prompt_tokens = saved.last_prompt_tokens;
            self.agent_last_usage_prompt_chars = saved.last_usage_prompt_chars;
            self.agent_last_spec_id = saved.last_spec_id;
            self.agent_last_spec_hash = saved.last_spec_hash;
        } else {
            self.agent_turns.clear();
            self.agent_compacted_from = 0;
            self.agent_last_prompt_tokens = 0;
            self.agent_last_usage_prompt_chars = 0;
            self.agent_last_spec_id.clear();
            self.agent_last_spec_hash = 0;
        }
        self.agent_pending_wire_chars = 0;
        self.agent_history_char_id = new_char_id.to_string();
        self.agent_scroll = 0;
        self.agent_tool_rounds_used = 0;
    }

    pub fn toggle_char_agent_shortcut(&mut self) {
        if self.last_char_width >= 150 {
            if !self.show_char_agent {
                self.show_char_agent = true;
                self.char_pane = CharPane::Agent;
            } else if self.char_pane != CharPane::Agent {
                self.char_pane = CharPane::Agent;
            } else {
                self.show_char_agent = false;
                self.char_pane = CharPane::Left;
            }
        } else if !self.char_agent_tab_open {
            self.char_agent_tab_open = true;
            self.char_pane = CharPane::Agent;
        } else if self.char_pane != CharPane::Agent {
            self.char_pane = CharPane::Agent;
        } else {
            self.char_agent_tab_open = false;
            self.char_pane = CharPane::Left;
        }
    }

    pub fn toggle_char_agent_pill(&mut self) {
        if self.last_char_width >= 150 {
            self.show_char_agent = !self.show_char_agent;
            if self.show_char_agent {
                self.char_pane = CharPane::Agent;
            } else if self.char_pane == CharPane::Agent {
                self.char_pane = CharPane::Left;
            }
        } else {
            self.char_agent_tab_open = !self.char_agent_tab_open;
            if self.char_agent_tab_open {
                self.char_pane = CharPane::Agent;
            } else if self.char_pane == CharPane::Agent {
                self.char_pane = CharPane::Right;
            }
        }
    }

    pub fn cancel_agent_streaming(&mut self) {
        if let Some(flag) = self.agent_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
        self.agent_streaming = false;
    }

    fn agent_fixed_overhead_chars(&self) -> usize {
        let sys_chars = build_char_agent_system_prompt_for(
            &self.tools.workspace,
            self.agent_workspace_tools,
            self.experimental_base,
        )
        .len()
            + 24;
        let tools_chars: usize = char_agent_all_tool_schemas_for(
            &self.tools,
            self.agent_workspace_tools,
            self.experimental_base,
        )
        .iter()
        .map(|v| v.to_string().len())
        .sum();
        sys_chars.saturating_add(tools_chars)
    }

    fn current_agent_wire_chars(&self) -> usize {
        let start = self.agent_compacted_from.min(self.agent_turns.len());
        let mut total = self.agent_fixed_overhead_chars();
        if start > 0 {
            total = total.saturating_add(INKBLOT_COMPACT_NOTE.len() + 1);
        }
        for t in &self.agent_turns[start..] {
            total = total.saturating_add(agent_turn_wire_chars(t));
        }
        total
    }

    /// Run chunked 85% -> 40% compaction on Inkblot's wire window (preserving full TUI scrollback
    /// in `agent_turns` while advancing `agent_compacted_from` only at clean user-turn boundaries).
    pub(crate) fn maybe_compact_char_agent(&mut self) -> bool {
        let fixed = self.agent_fixed_overhead_chars();
        let turns = &self.agent_turns;
        let next = plan_chunked_compaction(
            turns.len(),
            |i| match turns[i].role.as_str() {
                "user" => "user",
                "tool" => "tool",
                _ => "assistant",
            },
            |i| agent_turn_wire_chars(&turns[i]),
            self.agent_compacted_from,
            fixed,
            INKBLOT_COMPACT_NOTE.len() + 1,
            self.server_max_ctx,
            self.agent_last_prompt_tokens,
            self.agent_last_usage_prompt_chars,
        );
        if let Some(new_start) = next {
            self.agent_compacted_from = new_start;
            self.agent_last_prompt_tokens = 0;
            self.agent_last_usage_prompt_chars = 0;
            true
        } else {
            false
        }
    }

    pub(crate) fn build_char_agent_messages(&self) -> Vec<ChatMsg> {
        let start = self.agent_compacted_from.min(self.agent_turns.len());
        let mut out = Vec::with_capacity(self.agent_turns.len().saturating_sub(start) + 1);
        out.push(ChatMsg::simple(
            "system",
            build_char_agent_system_prompt_for(
                &self.tools.workspace,
                self.agent_workspace_tools,
                self.experimental_base,
            ),
        ));
        for (offset, t) in self.agent_turns[start..].iter().enumerate() {
            if t.role == "tool" {
                out.push(ChatMsg {
                    role: "tool".into(),
                    content: t.content.clone(),
                    tool_calls: Vec::new(),
                    tool_call_id: t.tool_call_id.clone(),
                    name: Some(t.speaker.clone()),
                });
            } else if t.role == "assistant" {
                if !t.content.is_empty() || !t.tool_calls.is_empty() {
                    out.push(ChatMsg {
                        role: "assistant".into(),
                        content: t.content.clone(),
                        tool_calls: t.tool_calls.clone(),
                        tool_call_id: None,
                        name: None,
                    });
                }
            } else if t.role == "user" {
                let wire = t.wire_content.as_deref().unwrap_or(&t.content);
                let content = if start > 0 && offset == 0 {
                    format!("{INKBLOT_COMPACT_NOTE}\n{wire}")
                } else {
                    wire.to_string()
                };
                out.push(ChatMsg::simple("user", content));
            } else {
                out.push(ChatMsg::simple(t.role.clone(), t.content.clone()));
            }
        }
        out
    }

    pub fn send_char_agent_message(&mut self, text: String) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if trimmed == "/clear" {
            self.cancel_agent_streaming();
            self.agent_turns.clear();
            self.agent_compacted_from = 0;
            self.agent_last_prompt_tokens = 0;
            self.agent_last_usage_prompt_chars = 0;
            self.agent_pending_wire_chars = 0;
            self.agent_histories.remove(&self.agent_history_char_id);
            self.agent_last_spec_id.clear();
            self.agent_last_spec_hash = 0;
            self.agent_scroll = 0;
            self.agent_tool_rounds_used = 0;
            self.status_msg = Some("Cleared Inkblot chat".into());
            return;
        }
        if self.is_agent_blocked_on_base() {
            self.status_msg = Some(
                "Inkblot needs tool calling — pass --agent-server <url> or run Studio on Instruct trunk."
                    .into(),
            );
            return;
        }
        if self.agent_streaming {
            self.cancel_agent_streaming();
        }
        self.agent_tool_rounds_used = 0;
        let cur_hash = spec_fingerprint(&self.spec);
        let active_start = self.agent_compacted_from.min(self.agent_turns.len());
        let is_first_turn = !self.agent_turns[active_start..]
            .iter()
            .any(|t| t.role == "user");
        let spec_changed = self.agent_last_spec_id != self.spec.id
            || self.agent_last_spec_hash != cur_hash;
        if is_first_turn || spec_changed {
            let display_name = if self.spec.name.trim().is_empty() {
                self.spec.id.as_str()
            } else {
                self.spec.name.as_str()
            };
            let wire = format!(
                "[Active workbench character: \"{}\" (id={}, trunk={}) — call get_character_spec to read its current spec before editing.]\n{}",
                display_name, self.spec.id, self.spec.target_trunk, trimmed
            );
            self.agent_turns.push(AgentTurn::user_with_wire(trimmed, wire));
        } else {
            self.agent_turns.push(AgentTurn::user(trimmed));
        }
        self.agent_last_spec_id = self.spec.id.clone();
        self.agent_last_spec_hash = cur_hash;
        self.agent_scroll = 0;
        self.launch_char_agent_turn();
    }

    fn launch_char_agent_turn(&mut self) {
        if self.is_agent_blocked_on_base() {
            self.status_msg = Some(
                "Inkblot needs tool calling — pass --agent-server <url> or run Studio on Instruct trunk."
                    .into(),
            );
            return;
        }
        let (client, model, ignore_character_system) = if let Some(ac) = self.agent_client.clone() {
            // Omit inkpot-specific `ignore_character_system` when routing to an external
            // `--agent-server` so strict OpenAI schemas pass cleanly.
            (ac, self.agent_model.clone(), false)
        } else if let Some(c) = self.client.clone() {
            // Always run Inkblot on stock `inkling-2-mini` Instruct (or explicit `--agent-model`)
            // with `ignore_character_system: true` so its dramaturge prompt and 12 tools run cleanly
            // with zero weight-space persona bleed into target characters' gold anchors.
            (c, self.char_agent_model_label().to_string(), true)
        } else {
            self.status_msg = Some(
                "Offline mode (connect --server or pass <model.safetensors> for Inkblot)"
                    .into(),
            );
            return;
        };
        self.maybe_compact_char_agent();
        self.agent_pending_wire_chars = self.current_agent_wire_chars();
        let messages = self.build_char_agent_messages();
        let cancel = Arc::new(AtomicBool::new(false));
        self.agent_cancel = Some(cancel.clone());
        self.agent_streaming = true;
        self.agent_turns.push(AgentTurn::assistant("inkblot"));

        let req = StreamChatReq {
            model,
            messages,
            knobs: BTreeMap::new(),
            ignore_character_system,
            temperature: 0.7,
            max_tokens: Some(4096),
            seed: None,
            tools: char_agent_all_tool_schemas_for(
                &self.tools,
                self.agent_workspace_tools,
                self.experimental_base,
            ),
        };
        let bg = self.bg_tx.clone();
        std::thread::spawn(move || {
            let (stx, srx) = mpsc::channel();
            let t_inner = std::thread::spawn(move || {
                client.stream_chat(StreamLane::CharAgent, req, stx, cancel)
            });
            while let Ok(ev) = srx.recv() {
                if bg.send(BgMsg::Stream(ev)).is_err() {
                    break;
                }
            }
            let _ = t_inner.join();
        });
    }

    pub fn clamp_char_cursors(&mut self) {
        let l_len = self.left_items().len();
        if self.left_cursor >= l_len {
            self.left_cursor = l_len.saturating_sub(1);
        }
        let r_len = self.right_items().len();
        if self.right_cursor >= r_len {
            self.right_cursor = r_len.saturating_sub(1);
        }
    }

    pub fn active_pad_xy(&self) -> (f32, f32) {
        let (kx, ky) = self.active_pad.keys();
        (
            self.knobs.get(kx).copied().unwrap_or(0.0),
            self.knobs.get(ky).copied().unwrap_or(0.0),
        )
    }

    pub fn set_active_pad_xy(&mut self, x: f32, y: f32) {
        let (kx, ky) = self.active_pad.keys();
        self.knobs.insert(kx.to_string(), round_tenth(x.clamp(-2.0, 2.0)));
        self.knobs.insert(ky.to_string(), round_tenth(y.clamp(-2.0, 2.0)));
    }

    /// Combined Euclidean (L2) norm `sqrt(Σ m_k^2)` across all active pad knobs.
    pub fn total_knobs_norm(&self) -> f32 {
        self.knobs
            .values()
            .map(|&v| v * v)
            .sum::<f32>()
            .sqrt()
    }

    /// Returns true when stacking knobs across multiple pads exceeds the calibrated linear
    /// envelope (`total_knobs_norm() > MULTI_PAD_HOT_NORM`).
    pub fn is_multi_pad_overdrive(&self) -> bool {
        self.total_knobs_norm() > MULTI_PAD_HOT_NORM
    }

    pub fn nudge_active_pad(&mut self, dx: f32, dy: f32) {
        let (x, y) = self.active_pad_xy();
        self.set_active_pad_xy(x + dx, y + dy);
    }

    pub fn reset_active_pad(&mut self) {
        self.set_active_pad_xy(0.0, 0.0);
        self.status_msg = Some(format!(
            "Reset {} pad to (0.0, 0.0)",
            self.active_pad.short_label()
        ));
    }

    pub fn cycle_character(&mut self, delta: isize) {
        if self.models.is_empty() {
            return;
        }
        let n = self.models.len() as isize;
        let next = (self.active_char_idx as isize + delta).rem_euclid(n) as usize;
        if next != self.active_char_idx {
            let target_id = self.models[next].id.clone();
            self.switch_character_thread(&target_id);
            self.active_char_idx = next;
            // Record MRU without re-sorting mid-cycle so repeated Ctrl+N / Ctrl+P traverses the
            // full roster cleanly instead of ping-ponging between indices 1 and 2.
            self.touch_character_mru_only(&target_id);
            self.sync_active_character();
            self.status_msg = Some(format!("Switched character → {}", self.active_character_id()));
        }
    }

    pub fn set_ab_mode(&mut self, mode: AbMode) {
        self.ab_mode = mode;
        match mode {
            AbMode::BaseVsLive => {
                self.status_msg = Some("A/B Mode: Unsteered vs Live".into());
            }
            AbMode::SnapAVsLiveB => {
                if self.ab_snap_a.is_none() {
                    self.pin_ab_snap_a();
                } else {
                    self.status_msg = Some("A/B Mode: Snap A vs Live B".into());
                }
            }
            AbMode::CharAVsCharB => {
                if self.models.len() > 1 && self.ab_char_a_idx == self.active_char_idx {
                    self.ab_char_a_idx = (self.active_char_idx + 1) % self.models.len();
                }
                self.clamp_ab_char_a();
                let a_id = self
                    .ab_lane_a_model()
                    .map(|m| m.id.as_str())
                    .unwrap_or(&self.base_model_id);
                self.status_msg = Some(format!(
                    "A/B Mode: Char A ({a_id}) vs Char B ({})",
                    self.active_character_id()
                ));
            }
        }
    }

    pub fn pin_ab_snap_a(&mut self) {
        let char_id = self.active_character_id().to_string();
        let (px, py) = self.active_pad_xy();
        self.ab_snap_a = Some(KnobSnapshot {
            char_id: char_id.clone(),
            knobs: self.knobs.clone(),
        });
        self.status_msg = Some(format!("Pinned Snap A: {char_id} ({px:+.1}, {py:+.1})"));
    }

    pub fn cycle_ab_char_a(&mut self) {
        if self.models.is_empty() {
            return;
        }
        self.ab_char_a_idx = (self.ab_char_a_idx + 1) % self.models.len();
        let a_id = self
            .ab_lane_a_model()
            .map(|m| m.id.as_str())
            .unwrap_or(&self.base_model_id)
            .to_string();
        self.status_msg = Some(format!("A/B Lane A → {a_id}"));
    }

    pub fn ab_lane_a_model(&self) -> Option<&ModelInfo> {
        self.models.get(self.ab_char_a_idx)
    }

    pub fn is_streaming(&self) -> bool {
        self.streaming_single
            || self.agent_streaming
            || self
                .split
                .as_ref()
                .is_some_and(|s| s.a.streaming || s.b.streaming)
    }

    pub fn cancel_streaming(&mut self) {
        if let Some(flag) = self.active_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
        self.streaming_single = false;
        if let Some(sp) = &mut self.split {
            sp.a.streaming = false;
            sp.b.streaming = false;
        }
        self.status_msg = Some("Cancelled active stream".into());
    }

    /// Filter `raw` knobs down to only knobs supported by `model_id`.
    pub fn filtered_knobs_for_model(
        &self,
        model_id: &str,
        raw: &BTreeMap<String, f32>,
    ) -> BTreeMap<String, f32> {
        let Some(m) = self.models.iter().find(|m| m.id == model_id) else {
            return BTreeMap::new();
        };
        if m.is_base || m.available_knobs.is_empty() {
            return BTreeMap::new();
        }
        let mut out = BTreeMap::new();
        for k in &m.available_knobs {
            if let Some(&v) = raw.get(k) {
                out.insert(k.clone(), v);
            }
        }
        out
    }

    /// Filter `self.knobs` down to only knobs supported by the active model.
    pub fn effective_request_knobs(&self) -> BTreeMap<String, f32> {
        self.filtered_knobs_for_model(self.active_character_id(), &self.knobs)
    }

    fn chat_fixed_overhead_chars(&self) -> usize {
        // Reserve a small cushion for the server-prepended character system prompt when no exact
        // usage count has been observed yet, plus any active workspace tool schemas.
        let sys_cushion: usize = if self.chat_last_prompt_tokens == 0 {
            768
        } else {
            0
        };
        let tools_chars: usize = if self.server_trunk == "base" {
            0
        } else {
            self.tools
                .active_tool_schemas()
                .iter()
                .map(|v| v.to_string().len())
                .sum()
        };
        sys_cushion.saturating_add(tools_chars)
    }

    fn current_chat_wire_chars(&self) -> usize {
        let start = self.chat_compacted_from.min(self.turns.len());
        let mut total = self.chat_fixed_overhead_chars();
        for t in &self.turns[start..] {
            total = total.saturating_add(chat_turn_wire_chars(t));
        }
        total
    }

    /// Run chunked 85% -> 40% compaction on the active Chat thread's wire window (preserving full
    /// TUI scrollback in `self.turns` while advancing `chat_compacted_from` only at clean user-turn
    /// boundaries).
    pub(crate) fn maybe_compact_chat(&mut self) -> bool {
        let fixed = self.chat_fixed_overhead_chars();
        let turns = &self.turns;
        let next = plan_chunked_compaction(
            turns.len(),
            |i| match turns[i].role.as_str() {
                "user" => "user",
                "tool" => "tool",
                _ => "assistant",
            },
            |i| chat_turn_wire_chars(&turns[i]),
            self.chat_compacted_from,
            fixed,
            0,
            self.server_max_ctx,
            self.chat_last_prompt_tokens,
            self.chat_last_usage_prompt_chars,
        );
        if let Some(new_start) = next {
            self.chat_compacted_from = new_start;
            self.chat_last_prompt_tokens = 0;
            self.chat_last_usage_prompt_chars = 0;
            true
        } else {
            false
        }
    }

    pub(crate) fn build_history_messages(&self, include_last_assistant: bool) -> Vec<ChatMsg> {
        let mut out = Vec::new();
        let limit = if include_last_assistant {
            self.turns.len()
        } else {
            self.turns
                .iter()
                .rposition(|t| t.role == "user")
                .map_or(self.turns.len(), |i| i + 1)
        };
        let start = self.chat_compacted_from.min(limit);
        for t in &self.turns[start..limit] {
            if t.role == "tool" {
                out.push(ChatMsg {
                    role: "tool".into(),
                    content: t.content.clone(),
                    tool_calls: Vec::new(),
                    tool_call_id: t.tool_call_id.clone(),
                    name: Some(t.speaker.clone()),
                });
            } else if t.role == "assistant" {
                if !t.content.is_empty() || !t.tool_calls.is_empty() {
                    out.push(ChatMsg {
                        role: "assistant".into(),
                        content: t.content.clone(),
                        tool_calls: t.tool_calls.clone(),
                        tool_call_id: None,
                        name: None,
                    });
                }
            } else {
                out.push(ChatMsg::simple(t.role.clone(), t.content.clone()));
            }
        }
        out
    }

    pub fn send_user_message(&mut self, text: String) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Some(cmd) = trimmed.strip_prefix('/') {
            self.handle_slash_command(cmd.trim());
            return;
        }
        if self.is_streaming() {
            self.cancel_streaming();
        }
        let active_id = self.active_character_id().to_string();
        self.touch_character_mru(&active_id);
        self.tool_rounds_used = 0;
        let prompt = trimmed.to_string();
        self.turns.push(ChatTurn {
            role: "user".into(),
            speaker: "you".into(),
            thinking: String::new(),
            thinking_tokens: 0,
            content: prompt.clone(),
            pinned: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            badge: None,
            is_error: false,
        });
        self.chat_scroll = 0;
        self.launch_generation(prompt);
    }

    fn handle_slash_command(&mut self, cmd: &str) {
        match cmd {
            "ab" => self.toggle_ab_split(),
            "switch" | "char-switch" => self.open_char_switcher_modal(),
            "tools" => self.open_tools_modal(),
            "retake" | "r" => self.retake_latest(),
            "gold" | "pin" => self.pin_latest(true),
            "slop" | "antislop" => self.pin_latest(false),
            "think" | "t" => {
                self.show_thinking = !self.show_thinking;
                self.status_msg = Some(if self.show_thinking {
                    "Thinking view: expanded".into()
                } else {
                    "Thinking view: collapsed".into()
                });
            }
            "export" | "e" => self.open_export_modal(),
            "import" | "i" => self.open_import_modal(),
            "new" => self.open_new_character_modal(),
            "thread" | "new-thread" => self.new_thread_for_active_character(),
            "reset" | "0" => self.reset_active_pad(),
            "clear" => self.clear_active_thread(),
            "character" | "char" => self.switch_flow(TopFlow::Character),
            _ => {
                self.status_msg = Some(format!(
                    "Unknown command /{cmd} (try /switch, /tools, /ab, /retake, /gold, /slop, /think, /export, /new, /reset, /clear)"
                ));
            }
        }
    }

    pub fn retake_latest(&mut self) {
        if self.is_streaming() {
            self.cancel_streaming();
        }
        // Drop trailing assistant & tool turns back to the last user turn.
        while self
            .turns
            .last()
            .is_some_and(|t| t.role == "assistant" || t.role == "tool")
        {
            self.turns.pop();
        }
        let Some(prompt) = self
            .turns
            .iter()
            .rev()
            .find(|t| t.role == "user")
            .map(|t| t.content.clone())
        else {
            self.status_msg = Some("Nothing to retake yet".into());
            return;
        };
        let active_id = self.active_character_id().to_string();
        self.touch_character_mru(&active_id);
        self.tool_rounds_used = 0;
        self.status_msg = Some("Retaking with live pad offsets...".into());
        self.launch_generation(prompt);
    }

    /// Build the `(A, B)` labels, speaker IDs, and `StreamChatReq` pair for the active `AbMode`.
    pub fn build_ab_requests(
        &mut self,
        messages: Vec<ChatMsg>,
    ) -> ((String, String, StreamChatReq), (String, String, StreamChatReq)) {
        let active_id = self.active_character_id().to_string();
        let active_knobs = self.effective_request_knobs();
        let base_id = self.base_model_id.clone();
        let (px, py) = self.active_pad_xy();
        let active_speaker = if self.spec.name.trim().is_empty() {
            active_id.clone()
        } else {
            slugify_id(&self.spec.name)
        };
        let tools = if self.server_trunk == "base" {
            Vec::new()
        } else {
            self.tools.active_tool_schemas()
        };

        match self.ab_mode {
            AbMode::BaseVsLive => {
                let a_label = format!("A · UNSTEERED ({base_id})");
                let b_label = format!("B · LIVE ({px:+.1}, {py:+.1})");
                let req_a = StreamChatReq {
                    model: base_id.clone(),
                    messages: messages.clone(),
                    knobs: BTreeMap::new(),
                    ignore_character_system: true,
                    temperature: 0.7,
                    max_tokens: Some(2048),
                    seed: Some(42),
                    tools: tools.clone(),
                };
                let req_b = StreamChatReq {
                    model: active_id,
                    messages,
                    knobs: active_knobs,
                    ignore_character_system: false,
                    temperature: 0.7,
                    max_tokens: Some(2048),
                    seed: Some(42),
                    tools,
                };
                ((a_label, base_id, req_a), (b_label, active_speaker, req_b))
            }
            AbMode::SnapAVsLiveB => {
                if self.ab_snap_a.is_none() {
                    self.pin_ab_snap_a();
                }
                let snap = self.ab_snap_a.clone().unwrap_or(KnobSnapshot {
                    char_id: active_id.clone(),
                    knobs: self.knobs.clone(),
                });
                let (kx, ky) = self.active_pad.keys();
                let sx = snap.knobs.get(kx).copied().unwrap_or(0.0);
                let sy = snap.knobs.get(ky).copied().unwrap_or(0.0);
                let snap_knobs = self.filtered_knobs_for_model(&snap.char_id, &snap.knobs);
                let a_label = format!("A · SNAP ({sx:+.1}, {sy:+.1})");
                let b_label = format!("B · LIVE ({px:+.1}, {py:+.1})");
                let req_a = StreamChatReq {
                    model: snap.char_id.clone(),
                    messages: messages.clone(),
                    knobs: snap_knobs,
                    ignore_character_system: false,
                    temperature: 0.7,
                    max_tokens: Some(2048),
                    seed: Some(42),
                    tools: tools.clone(),
                };
                let req_b = StreamChatReq {
                    model: active_id,
                    messages,
                    knobs: active_knobs,
                    ignore_character_system: false,
                    temperature: 0.7,
                    max_tokens: Some(2048),
                    seed: Some(42),
                    tools,
                };
                ((a_label, snap.char_id, req_a), (b_label, active_speaker, req_b))
            }
            AbMode::CharAVsCharB => {
                let model_a = self.ab_lane_a_model().cloned();
                let (a_id, a_is_base, a_default_knobs) = match model_a {
                    Some(m) => (m.id, m.is_base, m.default_knobs),
                    None => (base_id.clone(), true, BTreeMap::new()),
                };
                let a_knobs = self.filtered_knobs_for_model(&a_id, &a_default_knobs);
                let a_label = format!("A · {a_id}");
                let b_label = format!("B · {active_id} ({px:+.1}, {py:+.1})");
                let req_a = StreamChatReq {
                    model: a_id.clone(),
                    messages: messages.clone(),
                    knobs: a_knobs,
                    ignore_character_system: a_is_base,
                    temperature: 0.7,
                    max_tokens: Some(2048),
                    seed: Some(42),
                    tools: tools.clone(),
                };
                let req_b = StreamChatReq {
                    model: active_id,
                    messages,
                    knobs: active_knobs,
                    ignore_character_system: false,
                    temperature: 0.7,
                    max_tokens: Some(2048),
                    seed: Some(42),
                    tools,
                };
                ((a_label, a_id, req_a), (b_label, active_speaker, req_b))
            }
        }
    }

    fn launch_generation(&mut self, prompt: String) {
        let Some(client) = self.client.clone() else {
            self.status_msg = Some(
                "Offline mode (connect --server or pass <model.safetensors> to stream)".into(),
            );
            return;
        };
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_cancel = Some(cancel.clone());
        self.maybe_compact_chat();
        self.chat_pending_wire_chars = self.current_chat_wire_chars();
        let messages = self.build_history_messages(true);

        if self.ab_split {
            let ((a_label, a_speaker, req_a), (b_label, b_speaker, req_b)) =
                self.build_ab_requests(messages);
            self.split = Some(SplitState {
                prompt,
                a: SplitCandidate {
                    label: a_label,
                    speaker_id: a_speaker,
                    streaming: true,
                    ..Default::default()
                },
                b: SplitCandidate {
                    label: b_label,
                    speaker_id: b_speaker,
                    streaming: true,
                    ..Default::default()
                },
            });
            for (lane, req) in [(StreamLane::SplitA, req_a), (StreamLane::SplitB, req_b)] {
                let c = client.clone();
                let bg = self.bg_tx.clone();
                let fl = cancel.clone();
                std::thread::spawn(move || {
                    let (stx, srx) = mpsc::channel();
                    let t_inner = std::thread::spawn(move || c.stream_chat(lane, req, stx, fl));
                    while let Ok(ev) = srx.recv() {
                        if bg.send(BgMsg::Stream(ev)).is_err() {
                            break;
                        }
                    }
                    let _ = t_inner.join();
                });
            }
        } else {
            self.launch_single_turn(client, cancel, messages);
        }
    }

    fn launch_single_turn(
        &mut self,
        client: Client,
        cancel: Arc<AtomicBool>,
        messages: Vec<ChatMsg>,
    ) {
        let active_id = self.active_character_id().to_string();
        let active_knobs = self.effective_request_knobs();
        let tools = if self.server_trunk == "base" {
            Vec::new()
        } else {
            self.tools.active_tool_schemas()
        };
        self.streaming_single = true;
        let speaker = if self.spec.name.trim().is_empty() {
            active_id.clone()
        } else {
            slugify_id(&self.spec.name)
        };
        self.turns.push(ChatTurn {
            role: "assistant".into(),
            speaker,
            thinking: String::new(),
            thinking_tokens: 0,
            content: String::new(),
            pinned: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            badge: None,
            is_error: false,
        });
        let req = StreamChatReq {
            model: active_id,
            messages,
            knobs: active_knobs,
            ignore_character_system: false,
            temperature: 0.7,
            max_tokens: Some(4096),
            seed: None,
            tools,
        };
        let bg = self.bg_tx.clone();
        std::thread::spawn(move || {
            let (stx, srx) = mpsc::channel();
            let t_inner =
                std::thread::spawn(move || client.stream_chat(StreamLane::Single, req, stx, cancel));
            while let Ok(ev) = srx.recv() {
                if bg.send(BgMsg::Stream(ev)).is_err() {
                    break;
                }
            }
            let _ = t_inner.join();
        });
    }

    pub fn keep_split_choice(&mut self, choose_b: bool) {
        let Some(sp) = self.split.take() else {
            return;
        };
        if self.is_streaming() {
            if let Some(f) = self.active_cancel.take() {
                f.store(true, Ordering::Relaxed);
            }
        }
        let chosen = if choose_b { sp.b } else { sp.a };
        let speaker = if !chosen.speaker_id.is_empty() {
            chosen.speaker_id.clone()
        } else if choose_b {
            slugify_id(&self.spec.name)
        } else {
            self.base_model_id.clone()
        };
        let kept_label = chosen.label.clone();
        self.turns.push(ChatTurn {
            role: "assistant".into(),
            speaker,
            thinking: chosen.thinking,
            thinking_tokens: chosen.thinking_tokens,
            content: chosen.content,
            pinned: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            badge: None,
            is_error: false,
        });
        self.status_msg = Some(format!("Kept {kept_label}"));
    }

    pub fn toggle_ab_split(&mut self) {
        self.ab_split = !self.ab_split;
        self.status_msg = Some(if self.ab_split {
            format!(
                "A/B Audition Split ON ({}) — next prompt streams A vs B in parallel",
                self.ab_mode.label()
            )
        } else {
            "A/B Audition Split OFF".into()
        });
    }

    pub fn pin_latest(&mut self, is_gold: bool) {
        let Some(idx) = self.turns.iter().rposition(|t| t.role == "assistant") else {
            self.status_msg = Some("No assistant reply to pin yet".into());
            return;
        };
        let reply = self.turns[idx].content.clone();
        if reply.trim().is_empty() {
            self.status_msg = Some("Assistant reply is empty".into());
            return;
        }
        let user = self.turns[..idx]
            .iter()
            .rev()
            .find(|t| t.role == "user")
            .map(|t| t.content.clone())
            .unwrap_or_default();
        self.turns[idx].pinned = Some(if is_gold { "gold" } else { "anti_slop" });
        self.spec.samples.push(DialogueSample {
            kind: if is_gold {
                "gold".into()
            } else {
                "anti_slop".into()
            },
            user,
            reply,
        });
        self.mark_spec_dirty();
        self.status_msg = Some(if is_gold {
            "Pinned [+ GOLD] anchor → Character (unsynthesized changes ●)".into()
        } else {
            "Pinned [- ANTI-SLOP] anchor → Character (unsynthesized changes ●)".into()
        });
    }

    pub fn start_synthesize(&mut self) {
        self.start_synthesize_inner(false);
    }

    pub fn start_synthesize_from_agent(&mut self) {
        self.start_synthesize_inner(true);
    }

    fn start_synthesize_inner(&mut self, stay_in_char: bool) {
        if self.synthesizing {
            return;
        }
        let char_id = if self.spec.id.trim().is_empty() {
            self.active_character_id().to_string()
        } else {
            slugify_id(&self.spec.id)
        };
        if let Some(old_id) = self.loaded_char_id.clone() {
            if char_id != old_id && self.characters_dir.join(&old_id).is_dir() {
                let target_exists = self.characters_dir.join(&char_id).exists();
                self.modal = Some(Modal::IdChange(IdChangeModal {
                    old_id,
                    new_id: char_id,
                    target_exists,
                    from_synth: true,
                    stay_in_char,
                }));
                return;
            }
        }
        self.launch_synthesize_inner(char_id, stay_in_char);
    }

    fn launch_synthesize_inner(&mut self, char_id: String, stay_in_char: bool) {
        self.spec.id = char_id.clone();
        let mut normalized_base = false;
        if !self.experimental_base && self.spec.target_trunk == "base" {
            self.spec.target_trunk = "instruct".into();
            normalized_base = true;
        }
        let char_dir = self.characters_dir.join(&char_id);
        let spec = self.spec.clone();
        let client = self.client.clone();
        let tx = self.bg_tx.clone();
        self.synthesizing = true;
        self.synth_stay_in_char = stay_in_char;
        self.status_msg = Some(if normalized_base {
            format!("Synthesizing {char_id} (normalized target_trunk -> instruct)...")
        } else {
            format!("Synthesizing {char_id}...")
        });
        std::thread::spawn(move || {
            let res = synthesize_character(&char_dir, &spec).and_then(|outcome| {
                let mut models = Vec::new();
                if let Some(c) = &client {
                    let _ = c.reload_characters()?;
                    models = c.list_models().unwrap_or_default();
                }
                Ok((outcome, models))
            });
            let _ = tx.send(BgMsg::SynthDone(res));
        });
    }

    /// One-click / one-key jump straight from Character/Inkblot into Chat on the active
    /// character's isolated thread with the composer focused and ready to type immediately.
    pub fn jump_to_chat_with_active_character(&mut self) {
        let target_id = if !self.spec.id.trim().is_empty() {
            slugify_id(&self.spec.id)
        } else {
            self.active_character_id().to_string()
        };
        if let Some(pos) = self.models.iter().position(|m| m.id == target_id) {
            self.active_char_idx = pos;
            self.touch_character_mru(&target_id);
        }
        self.switch_character_thread(&target_id);
        self.just_synthesized_id = None;
        self.switch_flow(TopFlow::Chat);
        self.chat_focus = ChatFocus::Composer;
        let name = if self.spec.name.trim().is_empty() {
            target_id
        } else {
            self.spec.name.clone()
        };
        self.status_msg = Some(format!("Ready to chat with {name}"));
    }

    pub fn switch_flow(&mut self, flow: TopFlow) {
        self.flow = flow;
        self.pad_dragging = false;
        self.slider_dragging = None;
        match flow {
            TopFlow::Chat => {
                // Always land on Composer so typing works immediately without stranded focus.
                self.chat_focus = ChatFocus::Composer;
            }
            TopFlow::Character => {
                self.clamp_char_cursors();
            }
        }
    }

    pub fn open_export_modal(&mut self) {
        let id = self.active_character_id().to_string();
        let fmt = ExportFmt::PeftVllm;
        self.modal = Some(Modal::Export(ExportModal {
            format_idx: 0,
            out_path: fmt.default_out(&id),
            include_tier_b: false,
            editing_path: false,
            result_msg: None,
        }));
    }

    pub fn open_import_modal(&mut self) {
        self.modal = Some(Modal::Prompt(PromptModal {
            title: "Import Character Card V2 (.json or .png)".into(),
            hint: "Enter path to a V1/V2 .json or .png (tEXt chara) character card:".into(),
            input: String::new(),
            cursor: 0,
            kind: PromptKind::ImportV2Card,
            error: None,
        }));
    }

    pub fn open_new_character_modal(&mut self) {
        self.modal = Some(Modal::Prompt(PromptModal {
            title: "New Character".into(),
            hint: "Enter a display name (e.g. Florentine Apothecary):".into(),
            input: String::new(),
            cursor: 0,
            kind: PromptKind::NewCharacter,
            error: None,
        }));
    }

    pub fn open_load_custom_tools_modal(&mut self) {
        let initial = self.tools.custom_source.clone().unwrap_or_default();
        let cursor = initial.len();
        self.modal = Some(Modal::Prompt(PromptModal {
            title: "Load Custom OpenAI Tools JSON".into(),
            hint: "Enter path to a JSON file containing OpenAI function tool definitions:".into(),
            input: initial,
            cursor,
            kind: PromptKind::LoadCustomTools,
            error: None,
        }));
    }

    pub fn open_char_switcher_modal(&mut self) {
        let mut rows = Vec::new();
        // Loaded non-base characters first, then stock base model(s), then [+ New Character].
        for (i, m) in self.models.iter().enumerate() {
            if !m.is_base {
                rows.push(CharSwitcherRow::Model(i));
            }
        }
        for (i, m) in self.models.iter().enumerate() {
            if m.is_base {
                rows.push(CharSwitcherRow::Model(i));
            }
        }
        rows.push(CharSwitcherRow::NewCharacter);
        let cursor = rows
            .iter()
            .position(|r| matches!(r, CharSwitcherRow::Model(i) if *i == self.active_char_idx))
            .unwrap_or(0);
        self.modal = Some(Modal::CharSwitcher(CharSwitcherModal { cursor, rows }));
    }

    pub fn open_uce_picker_modal(&mut self) {
        let concepts = load_language_structure_labels();
        self.open_uce_picker_with_concepts(concepts);
    }

    pub fn open_uce_picker_with_concepts(&mut self, concepts: Vec<(usize, String)>) {
        self.modal = Some(Modal::UcePicker(UcePickerModal::new(concepts)));
    }

    pub fn open_tools_modal(&mut self) {
        self.modal = Some(Modal::Tools(ToolsModal { cursor: 0 }));
    }

    fn open_edit_modal(&mut self, title: &str, initial: String, target: EditTarget) {
        let cursor = initial.len();
        self.modal = Some(Modal::Prompt(PromptModal {
            title: title.into(),
            hint: "Enter to save, Esc to cancel:".into(),
            input: initial,
            cursor,
            kind: PromptKind::EditField(target),
            error: None,
        }));
    }

    pub fn toggle_uce_pin(&mut self, pin: &str) {
        if let Some(pos) = self.spec.uce_pins.iter().position(|p| p == pin) {
            self.spec.uce_pins.remove(pos);
        } else {
            self.spec.uce_pins.push(pin.to_string());
        }
        self.mark_spec_dirty();
    }

    pub fn left_items(&self) -> Vec<LeftItem> {
        let mut items = vec![
            LeftItem::Name,
            LeftItem::Id,
            LeftItem::Description,
        ];
        if self.experimental_base {
            items.push(LeftItem::Trunk);
        }
        for (k, _, _, _) in CORE_DIALS {
            items.push(LeftItem::Dial(k));
        }
        items.push(LeftItem::ToggleAgentPolicy);
        if self.show_agent_policy {
            for (k, _, _, _) in AGENT_POLICY_DIALS {
                items.push(LeftItem::Dial(k));
            }
        }
        items.push(LeftItem::Era);
        items.push(LeftItem::Role);
        items.push(LeftItem::FourthWall);
        items.push(LeftItem::Notes);
        items.push(LeftItem::ToggleV2Fields);
        if self.show_v2_fields {
            items.push(LeftItem::V2Personality);
            items.push(LeftItem::V2Scenario);
            items.push(LeftItem::V2CreatorNotes);
            items.push(LeftItem::V2PostHistory);
            items.push(LeftItem::V2Creator);
            items.push(LeftItem::V2Version);
            items.push(LeftItem::V2CountsInfo);
        }
        items
    }

    pub fn right_items(&self) -> Vec<RightItem> {
        let mut items = vec![RightItem::UceVoice];
        for i in 0..self.spec.samples.len() {
            items.push(RightItem::Sample(i));
        }
        items.push(RightItem::AddGold);
        items.push(RightItem::AddAntiSlop);
        items.push(RightItem::CustomEnabled);
        items.push(RightItem::CustomXLabel);
        items.push(RightItem::CustomYLabel);
        items
    }

    pub fn activate_left_item(&mut self, item: LeftItem) {
        match item {
            LeftItem::Name => {
                self.open_edit_modal("Edit Name", self.spec.name.clone(), EditTarget::Name)
            }
            LeftItem::Id => {
                self.open_edit_modal("Edit Character ID", self.spec.id.clone(), EditTarget::Id)
            }
            LeftItem::Description => self.open_edit_modal(
                "Edit Description",
                self.spec.description.clone(),
                EditTarget::Description,
            ),
            LeftItem::Trunk => {
                if !self.experimental_base {
                    return;
                }
                self.spec.target_trunk = if self.spec.target_trunk == "base" {
                    "instruct".into()
                } else {
                    "base".into()
                };
                self.mark_spec_dirty();
            }
            LeftItem::Dial(_) => {}
            LeftItem::ToggleAgentPolicy => {
                self.show_agent_policy = !self.show_agent_policy;
                self.clamp_char_cursors();
            }
            LeftItem::Era => self.open_edit_modal(
                "Edit World Era",
                self.spec.world.era.clone(),
                EditTarget::Era,
            ),
            LeftItem::Role => self.open_edit_modal(
                "Edit World Role",
                self.spec.world.role.clone(),
                EditTarget::Role,
            ),
            LeftItem::FourthWall => {
                self.spec.world.fourth_wall = if self.spec.world.fourth_wall == "strict" {
                    "permeable".into()
                } else {
                    "strict".into()
                };
                self.mark_spec_dirty();
            }
            LeftItem::Notes => self.open_edit_modal(
                "Edit World Notes",
                self.spec.world.notes.clone(),
                EditTarget::Notes,
            ),
            LeftItem::ToggleV2Fields => {
                self.show_v2_fields = !self.show_v2_fields;
                self.clamp_char_cursors();
            }
            LeftItem::V2Personality => self.open_edit_modal(
                "Edit V2 Personality",
                self.spec.v2_extra.personality.clone(),
                EditTarget::V2Personality,
            ),
            LeftItem::V2Scenario => self.open_edit_modal(
                "Edit V2 Scenario",
                self.spec.v2_extra.scenario.clone(),
                EditTarget::V2Scenario,
            ),
            LeftItem::V2CreatorNotes => self.open_edit_modal(
                "Edit V2 Creator Notes",
                self.spec.v2_extra.creator_notes.clone(),
                EditTarget::V2CreatorNotes,
            ),
            LeftItem::V2PostHistory => self.open_edit_modal(
                "Edit V2 Post-History Instructions",
                self.spec.v2_extra.post_history_instructions.clone(),
                EditTarget::V2PostHistory,
            ),
            LeftItem::V2Creator => self.open_edit_modal(
                "Edit V2 Creator",
                self.spec.v2_extra.creator.clone(),
                EditTarget::V2Creator,
            ),
            LeftItem::V2Version => self.open_edit_modal(
                "Edit V2 Character Version",
                self.spec.v2_extra.character_version.clone(),
                EditTarget::V2Version,
            ),
            LeftItem::V2CountsInfo => {
                self.status_msg = Some(format!(
                    "V2 card holds {} alternate greeting(s) & {} lorebook entry(ies) (preserved on v2-json export)",
                    self.spec.v2_extra.alternate_greetings.len(),
                    self.spec.v2_extra.lorebook_entry_count()
                ));
            }
        }
    }

    pub fn activate_right_item(&mut self, item: RightItem) {
        match item {
            RightItem::UceVoice => self.open_uce_picker_modal(),
            RightItem::Sample(idx) => {
                if let Some(s) = self.spec.samples.get(idx) {
                    self.open_edit_modal(
                        "Edit Dialogue Anchor",
                        s.reply.clone(),
                        EditTarget::SampleReply(idx),
                    );
                }
            }
            RightItem::AddGold => {
                self.modal = Some(Modal::Prompt(PromptModal {
                    title: "Add [+ GOLD] Dialogue Anchor".into(),
                    hint: "Enter an in-voice gold line:".into(),
                    input: String::new(),
                    cursor: 0,
                    kind: PromptKind::AddAnchor { is_gold: true },
                    error: None,
                }));
            }
            RightItem::AddAntiSlop => {
                self.modal = Some(Modal::Prompt(PromptModal {
                    title: "Add [- ANTI-SLOP] Dialogue Anchor".into(),
                    hint: "Enter a cliché / slop line to push away from:".into(),
                    input: String::new(),
                    cursor: 0,
                    kind: PromptKind::AddAnchor { is_gold: false },
                    error: None,
                }));
            }
            RightItem::CustomEnabled => {
                self.spec.custom_pad.enabled = !self.spec.custom_pad.enabled;
                self.mark_spec_dirty();
            }
            RightItem::CustomXLabel => {
                self.open_edit_modal(
                    "Edit Custom Pad X Label (e.g. Latinate ↔ Vernacular)",
                    self.spec.custom_pad.x_label.clone(),
                    EditTarget::CustomXLabel,
                );
            }
            RightItem::CustomYLabel => {
                self.open_edit_modal(
                    "Edit Custom Pad Y Label (e.g. Apothecary ↔ Courtier)",
                    self.spec.custom_pad.y_label.clone(),
                    EditTarget::CustomYLabel,
                );
            }
        }
    }

    pub fn delete_anchor(&mut self, idx: usize) {
        if idx < self.spec.samples.len() {
            self.spec.samples.remove(idx);
            self.mark_spec_dirty();
            self.clamp_char_cursors();
        }
    }

    /// Drain all pending background streaming / synthesis events.
    pub fn poll_bg(&mut self) -> bool {
        let mut updated = false;
        if self.synthesizing || self.is_streaming() {
            self.spinner_tick = self.spinner_tick.wrapping_add(1);
            updated = true;
        }
        while let Ok(msg) = self.bg_rx.try_recv() {
            updated = true;
            match msg {
                BgMsg::Stream(ev) => self.apply_stream_event(ev),
                BgMsg::SynthDone(res) => {
                    self.synthesizing = false;
                    let stay = self.synth_stay_in_char;
                    self.synth_stay_in_char = false;
                    let resume_agent = self.agent_pending_after_synth;
                    self.agent_pending_after_synth = false;
                    match res {
                        Ok((outcome, models)) => {
                            self.dirty = false;
                            let target_id = self.spec.id.clone();
                            self.loaded_char_id = Some(target_id.clone());
                            self.char_version += 1;
                            let prev_ab_a_id =
                                self.models.get(self.ab_char_a_idx).map(|m| m.id.clone());
                            let server_reloaded = !models.is_empty();
                            if server_reloaded {
                                self.models = models;
                            } else if !self.models.iter().any(|m| m.id == target_id) {
                                self.models.push(ModelInfo {
                                    id: target_id.clone(),
                                    name: self.spec.name.clone(),
                                    description: self.spec.description.clone(),
                                    default_knobs: self.spec.pad_defaults.clone(),
                                    available_knobs: KNOB_KEYS
                                        .iter()
                                        .map(|s| s.to_string())
                                        .collect(),
                                    has_tier_b: false,
                                    param_bytes: 0,
                                    is_base: false,
                                });
                            } else if let Some(m) = self
                                .models
                                .iter_mut()
                                .find(|m| m.id == target_id && !m.is_base)
                            {
                                if !self.spec.name.trim().is_empty() {
                                    m.name = self.spec.name.clone();
                                }
                                m.description = self.spec.description.clone();
                                m.default_knobs = self.spec.pad_defaults.clone();
                            }
                            if let Some(ab_id) = prev_ab_a_id {
                                if let Some(pos) = self.models.iter().position(|m| m.id == ab_id) {
                                    self.ab_char_a_idx = pos;
                                }
                            }
                            if let Some(pos) = self.models.iter().position(|m| m.id == target_id) {
                                self.active_char_idx = pos;
                            }
                            self.touch_character_mru(&target_id);
                            self.sort_models_mru();
                            if server_reloaded {
                                self.health_characters = self
                                    .models
                                    .iter()
                                    .filter(|m| !m.is_base)
                                    .map(|m| m.id.clone())
                                    .collect();
                            }
                            if let Some(m) = self.active_model() {
                                self.telemetry.cartridge_mb =
                                    m.param_bytes as f64 / (1024.0 * 1024.0);
                            }
                            for k in KNOB_KEYS {
                                if let Some(&v) = self.spec.pad_defaults.get(k) {
                                    self.knobs
                                        .insert(k.to_string(), round_tenth(v.clamp(-2.0, 2.0)));
                                }
                            }
                            let active_id = self.active_character_id().to_string();
                            self.switch_character_thread(&active_id);
                            self.just_synthesized_id = Some(active_id.clone());
                            let display_name = if self.spec.name.trim().is_empty() {
                                active_id.clone()
                            } else {
                                self.spec.name.clone()
                            };
                            if stay {
                                if let Some(t) = self
                                    .agent_turns
                                    .iter_mut()
                                    .rev()
                                    .find(|t| t.role == "tool" && t.speaker == "synthesize_character")
                                {
                                    t.content = serde_json::json!({
                                        "status": "synthesized_and_reloaded",
                                        "id": active_id,
                                        "name": display_name,
                                    })
                                    .to_string();
                                    t.badge = Some(format!(
                                        "✓ Synthesized {display_name} — click [→ Chat] or press F2"
                                    ));
                                }
                                self.status_msg = Some(format!(
                                    "✓ Synthesized {display_name} — press F2 / ^G or click [→ Chat with {display_name}]"
                                ));
                                if resume_agent {
                                    self.launch_char_agent_turn();
                                }
                            } else {
                                self.status_msg = Some(outcome.message);
                                self.switch_flow(TopFlow::Chat);
                            }
                        }
                        Err(e) => {
                            if resume_agent {
                                if let Some(t) = self
                                    .agent_turns
                                    .iter_mut()
                                    .rev()
                                    .find(|t| t.role == "tool" && t.speaker == "synthesize_character")
                                {
                                    t.content = serde_json::json!({
                                        "status": "error",
                                        "error": e,
                                    })
                                    .to_string();
                                    t.badge = Some("synthesize_character (error)".into());
                                    t.is_error = true;
                                }
                                self.launch_char_agent_turn();
                            }
                            self.status_msg = Some(format!("Synthesis error: {e}"));
                        }
                    }
                }
                BgMsg::CharactersReloaded(res) => match res {
                    Ok(models) if !models.is_empty() => {
                        let cur_id = self
                            .loaded_char_id
                            .clone()
                            .unwrap_or_else(|| self.active_character_id().to_string());
                        let prev_ab_a_id =
                            self.models.get(self.ab_char_a_idx).map(|m| m.id.clone());
                        self.models = models;
                        self.sort_models_mru();
                        self.health_characters = self
                            .models
                            .iter()
                            .filter(|m| !m.is_base)
                            .map(|m| m.id.clone())
                            .collect();
                        if let Some(pos) = self.models.iter().position(|m| m.id == cur_id) {
                            self.active_char_idx = pos;
                        } else {
                            self.active_char_idx = Self::pick_default_char_idx(&self.models);
                        }
                        if let Some(ab_id) = prev_ab_a_id {
                            if let Some(pos) = self.models.iter().position(|m| m.id == ab_id) {
                                self.ab_char_a_idx = pos;
                            }
                        }
                        self.clamp_ab_char_a();
                    }
                    Ok(_) => {}
                    Err(e) => {
                        self.status_msg = Some(format!("Reload characters failed: {e}"));
                    }
                },
            }
        }
        updated
    }

    fn apply_stream_event(&mut self, ev: StreamEvent) {
        match ev {
            StreamEvent::Reasoning(lane, delta) => match lane {
                StreamLane::Single => {
                    if let Some(last) = self.turns.last_mut() {
                        last.thinking.push_str(&delta);
                        last.thinking_tokens += 1;
                    }
                }
                StreamLane::SplitA => {
                    if let Some(sp) = &mut self.split {
                        sp.a.thinking.push_str(&delta);
                        sp.a.thinking_tokens += 1;
                    }
                }
                StreamLane::SplitB => {
                    if let Some(sp) = &mut self.split {
                        sp.b.thinking.push_str(&delta);
                        sp.b.thinking_tokens += 1;
                    }
                }
                StreamLane::CharAgent => {
                    if let Some(last) = self.agent_turns.last_mut() {
                        last.thinking.push_str(&delta);
                        last.thinking_tokens += 1;
                    }
                }
            },
            StreamEvent::Content(lane, delta) => match lane {
                StreamLane::Single => {
                    if let Some(last) = self.turns.last_mut() {
                        last.content.push_str(&delta);
                    }
                }
                StreamLane::SplitA => {
                    if let Some(sp) = &mut self.split {
                        sp.a.content.push_str(&delta);
                    }
                }
                StreamLane::SplitB => {
                    if let Some(sp) = &mut self.split {
                        sp.b.content.push_str(&delta);
                    }
                }
                StreamLane::CharAgent => {
                    if let Some(last) = self.agent_turns.last_mut() {
                        last.content.push_str(&delta);
                    }
                }
            },
            StreamEvent::Done {
                lane,
                tok_per_sec,
                spec_tpc,
                prompt_tokens,
                completion_tokens,
                reasoning_tokens,
                tool_calls,
                ..
            } => {
                if let Some(tps) = tok_per_sec {
                    self.telemetry.tok_per_sec = tps;
                }
                self.telemetry.spec_tpc = spec_tpc;
                if prompt_tokens + completion_tokens > 0 {
                    self.telemetry.kv_tokens = prompt_tokens + completion_tokens;
                }
                match lane {
                    StreamLane::Single => {
                        self.streaming_single = false;
                        if prompt_tokens > 0 {
                            self.chat_last_prompt_tokens = prompt_tokens;
                            self.chat_last_usage_prompt_chars = self.chat_pending_wire_chars;
                        }
                        if let Some(last) = self.turns.last_mut() {
                            if reasoning_tokens > 0 {
                                last.thinking_tokens = reasoning_tokens;
                            }
                            if !tool_calls.is_empty() {
                                last.tool_calls = tool_calls.clone();
                            }
                        }
                        if !tool_calls.is_empty() {
                            if self.tool_rounds_used < MAX_TOOL_ROUNDS {
                                for tc in &tool_calls {
                                    let res = self.tools.execute(&tc.name, &tc.arguments);
                                    let (badge, is_error) = ToolRegistry::format_tool_badge(
                                        &tc.name,
                                        &tc.arguments,
                                        &res,
                                    );
                                    self.turns.push(ChatTurn {
                                        role: "tool".into(),
                                        speaker: tc.name.clone(),
                                        thinking: String::new(),
                                        thinking_tokens: 0,
                                        content: res,
                                        pinned: None,
                                        tool_calls: Vec::new(),
                                        tool_call_id: Some(tc.id.clone()),
                                        badge: Some(badge),
                                        is_error,
                                    });
                                }
                                self.tool_rounds_used += 1;
                                if let Some(client) = self.client.clone() {
                                    let cancel = Arc::new(AtomicBool::new(false));
                                    self.active_cancel = Some(cancel.clone());
                                    self.maybe_compact_chat();
                                    self.chat_pending_wire_chars = self.current_chat_wire_chars();
                                    let msgs = self.build_history_messages(true);
                                    self.launch_single_turn(client, cancel, msgs);
                                }
                            } else {
                                self.status_msg = Some(format!(
                                    "Tool loop capped at max {MAX_TOOL_ROUNDS} rounds"
                                ));
                            }
                        }
                    }
                    StreamLane::SplitA => {
                        if let Some(sp) = &mut self.split {
                            sp.a.streaming = false;
                            sp.a.done = true;
                            if reasoning_tokens > 0 {
                                sp.a.thinking_tokens = reasoning_tokens;
                            }
                        }
                    }
                    StreamLane::SplitB => {
                        if prompt_tokens > 0 {
                            self.chat_last_prompt_tokens = prompt_tokens;
                            self.chat_last_usage_prompt_chars = self.chat_pending_wire_chars;
                        }
                        if let Some(sp) = &mut self.split {
                            sp.b.streaming = false;
                            sp.b.done = true;
                            if reasoning_tokens > 0 {
                                sp.b.thinking_tokens = reasoning_tokens;
                            }
                        }
                    }
                    StreamLane::CharAgent => {
                        self.agent_streaming = false;
                        if prompt_tokens > 0 {
                            self.agent_last_prompt_tokens = prompt_tokens;
                            self.agent_last_usage_prompt_chars = self.agent_pending_wire_chars;
                        }
                        if let Some(last) = self.agent_turns.last_mut() {
                            if reasoning_tokens > 0 {
                                last.thinking_tokens = reasoning_tokens;
                            }
                            if !tool_calls.is_empty() {
                                last.tool_calls = tool_calls.clone();
                            }
                        }
                        if !tool_calls.is_empty() {
                            if self.agent_tool_rounds_used < MAX_AGENT_TOOL_ROUNDS {
                                let needs_concepts = tool_calls
                                    .iter()
                                    .any(|tc| tc.name == "search_uce_concepts");
                                if needs_concepts && self.cached_uce_concepts.is_none() {
                                    self.cached_uce_concepts =
                                        Some(load_language_structure_labels());
                                }
                                let concepts_snapshot: Vec<(usize, String)> =
                                    self.cached_uce_concepts.clone().unwrap_or_default();

                                let mut should_synth = false;
                                for tc in &tool_calls {
                                    if ToolRegistry::is_workspace_tool(&tc.name) {
                                        let res = self.tools.execute_workspace_for_agent(
                                            &tc.name,
                                            &tc.arguments,
                                            self.agent_workspace_tools,
                                        );
                                        let (badge, is_error) = ToolRegistry::format_tool_badge(
                                            &tc.name,
                                            &tc.arguments,
                                            &res,
                                        );
                                        self.agent_turns.push(AgentTurn::tool(
                                            tc.name.clone(),
                                            tc.id.clone(),
                                            res,
                                            badge,
                                            false,
                                            is_error,
                                        ));
                                        continue;
                                    }
                                    let outcome = execute_char_tool_for(
                                        &mut self.spec,
                                        &concepts_snapshot,
                                        &tc.name,
                                        &tc.arguments,
                                        self.experimental_base,
                                    );
                                    if outcome.mutated_spec {
                                        self.just_synthesized_id = None;
                                        let reset_identity = tc.name == "set_identity"
                                            && !outcome.is_error
                                            && serde_json::from_str::<serde_json::Value>(
                                                &tc.arguments,
                                            )
                                            .ok()
                                            .and_then(|v| v.get("reset").and_then(|r| r.as_bool()))
                                            .unwrap_or(false);
                                        if (tc.name == "new_character" && !outcome.is_error)
                                            || reset_identity
                                        {
                                            // Keep this Inkblot conversation alive under the newly created draft ID
                                            // without clobbering the previous character's saved history.
                                            self.loaded_char_id = None;
                                            self.agent_history_char_id = self.spec.id.clone();
                                        }
                                        self.mark_spec_dirty();
                                        self.agent_last_spec_id = self.spec.id.clone();
                                        self.agent_last_spec_hash = spec_fingerprint(&self.spec);
                                        self.clamp_char_cursors();
                                    }
                                    if outcome.mutated_pad_defaults {
                                        for k in KNOB_KEYS {
                                            if let Some(&v) = self.spec.pad_defaults.get(k) {
                                                self.knobs.insert(
                                                    k.to_string(),
                                                    round_tenth(v.clamp(-2.0, 2.0)),
                                                );
                                            }
                                        }
                                    }
                                    if outcome.trigger_synthesize {
                                        should_synth = true;
                                    }
                                    self.agent_turns.push(AgentTurn::tool(
                                        tc.name.clone(),
                                        tc.id.clone(),
                                        outcome.json_result,
                                        outcome.badge,
                                        outcome.mutated_spec,
                                        outcome.is_error,
                                    ));
                                }
                                self.agent_tool_rounds_used += 1;
                                if should_synth {
                                    // Avoid racing the local GPU: wait for SynthDone before resuming
                                    // Inkblot's closing message so synthesis + hot-reload finishes cleanly first.
                                    self.agent_pending_after_synth = true;
                                    self.start_synthesize_from_agent();
                                } else {
                                    self.launch_char_agent_turn();
                                }
                            } else {
                                self.status_msg = Some(format!(
                                    "Agent tool loop capped at max {MAX_AGENT_TOOL_ROUNDS} rounds"
                                ));
                            }
                        }
                    }
                }
            }
            StreamEvent::Error(lane, msg) => match lane {
                StreamLane::Single => {
                    self.streaming_single = false;
                    self.status_msg = Some(format!("Stream error: {msg}"));
                }
                StreamLane::SplitA => {
                    if let Some(sp) = &mut self.split {
                        sp.a.streaming = false;
                        sp.a.error = Some(msg.clone());
                    }
                    self.status_msg = Some(format!("Stream A error: {msg}"));
                }
                StreamLane::SplitB => {
                    if let Some(sp) = &mut self.split {
                        sp.b.streaming = false;
                        sp.b.error = Some(msg.clone());
                    }
                    self.status_msg = Some(format!("Stream B error: {msg}"));
                }
                StreamLane::CharAgent => {
                    self.agent_streaming = false;
                    self.status_msg = Some(format!("Agent error: {msg}"));
                }
            },
        }
    }

    /// Handle bracketed paste events (`Event::Paste(text)`) cleanly without prematurely
    /// submitting multi-line text.
    pub fn on_paste(&mut self, text: String) {
        if text.is_empty() {
            return;
        }
        if let Some(modal) = &mut self.modal {
            let single_line = normalize_paste_single_line(&text);
            match modal {
                Modal::Prompt(pr) => {
                    let cur = pr.cursor.min(pr.input.len());
                    pr.input.insert_str(cur, &single_line);
                    pr.cursor = cur + single_line.len();
                    pr.error = None;
                }
                Modal::UcePicker(up) => {
                    up.query.push_str(&single_line);
                    up.rebuild_filter();
                }
                Modal::Export(ex) if ex.editing_path => {
                    ex.out_path.push_str(single_line.trim());
                }
                _ => {}
            }
            return;
        }

        let normalized = normalize_paste_multiline(&text);
        match self.flow {
            TopFlow::Chat => {
                self.chat_focus = ChatFocus::Composer;
                let cur = self.composer_cursor.min(self.composer.len());
                self.composer.insert_str(cur, &normalized);
                self.composer_cursor = cur + normalized.len();
            }
            TopFlow::Character if self.char_pane == CharPane::Agent => {
                let cur = self.agent_composer_cursor.min(self.agent_composer.len());
                self.agent_composer.insert_str(cur, &normalized);
                self.agent_composer_cursor = cur + normalized.len();
            }
            TopFlow::Character => {}
        }
    }

    /// Handle a keyboard event cleanly, ensuring typing in the Chat composer is NEVER blocked by
    /// single-letter hotkeys.
    pub fn on_key(&mut self, k: KeyEvent) {
        // Global quit shortcuts.
        if k.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(k.code, KeyCode::Char('c') | KeyCode::Char('q'))
        {
            self.cancel_streaming();
            self.cancel_agent_streaming();
            self.should_quit = true;
            return;
        }

        // Modal captures all keys first.
        if self.modal.is_some() {
            self.on_key_modal(k);
            return;
        }

        // Global Tab switches between Chat <-> Character with guaranteed valid focus.
        if k.code == KeyCode::Tab && k.modifiers.is_empty() {
            let next = match self.flow {
                TopFlow::Chat => TopFlow::Character,
                TopFlow::Character => TopFlow::Chat,
            };
            self.switch_flow(next);
            return;
        }

        // Global Ctrl+E / Alt+E opens Export modal.
        if (k.modifiers.contains(KeyModifiers::CONTROL) || k.modifiers.contains(KeyModifiers::ALT))
            && matches!(k.code, KeyCode::Char('e') | KeyCode::Char('E'))
        {
            self.open_export_modal();
            return;
        }

        // Global Ctrl+K opens Character Switcher modal.
        if k.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(k.code, KeyCode::Char('k') | KeyCode::Char('K'))
        {
            self.open_char_switcher_modal();
            return;
        }

        // Global Ctrl+N / Ctrl+P: in Chat, Ctrl+N starts a new isolated thread for the active
        // character and Ctrl+P cycles threads; in Character workbench, Ctrl+N / Ctrl+P cycle
        // characters cleanly across the roster.
        if k.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(k.code, KeyCode::Char('n') | KeyCode::Char('N'))
        {
            if self.flow == TopFlow::Chat {
                self.new_thread_for_active_character();
            } else {
                self.cycle_character(1);
            }
            return;
        }
        if k.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(k.code, KeyCode::Char('p') | KeyCode::Char('P'))
        {
            if self.flow == TopFlow::Chat {
                self.cycle_active_thread(-1);
            } else {
                self.cycle_character(-1);
            }
            return;
        }

        // Global Ctrl+L opens Sandbox Tools drawer modal.
        if k.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(k.code, KeyCode::Char('l') | KeyCode::Char('L'))
        {
            self.open_tools_modal();
            return;
        }

        match self.flow {
            TopFlow::Chat => self.on_key_chat(k),
            TopFlow::Character => self.on_key_character(k),
        }
    }

    fn on_key_chat(&mut self, k: KeyEvent) {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let alt = k.modifiers.contains(KeyModifiers::ALT);
        let shift = k.modifiers.contains(KeyModifiers::SHIFT);

        // Shift+Tab toggles focus between Composer and PadRail.
        if k.code == KeyCode::BackTab {
            self.chat_focus = match self.chat_focus {
                ChatFocus::Composer => ChatFocus::PadRail,
                ChatFocus::PadRail => ChatFocus::Composer,
            };
            return;
        }

        // Modifier-qualified hotkeys that work regardless of Composer vs PadRail focus:
        if ctrl || alt {
            match k.code {
                KeyCode::Char('a') | KeyCode::Char('A') => {
                    self.toggle_ab_split();
                    return;
                }
                KeyCode::Char('r') | KeyCode::Char('R') => {
                    self.retake_latest();
                    return;
                }
                KeyCode::Char('t') | KeyCode::Char('T') => {
                    self.show_thinking = !self.show_thinking;
                    return;
                }
                KeyCode::Char('g') | KeyCode::Char('G') => {
                    self.pin_latest(true);
                    return;
                }
                KeyCode::Char('x') | KeyCode::Char('X') => {
                    self.pin_latest(false);
                    return;
                }
                KeyCode::Char('b') | KeyCode::Char('B') if ctrl => {
                    self.show_threads_rail = !self.show_threads_rail;
                    self.status_msg = Some(if self.show_threads_rail {
                        "THREADS rail shown".into()
                    } else {
                        "THREADS rail hidden (^B to restore)".into()
                    });
                    return;
                }
                KeyCode::Up if alt => {
                    self.cycle_active_thread(-1);
                    return;
                }
                KeyCode::Down if alt => {
                    self.cycle_active_thread(1);
                    return;
                }
                KeyCode::Char('n') | KeyCode::Char('N') if ctrl => {
                    self.new_thread_for_active_character();
                    return;
                }
                KeyCode::Char('p') | KeyCode::Char('P') if ctrl => {
                    self.cycle_active_thread(-1);
                    return;
                }
                KeyCode::Char('1') if alt => {
                    self.active_pad = PadTab::Tone;
                    return;
                }
                KeyCode::Char('2') if alt => {
                    self.active_pad = PadTab::Mind;
                    return;
                }
                KeyCode::Char('3') if alt => {
                    self.active_pad = PadTab::Stance;
                    return;
                }
                KeyCode::Char('4') if alt => {
                    self.active_pad = PadTab::Custom;
                    return;
                }
                KeyCode::Char('0') if alt => {
                    self.reset_active_pad();
                    return;
                }
                KeyCode::Char('[') if alt => {
                    self.active_pad = self.active_pad.prev();
                    return;
                }
                KeyCode::Char(']') if alt => {
                    self.active_pad = self.active_pad.next();
                    return;
                }
                KeyCode::Enter if self.chat_focus == ChatFocus::Composer => {
                    self.composer.insert(self.composer_cursor, '\n');
                    self.composer_cursor += 1;
                    return;
                }
                KeyCode::Char('u') | KeyCode::Char('U')
                    if ctrl && self.chat_focus == ChatFocus::Composer =>
                {
                    self.composer.clear();
                    self.composer_cursor = 0;
                    return;
                }
                KeyCode::Char('b') | KeyCode::Char('B')
                    if alt && self.chat_focus == ChatFocus::Composer =>
                {
                    self.composer_cursor =
                        move_word_left(&self.composer, self.composer_cursor);
                    return;
                }
                KeyCode::Char('f') | KeyCode::Char('F')
                    if alt && self.chat_focus == ChatFocus::Composer =>
                {
                    self.composer_cursor =
                        move_word_right(&self.composer, self.composer_cursor);
                    return;
                }
                KeyCode::Left if self.chat_focus == ChatFocus::Composer => {
                    self.composer_cursor =
                        move_word_left(&self.composer, self.composer_cursor);
                    return;
                }
                KeyCode::Right if self.chat_focus == ChatFocus::Composer => {
                    self.composer_cursor =
                        move_word_right(&self.composer, self.composer_cursor);
                    return;
                }
                KeyCode::Backspace if self.chat_focus == ChatFocus::Composer => {
                    delete_prev_word(&mut self.composer, &mut self.composer_cursor);
                    return;
                }
                _ => {}
            }
        }

        if k.code == KeyCode::Esc {
            if self.is_streaming() {
                self.cancel_streaming();
            } else if self.chat_focus == ChatFocus::PadRail {
                self.chat_focus = ChatFocus::Composer;
            } else if self.ab_split {
                self.ab_split = false;
            }
            return;
        }

        match self.chat_focus {
            ChatFocus::Composer => {
                // When A/B split has active candidates and composer is empty, allow [1]/[2] to adopt A/B!
                if self.ab_split
                    && self.split.is_some()
                    && self.composer.is_empty()
                    && !ctrl
                    && !alt
                {
                    match k.code {
                        KeyCode::Char('1') => {
                            self.keep_split_choice(false);
                            return;
                        }
                        KeyCode::Char('2') => {
                            self.keep_split_choice(true);
                            return;
                        }
                        _ => {}
                    }
                }
                match k.code {
                    KeyCode::Enter if shift => {
                        self.composer.insert(self.composer_cursor, '\n');
                        self.composer_cursor += 1;
                    }
                    KeyCode::Enter => {
                        let msg = std::mem::take(&mut self.composer);
                        self.composer_cursor = 0;
                        self.send_user_message(msg);
                    }
                    KeyCode::Backspace => {
                        if self.composer_cursor > 0 {
                            let prev = prev_char_boundary(&self.composer, self.composer_cursor);
                            self.composer.drain(prev..self.composer_cursor);
                            self.composer_cursor = prev;
                        }
                    }
                    KeyCode::Delete => {
                        if self.composer_cursor < self.composer.len() {
                            let next = next_char_boundary(&self.composer, self.composer_cursor);
                            self.composer.drain(self.composer_cursor..next);
                        }
                    }
                    KeyCode::Left => {
                        self.composer_cursor =
                            prev_char_boundary(&self.composer, self.composer_cursor);
                    }
                    KeyCode::Right => {
                        self.composer_cursor =
                            next_char_boundary(&self.composer, self.composer_cursor);
                    }
                    KeyCode::Home => self.composer_cursor = 0,
                    KeyCode::End => self.composer_cursor = self.composer.len(),
                    KeyCode::Up => {
                        if self.composer.is_empty() {
                            self.chat_scroll = self.chat_scroll.saturating_add(2);
                        } else if let Some(pos) = move_cursor_vertical(
                            &self.composer,
                            self.composer_cursor,
                            self.last_chat_composer_width,
                            2,
                            -1,
                        ) {
                            self.composer_cursor = pos;
                        } else if self.composer_cursor > 0 {
                            self.composer_cursor = 0;
                        } else {
                            self.chat_scroll = self.chat_scroll.saturating_add(2);
                        }
                    }
                    KeyCode::Down => {
                        if self.composer.is_empty() {
                            self.chat_scroll = self.chat_scroll.saturating_sub(2);
                        } else if let Some(pos) = move_cursor_vertical(
                            &self.composer,
                            self.composer_cursor,
                            self.last_chat_composer_width,
                            2,
                            1,
                        ) {
                            self.composer_cursor = pos;
                        } else if self.composer_cursor < self.composer.len() {
                            self.composer_cursor = self.composer.len();
                        } else {
                            self.chat_scroll = self.chat_scroll.saturating_sub(2);
                        }
                    }
                    KeyCode::PageUp => self.chat_scroll = self.chat_scroll.saturating_add(4),
                    KeyCode::PageDown => self.chat_scroll = self.chat_scroll.saturating_sub(4),
                    KeyCode::Char(c) if !ctrl && !alt => {
                        self.composer.insert(self.composer_cursor, c);
                        self.composer_cursor += c.len_utf8();
                    }
                    _ => {}
                }
            }
            ChatFocus::PadRail => {
                let step = if shift { 0.5 } else { 0.1 };
                match k.code {
                    KeyCode::Left => self.nudge_active_pad(-step, 0.0),
                    KeyCode::Right => self.nudge_active_pad(step, 0.0),
                    KeyCode::Up => self.nudge_active_pad(0.0, step),
                    KeyCode::Down => self.nudge_active_pad(0.0, -step),
                    KeyCode::Char('[') => self.active_pad = self.active_pad.prev(),
                    KeyCode::Char(']') => self.active_pad = self.active_pad.next(),
                    KeyCode::Char('1') => {
                        if self.ab_split && self.split.is_some() {
                            self.keep_split_choice(false);
                        } else {
                            self.active_pad = PadTab::Tone;
                        }
                    }
                    KeyCode::Char('2') => {
                        if self.ab_split && self.split.is_some() {
                            self.keep_split_choice(true);
                        } else {
                            self.active_pad = PadTab::Mind;
                        }
                    }
                    KeyCode::Char('3') => self.active_pad = PadTab::Stance,
                    KeyCode::Char('4') => self.active_pad = PadTab::Custom,
                    KeyCode::Char('0') => self.reset_active_pad(),
                    KeyCode::Char('t') => self.show_thinking = !self.show_thinking,
                    KeyCode::Char('a') => self.toggle_ab_split(),
                    KeyCode::Char('r') => self.retake_latest(),
                    KeyCode::Char('g') | KeyCode::Char('+') => self.pin_latest(true),
                    KeyCode::Char('x') | KeyCode::Char('-') => self.pin_latest(false),
                    KeyCode::Char('e') => self.open_export_modal(),
                    KeyCode::Char('l') => self.open_tools_modal(),
                    KeyCode::Char('k') => self.open_char_switcher_modal(),
                    KeyCode::Char('n') => self.open_new_character_modal(),
                    KeyCode::Char('i') | KeyCode::Enter => self.chat_focus = ChatFocus::Composer,
                    _ => {}
                }
            }
        }
    }

    fn on_key_character(&mut self, k: KeyEvent) {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let alt = k.modifiers.contains(KeyModifiers::ALT);
        let shift = k.modifiers.contains(KeyModifiers::SHIFT);

        if (ctrl || alt) && matches!(k.code, KeyCode::Char('s') | KeyCode::Char('S')) {
            self.start_synthesize();
            return;
        }
        // F2 or Ctrl+G: zero-friction jump straight into Chat with the active/synthesized character
        // (or synthesize-and-jump if there are unsynthesized edits!).
        if k.code == KeyCode::F(2)
            || (ctrl && matches!(k.code, KeyCode::Char('g') | KeyCode::Char('G')))
        {
            if !self.synthesizing {
                if self.dirty {
                    self.start_synthesize();
                } else {
                    self.jump_to_chat_with_active_character();
                }
            }
            return;
        }
        if (ctrl || alt) && matches!(k.code, KeyCode::Char('w') | KeyCode::Char('W')) {
            self.toggle_char_agent_shortcut();
            return;
        }
        if (ctrl || alt) && matches!(k.code, KeyCode::Char('i') | KeyCode::Char('I')) {
            self.open_import_modal();
            return;
        }
        if k.code == KeyCode::BackTab {
            if self.last_char_width >= 150 {
                self.char_pane = match self.char_pane {
                    CharPane::Left => CharPane::Right,
                    CharPane::Right => {
                        if self.show_char_agent {
                            CharPane::Agent
                        } else {
                            CharPane::Left
                        }
                    }
                    CharPane::Agent => CharPane::Left,
                };
            } else {
                self.char_pane = match self.char_pane {
                    CharPane::Left => {
                        self.char_agent_tab_open = false;
                        CharPane::Right
                    }
                    CharPane::Right => {
                        self.char_agent_tab_open = true;
                        CharPane::Agent
                    }
                    CharPane::Agent => CharPane::Left,
                };
            }
            self.clamp_char_cursors();
            return;
        }

        // CRITICAL focus hygiene: when focused on the Inkblot composer, plain English
        // typing goes strictly into the Inkblot composer and NEVER triggers single-letter shortcuts!
        if self.char_pane == CharPane::Agent {
            match k.code {
                KeyCode::Esc => {
                    if self.agent_streaming {
                        self.cancel_agent_streaming();
                        self.status_msg = Some("Cancelled Inkblot stream".into());
                    } else {
                        self.char_pane = CharPane::Left;
                    }
                }
                KeyCode::Enter if shift || alt => {
                    self.agent_composer
                        .insert(self.agent_composer_cursor, '\n');
                    self.agent_composer_cursor += 1;
                }
                KeyCode::Enter => {
                    let msg = std::mem::take(&mut self.agent_composer);
                    self.agent_composer_cursor = 0;
                    self.send_char_agent_message(msg);
                }
                KeyCode::Char('u') | KeyCode::Char('U') if ctrl => {
                    self.agent_composer.clear();
                    self.agent_composer_cursor = 0;
                }
                KeyCode::Char('b') | KeyCode::Char('B') if alt => {
                    self.agent_composer_cursor =
                        move_word_left(&self.agent_composer, self.agent_composer_cursor);
                }
                KeyCode::Char('f') | KeyCode::Char('F') if alt => {
                    self.agent_composer_cursor =
                        move_word_right(&self.agent_composer, self.agent_composer_cursor);
                }
                KeyCode::Backspace if ctrl || alt => {
                    delete_prev_word(&mut self.agent_composer, &mut self.agent_composer_cursor);
                }
                KeyCode::Backspace => {
                    if self.agent_composer_cursor > 0 {
                        let prev =
                            prev_char_boundary(&self.agent_composer, self.agent_composer_cursor);
                        self.agent_composer.drain(prev..self.agent_composer_cursor);
                        self.agent_composer_cursor = prev;
                    }
                }
                KeyCode::Delete => {
                    if self.agent_composer_cursor < self.agent_composer.len() {
                        let next =
                            next_char_boundary(&self.agent_composer, self.agent_composer_cursor);
                        self.agent_composer.drain(self.agent_composer_cursor..next);
                    }
                }
                KeyCode::Left if ctrl || alt => {
                    self.agent_composer_cursor =
                        move_word_left(&self.agent_composer, self.agent_composer_cursor);
                }
                KeyCode::Right if ctrl || alt => {
                    self.agent_composer_cursor =
                        move_word_right(&self.agent_composer, self.agent_composer_cursor);
                }
                KeyCode::Left => {
                    self.agent_composer_cursor =
                        prev_char_boundary(&self.agent_composer, self.agent_composer_cursor);
                }
                KeyCode::Right => {
                    self.agent_composer_cursor =
                        next_char_boundary(&self.agent_composer, self.agent_composer_cursor);
                }
                KeyCode::Home => self.agent_composer_cursor = 0,
                KeyCode::End => self.agent_composer_cursor = self.agent_composer.len(),
                KeyCode::Up => {
                    if self.agent_composer.is_empty() {
                        self.agent_scroll = self.agent_scroll.saturating_add(2);
                    } else if let Some(pos) = move_cursor_vertical(
                        &self.agent_composer,
                        self.agent_composer_cursor,
                        self.last_agent_composer_width,
                        2,
                        -1,
                    ) {
                        self.agent_composer_cursor = pos;
                    } else if self.agent_composer_cursor > 0 {
                        self.agent_composer_cursor = 0;
                    } else {
                        self.agent_scroll = self.agent_scroll.saturating_add(2);
                    }
                }
                KeyCode::Down => {
                    if self.agent_composer.is_empty() {
                        self.agent_scroll = self.agent_scroll.saturating_sub(2);
                    } else if let Some(pos) = move_cursor_vertical(
                        &self.agent_composer,
                        self.agent_composer_cursor,
                        self.last_agent_composer_width,
                        2,
                        1,
                    ) {
                        self.agent_composer_cursor = pos;
                    } else if self.agent_composer_cursor < self.agent_composer.len() {
                        self.agent_composer_cursor = self.agent_composer.len();
                    } else {
                        self.agent_scroll = self.agent_scroll.saturating_sub(2);
                    }
                }
                KeyCode::PageUp => self.agent_scroll = self.agent_scroll.saturating_add(4),
                KeyCode::PageDown => self.agent_scroll = self.agent_scroll.saturating_sub(4),
                KeyCode::Char(c) if !ctrl && !alt => {
                    self.agent_composer.insert(self.agent_composer_cursor, c);
                    self.agent_composer_cursor += c.len_utf8();
                }
                _ => {}
            }
            return;
        }

        if !ctrl && !alt {
            match k.code {
                KeyCode::Char('s') | KeyCode::Char('S') => {
                    self.start_synthesize();
                    return;
                }
                KeyCode::Char('i') | KeyCode::Char('I') => {
                    self.open_import_modal();
                    return;
                }
                KeyCode::Char('e') | KeyCode::Char('E') => {
                    self.open_export_modal();
                    return;
                }
                KeyCode::Char('h') => {
                    self.char_pane = CharPane::Left;
                    self.clamp_char_cursors();
                    return;
                }
                KeyCode::Char('l') => {
                    self.char_pane = CharPane::Right;
                    self.char_agent_tab_open = false;
                    self.clamp_char_cursors();
                    return;
                }
                KeyCode::Esc => {
                    self.switch_flow(TopFlow::Chat);
                    return;
                }
                _ => {}
            }
        }

        match self.char_pane {
            CharPane::Left => {
                let items = self.left_items();
                if self.left_cursor >= items.len() {
                    self.left_cursor = items.len().saturating_sub(1);
                }
                let step = if shift { 0.5 } else { 0.1 };
                match k.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        self.left_cursor = self.left_cursor.saturating_sub(1);
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        if self.left_cursor + 1 < items.len() {
                            self.left_cursor += 1;
                        }
                    }
                    KeyCode::Left => match items.get(self.left_cursor) {
                        Some(LeftItem::Dial(key)) => {
                            let v = self.spec.dial(key) - step;
                            self.spec.set_dial(key, v);
                            self.mark_spec_dirty();
                        }
                        Some(LeftItem::Trunk) => self.activate_left_item(LeftItem::Trunk),
                        Some(LeftItem::FourthWall) => self.activate_left_item(LeftItem::FourthWall),
                        _ => {}
                    },
                    KeyCode::Right => match items.get(self.left_cursor) {
                        Some(LeftItem::Dial(key)) => {
                            let v = self.spec.dial(key) + step;
                            self.spec.set_dial(key, v);
                            self.mark_spec_dirty();
                        }
                        Some(LeftItem::Trunk) => self.activate_left_item(LeftItem::Trunk),
                        Some(LeftItem::FourthWall) => self.activate_left_item(LeftItem::FourthWall),
                        _ => {}
                    },
                    KeyCode::Char('0') => {
                        if let Some(LeftItem::Dial(key)) = items.get(self.left_cursor) {
                            self.spec.set_dial(key, 0.0);
                            self.mark_spec_dirty();
                        }
                    }
                    KeyCode::Enter | KeyCode::Char(' ') => {
                        if let Some(it) = items.get(self.left_cursor).cloned() {
                            self.activate_left_item(it);
                        }
                    }
                    _ => {}
                }
            }
            CharPane::Right => {
                let items = self.right_items();
                if self.right_cursor >= items.len() {
                    self.right_cursor = items.len().saturating_sub(1);
                }
                match k.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        self.right_cursor = self.right_cursor.saturating_sub(1);
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        if self.right_cursor + 1 < items.len() {
                            self.right_cursor += 1;
                        }
                    }
                    KeyCode::Char('+') | KeyCode::Char('a') => {
                        self.activate_right_item(RightItem::AddGold);
                    }
                    KeyCode::Char('-') => {
                        self.activate_right_item(RightItem::AddAntiSlop);
                    }
                    KeyCode::Char('d') | KeyCode::Delete | KeyCode::Backspace => {
                        if let Some(RightItem::Sample(idx)) = items.get(self.right_cursor) {
                            self.delete_anchor(*idx);
                        }
                    }
                    KeyCode::Char(' ') => match items.get(self.right_cursor) {
                        Some(RightItem::Sample(idx)) => {
                            if let Some(s) = self.spec.samples.get_mut(*idx) {
                                s.kind = if s.is_gold() {
                                    "anti_slop".into()
                                } else {
                                    "gold".into()
                                };
                                self.mark_spec_dirty();
                            }
                        }
                        Some(RightItem::CustomEnabled) => {
                            self.activate_right_item(RightItem::CustomEnabled);
                        }
                        Some(RightItem::UceVoice) => {
                            self.activate_right_item(RightItem::UceVoice);
                        }
                        _ => {}
                    },
                    KeyCode::Enter => {
                        if let Some(it) = items.get(self.right_cursor).cloned() {
                            self.activate_right_item(it);
                        }
                    }
                    _ => {}
                }
            }
            CharPane::Agent => {}
        }
    }

    fn on_key_modal(&mut self, k: KeyEvent) {
        let Some(modal) = self.modal.take() else {
            return;
        };
        match modal {
            Modal::Export(mut ex) => {
                if k.code == KeyCode::Esc {
                    return;
                }
                if ex.editing_path {
                    match k.code {
                        KeyCode::Enter => ex.editing_path = false,
                        KeyCode::Backspace => {
                            ex.out_path.pop();
                        }
                        KeyCode::Char(c) if !k.modifiers.contains(KeyModifiers::CONTROL) => {
                            ex.out_path.push(c);
                        }
                        _ => {}
                    }
                    self.modal = Some(Modal::Export(ex));
                    return;
                }
                match k.code {
                    KeyCode::Left | KeyCode::Up => {
                        ex.format_idx =
                            (ex.format_idx + ExportFmt::ALL.len() - 1) % ExportFmt::ALL.len();
                        ex.out_path =
                            ExportFmt::ALL[ex.format_idx].default_out(self.active_character_id());
                        ex.result_msg = None;
                    }
                    KeyCode::Right | KeyCode::Down => {
                        ex.format_idx = (ex.format_idx + 1) % ExportFmt::ALL.len();
                        ex.out_path =
                            ExportFmt::ALL[ex.format_idx].default_out(self.active_character_id());
                        ex.result_msg = None;
                    }
                    KeyCode::Char('t') | KeyCode::Char(' ') => {
                        ex.include_tier_b = !ex.include_tier_b;
                    }
                    KeyCode::Char('p') => {
                        ex.editing_path = true;
                    }
                    KeyCode::Enter => {
                        let res = self.execute_export(&ex);
                        ex.result_msg = Some(res);
                    }
                    _ => {}
                }
                self.modal = Some(Modal::Export(ex));
            }
            Modal::Prompt(mut pr) => {
                let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
                let alt = k.modifiers.contains(KeyModifiers::ALT);
                pr.cursor = pr.cursor.min(pr.input.len());
                match k.code {
                    KeyCode::Esc => return,
                    KeyCode::Char('u') | KeyCode::Char('U') if ctrl => {
                        pr.input.clear();
                        pr.cursor = 0;
                        pr.error = None;
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::Char('b') | KeyCode::Char('B') if alt => {
                        pr.cursor = move_word_left(&pr.input, pr.cursor);
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::Char('f') | KeyCode::Char('F') if alt => {
                        pr.cursor = move_word_right(&pr.input, pr.cursor);
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::Backspace if ctrl || alt => {
                        delete_prev_word(&mut pr.input, &mut pr.cursor);
                        pr.error = None;
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::Backspace => {
                        if pr.cursor > 0 {
                            let prev = prev_char_boundary(&pr.input, pr.cursor);
                            pr.input.drain(prev..pr.cursor);
                            pr.cursor = prev;
                        }
                        pr.error = None;
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::Delete => {
                        if pr.cursor < pr.input.len() {
                            let next = next_char_boundary(&pr.input, pr.cursor);
                            pr.input.drain(pr.cursor..next);
                        }
                        pr.error = None;
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::Left if ctrl || alt => {
                        pr.cursor = move_word_left(&pr.input, pr.cursor);
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::Right if ctrl || alt => {
                        pr.cursor = move_word_right(&pr.input, pr.cursor);
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::Left => {
                        pr.cursor = prev_char_boundary(&pr.input, pr.cursor);
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::Right => {
                        pr.cursor = next_char_boundary(&pr.input, pr.cursor);
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::Home => {
                        pr.cursor = 0;
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::End => {
                        pr.cursor = pr.input.len();
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::Up => {
                        if let Some(pos) = move_cursor_vertical(
                            &pr.input,
                            pr.cursor,
                            self.last_prompt_input_width,
                            2,
                            -1,
                        ) {
                            pr.cursor = pos;
                        } else {
                            pr.cursor = 0;
                        }
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::Down => {
                        if let Some(pos) = move_cursor_vertical(
                            &pr.input,
                            pr.cursor,
                            self.last_prompt_input_width,
                            2,
                            1,
                        ) {
                            pr.cursor = pos;
                        } else {
                            pr.cursor = pr.input.len();
                        }
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    KeyCode::Enter => {
                        if let Err(e) = self.submit_prompt(&pr) {
                            pr.error = Some(e);
                            self.modal = Some(Modal::Prompt(pr));
                        }
                    }
                    KeyCode::Char(c) if !ctrl && !alt => {
                        pr.input.insert(pr.cursor, c);
                        pr.cursor += c.len_utf8();
                        pr.error = None;
                        self.modal = Some(Modal::Prompt(pr));
                    }
                    _ => {
                        self.modal = Some(Modal::Prompt(pr));
                    }
                }
            }
            Modal::CharSwitcher(mut cs) => match k.code {
                KeyCode::Esc => return,
                KeyCode::Up | KeyCode::Char('k') => {
                    cs.cursor = cs.cursor.saturating_sub(1);
                    self.modal = Some(Modal::CharSwitcher(cs));
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    if cs.cursor + 1 < cs.rows.len() {
                        cs.cursor += 1;
                    }
                    self.modal = Some(Modal::CharSwitcher(cs));
                }
                KeyCode::Enter | KeyCode::Char(' ') => {
                    let row = cs.rows.get(cs.cursor).cloned();
                    self.apply_char_switcher_row(row);
                }
                KeyCode::Char('d') | KeyCode::Char('D') | KeyCode::Delete => {
                    let row_idx = cs.cursor;
                    self.request_delete_char_switcher_row(cs, row_idx);
                }
                _ => {
                    self.modal = Some(Modal::CharSwitcher(cs));
                }
            },
            Modal::ConfirmDeleteCharacter { id, name } => match k.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    self.apply_delete_character(&id);
                }
                KeyCode::Esc | KeyCode::Char('n') | KeyCode::Char('N') => return,
                _ => {
                    self.modal = Some(Modal::ConfirmDeleteCharacter { id, name });
                }
            },
            Modal::UcePicker(mut up) => match k.code {
                KeyCode::Esc => return,
                KeyCode::Up => {
                    up.cursor = up.cursor.saturating_sub(1);
                    if up.cursor < up.scroll {
                        up.scroll = up.cursor;
                    }
                    self.modal = Some(Modal::UcePicker(up));
                }
                KeyCode::Down => {
                    if up.cursor + 1 < up.filtered.len() {
                        up.cursor += 1;
                    }
                    self.modal = Some(Modal::UcePicker(up));
                }
                KeyCode::PageUp => {
                    up.cursor = up.cursor.saturating_sub(8);
                    up.scroll = up.scroll.saturating_sub(8);
                    self.modal = Some(Modal::UcePicker(up));
                }
                KeyCode::PageDown => {
                    up.cursor = (up.cursor + 8).min(up.filtered.len().saturating_sub(1));
                    self.modal = Some(Modal::UcePicker(up));
                }
                KeyCode::Enter | KeyCode::Char(' ') => {
                    if let Some(row) = up.filtered.get(up.cursor) {
                        let pin = row.pin_value().to_string();
                        self.toggle_uce_pin(&pin);
                    }
                    self.modal = Some(Modal::UcePicker(up));
                }
                KeyCode::Backspace => {
                    up.query.pop();
                    up.rebuild_filter();
                    self.modal = Some(Modal::UcePicker(up));
                }
                KeyCode::Char(c) if !k.modifiers.contains(KeyModifiers::CONTROL) => {
                    up.query.push(c);
                    up.rebuild_filter();
                    self.modal = Some(Modal::UcePicker(up));
                }
                _ => {
                    self.modal = Some(Modal::UcePicker(up));
                }
            },
            Modal::Tools(mut tm) => {
                let total_rows = self.tools.entries.len() + 1; // +1 for Load Custom Tools JSON
                match k.code {
                    KeyCode::Esc => return,
                    KeyCode::Up | KeyCode::Char('k') => {
                        tm.cursor = tm.cursor.saturating_sub(1);
                        self.modal = Some(Modal::Tools(tm));
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        if tm.cursor + 1 < total_rows {
                            tm.cursor += 1;
                        }
                        self.modal = Some(Modal::Tools(tm));
                    }
                    KeyCode::Enter | KeyCode::Char(' ') => {
                        if tm.cursor < self.tools.entries.len() {
                            if !self.tools.toggle(tm.cursor) {
                                self.status_msg = Some(
                                    "bash tool is disabled by default (unsandboxed); restart studio with --allow-bash to enable it"
                                        .into(),
                                );
                            }
                            self.modal = Some(Modal::Tools(tm));
                        } else {
                            self.open_load_custom_tools_modal();
                        }
                    }
                    _ => {
                        self.modal = Some(Modal::Tools(tm));
                    }
                }
            }
            Modal::IdChange(idc) => match k.code {
                KeyCode::Char('r') | KeyCode::Char('R') => self.apply_id_change_rename(idc),
                KeyCode::Char('c') | KeyCode::Char('C') => self.apply_id_change_copy(idc),
                KeyCode::Esc => self.apply_id_change_cancel(idc),
                _ => {
                    self.modal = Some(Modal::IdChange(idc));
                }
            },
        }
    }

    fn apply_id_change_rename(&mut self, idc: IdChangeModal) {
        let valid_slug = |s: &str| {
            !s.is_empty()
                && s != "."
                && s != ".."
                && !s.contains('/')
                && !s.contains('\\')
                && !s.contains('\0')
        };
        if idc.old_id == idc.new_id || !valid_slug(&idc.old_id) || !valid_slug(&idc.new_id) {
            self.status_msg = Some(format!("Invalid character rename '{}' → '{}'", idc.old_id, idc.new_id));
            return;
        }
        let old_dir = self.characters_dir.join(&idc.old_id);
        let new_dir = self.characters_dir.join(&idc.new_id);
        if new_dir.exists() {
            if let Err(e) = std::fs::remove_dir_all(&new_dir) {
                self.status_msg = Some(format!("Rename failed removing '{}': {e}", idc.new_id));
                return;
            }
        }
        if let Err(e) = std::fs::rename(&old_dir, &new_dir) {
            self.status_msg = Some(format!("Rename failed: {e}"));
            return;
        }
        // Update `"id"` inside `<new_id>/spec.json` and `<new_id>/character.json` if present.
        for fname in ["spec.json", "character.json"] {
            let p = new_dir.join(fname);
            if p.is_file() {
                if let Ok(raw) = std::fs::read_to_string(&p) {
                    if let Ok(mut v) = serde_json::from_str::<serde_json::Value>(&raw) {
                        if let Some(obj) = v.as_object_mut() {
                            obj.insert("id".into(), serde_json::Value::String(idc.new_id.clone()));
                            if let Ok(out) = serde_json::to_string_pretty(&v) {
                                let _ = std::fs::write(&p, out + "\n");
                            }
                        }
                    }
                }
            }
        }

        self.spec.id = idc.new_id.clone();
        self.loaded_char_id = Some(idc.new_id.clone());

        // Migrate any open chat thread key/state and Inkblot history referencing old_id.
        if self.active_thread_char_id == idc.old_id {
            self.active_thread_char_id = idc.new_id.clone();
        }
        if let Some(threads) = self.char_threads.remove(&idc.old_id) {
            self.char_threads.insert(idc.new_id.clone(), threads);
        }
        if let Some(idx) = self.active_thread_idx.remove(&idc.old_id) {
            self.active_thread_idx.insert(idc.new_id.clone(), idx);
        }
        if self.agent_history_char_id == idc.old_id {
            self.agent_history_char_id = idc.new_id.clone();
        }
        if let Some(ah) = self.agent_histories.remove(&idc.old_id) {
            self.agent_histories.insert(idc.new_id.clone(), ah);
        }
        if self.agent_last_spec_id == idc.old_id {
            self.agent_last_spec_id = idc.new_id.clone();
        }

        // Refresh models & health_characters list locally, removing old_id from MRU and bumping new_id.
        let prev_ab_a_id = self.models.get(self.ab_char_a_idx).map(|m| {
            if m.id == idc.old_id {
                idc.new_id.clone()
            } else {
                m.id.clone()
            }
        });
        self.mru_map.remove(&idc.old_id);
        self.models.retain(|m| m.id != idc.new_id || m.is_base);
        if let Some(m) = self.models.iter_mut().find(|m| m.id == idc.old_id && !m.is_base) {
            m.id = idc.new_id.clone();
            if !self.spec.name.trim().is_empty() {
                m.name = self.spec.name.clone();
            }
            if !self.spec.description.trim().is_empty() {
                m.description = self.spec.description.clone();
            }
        } else {
            let avail: Vec<String> = existing_knob_names(&new_dir).into_iter().collect();
            self.models.push(ModelInfo {
                id: idc.new_id.clone(),
                name: self.spec.name.clone(),
                description: self.spec.description.clone(),
                default_knobs: self.spec.pad_defaults.clone(),
                available_knobs: avail,
                has_tier_b: false,
                param_bytes: 0,
                is_base: false,
            });
        }
        if let Some(pos) = self.models.iter().position(|m| m.id == idc.new_id) {
            self.active_char_idx = pos;
        }
        if let Some(ab_id) = prev_ab_a_id {
            if let Some(pos) = self.models.iter().position(|m| m.id == ab_id) {
                self.ab_char_a_idx = pos;
            }
        }
        self.touch_character_mru(&idc.new_id);
        self.health_characters = self
            .models
            .iter()
            .filter(|m| !m.is_base)
            .map(|m| m.id.clone())
            .collect();
        self.clamp_ab_char_a();

        if idc.from_synth {
            self.launch_synthesize_inner(idc.new_id, idc.stay_in_char);
        } else {
            if let Some(client) = self.client.clone() {
                let tx = self.bg_tx.clone();
                std::thread::spawn(move || {
                    let res = client
                        .reload_characters()
                        .and_then(|_| client.list_models());
                    let _ = tx.send(BgMsg::CharactersReloaded(res));
                });
            }
            self.status_msg = Some(format!("Renamed '{}' → '{}'", idc.old_id, idc.new_id));
        }
    }

    fn apply_id_change_copy(&mut self, idc: IdChangeModal) {
        self.spec.id = idc.new_id.clone();
        self.loaded_char_id = None;
        self.dirty = true;
        if idc.from_synth {
            self.launch_synthesize_inner(idc.new_id, idc.stay_in_char);
        } else {
            self.status_msg = Some(format!(
                "Saved as copy '{}' — press [s] to synthesize",
                idc.new_id
            ));
        }
    }

    fn apply_id_change_cancel(&mut self, idc: IdChangeModal) {
        if !idc.from_synth {
            self.spec.id = idc.old_id;
        } else {
            self.agent_pending_after_synth = false;
        }
    }

    fn apply_char_switcher_row(&mut self, row: Option<CharSwitcherRow>) {
        match row {
            Some(CharSwitcherRow::Model(idx)) => {
                self.select_character_idx(idx);
            }
            Some(CharSwitcherRow::NewCharacter) => {
                self.open_new_character_modal();
            }
            None => {}
        }
    }

    fn request_delete_char_switcher_row(&mut self, cs: CharSwitcherModal, row_idx: usize) {
        match cs.rows.get(row_idx) {
            Some(CharSwitcherRow::Model(mi)) => {
                if let Some(m) = self.models.get(*mi).cloned() {
                    if m.is_base || m.id == "base" || m.id == "__base__" {
                        self.status_msg = Some("Cannot delete the stock base model".into());
                        self.modal = Some(Modal::CharSwitcher(cs));
                        return;
                    }
                    let name = if !m.name.trim().is_empty() {
                        m.name
                    } else {
                        m.id.clone()
                    };
                    self.modal = Some(Modal::ConfirmDeleteCharacter { id: m.id, name });
                } else {
                    self.modal = Some(Modal::CharSwitcher(cs));
                }
            }
            Some(CharSwitcherRow::NewCharacter) | None => {
                self.modal = Some(Modal::CharSwitcher(cs));
            }
        }
    }

    fn apply_delete_character(&mut self, id: &str) {
        let valid_slug = !id.is_empty()
            && id != "."
            && id != ".."
            && !id.contains('/')
            && !id.contains('\\')
            && !id.contains('\0');
        if !valid_slug {
            self.status_msg = Some(format!("Invalid character ID '{id}'"));
            return;
        }
        if id == "base"
            || id == "__base__"
            || self.models.iter().any(|m| m.id == id && m.is_base)
        {
            self.status_msg = Some("Cannot delete the stock base model".into());
            return;
        }

        let char_dir = self.characters_dir.join(id);
        if char_dir.exists() {
            if let Err(e) = std::fs::remove_dir_all(&char_dir) {
                self.status_msg = Some(format!("Delete failed for '{id}': {e}"));
                return;
            }
        }

        let prev_active_id = self.active_character_id().to_string();
        let prev_ab_a_id = self.models.get(self.ab_char_a_idx).map(|m| m.id.clone());
        let was_active = prev_active_id == id
            || self.spec.id == id
            || self.loaded_char_id.as_deref() == Some(id);

        if was_active {
            self.cancel_streaming();
            self.cancel_agent_streaming();
        }

        self.mru_map.remove(id);
        save_mru_map(&self.characters_dir, &self.mru_map);
        self.char_threads.remove(id);
        self.active_thread_idx.remove(id);
        self.agent_histories.remove(id);
        self.models.retain(|m| m.id != id || m.is_base);
        self.sort_models_mru();
        self.health_characters.retain(|c| c != id);
        if self.ab_snap_a.as_ref().is_some_and(|s| s.char_id == id) {
            self.ab_snap_a = None;
        }

        if self.active_thread_char_id == id {
            self.turns.clear();
            self.chat_compacted_from = 0;
            self.chat_last_prompt_tokens = 0;
            self.chat_last_usage_prompt_chars = 0;
            self.chat_pending_wire_chars = 0;
            self.composer.clear();
            self.composer_cursor = 0;
            self.chat_scroll = 0;
            self.split = None;
            self.tool_rounds_used = 0;
            self.active_thread_char_id.clear();
        }
        if self.agent_history_char_id == id {
            self.agent_turns.clear();
            self.agent_compacted_from = 0;
            self.agent_last_prompt_tokens = 0;
            self.agent_last_usage_prompt_chars = 0;
            self.agent_pending_wire_chars = 0;
            self.agent_last_spec_id.clear();
            self.agent_last_spec_hash = 0;
            self.agent_scroll = 0;
            self.agent_tool_rounds_used = 0;
            self.agent_history_char_id.clear();
        }

        if was_active {
            if self.models.is_empty() {
                self.active_char_idx = 0;
                self.loaded_char_id = None;
                let fallback_id = self.base_model_id.clone();
                self.spec =
                    load_or_init_spec(&self.characters_dir.join(&fallback_id), &fallback_id);
                self.dirty = false;
                self.switch_character_thread(&fallback_id);
                self.switch_agent_history_to(&fallback_id);
                self.clamp_char_cursors();
            } else {
                self.active_char_idx = Self::pick_default_char_idx(&self.models);
                let target_id = self.active_character_id().to_string();
                self.switch_character_thread(&target_id);
                self.sync_active_character();
            }
        } else if let Some(pos) = self.models.iter().position(|m| m.id == prev_active_id) {
            self.active_char_idx = pos;
        } else if !self.models.is_empty() {
            self.active_char_idx = Self::pick_default_char_idx(&self.models);
            let target_id = self.active_character_id().to_string();
            self.switch_character_thread(&target_id);
            self.sync_active_character();
        }
        if let Some(ab_id) = prev_ab_a_id {
            if let Some(pos) = self.models.iter().position(|m| m.id == ab_id) {
                self.ab_char_a_idx = pos;
            } else {
                self.ab_char_a_idx = 0;
            }
        }
        self.clamp_ab_char_a();

        if let Some(client) = self.client.clone() {
            let tx = self.bg_tx.clone();
            std::thread::spawn(move || {
                let res = client
                    .reload_characters()
                    .and_then(|_| client.list_models());
                let _ = tx.send(BgMsg::CharactersReloaded(res));
            });
        }
        self.status_msg = Some(format!("Deleted '{id}'"));
    }

    fn submit_prompt(&mut self, pr: &PromptModal) -> Result<(), String> {
        let val = pr.input.trim().to_string();
        match pr.kind.clone() {
            PromptKind::ImportV2Card => {
                let imported = import_v2_card_path(Path::new(&val))?;
                let new_id = imported.id.clone();
                self.spec = imported;
                self.loaded_char_id = None;
                self.dirty = true;
                self.switch_agent_history_to(&new_id);
                self.switch_flow(TopFlow::Character);
                self.status_msg = Some(format!(
                    "Imported Character Card V2 \"{}\" ({} anchors) — ^S to synthesize",
                    self.spec.name,
                    self.spec.samples.len()
                ));
                Ok(())
            }
            PromptKind::NewCharacter => {
                if val.is_empty() {
                    return Err("Name cannot be empty".into());
                }
                let id = slugify_id(&val);
                let mut sp = CharacterSpec::default();
                sp.id = id.clone();
                sp.name = val;
                self.spec = sp;
                self.loaded_char_id = None;
                self.dirty = true;
                self.switch_agent_history_to(&id);
                self.switch_flow(TopFlow::Character);
                self.status_msg = Some(format!(
                    "Created draft character \"{id}\" — edit & press ^S to synthesize"
                ));
                Ok(())
            }
            PromptKind::LoadCustomTools => {
                if val.is_empty() {
                    return Err("Path cannot be empty".into());
                }
                let n = self.tools.load_custom_tools_path(Path::new(&val))?;
                self.status_msg = Some(format!("Loaded {n} custom OpenAI tool(s) from {val}"));
                self.open_tools_modal();
                Ok(())
            }
            PromptKind::AddAnchor { is_gold } => {
                if !val.is_empty() {
                    self.spec.samples.push(DialogueSample {
                        kind: if is_gold {
                            "gold".into()
                        } else {
                            "anti_slop".into()
                        },
                        user: String::new(),
                        reply: val,
                    });
                    self.mark_spec_dirty();
                }
                Ok(())
            }
            PromptKind::EditField(target) => {
                match target {
                    EditTarget::Name => {
                        if !val.is_empty() {
                            self.spec.name = val;
                            self.mark_spec_dirty();
                        }
                    }
                    EditTarget::Id => {
                        if !val.is_empty() {
                            let new_id = slugify_id(&val);
                            if let Some(old_id) = self.loaded_char_id.clone() {
                                if new_id != old_id && self.characters_dir.join(&old_id).is_dir() {
                                    let target_exists = self.characters_dir.join(&new_id).exists();
                                    self.modal = Some(Modal::IdChange(IdChangeModal {
                                        old_id,
                                        new_id,
                                        target_exists,
                                        from_synth: false,
                                        stay_in_char: false,
                                    }));
                                    return Ok(());
                                }
                            }
                            self.spec.id = new_id;
                            self.mark_spec_dirty();
                        }
                    }
                    EditTarget::Description => {
                        self.spec.description = val;
                        self.mark_spec_dirty();
                    }
                    EditTarget::Era => {
                        self.spec.world.era = val;
                        self.mark_spec_dirty();
                    }
                    EditTarget::Role => {
                        self.spec.world.role = val;
                        self.mark_spec_dirty();
                    }
                    EditTarget::Notes => {
                        self.spec.world.notes = val;
                        self.mark_spec_dirty();
                    }
                    EditTarget::UceTags => {
                        self.spec.uce_tags = val
                            .split(',')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(String::from)
                            .collect();
                        self.mark_spec_dirty();
                    }
                    EditTarget::CustomXLabel => {
                        self.spec.custom_pad.x_label = val;
                        self.mark_spec_dirty();
                    }
                    EditTarget::CustomYLabel => {
                        self.spec.custom_pad.y_label = val;
                        self.mark_spec_dirty();
                    }
                    EditTarget::SampleReply(idx) => {
                        if let Some(s) = self.spec.samples.get_mut(idx) {
                            s.reply = val;
                            self.mark_spec_dirty();
                        }
                    }
                    EditTarget::V2Personality => {
                        self.spec.v2_extra.personality = val;
                        self.mark_spec_dirty();
                    }
                    EditTarget::V2Scenario => {
                        self.spec.v2_extra.scenario = val;
                        self.mark_spec_dirty();
                    }
                    EditTarget::V2CreatorNotes => {
                        self.spec.v2_extra.creator_notes = val;
                        self.mark_spec_dirty();
                    }
                    EditTarget::V2PostHistory => {
                        self.spec.v2_extra.post_history_instructions = val;
                        self.mark_spec_dirty();
                    }
                    EditTarget::V2Creator => {
                        self.spec.v2_extra.creator = val;
                        self.mark_spec_dirty();
                    }
                    EditTarget::V2Version => {
                        self.spec.v2_extra.character_version = val;
                        self.mark_spec_dirty();
                    }
                }
                Ok(())
            }
        }
    }

    fn execute_export(&self, ex: &ExportModal) -> Result<String, String> {
        let fmt = ExportFmt::ALL[ex.format_idx];
        let out_path = PathBuf::from(ex.out_path.trim());
        if fmt == ExportFmt::V2Json {
            let card = self.spec.to_card_v2_json();
            if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            let text = serde_json::to_string_pretty(&card).map_err(|e| e.to_string())? + "\n";
            std::fs::write(&out_path, &text)
                .map_err(|e| format!("{}: {e}", out_path.display()))?;
            return Ok(format!(
                "Exported {} → {} ({})",
                fmt.label(),
                out_path.display(),
                fmt_bytes(text.len() as u64)
            ));
        }

        let cart_dir = self.active_character_dir();
        if !cart_dir.exists() {
            return Err(format!(
                "Cartridge directory {} does not exist yet (press ^S in Character to synthesize first)",
                cart_dir.display()
            ));
        }
        let disk_knobs = existing_knob_names(&cart_dir);
        let avail_knobs = self.effective_request_knobs();
        let knobs: Vec<String> = avail_knobs
            .iter()
            .filter(|(k, _)| disk_knobs.contains(k.as_str()))
            .map(|(k, v)| format!("{k}={v:.2}"))
            .collect();
        let args = crate::export::Args {
            cartridge: cart_dir,
            out: out_path.clone(),
            format: fmt.to_export_format(),
            knobs,
            base_model: self.base_model_id.clone(),
            include_tier_b: ex.include_tier_b,
            dtype: Some(crate::export::OutDtype::Bf16),
            config: None,
        };
        crate::export::run_quiet(&args, true)?;
        let bytes = dir_or_file_bytes(&out_path);
        Ok(format!(
            "Exported {} → {} ({})",
            fmt.label(),
            out_path.display(),
            fmt_bytes(bytes)
        ))
    }

    fn on_mouse_modal(&mut self, m: MouseEvent) {
        let (col, row) = (m.column, m.row);
        match m.kind {
            MouseEventKind::ScrollUp => match &mut self.modal {
                Some(Modal::UcePicker(up)) => {
                    up.cursor = up.cursor.saturating_sub(2);
                    up.scroll = up.scroll.saturating_sub(2);
                }
                Some(Modal::CharSwitcher(cs)) => {
                    cs.cursor = cs.cursor.saturating_sub(1);
                }
                Some(Modal::Tools(tm)) => {
                    tm.cursor = tm.cursor.saturating_sub(1);
                }
                _ => {}
            },
            MouseEventKind::ScrollDown => match &mut self.modal {
                Some(Modal::UcePicker(up)) => {
                    let max_i = up.filtered.len().saturating_sub(1);
                    up.cursor = (up.cursor + 2).min(max_i);
                }
                Some(Modal::CharSwitcher(cs)) => {
                    let max_i = cs.rows.len().saturating_sub(1);
                    cs.cursor = (cs.cursor + 1).min(max_i);
                }
                Some(Modal::Tools(tm)) => {
                    let max_i = self.tools.entries.len();
                    tm.cursor = (tm.cursor + 1).min(max_i);
                }
                _ => {}
            },
            MouseEventKind::Down(MouseButton::Left) => {
                let hit = self
                    .hits
                    .modal_hits
                    .iter()
                    .find(|(r, _)| in_rect(col, row, *r))
                    .map(|(_, act)| act.clone());

                if let Some(action) = hit {
                    self.apply_modal_action(action);
                    return;
                }
                // Clicking outside the modal frame dismisses it cleanly without losing focus.
                if self.hits.modal_rect.width > 0 && !in_rect(col, row, self.hits.modal_rect) {
                    if let Some(Modal::IdChange(idc)) = self.modal.take() {
                        self.apply_id_change_cancel(idc);
                    }
                }
            }
            _ => {}
        }
    }

    fn apply_modal_action(&mut self, action: ModalAction) {
        match action {
            ModalAction::Close => {
                if let Some(Modal::IdChange(idc)) = self.modal.take() {
                    self.apply_id_change_cancel(idc);
                }
            }
            ModalAction::IdChangeRename => {
                if let Some(Modal::IdChange(idc)) = self.modal.take() {
                    self.apply_id_change_rename(idc);
                }
            }
            ModalAction::IdChangeCopy => {
                if let Some(Modal::IdChange(idc)) = self.modal.take() {
                    self.apply_id_change_copy(idc);
                }
            }
            ModalAction::Confirm => {
                let Some(modal) = self.modal.take() else {
                    return;
                };
                match modal {
                    Modal::Export(mut ex) => {
                        ex.editing_path = false;
                        ex.result_msg = Some(self.execute_export(&ex));
                        self.modal = Some(Modal::Export(ex));
                    }
                    Modal::Prompt(mut pr) => {
                        if let Err(e) = self.submit_prompt(&pr) {
                            pr.error = Some(e);
                            self.modal = Some(Modal::Prompt(pr));
                        }
                    }
                    other => {
                        self.modal = Some(other);
                    }
                }
            }
            ModalAction::ExportFormat(idx) => {
                let active_id = self.active_character_id().to_string();
                if let Some(Modal::Export(ref mut ex)) = self.modal {
                    if idx < ExportFmt::ALL.len() {
                        ex.format_idx = idx;
                        ex.editing_path = false;
                        ex.out_path = ExportFmt::ALL[idx].default_out(&active_id);
                        ex.result_msg = None;
                    }
                }
            }
            ModalAction::ExportToggleTierB => {
                if let Some(Modal::Export(ref mut ex)) = self.modal {
                    ex.include_tier_b = !ex.include_tier_b;
                }
            }
            ModalAction::ExportEditPath => {
                if let Some(Modal::Export(ref mut ex)) = self.modal {
                    ex.editing_path = true;
                }
            }
            ModalAction::SelectCharRow(idx) => {
                let row = if let Some(Modal::CharSwitcher(cs)) = self.modal.take() {
                    cs.rows.get(idx).cloned()
                } else {
                    None
                };
                self.apply_char_switcher_row(row);
            }
            ModalAction::RequestDeleteCharRow(idx) => {
                if let Some(Modal::CharSwitcher(cs)) = self.modal.take() {
                    self.request_delete_char_switcher_row(cs, idx);
                }
            }
            ModalAction::ConfirmDeleteChar => {
                if let Some(Modal::ConfirmDeleteCharacter { id, .. }) = self.modal.take() {
                    self.apply_delete_character(&id);
                }
            }
            ModalAction::ToggleUceRow(idx) => {
                let pin_opt = if let Some(Modal::UcePicker(ref mut up)) = self.modal {
                    if idx < up.filtered.len() {
                        up.cursor = idx;
                        Some(up.filtered[idx].pin_value().to_string())
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(pin) = pin_opt {
                    self.toggle_uce_pin(&pin);
                }
            }
            ModalAction::ToggleToolRow(idx) => {
                if let Some(Modal::Tools(ref mut tm)) = self.modal {
                    tm.cursor = idx;
                }
                if !self.tools.toggle(idx) {
                    self.status_msg = Some(
                        "bash tool is disabled by default (unsandboxed); restart studio with --allow-bash to enable it"
                            .into(),
                    );
                }
            }
            ModalAction::ToolPresetPi4 => {
                self.tools.apply_preset_pi4();
                self.status_msg = Some(if self.tools.allow_bash {
                    "Tools preset: pi 4 (read/write/edit/bash [unsandboxed])".into()
                } else {
                    "Tools preset: pi 4 (read/write/edit; bash disabled — pass --allow-bash)".into()
                });
            }
            ModalAction::ToolPresetReadOnly => {
                self.tools.apply_preset_readonly();
                self.status_msg = Some("Tools preset: Read-Only (read/ls/find/grep)".into());
            }
            ModalAction::ToolPresetOffAll => {
                self.tools.disable_all();
                self.status_msg = Some("Tools preset: Off All".into());
            }
            ModalAction::LoadCustomTools => {
                self.open_load_custom_tools_modal();
            }
        }
    }

    /// Handle mouse click, drag, and scroll events across Chat, Character, and all Modals.
    pub fn on_mouse(&mut self, m: MouseEvent) {
        if self.modal.is_some() {
            self.on_mouse_modal(m);
            return;
        }
        let (col, row) = (m.column, m.row);
        match m.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                self.pad_dragging = false;
                self.slider_dragging = None;

                if in_rect(col, row, self.hits.tab_chat) {
                    self.switch_flow(TopFlow::Chat);
                    return;
                }
                if in_rect(col, row, self.hits.tab_character) {
                    self.switch_flow(TopFlow::Character);
                    return;
                }

                if self.flow == TopFlow::Chat {
                    if in_rect(col, row, self.hits.btn_new_thread) {
                        self.new_thread_for_active_character();
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_clear_thread) {
                        self.delete_or_clear_active_thread();
                        return;
                    }
                    if let Some((_, tidx)) = self
                        .hits
                        .thread_rows
                        .iter()
                        .find(|(r, _)| in_rect(col, row, *r))
                        .copied()
                    {
                        self.select_thread_idx(tidx);
                        return;
                    }
                    if let Some((_, cidx)) = self
                        .hits
                        .thread_char_rows
                        .iter()
                        .find(|(r, _)| in_rect(col, row, *r))
                        .copied()
                    {
                        self.select_character_idx(cidx);
                        self.chat_focus = ChatFocus::Composer;
                        return;
                    }
                    if in_rect(col, row, self.hits.pad_rect) {
                        self.chat_focus = ChatFocus::PadRail;
                        self.pad_dragging = true;
                        self.update_pad_from_mouse(col, row);
                        return;
                    }
                    for (i, r) in self.hits.pad_tabs.iter().enumerate() {
                        if in_rect(col, row, *r) {
                            self.active_pad = PadTab::from_index(i);
                            return;
                        }
                    }
                    if in_rect(col, row, self.hits.btn_new_char) {
                        self.open_new_character_modal();
                        return;
                    }
                    if in_rect(col, row, self.hits.char_selector) {
                        self.open_char_switcher_modal();
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_eco_lush) {
                        self.knobs.insert("thinking_economy".into(), -0.4);
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_eco_crisp) {
                        self.knobs.insert("thinking_economy".into(), 0.0);
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_eco_terse) {
                        self.knobs.insert("thinking_economy".into(), 0.8);
                        return;
                    }
                    for r in &self.hits.think_pills {
                        if in_rect(col, row, *r) {
                            self.show_thinking = !self.show_thinking;
                            self.chat_focus = ChatFocus::Composer;
                            return;
                        }
                    }
                    if in_rect(col, row, self.hits.btn_pin_gold) {
                        self.pin_latest(true);
                        self.chat_focus = ChatFocus::Composer;
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_pin_slop) {
                        self.pin_latest(false);
                        self.chat_focus = ChatFocus::Composer;
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_retake) {
                        self.retake_latest();
                        self.chat_focus = ChatFocus::Composer;
                        return;
                    }
                    for (i, r) in self.hits.btn_ab_modes.iter().enumerate() {
                        if in_rect(col, row, *r) {
                            self.set_ab_mode(AbMode::ALL[i]);
                            self.chat_focus = ChatFocus::Composer;
                            return;
                        }
                    }
                    if in_rect(col, row, self.hits.btn_ab_action) {
                        match self.ab_mode {
                            AbMode::SnapAVsLiveB => self.pin_ab_snap_a(),
                            AbMode::CharAVsCharB => self.cycle_ab_char_a(),
                            AbMode::BaseVsLive => {}
                        }
                        self.chat_focus = ChatFocus::Composer;
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_keep_a) {
                        self.keep_split_choice(false);
                        self.chat_focus = ChatFocus::Composer;
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_keep_b) {
                        self.keep_split_choice(true);
                        self.chat_focus = ChatFocus::Composer;
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_ab_toggle) {
                        self.toggle_ab_split();
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_tools) {
                        self.open_tools_modal();
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_export) {
                        self.open_export_modal();
                        return;
                    }
                    // Clicking in the composer OR anywhere in the Chat transcript keeps Composer focused!
                    if in_rect(col, row, self.hits.composer)
                        || in_rect(col, row, self.hits.chat_area)
                    {
                        self.chat_focus = ChatFocus::Composer;
                        return;
                    }
                } else {
                    // Character flow: Inkblot quick-action pills & footer actions
                    if in_rect(col, row, self.hits.btn_agent_chat_jump) {
                        self.jump_to_chat_with_active_character();
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_agent_synth_chat) {
                        self.start_synthesize();
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_synth) {
                        self.start_synthesize();
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_import) {
                        self.open_import_modal();
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_export) {
                        self.open_export_modal();
                        return;
                    }
                    if in_rect(col, row, self.hits.btn_char_agent_toggle) {
                        self.toggle_char_agent_pill();
                        return;
                    }
                    // Standard-width 2-tab header bar (`[Anchors & UCE]` | `[✦ Agent Chat]`)
                    if in_rect(col, row, self.hits.char_tab_anchors) {
                        self.char_agent_tab_open = false;
                        self.char_pane = CharPane::Right;
                        return;
                    }
                    if in_rect(col, row, self.hits.char_tab_agent) {
                        self.char_agent_tab_open = true;
                        self.char_pane = CharPane::Agent;
                        return;
                    }
                    // Clicking into Co-Creator Agent composer or pane focuses CharPane::Agent cleanly
                    if in_rect(col, row, self.hits.char_agent_composer)
                        || in_rect(col, row, self.hits.char_agent_pane)
                    {
                        self.char_pane = CharPane::Agent;
                        return;
                    }
                    // Check spark-slider bars first for direct click + drag!
                    let slider_hit = self
                        .hits
                        .char_sliders
                        .iter()
                        .find(|(r, _)| in_rect(col, row, *r))
                        .copied();
                    if let Some((rect, key)) = slider_hit {
                        self.char_pane = CharPane::Left;
                        if let Some(pos) = self
                            .left_items()
                            .iter()
                            .position(|it| *it == LeftItem::Dial(key))
                        {
                            self.left_cursor = pos;
                        }
                        self.slider_dragging = Some((key, rect));
                        self.update_slider_from_mouse(key, rect, col);
                        return;
                    }
                    // Check left-pane rows
                    let left_hit = self
                        .hits
                        .char_left_rows
                        .iter()
                        .find(|(r, _)| in_rect(col, row, *r))
                        .map(|(_, it)| it.clone());
                    if let Some(item) = left_hit {
                        self.char_pane = CharPane::Left;
                        if let Some(pos) = self.left_items().iter().position(|it| *it == item) {
                            self.left_cursor = pos;
                        }
                        self.activate_left_item(item);
                        return;
                    }
                    // Check anchor `[×]` delete pills before general right-pane rows!
                    let del_hit = self
                        .hits
                        .char_anchor_deletes
                        .iter()
                        .find(|(r, _)| in_rect(col, row, *r))
                        .map(|(_, idx)| *idx);
                    if let Some(idx) = del_hit {
                        self.char_pane = CharPane::Right;
                        self.delete_anchor(idx);
                        return;
                    }
                    // Check right-pane rows
                    let right_hit = self
                        .hits
                        .char_right_rows
                        .iter()
                        .find(|(r, _)| in_rect(col, row, *r))
                        .map(|(_, it)| it.clone());
                    if let Some(item) = right_hit {
                        self.char_pane = CharPane::Right;
                        if let Some(pos) = self.right_items().iter().position(|it| *it == item) {
                            self.right_cursor = pos;
                        }
                        self.activate_right_item(item);
                        return;
                    }
                    // Clicking empty space in left/right pane switches pane focus cleanly.
                    if in_rect(col, row, self.hits.char_left_pane) {
                        self.char_pane = CharPane::Left;
                        return;
                    }
                    if in_rect(col, row, self.hits.char_right_pane) {
                        self.char_pane = CharPane::Right;
                        return;
                    }
                }
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                if self.flow == TopFlow::Chat
                    && (self.pad_dragging || in_rect(col, row, self.hits.pad_rect))
                {
                    self.pad_dragging = true;
                    self.update_pad_from_mouse(col, row);
                } else if self.flow == TopFlow::Character {
                    if let Some((key, rect)) = self.slider_dragging {
                        self.update_slider_from_mouse(key, rect, col);
                    }
                }
            }
            MouseEventKind::Up(MouseButton::Left) => {
                self.pad_dragging = false;
                self.slider_dragging = None;
            }
            MouseEventKind::ScrollUp => {
                if self.flow == TopFlow::Chat && in_rect(col, row, self.hits.chat_area) {
                    self.chat_scroll = self.chat_scroll.saturating_add(2);
                } else if self.flow == TopFlow::Character {
                    if in_rect(col, row, self.hits.char_agent_pane) {
                        self.agent_scroll = self.agent_scroll.saturating_add(2);
                    } else if in_rect(col, row, self.hits.char_left_pane) {
                        self.left_scroll = self.left_scroll.saturating_sub(2);
                    } else if in_rect(col, row, self.hits.char_right_pane) {
                        self.right_scroll = self.right_scroll.saturating_sub(2);
                    }
                }
            }
            MouseEventKind::ScrollDown => {
                if self.flow == TopFlow::Chat && in_rect(col, row, self.hits.chat_area) {
                    self.chat_scroll = self.chat_scroll.saturating_sub(2);
                } else if self.flow == TopFlow::Character {
                    if in_rect(col, row, self.hits.char_agent_pane) {
                        self.agent_scroll = self.agent_scroll.saturating_sub(2);
                    } else if in_rect(col, row, self.hits.char_left_pane) {
                        self.left_scroll = self.left_scroll.saturating_add(2);
                    } else if in_rect(col, row, self.hits.char_right_pane) {
                        self.right_scroll = self.right_scroll.saturating_add(2);
                    }
                }
            }
            _ => {}
        }
    }

    pub fn update_pad_from_mouse(&mut self, col: u16, row: u16) {
        let r = self.hits.pad_rect;
        if r.width < 2 || r.height < 2 {
            return;
        }
        let cx = col.clamp(r.x, r.x + r.width - 1) - r.x;
        let cy = row.clamp(r.y, r.y + r.height - 1) - r.y;
        let nx = (cx as f32) / ((r.width - 1) as f32);
        let ny = 1.0 - (cy as f32) / ((r.height - 1) as f32);
        let x = -2.0 + 4.0 * nx;
        let y = -2.0 + 4.0 * ny;
        self.set_active_pad_xy(x, y);
    }

    pub fn update_slider_from_mouse(&mut self, key: &'static str, rect: Rect, col: u16) {
        if rect.width < 2 {
            return;
        }
        let cx = col.clamp(rect.x, rect.x + rect.width - 1) - rect.x;
        let norm = (cx as f32) / ((rect.width - 1) as f32);
        let val = -2.0 + 4.0 * norm;
        self.spec.set_dial(key, val);
        self.mark_spec_dirty();
    }
}

fn in_rect(col: u16, row: u16, r: Rect) -> bool {
    r.width > 0
        && r.height > 0
        && col >= r.x
        && col < r.x + r.width
        && row >= r.y
        && row < r.y + r.height
}

fn prev_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.saturating_sub(1);
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = (idx + 1).min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn normalize_paste_multiline(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

fn normalize_paste_single_line(text: &str) -> String {
    let norm = normalize_paste_multiline(text);
    norm.replace('\n', " ")
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

pub(crate) fn move_word_left(s: &str, cursor: usize) -> usize {
    let cur = cursor.min(s.len());
    let before = &s[..cur];
    let mut iter = before.char_indices().rev().peekable();
    while let Some(&(_, c)) = iter.peek() {
        if !is_word_char(c) {
            iter.next();
        } else {
            break;
        }
    }
    let mut target = 0usize;
    while let Some(&(i, c)) = iter.peek() {
        if is_word_char(c) {
            target = i;
            iter.next();
        } else {
            break;
        }
    }
    target
}

pub(crate) fn move_word_right(s: &str, cursor: usize) -> usize {
    let cur = cursor.min(s.len());
    let after = &s[cur..];
    let mut iter = after.char_indices().peekable();
    while let Some(&(_, c)) = iter.peek() {
        if !is_word_char(c) {
            iter.next();
        } else {
            break;
        }
    }
    while let Some(&(_, c)) = iter.peek() {
        if is_word_char(c) {
            iter.next();
        } else {
            break;
        }
    }
    match iter.peek() {
        Some(&(rel, _)) => cur + rel,
        None => s.len(),
    }
}

pub(crate) fn delete_prev_word(buf: &mut String, cursor: &mut usize) {
    let cur = (*cursor).min(buf.len());
    if cur == 0 {
        return;
    }
    let new_pos = move_word_left(buf, cur);
    buf.drain(new_pos..cur);
    *cursor = new_pos;
}

/// Move cursor up (`delta = -1`) or down (`delta = +1`) across visual wrapped composer rows,
/// matching the exact line-wrapping geometry of `ui::wrap_composer_lines`.
pub(crate) fn move_cursor_vertical(
    buf: &str,
    cursor: usize,
    width: usize,
    prefix_w: usize,
    delta: isize,
) -> Option<usize> {
    let text_w = width.saturating_sub(prefix_w).max(4);
    let cur = cursor.min(buf.len());
    // Build visual rows as vectors of byte offsets (one per char cell plus the end offset of that row).
    let mut rows: Vec<Vec<usize>> = vec![Vec::new()];
    let mut cur_row = 0usize;
    let mut cur_col = 0usize;
    let mut found_cur = false;

    for (byte_idx, ch) in buf.char_indices() {
        if !found_cur && byte_idx == cur {
            cur_row = rows.len() - 1;
            cur_col = rows.last().unwrap().len();
            found_cur = true;
        }
        if ch == '\n' {
            rows.last_mut().unwrap().push(byte_idx);
            rows.push(Vec::new());
            continue;
        }
        if rows.last().unwrap().len() >= text_w {
            rows.push(Vec::new());
            if !found_cur && byte_idx == cur {
                cur_row = rows.len() - 1;
                cur_col = 0;
                found_cur = true;
            }
        }
        rows.last_mut().unwrap().push(byte_idx);
    }
    // Push sentinel end-of-buffer offset onto final row
    if rows.last().unwrap().len() >= text_w && !buf.is_empty() && !buf.ends_with('\n') {
        rows.push(vec![buf.len()]);
    } else {
        rows.last_mut().unwrap().push(buf.len());
    }
    if !found_cur {
        cur_row = rows.len() - 1;
        cur_col = rows.last().unwrap().len().saturating_sub(1);
    }

    let target = cur_row as isize + delta;
    if target < 0 || target >= rows.len() as isize {
        return None;
    }
    let row = &rows[target as usize];
    if row.is_empty() {
        return None;
    }
    let idx = cur_col.min(row.len() - 1);
    Some(row[idx])
}

fn dir_or_file_bytes(p: &Path) -> u64 {
    if p.is_file() {
        return std::fs::metadata(p).map_or(0, |m| m.len());
    }
    let mut total = 0u64;
    if let Ok(rd) = std::fs::read_dir(p) {
        for e in rd.flatten() {
            total += dir_or_file_bytes(&e.path());
        }
    }
    total
}

fn fmt_bytes(b: u64) -> String {
    if b >= 1024 * 1024 {
        format!("{:.2} MB", b as f64 / (1024.0 * 1024.0))
    } else if b >= 1024 {
        format!("{:.1} KB", b as f64 / 1024.0)
    } else {
        format!("{b} B")
    }
}
