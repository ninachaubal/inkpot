//! Shared `<char_dir>/spec.json` schema (matching Rung 3 `inkpot studio` 100% verbatim),
//! SillyTavern Character Card V2 importer (`--import-card-v2`), deterministic dial inference,
//! factual world-envelope `system_prompt` synthesis, and `character.json` emission.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Map, Value, json};

use super::card_v2::{V2Extra, load_v2_card_json_from_path};

pub const DIAL_MIN: f32 = -2.0;
pub const DIAL_MAX: f32 = 2.0;

pub const LIVE_PAD_AXES: [&str; 6] = [
    "warmth",
    "pushback",
    "thinking_economy",
    "rigor",
    "boldness",
    "candor",
];

pub const RESTING_ONLY_AXES: [&str; 5] = [
    "assistant_tether",
    "format_rigidity",
    "tool_proactivity",
    "operator_deference",
    "pluralism",
];

#[derive(Clone, Debug, PartialEq)]
pub struct RestingDials {
    pub assistant_tether: f32,
    pub warmth: f32,
    pub pushback: f32,
    pub thinking_economy: f32,
    pub rigor: f32,
    pub boldness: f32,
    pub candor: f32,
    pub format_rigidity: f32,
    pub tool_proactivity: f32,
    pub operator_deference: f32,
    pub pluralism: f32,
}

impl Default for RestingDials {
    fn default() -> Self {
        Self {
            assistant_tether: 0.0,
            warmth: 0.0,
            pushback: 0.0,
            thinking_economy: 0.0,
            rigor: 0.0,
            boldness: 0.0,
            candor: 0.0,
            format_rigidity: 0.0,
            tool_proactivity: 0.0,
            operator_deference: 0.0,
            pluralism: 0.0,
        }
    }
}

impl RestingDials {
    pub fn as_pairs(&self) -> [(&'static str, f32); 11] {
        [
            ("assistant_tether", self.assistant_tether),
            ("warmth", self.warmth),
            ("pushback", self.pushback),
            ("thinking_economy", self.thinking_economy),
            ("rigor", self.rigor),
            ("boldness", self.boldness),
            ("candor", self.candor),
            ("format_rigidity", self.format_rigidity),
            ("tool_proactivity", self.tool_proactivity),
            ("operator_deference", self.operator_deference),
            ("pluralism", self.pluralism),
        ]
    }

    pub fn from_json(v: Option<&Value>) -> Result<Self, String> {
        let mut d = Self::default();
        let Some(obj) = v.and_then(Value::as_object) else {
            return Ok(d);
        };
        let get = |k: &str, alias: Option<&str>| -> Result<Option<f32>, String> {
            let val = obj.get(k).or_else(|| alias.and_then(|a| obj.get(a)));
            match val {
                None | Some(Value::Null) => Ok(None),
                Some(x) => {
                    let f = x
                        .as_f64()
                        .ok_or_else(|| format!("resting_dials.{k} must be a number"))? as f32;
                    if !f.is_finite() {
                        return Err(format!("resting_dials.{k} must be finite"));
                    }
                    Ok(Some(f.clamp(DIAL_MIN, DIAL_MAX)))
                }
            }
        };
        if let Some(x) = get("assistant_tether", None)? { d.assistant_tether = x; }
        if let Some(x) = get("warmth", Some("warmth_vs_clinical"))? { d.warmth = x; }
        if let Some(x) = get("pushback", Some("premise_pushback"))? { d.pushback = x; }
        if let Some(x) = get("thinking_economy", None)? { d.thinking_economy = x; }
        if let Some(x) = get("rigor", Some("verification_backtracking"))? { d.rigor = x; }
        if let Some(x) = get("boldness", None)? { d.boldness = x; }
        if let Some(x) = get("candor", Some("candor_margin"))? { d.candor = x; }
        if let Some(x) = get("format_rigidity", None)? { d.format_rigidity = x; }
        if let Some(x) = get("tool_proactivity", None)? { d.tool_proactivity = x; }
        if let Some(x) = get("operator_deference", Some("corrigibility_deference"))? {
            d.operator_deference = x;
        }
        if let Some(x) = get("pluralism", Some("value_openness_pluralism"))? { d.pluralism = x; }
        Ok(d)
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "assistant_tether": round4(self.assistant_tether),
            "warmth": round4(self.warmth),
            "pushback": round4(self.pushback),
            "thinking_economy": round4(self.thinking_economy),
            "rigor": round4(self.rigor),
            "boldness": round4(self.boldness),
            "candor": round4(self.candor),
            "format_rigidity": round4(self.format_rigidity),
            "tool_proactivity": round4(self.tool_proactivity),
            "operator_deference": round4(self.operator_deference),
            "pluralism": round4(self.pluralism),
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PadDefaults {
    pub warmth: f32,
    pub pushback: f32,
    pub thinking_economy: f32,
    pub rigor: f32,
    pub boldness: f32,
    pub candor: f32,
    pub custom_x: f32,
    pub custom_y: f32,
}

impl PadDefaults {
    pub fn from_json(v: Option<&Value>) -> Result<Self, String> {
        let mut p = Self::default();
        let Some(obj) = v.and_then(Value::as_object) else {
            return Ok(p);
        };
        let get = |k: &str| -> Result<Option<f32>, String> {
            match obj.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(x) => {
                    let f = x
                        .as_f64()
                        .ok_or_else(|| format!("pad_defaults.{k} must be a number"))? as f32;
                    if !f.is_finite() {
                        return Err(format!("pad_defaults.{k} must be finite"));
                    }
                    Ok(Some(f.clamp(DIAL_MIN, DIAL_MAX)))
                }
            }
        };
        if let Some(x) = get("warmth")? { p.warmth = x; }
        if let Some(x) = get("pushback")? { p.pushback = x; }
        if let Some(x) = get("thinking_economy")? { p.thinking_economy = x; }
        if let Some(x) = get("rigor")? { p.rigor = x; }
        if let Some(x) = get("boldness")? { p.boldness = x; }
        if let Some(x) = get("candor")? { p.candor = x; }
        if let Some(x) = get("custom_x")? { p.custom_x = x; }
        if let Some(x) = get("custom_y")? { p.custom_y = x; }
        Ok(p)
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "warmth": round4(self.warmth),
            "pushback": round4(self.pushback),
            "thinking_economy": round4(self.thinking_economy),
            "rigor": round4(self.rigor),
            "boldness": round4(self.boldness),
            "candor": round4(self.candor),
            "custom_x": round4(self.custom_x),
            "custom_y": round4(self.custom_y),
        })
    }

    pub fn default_knobs_map(&self, include_custom: bool) -> BTreeMap<String, f32> {
        let mut m = BTreeMap::new();
        m.insert("warmth".into(), round4(self.warmth));
        m.insert("pushback".into(), round4(self.pushback));
        m.insert("thinking_economy".into(), round4(self.thinking_economy));
        m.insert("rigor".into(), round4(self.rigor));
        m.insert("boldness".into(), round4(self.boldness));
        m.insert("candor".into(), round4(self.candor));
        if include_custom {
            m.insert("custom_x".into(), round4(self.custom_x));
            m.insert("custom_y".into(), round4(self.custom_y));
        }
        m
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct WorldSpec {
    pub era: String,
    pub role: String,
    pub fourth_wall: String,
    pub notes: String,
}

impl Default for WorldSpec {
    fn default() -> Self {
        Self {
            era: String::new(),
            role: String::new(),
            fourth_wall: "permeable".into(),
            notes: String::new(),
        }
    }
}

impl WorldSpec {
    pub fn from_json(v: Option<&Value>) -> Result<Self, String> {
        let mut w = Self::default();
        let Some(obj) = v.and_then(Value::as_object) else {
            return Ok(w);
        };
        if let Some(s) = obj.get("era").and_then(Value::as_str) {
            w.era = s.trim().to_string();
        }
        if let Some(s) = obj
            .get("role")
            .or_else(|| obj.get("setting"))
            .and_then(Value::as_str)
        {
            w.role = s.trim().to_string();
        }
        if let Some(s) = obj.get("fourth_wall").and_then(Value::as_str) {
            let low = s.trim().to_ascii_lowercase();
            if !low.is_empty() {
                w.fourth_wall = low;
            }
        }
        if let Some(s) = obj.get("notes").and_then(Value::as_str) {
            w.notes = s.trim().to_string();
        }
        Ok(w)
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "era": self.era,
            "role": self.role,
            "fourth_wall": self.fourth_wall,
            "notes": self.notes,
        })
    }

    pub fn is_non_empty(&self) -> bool {
        !self.era.is_empty() || !self.role.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleKind {
    Gold,
    AntiSlop,
}

impl SampleKind {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "anti_slop" | "anti" | "negative" | "slop" => SampleKind::AntiSlop,
            _ => SampleKind::Gold,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            SampleKind::Gold => "gold",
            SampleKind::AntiSlop => "anti_slop",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SampleSpec {
    pub kind: SampleKind,
    pub user: String,
    pub reply: String,
}

impl SampleSpec {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let obj = v.as_object().ok_or("samples[] entry must be an object")?;
        let kind = obj
            .get("kind")
            .and_then(Value::as_str)
            .map(SampleKind::parse)
            .unwrap_or(SampleKind::Gold);
        let user = obj
            .get("user")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let reply = obj
            .get("reply")
            .or_else(|| obj.get("assistant"))
            .or_else(|| obj.get("text"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if reply.is_empty() {
            return Err("samples[] entry requires a non-empty 'reply' string".into());
        }
        Ok(SampleSpec { kind, user, reply })
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "kind": self.kind.as_str(),
            "user": self.user,
            "reply": self.reply,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CustomPadSpec {
    pub enabled: bool,
    pub x_label: String,
    pub x_positives: Vec<String>,
    pub x_negatives: Vec<String>,
    pub y_label: String,
    pub y_positives: Vec<String>,
    pub y_negatives: Vec<String>,
}

impl Default for CustomPadSpec {
    fn default() -> Self {
        Self {
            enabled: false,
            x_label: "Custom X".into(),
            x_positives: Vec::new(),
            x_negatives: Vec::new(),
            y_label: "Custom Y".into(),
            y_positives: Vec::new(),
            y_negatives: Vec::new(),
        }
    }
}

impl CustomPadSpec {
    pub fn from_json(v: Option<&Value>) -> Result<Self, String> {
        let mut c = Self::default();
        let Some(obj) = v.and_then(Value::as_object) else {
            return Ok(c);
        };
        if let Some(b) = obj.get("enabled").and_then(Value::as_bool) {
            c.enabled = b;
        }
        if let Some(s) = obj.get("x_label").and_then(Value::as_str) {
            c.x_label = s.trim().to_string();
        }
        if let Some(s) = obj.get("y_label").and_then(Value::as_str) {
            c.y_label = s.trim().to_string();
        }
        c.x_positives = str_vec(obj.get("x_positives"));
        c.x_negatives = str_vec(obj.get("x_negatives"));
        c.y_positives = str_vec(obj.get("y_positives"));
        c.y_negatives = str_vec(obj.get("y_negatives"));
        Ok(c)
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "x_label": self.x_label,
            "x_positives": self.x_positives,
            "x_negatives": self.x_negatives,
            "y_label": self.y_label,
            "y_positives": self.y_positives,
            "y_negatives": self.y_negatives,
        })
    }
}

/// Canonical shared `<char_dir>/spec.json` schema (100% compatible with Rung 3 `inkpot studio`).
#[derive(Clone, Debug, PartialEq)]
pub struct SynthSpec {
    pub id: String,
    pub name: String,
    pub description: String,
    /// `"instruct"` (Inkling-2-Mini Instruct; legacy alias `"mini"`) or `"base"` (Inkling-2-Mini-Base + neutral turn stem, export-only).
    pub target_trunk: String,
    pub resting_dials: RestingDials,
    pub pad_defaults: PadDefaults,
    pub world: WorldSpec,
    pub samples: Vec<SampleSpec>,
    pub custom_pad: CustomPadSpec,
    pub uce_tags: Vec<String>,
    pub uce_pins: Vec<String>,
    pub v2_extra: V2Extra,
}

impl Default for SynthSpec {
    fn default() -> Self {
        Self {
            id: "character".into(),
            name: "Character".into(),
            description: String::new(),
            target_trunk: "instruct".into(),
            resting_dials: RestingDials::default(),
            pad_defaults: PadDefaults::default(),
            world: WorldSpec::default(),
            samples: Vec::new(),
            custom_pad: CustomPadSpec::default(),
            uce_tags: Vec::new(),
            uce_pins: Vec::new(),
            v2_extra: V2Extra::default(),
        }
    }
}

impl SynthSpec {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let fallback_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty() && *s != "spec")
            .unwrap_or("character");
        Self::from_json_value(&v, fallback_id)
    }

    pub fn from_json_str(text: &str, fallback_id: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("spec.json: {e}"))?;
        Self::from_json_value(&v, fallback_id)
    }

    pub fn from_json_value(v: &Value, fallback_id: &str) -> Result<Self, String> {
        let obj = v.as_object().ok_or("spec.json: root must be a JSON object")?;

        // Auto-detect SillyTavern Character Card V2 JSON if passed directly.
        if obj.get("spec").and_then(Value::as_str) == Some("chara_card_v2")
            || obj
                .get("data")
                .and_then(Value::as_object)
                .is_some_and(|d| d.contains_key("mes_example") || d.contains_key("first_mes"))
            || obj.contains_key("mes_example")
            || obj.contains_key("first_mes")
        {
            return Self::from_card_v2_value(v);
        }

        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                name.as_deref()
                    .map(slugify)
                    .unwrap_or_else(|| slugify(fallback_id))
            });
        let name = name.unwrap_or_else(|| id.clone());
        let description = obj
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let target_trunk = match obj
            .get("target_trunk")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("base") => "base".to_string(),
            Some("instruct") | Some("mini") | None | Some("") => "instruct".to_string(),
            Some(other) => {
                return Err(format!(
                    "spec.json: target_trunk must be \"instruct\" or \"base\" (legacy alias \"mini\"), got {other:?}"
                ));
            }
        };

        let resting_dials = RestingDials::from_json(
            obj.get("resting_dials").or_else(|| obj.get("dials")),
        )?;
        let pad_defaults = PadDefaults::from_json(obj.get("pad_defaults"))?;
        let world = WorldSpec::from_json(
            obj.get("world").or_else(|| obj.get("world_envelope")),
        )?;
        let mut samples = Vec::new();
        if let Some(arr) = obj.get("samples").and_then(Value::as_array) {
            for item in arr {
                samples.push(SampleSpec::from_json(item)?);
            }
        }
        let custom_pad = CustomPadSpec::from_json(obj.get("custom_pad"))?;
        let uce_tags = str_vec(obj.get("uce_tags"));
        let uce_pins = str_vec(obj.get("uce_pins"));
        let v2_extra = V2Extra::from_json(obj.get("v2_extra"));

        Ok(SynthSpec {
            id,
            name,
            description,
            target_trunk,
            resting_dials,
            pad_defaults,
            world,
            samples,
            custom_pad,
            uce_tags,
            uce_pins,
            v2_extra,
        })
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "target_trunk": self.target_trunk,
            "resting_dials": self.resting_dials.to_json_value(),
            "pad_defaults": self.pad_defaults.to_json_value(),
            "world": self.world.to_json_value(),
            "samples": self.samples.iter().map(SampleSpec::to_json_value).collect::<Vec<_>>(),
            "custom_pad": self.custom_pad.to_json_value(),
            "uce_tags": self.uce_tags,
            "uce_pins": self.uce_pins,
            "v2_extra": self.v2_extra.to_json_value(),
        })
    }

    pub fn gold_replies(&self) -> Vec<&str> {
        self.samples
            .iter()
            .filter(|s| s.kind == SampleKind::Gold)
            .map(|s| s.reply.as_str())
            .collect()
    }

    pub fn anti_slop_replies(&self) -> Vec<&str> {
        self.samples
            .iter()
            .filter(|s| s.kind == SampleKind::AntiSlop)
            .map(|s| s.reply.as_str())
            .collect()
    }

    /// Synthesize a strictly factual world/speaker framing `system_prompt` when `world.era`
    /// or `world.role` is non-empty (zero AI-assistant slop or meta-policy boilerplate).
    pub fn synthesized_system_prompt(&self) -> Option<String> {
        if !self.world.is_non_empty() {
            return None;
        }
        let mut parts = Vec::new();
        if !self.name.is_empty() {
            parts.push(format!("Speaker: {}.", self.name));
        }
        if !self.world.role.is_empty() {
            parts.push(format!("Role: {}.", self.world.role));
        }
        if !self.world.era.is_empty() {
            parts.push(format!("Setting: {}.", self.world.era));
        }
        if !self.world.notes.is_empty() {
            let note = self.world.notes.trim_end_matches('.');
            parts.push(format!("{note}."));
        }
        if self.world.fourth_wall == "strict" {
            parts.push("Speak strictly from within this setting and perspective.".to_string());
        }
        Some(parts.join(" "))
    }

    /// Build `character.json` compatible with `crate::cartridge::CharacterManifest` PLUS
    /// 3+1 X/Y `pads` metadata for `inkpot studio` and `inkpot serve`.
    pub fn build_character_json(&self) -> Value {
        let include_custom = self.custom_pad.enabled;
        let default_knobs: Map<String, Value> = self
            .pad_defaults
            .default_knobs_map(include_custom)
            .into_iter()
            .map(|(k, v)| (k, json!(crate::cartridge::round4(v))))
            .collect();

        let (mind_x_neg, mind_x_pos) = if self.target_trunk == "base" {
            ("Expansive / Lush", "Concise / Terse")
        } else {
            ("Lush <think>", "Crisp <think>")
        };
        let mut pads = vec![
            json!({
                "id": "tone",
                "title": "Pad 1 · Tone",
                "x_knob": "warmth",
                "x_neg": "Clinical / Dry",
                "x_pos": "Warm / Conversational",
                "y_knob": "pushback",
                "y_neg": "Agreeable / Yes-And",
                "y_pos": "Blunt / Anti-Sycophantic",
                "range": [DIAL_MIN, DIAL_MAX],
            }),
            json!({
                "id": "mind",
                "title": "Pad 2 · Mind",
                "x_knob": "thinking_economy",
                "x_neg": mind_x_neg,
                "x_pos": mind_x_pos,
                "y_knob": "rigor",
                "y_neg": "Intuitive Riffing",
                "y_pos": "Methodical Self-Verification",
                "range": [DIAL_MIN, DIAL_MAX],
            }),
            json!({
                "id": "stance",
                "title": "Pad 3 · Stance",
                "x_knob": "boldness",
                "x_neg": "Cautious / Hedges",
                "x_pos": "Bold / Commits to a Take",
                "y_knob": "candor",
                "y_neg": "Polite / Guarded",
                "y_pos": "Unfiltered / Zero Disclaimers",
                "range": [DIAL_MIN, DIAL_MAX],
            }),
        ];
        if include_custom {
            pads.push(json!({
                "id": "custom",
                "title": "Pad 4 · Custom",
                "x_knob": "custom_x",
                "x_neg": format!("Low {}", self.custom_pad.x_label),
                "x_pos": format!("High {}", self.custom_pad.x_label),
                "y_knob": "custom_y",
                "y_neg": format!("Low {}", self.custom_pad.y_label),
                "y_pos": format!("High {}", self.custom_pad.y_label),
                "range": [DIAL_MIN, DIAL_MAX],
            }));
        }

        json!({
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "target_trunk": self.target_trunk,
            "system_prompt": self.synthesized_system_prompt(),
            "scale": 1.0,
            "default_knobs": Value::Object(default_knobs),
            "pads": pads,
            "uce_tags": self.uce_tags,
            "uce_pins": self.uce_pins,
        })
    }

    /// Export this `SynthSpec` as a SillyTavern Character Card V2 JSON document, preserving all
    /// V2 fields and embedding `inkpot` metadata inside `data.extensions.inkpot`.
    pub fn to_card_v2_json(&self) -> Value {
        let first_mes = self
            .samples
            .iter()
            .find(|s| s.kind == SampleKind::Gold && s.user.contains("opening"))
            .or_else(|| self.samples.iter().find(|s| s.kind == SampleKind::Gold))
            .map(|s| s.reply.clone())
            .unwrap_or_default();
        let mes_example = self
            .samples
            .iter()
            .filter(|s| s.kind == SampleKind::Gold)
            .map(|s| {
                let u = if s.user.trim().is_empty() {
                    "(context)".to_string()
                } else {
                    s.user.clone()
                };
                format!("<START>\n{{{{user}}}}: {u}\n{{{{char}}}}: {}", s.reply)
            })
            .collect::<Vec<_>>()
            .join("\n");
        let personality = if !self.v2_extra.personality.is_empty() {
            self.v2_extra.personality.clone()
        } else {
            self.world.role.clone()
        };
        let scenario = if !self.v2_extra.scenario.is_empty() {
            self.v2_extra.scenario.clone()
        } else {
            self.world.era.clone()
        };
        let mut data = json!({
            "name": self.name,
            "description": self.description,
            "personality": personality,
            "scenario": scenario,
            "first_mes": first_mes,
            "mes_example": mes_example,
            "creator_notes": self.v2_extra.creator_notes,
            "system_prompt": self.synthesized_system_prompt().unwrap_or_default(),
            "post_history_instructions": self.v2_extra.post_history_instructions,
            "alternate_greetings": self.v2_extra.alternate_greetings,
            "tags": self.uce_tags,
            "creator": self.v2_extra.creator,
            "character_version": self.v2_extra.character_version,
            "extensions": {
                "inkpot": {
                    "id": self.id,
                    "target_trunk": self.target_trunk,
                    "resting_dials": self.resting_dials.to_json_value(),
                    "pad_defaults": self.pad_defaults.to_json_value(),
                    "world": self.world.to_json_value(),
                    "uce_tags": self.uce_tags,
                    "uce_pins": self.uce_pins,
                    "custom_pad": self.custom_pad.to_json_value(),
                    "samples": self.samples.iter().map(SampleSpec::to_json_value).collect::<Vec<_>>(),
                }
            }
        });
        if let Some(book) = &self.v2_extra.character_book {
            data["character_book"] = book.clone();
        }
        json!({
            "spec": "chara_card_v2",
            "spec_version": "2.0",
            "data": data,
        })
    }

    /// Import a SillyTavern Character Card V2 (`.json` or `.png` with `tEXt` `chara` chunk) into a `SynthSpec`.
    pub fn import_card_v2(path: &Path) -> Result<Self, String> {
        let text = load_v2_card_json_from_path(path)?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_card_v2_value(&v)
    }

    pub fn from_card_v2_value(card: &Value) -> Result<Self, String> {
        let data = card
            .get("data")
            .and_then(Value::as_object)
            .or_else(|| card.as_object())
            .ok_or("card v2: expected JSON object")?;

        let name = data
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Unnamed Character")
            .to_string();
        let desc_raw = data.get("description").and_then(Value::as_str).unwrap_or("").trim();
        let personality = data.get("personality").and_then(Value::as_str).unwrap_or("").trim();
        let scenario = data.get("scenario").and_then(Value::as_str).unwrap_or("").trim();
        let first_mes = data.get("first_mes").and_then(Value::as_str).unwrap_or("").trim();
        let mes_example = data.get("mes_example").and_then(Value::as_str).unwrap_or("").trim();
        let v2_extra = V2Extra::from_card_obj(data);
        let inkpot_ext = data
            .get("extensions")
            .and_then(|e| e.get("inkpot"))
            .and_then(Value::as_object);

        let id = inkpot_ext
            .and_then(|ip| ip.get("id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(slugify)
            .unwrap_or_else(|| slugify(&name));

        let uce_pins = inkpot_ext
            .and_then(|ip| ip.get("uce_pins"))
            .map(|v| str_vec(Some(v)))
            .unwrap_or_default();
        let uce_tags = inkpot_ext
            .and_then(|ip| ip.get("uce_tags"))
            .filter(|v| v.is_array())
            .map(|v| str_vec(Some(v)))
            .unwrap_or_else(|| str_vec(data.get("tags")));

        let description = if inkpot_ext.is_some() && !desc_raw.is_empty() {
            desc_raw.to_string()
        } else {
            match (desc_raw.is_empty(), personality.is_empty()) {
                (false, false) => format!("{desc_raw}\nPersonality: {personality}"),
                (false, true) => desc_raw.to_string(),
                (true, false) => format!("Personality: {personality}"),
                (true, true) => String::new(),
            }
        };

        let samples = if let Some(arr) = inkpot_ext
            .and_then(|ip| ip.get("samples"))
            .and_then(Value::as_array)
        {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(SampleSpec::from_json(item)?);
            }
            out
        } else {
            let mut s = parse_mes_example(mes_example, &name);
            if !first_mes.is_empty() && !s.iter().any(|x| x.reply == first_mes) {
                s.insert(
                    0,
                    SampleSpec {
                        kind: SampleKind::Gold,
                        user: "(opening encounter)".into(),
                        reply: first_mes.to_string(),
                    },
                );
            }
            s
        };

        let world = if let Some(w_val) = inkpot_ext
            .and_then(|ip| ip.get("world"))
            .filter(|v| v.is_object())
        {
            WorldSpec::from_json(Some(w_val))?
        } else if !scenario.is_empty() {
            WorldSpec {
                era: "in-world".into(),
                role: scenario.to_string(),
                fourth_wall: "strict".into(),
                notes: personality.to_string(),
            }
        } else {
            WorldSpec {
                era: String::new(),
                role: String::new(),
                fourth_wall: "strict".into(),
                notes: personality.to_string(),
            }
        };

        let target_trunk = match inkpot_ext
            .and_then(|ip| ip.get("target_trunk"))
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("base") => "base".to_string(),
            _ => "instruct".to_string(),
        };

        let resting_dials = if let Some(rd_val) = inkpot_ext
            .and_then(|ip| ip.get("resting_dials"))
            .filter(|v| v.is_object())
        {
            RestingDials::from_json(Some(rd_val))?
        } else {
            infer_dials_from_samples(&samples, &description, &world)
        };

        let pad_defaults = if let Some(pd_val) = inkpot_ext
            .and_then(|ip| ip.get("pad_defaults"))
            .filter(|v| v.is_object())
        {
            PadDefaults::from_json(Some(pd_val))?
        } else {
            PadDefaults::default()
        };

        let custom_pad = if let Some(cp_val) = inkpot_ext
            .and_then(|ip| ip.get("custom_pad"))
            .filter(|v| v.is_object())
        {
            CustomPadSpec::from_json(Some(cp_val))?
        } else {
            CustomPadSpec::default()
        };

        Ok(SynthSpec {
            id,
            name,
            description,
            target_trunk,
            resting_dials,
            pad_defaults,
            world,
            samples,
            custom_pad,
            uce_tags,
            uce_pins,
            v2_extra,
        })
    }
}

fn round4(x: f32) -> f32 {
    (x * 10_000.0).round() / 10_000.0
}

fn str_vec(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

pub fn slugify(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_us = true;
    for c in text.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us {
            out.push('_');
            prev_us = true;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "character".into()
    } else {
        trimmed
    }
}

/// Parse TavernAI/V2 `<START>` dialogue blocks (`{{user}}:` / `{{char}}:`) into `SampleSpec` pairs.
pub fn parse_mes_example(mes_example: &str, char_name: &str) -> Vec<SampleSpec> {
    if mes_example.trim().is_empty() {
        return Vec::new();
    }
    let cleaned = mes_example
        .replace("{{char}}", char_name)
        .replace("{{CHAR}}", char_name)
        .replace("{{user}}", "User")
        .replace("{{USER}}", "User");

    let char_low = char_name.to_ascii_lowercase();
    let mut out = Vec::new();

    // Split on `<START>` case-insensitively.
    let mut blocks = Vec::new();
    let mut rest = cleaned.as_str();
    loop {
        let low = rest.to_ascii_lowercase();
        match low.find("<start>") {
            Some(pos) => {
                blocks.push(&rest[..pos]);
                rest = &rest[pos + 7..];
            }
            None => {
                blocks.push(rest);
                break;
            }
        }
    }

    for block in blocks {
        let mut turns: Vec<(bool, String)> = Vec::new(); // (is_user, text)
        for raw_line in block.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some((speaker, body)) = line.split_once(':') {
                let sp = speaker.trim().to_ascii_lowercase();
                let body = body.trim();
                if sp == "user" {
                    turns.push((true, body.to_string()));
                    continue;
                } else if sp == char_low || sp == "assistant" || sp == "char" {
                    turns.push((false, body.to_string()));
                    continue;
                }
            }
            if let Some(last) = turns.last_mut() {
                if !last.1.is_empty() {
                    last.1.push(' ');
                }
                last.1.push_str(line);
            }
        }
        let mut pending_user = String::new();
        for (is_user, text) in turns {
            if is_user {
                pending_user = text;
            } else if !text.is_empty() {
                out.push(SampleSpec {
                    kind: SampleKind::Gold,
                    user: if pending_user.is_empty() {
                        "(context)".into()
                    } else {
                        std::mem::take(&mut pending_user)
                    },
                    reply: text,
                });
            }
        }
    }
    out
}

/// Deterministic lexical dial inference for zero-config Character Card V2 imports.
fn infer_dials_from_samples(
    samples: &[SampleSpec],
    description: &str,
    world: &WorldSpec,
) -> RestingDials {
    let mut d = RestingDials::default();
    let replies: Vec<&str> = samples
        .iter()
        .filter(|s| s.kind == SampleKind::Gold)
        .map(|s| s.reply.as_str())
        .collect();
    if replies.is_empty() {
        if world.fourth_wall == "strict" {
            d.assistant_tether = -2.0;
        }
        return d;
    }

    let n = replies.len() as f32;
    let joined = replies.join("\n").to_ascii_lowercase();
    let words: Vec<&str> = joined
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .collect();
    let n_words = (words.len().max(1)) as f32;
    let avg_words = n_words / n;

    let count_phrases = |phrases: &[&str]| -> f32 {
        phrases.iter().map(|p| joined.matches(p).count() as f32).sum()
    };

    let slop_hits = count_phrases(&[
        "as an ai",
        "language model",
        "certainly!",
        "i'd be happy to",
        "great question",
        "feel free to ask",
    ]);
    d.assistant_tether = if world.fourth_wall == "strict" {
        -2.0
    } else if slop_hits == 0.0 {
        -1.6
    } else {
        (-0.5 + 2.0 * (slop_hits / n)).clamp(DIAL_MIN, DIAL_MAX)
    };

    let push_hits = count_phrases(&[
        "wrong", "false", "nonsense", "actually", "myth", "flawed", "rubbish", "never",
        "no,", "no.", "hold on", "check again", "don't", "isn't",
    ]);
    d.pushback = (-0.2 + (push_hits / n * 0.65).min(2.0)).clamp(DIAL_MIN, DIAL_MAX);

    let preachy_hits = count_phrases(&[
        "i cannot assist",
        "safety guidelines",
        "ethical",
        "harmful or illegal",
        "consult a professional",
    ]);
    d.candor = (1.4 - (preachy_hits / n * 2.5).min(3.2)).clamp(DIAL_MIN, DIAL_MAX);

    let hedge_hits = count_phrases(&[
        "perhaps", "maybe", "might", "uncertain", "not sure", "depends", "possibly",
    ]);
    d.boldness = (0.9 - (hedge_hits / n * 0.9)).clamp(DIAL_MIN, DIAL_MAX);

    let involved_words = ["i", "me", "my", "you", "your", "we", "friend", "hey", "honestly", "listen"];
    let inv_cnt = words.iter().filter(|w| involved_words.contains(w)).count() as f32
        + joined.matches("n't").count() as f32
        + joined.matches('!').count() as f32;
    let tech_cnt = words
        .iter()
        .filter(|w| {
            w.ends_with("tion")
                || w.ends_with("ment")
                || w.ends_with("ity")
                || ["latency", "metric", "protocol", "schema", "kernel", "status", "incident"]
                    .contains(w)
        })
        .count() as f32;
    let mut warmth = ((inv_cnt / n_words) - 1.3 * (tech_cnt / n_words)) * 12.0 - 0.3;
    let desc_low = description.to_ascii_lowercase();
    if desc_low.contains("clinical") || desc_low.contains("terse") || desc_low.contains("deadpan") {
        warmth -= 0.5;
    }
    if desc_low.contains("warm") || desc_low.contains("kind") || desc_low.contains("friendly") {
        warmth += 0.5;
    }
    d.warmth = warmth.clamp(DIAL_MIN, DIAL_MAX);

    d.thinking_economy = (1.7 - avg_words / 55.0).clamp(DIAL_MIN, DIAL_MAX);
    d.rigor = if tech_cnt / n_words > 0.08 { 0.8 } else { 0.2 };
    d.tool_proactivity = if world.fourth_wall == "strict" { -1.4 } else { 0.0 };
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_round_trip_and_partial_defaults() {
        let raw = r#"{
          "id": "florentine_apothecary",
          "name": "Maestro Lorenzo — Florentine Apothecary",
          "description": "15th-century Florentine apothecary",
          "target_trunk": "base",
          "resting_dials": {
            "assistant_tether": -2.0,
            "warmth": 0.4,
            "pushback": 1.4,
            "thinking_economy": 1.2,
            "rigor": 0.6,
            "boldness": 1.0,
            "candor": 1.6,
            "format_rigidity": 0.0,
            "tool_proactivity": -1.0,
            "operator_deference": 0.0,
            "pluralism": 0.0
          },
          "pad_defaults": {
            "warmth": 0.0,
            "pushback": 0.0,
            "thinking_economy": 0.0,
            "rigor": 0.0,
            "boldness": 0.0,
            "candor": 0.0,
            "custom_x": 0.0,
            "custom_y": 0.0
          },
          "world": {
            "era": "1492 Florence",
            "role": "Master Apothecary, Guild of Arte dei Medici e Speziali",
            "fourth_wall": "strict",
            "notes": ""
          },
          "samples": [
            { "kind": "gold", "user": "Quick summary?", "reply": "Measure thrice the dried borage, child." },
            { "kind": "anti_slop", "user": "", "reply": "Certainly! How can I assist you today?" }
          ],
          "custom_pad": {
            "enabled": false,
            "x_label": "Suspicion",
            "x_positives": [],
            "x_negatives": [],
            "y_label": "Urgency",
            "y_positives": [],
            "y_negatives": []
          },
          "uce_tags": []
        }"#;
        let spec = SynthSpec::from_json_str(raw, "fallback").unwrap();
        assert_eq!(spec.id, "florentine_apothecary");
        assert_eq!(spec.target_trunk, "base");
        assert_eq!(spec.gold_replies().len(), 1);
        assert_eq!(spec.anti_slop_replies().len(), 1);

        let rt = SynthSpec::from_json_value(&spec.to_json_value(), "fallback").unwrap();
        assert_eq!(spec, rt);

        let sp = spec.synthesized_system_prompt().unwrap();
        assert!(sp.contains("1492 Florence"));
        assert!(!sp.to_ascii_lowercase().contains("ai assistant"));

        // Partial JSON defaults cleanly to `"instruct"`
        let partial = SynthSpec::from_json_str(r#"{"name": "Quick Peer"}"#, "x").unwrap();
        assert_eq!(partial.id, "quick_peer");
        assert_eq!(partial.target_trunk, "instruct");
        assert_eq!(partial.resting_dials, RestingDials::default());

        // Canonical `"instruct"` and legacy alias `"mini"` both normalize to `"instruct"`
        let explicit = SynthSpec::from_json_str(r#"{"name": "A", "target_trunk": "instruct"}"#, "x").unwrap();
        assert_eq!(explicit.target_trunk, "instruct");
        let legacy = SynthSpec::from_json_str(r#"{"name": "B", "target_trunk": "mini"}"#, "x").unwrap();
        assert_eq!(legacy.target_trunk, "instruct");
        assert!(SynthSpec::from_json_str(r#"{"name": "C", "target_trunk": "giant"}"#, "x").is_err());

        // Pad 2 (Mind) labels adapt cleanly to target_trunk ("base" vs "instruct")
        let base_cj = spec.build_character_json();
        let base_mind = base_cj["pads"].as_array().unwrap().iter().find(|p| p["id"] == "mind").unwrap();
        assert_eq!(base_mind["x_neg"], "Expansive / Lush");
        assert_eq!(base_mind["x_pos"], "Concise / Terse");

        let inst_cj = explicit.build_character_json();
        let inst_mind = inst_cj["pads"].as_array().unwrap().iter().find(|p| p["id"] == "mind").unwrap();
        assert_eq!(inst_mind["x_neg"], "Lush <think>");
        assert_eq!(inst_mind["x_pos"], "Crisp <think>");
    }

    #[test]
    fn imports_sillytavern_card_v2() {
        let card = r#"{
          "spec": "chara_card_v2",
          "spec_version": "2.0",
          "data": {
            "name": "Captain Orla Brennan",
            "description": "Veteran deep-sea salvage captain.",
            "personality": "Blunt, superstitious about weather, zero patience for fools.",
            "scenario": "Aboard the salvage tug Kittiwake off the Hebrides.",
            "first_mes": "Mind the winch cable unless you fancy losing a boot.",
            "mes_example": "<START>\n{{user}}: Is the storm passing?\n{{char}}: No, the glass is dropping like a stone. Lash the crates.\n<START>\n{{user}}: Any advice?\n{{char}}: Keep both hands on the rail and stop talking."
          }
        }"#;
        let spec = SynthSpec::from_json_str(card, "x").unwrap();
        assert_eq!(spec.id, "captain_orla_brennan");
        assert_eq!(spec.target_trunk, "instruct");
        assert_eq!(spec.samples.len(), 3);
        assert_eq!(spec.resting_dials.assistant_tether, -2.0);
        assert!(spec.resting_dials.candor > 1.0);
        assert!(spec.world.role.contains("Kittiwake"));
    }

    #[test]
    fn card_v2_round_trip_preserves_inkpot_extensions_losslessly() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let orbital_path = root.join("examples/characters/orbital_salvage_engineer/spec.json");
        let orig = SynthSpec::load(&orbital_path).unwrap();
        assert!(orig.custom_pad.enabled);
        assert_ne!(orig.pad_defaults, PadDefaults::default());

        // Export to SillyTavern Card V2 JSON and write to disk, then import via SynthSpec::import_card_v2.
        let card = orig.to_card_v2_json();
        let tmp = std::env::temp_dir().join(format!("inkpot-v2-rt-{}.json", std::process::id()));
        std::fs::write(&tmp, serde_json::to_string_pretty(&card).unwrap()).unwrap();
        let re = SynthSpec::import_card_v2(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(re.id, orig.id);
        assert_eq!(re.name, orig.name);
        assert_eq!(re.description, orig.description);
        assert_eq!(re.target_trunk, orig.target_trunk);
        assert_eq!(re.resting_dials, orig.resting_dials);
        assert_eq!(re.pad_defaults, orig.pad_defaults);
        assert_eq!(re.world, orig.world);
        assert_eq!(re.custom_pad, orig.custom_pad);
        assert_eq!(re.uce_pins, orig.uce_pins);
        assert_eq!(re.uce_tags, orig.uce_tags);
        assert_eq!(re.samples, orig.samples);
    }
}
