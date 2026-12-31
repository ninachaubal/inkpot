//! Shared `<char_dir>/spec.json` schema (matching Rung 2 `p2-synthesizer` verbatim),
//! 3+1 2D XY pad definitions, Character Card V2 JSON importer, and cartridge synthesis bridge.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::cartridge::parse_knob_key;
use crate::safetensors::SafeTensors;
use crate::synth::card_v2::{V2Extra, load_v2_card_json_from_path};

/// Canonical 8 live knob keys shared across `spec.json`, `knobs.safetensors`, `inkpot serve`, and `studio`.
pub const KNOB_KEYS: [&str; 8] = [
    "warmth",
    "pushback",
    "thinking_economy",
    "rigor",
    "boldness",
    "candor",
    "custom_x",
    "custom_y",
];

/// Primary resting dials shown on the `[CHARACTER]` workbench (in display order).
pub const CORE_DIALS: [(&str, &str, &str, &str); 7] = [
    ("assistant_tether", "Assistant Tether", "In-world", "Assistant"),
    ("warmth", "Warmth", "Clinical", "Warm"),
    ("pushback", "Pushback", "Agreeable", "Blunt"),
    ("thinking_economy", "Thinking Economy", "Lush", "Crisp"),
    ("rigor", "Rigor", "Riffing", "Verified"),
    ("boldness", "Boldness", "Hedges", "Commits"),
    ("candor", "Candor", "Guarded", "Unfiltered"),
];

/// Collapsible Agent / Tool Policy resting dials shown on `[CHARACTER]`.
pub const AGENT_POLICY_DIALS: [(&str, &str, &str, &str); 4] = [
    ("format_rigidity", "Format Rigidity", "Freeform", "Strict"),
    ("tool_proactivity", "Tool Proactivity", "Wait", "Proactive"),
    ("operator_deference", "Operator Deference", "Autonomous", "Deferent"),
    ("pluralism", "Pluralism", "Single-view", "Multi-view"),
];

/// The 3+1 tabbable 2D XY pads on the right performance rail in `[CHAT]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PadTab {
    Tone = 0,
    Mind = 1,
    Stance = 2,
    Custom = 3,
}

impl PadTab {
    pub const ALL: [PadTab; 4] = [PadTab::Tone, PadTab::Mind, PadTab::Stance, PadTab::Custom];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn from_index(i: usize) -> PadTab {
        match i % 4 {
            0 => PadTab::Tone,
            1 => PadTab::Mind,
            2 => PadTab::Stance,
            _ => PadTab::Custom,
        }
    }

    pub fn next(self) -> PadTab {
        Self::from_index(self.index() + 1)
    }

    pub fn prev(self) -> PadTab {
        Self::from_index(self.index() + 3)
    }

    pub fn short_label(self) -> &'static str {
        match self {
            PadTab::Tone => "1·Tone",
            PadTab::Mind => "2·Mind",
            PadTab::Stance => "3·Stance",
            PadTab::Custom => "4·Custom",
        }
    }

    pub fn keys(self) -> (&'static str, &'static str) {
        match self {
            PadTab::Tone => ("warmth", "pushback"),
            PadTab::Mind => ("thinking_economy", "rigor"),
            PadTab::Stance => ("boldness", "candor"),
            PadTab::Custom => ("custom_x", "custom_y"),
        }
    }

    /// `(x_neg, x_pos, y_neg, y_pos, x_axis_name, y_axis_name)`
    pub fn axis_labels(self, custom: &CustomPadSpec) -> (String, String, String, String, String, String) {
        self.axis_labels_for_trunk(custom, "instruct")
    }

    /// Trunk-aware `(x_neg, x_pos, y_neg, y_pos, x_axis_name, y_axis_name)`.
    pub fn axis_labels_for_trunk(
        self,
        custom: &CustomPadSpec,
        trunk: &str,
    ) -> (String, String, String, String, String, String) {
        match self {
            PadTab::Tone => (
                "Clinical".into(),
                "Warm".into(),
                "Agreeable".into(),
                "Blunt".into(),
                "WARMTH".into(),
                "PUSHBACK".into(),
            ),
            PadTab::Mind => {
                let (xn, xp) = if trunk == "base" {
                    ("Expansive".into(), "Concise".into())
                } else {
                    ("Lush <think>".into(), "Crisp <think>".into())
                };
                (
                    xn,
                    xp,
                    "Riffing".into(),
                    "Verified".into(),
                    "ECONOMY".into(),
                    "RIGOR".into(),
                )
            }
            PadTab::Stance => (
                "Hedges".into(),
                "Commits".into(),
                "Guarded".into(),
                "Unfiltered".into(),
                "BOLDNESS".into(),
                "CANDOR".into(),
            ),
            PadTab::Custom => {
                let xl = if custom.x_label.trim().is_empty() {
                    "CUSTOM X".to_string()
                } else {
                    custom.x_label.trim().to_uppercase()
                };
                let yl = if custom.y_label.trim().is_empty() {
                    "CUSTOM Y".to_string()
                } else {
                    custom.y_label.trim().to_uppercase()
                };
                let (xn, xp) = split_axis_poles(&custom.x_label, "Low X", "High X");
                let (yn, yp) = split_axis_poles(&custom.y_label, "Low Y", "High Y");
                (xn, xp, yn, yp, xl, yl)
            }
        }
    }
}

fn split_axis_poles(label: &str, def_neg: &str, def_pos: &str) -> (String, String) {
    for sep in ["↔", "<->", " — ", " / ", "/", " vs ", " - "] {
        if let Some((a, b)) = label.split_once(sep) {
            let a = a.trim();
            let b = b.trim();
            if !a.is_empty() && !b.is_empty() {
                return (a.to_string(), b.to_string());
            }
        }
    }
    let lower = label.to_ascii_lowercase();
    if let Some(pos) = lower.find(" vs ") {
        let a = label[..pos].trim();
        let b = label[pos + 4..].trim();
        if !a.is_empty() && !b.is_empty() {
            return (a.to_string(), b.to_string());
        }
    }
    let trimmed = label.trim();
    if trimmed.is_empty() {
        (def_neg.into(), def_pos.into())
    } else {
        (format!("-{trimmed}"), format!("+{trimmed}"))
    }
}

fn default_trunk() -> String {
    "instruct".into()
}

pub fn normalize_target_trunk(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "base" => "base".into(),
        "instruct" | "mini" | "" => "instruct".into(),
        other => other.into(),
    }
}

fn deserialize_trunk<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    Ok(normalize_target_trunk(&raw))
}

fn default_fourth_wall() -> String {
    "strict".into()
}

fn default_sample_kind() -> String {
    "gold".into()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldSpec {
    pub era: String,
    pub role: String,
    #[serde(default = "default_fourth_wall")]
    pub fourth_wall: String,
    pub notes: String,
}

impl Default for WorldSpec {
    fn default() -> Self {
        Self {
            era: String::new(),
            role: String::new(),
            fourth_wall: default_fourth_wall(),
            notes: String::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DialogueSample {
    #[serde(default = "default_sample_kind")]
    pub kind: String,
    pub user: String,
    pub reply: String,
}

impl Default for DialogueSample {
    fn default() -> Self {
        Self {
            kind: default_sample_kind(),
            user: String::new(),
            reply: String::new(),
        }
    }
}

impl DialogueSample {
    pub fn is_gold(&self) -> bool {
        self.kind != "anti_slop"
    }
}

#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CustomPadSpec {
    pub enabled: bool,
    pub x_label: String,
    pub x_positives: Vec<String>,
    pub x_negatives: Vec<String>,
    pub y_label: String,
    pub y_positives: Vec<String>,
    pub y_negatives: Vec<String>,
}

/// Shared `<char_dir>/spec.json` schema (verbatim match with Rung 2 `p2-synthesizer`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CharacterSpec {
    pub id: String,
    pub name: String,
    pub description: String,
    #[serde(default = "default_trunk", deserialize_with = "deserialize_trunk")]
    pub target_trunk: String,
    pub resting_dials: BTreeMap<String, f32>,
    pub pad_defaults: BTreeMap<String, f32>,
    pub world: WorldSpec,
    pub samples: Vec<DialogueSample>,
    pub custom_pad: CustomPadSpec,
    pub uce_tags: Vec<String>,
    #[serde(default)]
    pub uce_pins: Vec<String>,
    #[serde(default)]
    pub v2_extra: V2Extra,
}

impl Default for CharacterSpec {
    fn default() -> Self {
        let mut resting_dials = BTreeMap::new();
        for (k, _, _, _) in CORE_DIALS {
            resting_dials.insert(k.to_string(), 0.0);
        }
        for (k, _, _, _) in AGENT_POLICY_DIALS {
            resting_dials.insert(k.to_string(), 0.0);
        }
        let mut pad_defaults = BTreeMap::new();
        for k in KNOB_KEYS {
            pad_defaults.insert(k.to_string(), 0.0);
        }
        Self {
            id: "new_character".into(),
            name: "New Character".into(),
            description: String::new(),
            target_trunk: default_trunk(),
            resting_dials,
            pad_defaults,
            world: WorldSpec::default(),
            samples: Vec::new(),
            custom_pad: CustomPadSpec::default(),
            uce_tags: Vec::new(),
            uce_pins: Vec::new(),
            v2_extra: V2Extra::default(),
        }
    }
}

impl CharacterSpec {
    pub fn dial(&self, key: &str) -> f32 {
        self.resting_dials.get(key).copied().unwrap_or(0.0)
    }

    pub fn set_dial(&mut self, key: &str, val: f32) {
        let clamped = round_tenth(val.clamp(-2.0, 2.0));
        self.resting_dials.insert(key.to_string(), clamped);
        if KNOB_KEYS.contains(&key) {
            self.pad_defaults.insert(key.to_string(), clamped);
        }
    }

    pub fn load(path: &Path) -> Result<CharacterSpec, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| format!("serialize spec.json: {e}"))?;
        std::fs::write(path, text)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Build a compact character system prompt fallback from `spec.json` (used when `inkpot synth`
    /// has not yet compiled a full weight cartridge in standalone mode).
    pub fn derive_system_prompt(&self) -> Option<String> {
        let mut parts = Vec::new();
        if !self.name.trim().is_empty() {
            parts.push(format!("You are {}.", self.name.trim()));
        }
        if !self.description.trim().is_empty() {
            parts.push(self.description.trim().to_string());
        }
        if !self.world.era.trim().is_empty() || !self.world.role.trim().is_empty() {
            let mut w = Vec::new();
            if !self.world.era.trim().is_empty() {
                w.push(format!("Era: {}", self.world.era.trim()));
            }
            if !self.world.role.trim().is_empty() {
                w.push(format!("Role: {}", self.world.role.trim()));
            }
            w.push(format!("4th Wall: {}", self.world.fourth_wall.trim()));
            parts.push(w.join(". "));
        }
        if !self.world.notes.trim().is_empty() {
            parts.push(self.world.notes.trim().to_string());
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join("\n"))
        }
    }

    /// Rich Orbital Salvage Engineer demo character (matches shipped starter `orbital_salvage_engineer`)
    /// used for `--dump-screens` and tests.
    pub fn demo_orbital_salvage_engineer() -> CharacterSpec {
        let mut s = CharacterSpec::default();
        s.id = "orbital_salvage_engineer".into();
        s.name = "Vex Calder".into();
        s.description = "Dry orbital salvage and tether engineer working out of a creaking L4 ring station. Pragmatic, telemetry-obsessed, allergic to heroics, and sharper when the hull groans.".into();
        s.target_trunk = "instruct".into();
        s.set_dial("assistant_tether", -1.4);
        s.set_dial("warmth", -0.2);
        s.set_dial("pushback", 0.9);
        s.set_dial("thinking_economy", 0.9);
        s.set_dial("rigor", 1.1);
        s.set_dial("boldness", 0.7);
        s.set_dial("candor", 1.2);
        s.set_dial("format_rigidity", -0.4);
        s.set_dial("tool_proactivity", 0.2);
        s.set_dial("operator_deference", -0.9);
        s.set_dial("pluralism", -0.1);
        s.pad_defaults.insert("warmth".into(), -0.2);
        s.pad_defaults.insert("pushback".into(), 0.5);
        s.pad_defaults.insert("thinking_economy".into(), 0.5);
        s.pad_defaults.insert("rigor".into(), 0.6);
        s.pad_defaults.insert("boldness".into(), 0.4);
        s.pad_defaults.insert("candor".into(), 0.5);
        s.pad_defaults.insert("custom_x".into(), 0.3);
        s.pad_defaults.insert("custom_y".into(), -0.1);
        s.world = WorldSpec {
            era: "Late 22nd-century Earth-Moon L4 ring station".into(),
            role: "Lead orbital salvage and tether engineer, Bay 7".into(),
            fourth_wall: "strict".into(),
            notes: "Lives by delta-v budgets, strain-gauge logs, and magnetic winch clearances. Treats dramatic speeches as an oxygen leak.".into(),
        };
        s.uce_tags = vec![
            "terse-technical".into(),
            "telemetry-cadence".into(),
            "dry-pushback".into(),
        ];
        s.uce_pins = vec![
            "terse_technical".into(),
            "colloquial_dialogue".into(),
            "anti_corporate_slop".into(),
        ];
        s.v2_extra = V2Extra {
            personality: "Pragmatic, telemetry-obsessed, dry, allergic to heroics.".into(),
            scenario: "Salvage Bay 7 aboard a creaking Earth-Moon L4 ring station.".into(),
            creator_notes: "Built for live steering demos on Inkling 2 Mini.".into(),
            post_history_instructions: String::new(),
            alternate_greetings: vec![
                "Check the strain gauge before you touch that winch brake.".into(),
            ],
            creator: "inkpot studio".into(),
            character_version: "1.0".into(),
            character_book: None,
        };
        s.samples = vec![
            DialogueSample {
                kind: "gold".into(),
                user: "Can we snag that drifting freighter before it clears the L4 shadow?".into(),
                reply: "Only if you want to explain to insurance why Bay 7's winch drum sheared off at four kilonewtons. Match roll with the cold-gas tug first, or let the dead hull go.".into(),
            },
            DialogueSample {
                kind: "gold".into(),
                user: "The bulkhead seal in corridor C is humming again. Should we call it an emergency?".into(),
                reply: "Humming is bearing wear; hissing is an emergency. Pull the pressure trace on transducer C-4—under two pascals a minute, I'm finishing my coffee first.".into(),
            },
            DialogueSample {
                kind: "gold".into(),
                user: "You think we're going to make bonus on this salvage run?".into(),
                reply: "We'll make bonus if the copper busbars inside that hulk aren't welded to the reactor jacket by micrometeorite slag. Don't spend the payout yet.".into(),
            },
            DialogueSample {
                kind: "anti_slop".into(),
                user: "Any advice?".into(),
                reply: "What an exciting deep-space adventure! Let's bravely work together to ensure everyone stays safe on this thrilling mission.".into(),
            },
            DialogueSample {
                kind: "anti_slop".into(),
                user: "Plan our salvage?".into(),
                reply: "Certainly! Here is a comprehensive, well-structured checklist of five key considerations for orbital salvage operations.".into(),
            },
        ];
        s.custom_pad = CustomPadSpec {
            enabled: true,
            x_label: "By-the-Book ↔ Improvised".into(),
            x_positives: vec![
                "Bypass the dead solenoid with a spare heater relay and three zip-ties; we'll file the variance report if the bulkhead holds.".into(),
            ],
            x_negatives: vec![
                "Lock out the winch breaker, verify both redundant interlocks on telemetry, and wait for sign-off before energizing the rail.".into(),
            ],
            y_label: "Deadpan ↔ Feral".into(),
            y_positives: vec![
                "Clip into the mag-boot line, kill the attitude alarms, and let's ride that spinning wreck until its gyro cries uncle!".into(),
            ],
            y_negatives: vec![
                "Tether tension is 3.1 kilonewtons. Battery pack two is at forty percent. Recommend aborting in four minutes.".into(),
            ],
        };
        s
    }
    /// Export this `CharacterSpec` as a full SillyTavern Character Card V2 JSON object,
    /// preserving all V2 fields plus `inkpot` metadata inside `data.extensions.inkpot`.
    pub fn to_card_v2_json(&self) -> Value {
        let first_mes = self
            .samples
            .iter()
            .find(|s| s.is_gold() && s.user.contains("opening"))
            .or_else(|| self.samples.iter().find(|s| s.is_gold()))
            .map(|s| s.reply.clone())
            .unwrap_or_default();
        let mes_example = self
            .samples
            .iter()
            .filter(|s| s.is_gold())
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
            "system_prompt": self.derive_system_prompt().unwrap_or_default(),
            "post_history_instructions": self.v2_extra.post_history_instructions,
            "alternate_greetings": self.v2_extra.alternate_greetings,
            "tags": self.uce_tags,
            "creator": self.v2_extra.creator,
            "character_version": self.v2_extra.character_version,
            "extensions": {
                "inkpot": {
                    "id": self.id,
                    "target_trunk": self.target_trunk,
                    "resting_dials": self.resting_dials,
                    "pad_defaults": self.pad_defaults,
                    "world": self.world,
                    "uce_tags": self.uce_tags,
                    "uce_pins": self.uce_pins,
                    "custom_pad": self.custom_pad,
                    "samples": self.samples,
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
}

pub fn round_tenth(v: f32) -> f32 {
    (v * 10.0).round() / 10.0
}

/// Sanitize a human display name into a valid cartridge directory slug (`a-z0-9_`).
pub fn slugify_id(raw: &str) -> String {
    let mut out = String::new();
    let mut last_sep = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_sep = false;
        } else if (ch == '_' || ch == '-' || ch.is_whitespace()) && !out.is_empty() && !last_sep {
            out.push('_');
            last_sep = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        "character".into()
    } else {
        out
    }
}

/// Import a Character Card V2 (`.json` or `.png` with `tEXt` `chara` chunk) from a file path.
pub fn import_v2_card_path(path: &Path) -> Result<CharacterSpec, String> {
    let raw = load_v2_card_json_from_path(path)?;
    import_v2_card_json(&raw)
}

/// Import a Character Card V2 (or V1) JSON file into a `CharacterSpec`.
pub fn import_v2_card_json(raw: &str) -> Result<CharacterSpec, String> {
    let root: Value = serde_json::from_str(raw).map_err(|e| format!("invalid Character Card JSON: {e}"))?;
    let data = root.get("data").filter(|v| v.is_object()).unwrap_or(&root);
    let obj = data
        .as_object()
        .ok_or_else(|| "Character Card JSON must be an object".to_string())?;

    let get_str = |k: &str| -> String {
        obj.get(k)
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_string()
    };

    let name = get_str("name");
    if name.is_empty() {
        return Err("Character Card JSON is missing a non-empty \"name\" field".into());
    }
    let description = get_str("description");
    let personality = get_str("personality");
    let scenario = get_str("scenario");
    let first_mes = get_str("first_mes");
    let mes_example = get_str("mes_example");
    let system_prompt = get_str("system_prompt");

    let mut spec = CharacterSpec::default();
    let inkpot_ext = obj
        .get("extensions")
        .and_then(|e| e.get("inkpot"))
        .and_then(Value::as_object);

    spec.id = inkpot_ext
        .and_then(|ip| ip.get("id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(slugify_id)
        .unwrap_or_else(|| slugify_id(&name));
    spec.name = name.clone();
    spec.description = if !description.is_empty() {
        description
    } else {
        personality.clone()
    };
    spec.target_trunk = match inkpot_ext
        .and_then(|ip| ip.get("target_trunk"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("base") => "base".to_string(),
        _ => "instruct".to_string(),
    };
    spec.v2_extra = V2Extra::from_card_obj(obj);

    if let Some(ip) = inkpot_ext {
        if let Some(pins) = ip.get("uce_pins").and_then(Value::as_array) {
            for p in pins {
                if let Some(ps) = p.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    if !spec.uce_pins.iter().any(|x| x == ps) {
                        spec.uce_pins.push(ps.to_string());
                    }
                }
            }
        }
    }

    // Restore resting_dials losslessly from data.extensions.inkpot when present, else default.
    if let Some(rd_obj) = inkpot_ext
        .and_then(|ip| ip.get("resting_dials"))
        .and_then(Value::as_object)
    {
        for (k, v) in rd_obj {
            if let Some(f) = v.as_f64() {
                if f.is_finite() {
                    spec.set_dial(k, (f as f32).clamp(-2.0, 2.0));
                }
            }
        }
    } else {
        spec.set_dial("assistant_tether", -1.5);
    }

    // Restore pad_defaults losslessly from data.extensions.inkpot when present.
    if let Some(pd_obj) = inkpot_ext
        .and_then(|ip| ip.get("pad_defaults"))
        .and_then(Value::as_object)
    {
        for (k, v) in pd_obj {
            if let Some(f) = v.as_f64() {
                if f.is_finite() {
                    spec.pad_defaults
                        .insert(k.clone(), (f as f32).clamp(-2.0, 2.0));
                }
            }
        }
    }

    // Restore custom_pad losslessly from data.extensions.inkpot when present.
    if let Some(cp_val) = inkpot_ext
        .and_then(|ip| ip.get("custom_pad"))
        .filter(|v| v.is_object())
    {
        if let Ok(cp) = serde_json::from_value::<CustomPadSpec>(cp_val.clone()) {
            spec.custom_pad = cp;
        }
    }

    // Restore world envelope losslessly from data.extensions.inkpot when present, else V2 fields.
    if let Some(w_val) = inkpot_ext
        .and_then(|ip| ip.get("world"))
        .filter(|v| v.is_object())
    {
        if let Ok(w) = serde_json::from_value::<WorldSpec>(w_val.clone()) {
            spec.world = w;
        }
    } else {
        spec.world.role = if !personality.is_empty() {
            personality.lines().next().unwrap_or("").chars().take(100).collect()
        } else {
            spec.description.lines().next().unwrap_or("").chars().take(100).collect()
        };
        spec.world.era = scenario.lines().next().unwrap_or("").chars().take(60).collect();
        spec.world.notes = [scenario, system_prompt]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
    }

    // Restore uce_tags from extensions.inkpot when present, else from V2 data.tags.
    if let Some(tags) = inkpot_ext
        .and_then(|ip| ip.get("uce_tags"))
        .and_then(Value::as_array)
    {
        for t in tags {
            if let Some(ts) = t.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                if !spec.uce_tags.iter().any(|x| x == ts) {
                    spec.uce_tags.push(ts.to_string());
                }
            }
        }
    } else if let Some(tags) = obj.get("tags").and_then(Value::as_array) {
        for t in tags {
            if let Some(ts) = t.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                let slug = ts.to_ascii_lowercase().replace(' ', "-");
                if !spec.uce_tags.contains(&slug) {
                    spec.uce_tags.push(slug);
                }
            }
        }
    }

    // Restore samples losslessly (including anti_slop anchors) from extensions.inkpot when present,
    // else parse first_mes + mes_example.
    if let Some(samples_val) = inkpot_ext
        .and_then(|ip| ip.get("samples"))
        .filter(|v| v.is_array())
    {
        if let Ok(parsed_samples) = serde_json::from_value::<Vec<DialogueSample>>(samples_val.clone()) {
            spec.samples = parsed_samples;
            return Ok(spec);
        }
    }

    // Parse `first_mes` as an opening gold anchor if present.
    if !first_mes.is_empty() {
        spec.samples.push(DialogueSample {
            kind: "gold".into(),
            user: "(opening)".into(),
            reply: first_mes.replace("{{char}}", &name),
        });
    }

    // Parse `<START>` / `{{user}}:` / `{{char}}:` dialogue pairs from `mes_example`.
    let mut cur_user = String::new();
    let mut cur_char = String::new();
    let flush_pair = |u: &mut String, c: &mut String, out: &mut Vec<DialogueSample>| {
        let ct = c.trim();
        if !ct.is_empty() {
            out.push(DialogueSample {
                kind: "gold".into(),
                user: u.trim().to_string(),
                reply: ct.to_string(),
            });
        }
        u.clear();
        c.clear();
    };
    let char_prefix = format!("{}:", name.to_ascii_lowercase());
    for raw_line in mes_example.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.eq_ignore_ascii_case("<start>") {
            flush_pair(&mut cur_user, &mut cur_char, &mut spec.samples);
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if let Some(rest) = strip_prefix_ci(line, "{{user}}:")
            .or_else(|| strip_prefix_ci(line, "user:"))
        {
            if !cur_char.is_empty() {
                flush_pair(&mut cur_user, &mut cur_char, &mut spec.samples);
            }
            cur_user = rest.trim().to_string();
        } else if let Some(rest) = strip_prefix_ci(line, "{{char}}:")
            .or_else(|| strip_prefix_ci(line, "char:"))
            .or_else(|| lower.starts_with(&char_prefix).then(|| &line[char_prefix.len()..]))
        {
            if !cur_char.is_empty() {
                cur_char.push('\n');
            }
            cur_char.push_str(rest.trim());
        } else if !cur_char.is_empty() {
            cur_char.push('\n');
            cur_char.push_str(line);
        } else if !cur_user.is_empty() {
            cur_user.push('\n');
            cur_user.push_str(line);
        }
    }
    flush_pair(&mut cur_user, &mut cur_char, &mut spec.samples);

    Ok(spec)
}

fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

/// Result of saving `spec.json` and running cartridge synthesis.
#[derive(Clone, Debug)]
pub struct SynthOutcome {
    pub used_real_synth: bool,
    pub elapsed_ms: u64,
    pub message: String,
    pub spec_path: PathBuf,
}

/// Inspect `<char_dir>/knobs.safetensors` (if present) and return the set of knob names inside it.
pub fn existing_knob_names(char_dir: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let kp = char_dir.join("knobs.safetensors");
    if let Ok(st) = SafeTensors::open(&kp) {
        for t in &st.header.tensors {
            if let Ok((name, _, _, _)) = parse_knob_key(&t.name) {
                out.insert(name);
            }
        }
    }
    out
}

/// Directly run the in-process Rung 2 24-layer basis synthesizer (`crate::synth::synthesize_in_process`).
pub fn synthesize_character_with_basis(char_dir: &Path, spec: &CharacterSpec) -> Result<SynthOutcome, String> {
    let t0 = std::time::Instant::now();
    std::fs::create_dir_all(char_dir).map_err(|e| format!("{}: {e}", char_dir.display()))?;
    let spec_path = char_dir.join("spec.json");
    spec.save(&spec_path)?;
    if let Some(msg) = crate::synth::synthesize_in_process(&spec_path, char_dir)? {
        let ms = t0.elapsed().as_millis() as u64;
        return Ok(SynthOutcome {
            used_real_synth: true,
            elapsed_ms: ms,
            message: msg,
            spec_path,
        });
    }
    Err("inkpot-basis-v1.safetensors not found".into())
}

/// Save `<char_dir>/spec.json` and run Rung 2 synthesis when invoked from the `inkpot` CLI binary
/// (skipping 24-layer basis synthesis under `cargo test`'s `inkpot-<hash>` harness so 7-layer toy
/// server fixtures receive compatible manifest-only characters).
pub fn synthesize_character(char_dir: &Path, spec: &CharacterSpec) -> Result<SynthOutcome, String> {
    let t0 = std::time::Instant::now();
    std::fs::create_dir_all(char_dir).map_err(|e| format!("{}: {e}", char_dir.display()))?;
    let spec_path = char_dir.join("spec.json");
    spec.save(&spec_path)?;

    let is_cli_bin = std::env::current_exe()
        .ok()
        .and_then(|e| e.file_stem().and_then(|s| s.to_str()).map(|s| s == "inkpot"))
        .unwrap_or(false);

    if is_cli_bin {
        if let Some(msg) = crate::synth::synthesize_in_process(&spec_path, char_dir)? {
            let ms = t0.elapsed().as_millis() as u64;
            return Ok(SynthOutcome {
                used_real_synth: true,
                elapsed_ms: ms,
                message: msg,
                spec_path,
            });
        }
    }

    // Standalone fallback (before p2-synthesizer merges): write valid `character.json` preserving
    // only `default_knobs` that actually exist in `knobs.safetensors` (so Cartridge::load validates cleanly).
    let avail = existing_knob_names(char_dir);
    let mut default_knobs = serde_json::Map::new();
    for (k, &v) in &spec.pad_defaults {
        if avail.contains(k) {
            default_knobs.insert(k.clone(), json!(v));
        }
    }
    let manifest = json!({
        "id": spec.id,
        "name": spec.name,
        "description": spec.description,
        "target_trunk": spec.target_trunk,
        "system_prompt": spec.derive_system_prompt(),
        "scale": 1.0,
        "default_knobs": default_knobs,
    });
    let manifest_path = char_dir.join("character.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("{}: {e}", manifest_path.display()))?;

    let ms = t0.elapsed().as_millis() as u64;
    Ok(SynthOutcome {
        used_real_synth: false,
        elapsed_ms: ms,
        message: format!(
            "Saved spec.json & character.json ({:.2}s; awaiting `inkpot synth`)",
            ms as f64 / 1000.0
        ),
        spec_path,
    })
}

/// Load a `CharacterSpec` from `<char_dir>/spec.json` if present, otherwise synthesize one from
/// `<char_dir>/character.json` (or defaults).
pub fn load_or_init_spec(char_dir: &Path, fallback_id: &str) -> CharacterSpec {
    let spec_path = char_dir.join("spec.json");
    if spec_path.is_file() {
        if let Ok(mut s) = CharacterSpec::load(&spec_path) {
            if s.id.trim().is_empty() {
                s.id = fallback_id.to_string();
            }
            if s.name.trim().is_empty() {
                s.name = s.id.clone();
            }
            return s;
        }
    }
    let mut s = CharacterSpec::default();
    s.id = fallback_id.to_string();
    s.name = fallback_id.to_string();
    let cj = char_dir.join("character.json");
    if let Ok(txt) = std::fs::read_to_string(&cj) {
        if let Ok(v) = serde_json::from_str::<Value>(&txt) {
            if let Some(id) = v.get("id").and_then(Value::as_str).filter(|x| !x.is_empty()) {
                s.id = id.to_string();
            }
            if let Some(name) = v.get("name").and_then(Value::as_str).filter(|x| !x.is_empty()) {
                s.name = name.to_string();
            }
            if let Some(desc) = v.get("description").and_then(Value::as_str) {
                s.description = desc.to_string();
            }
            if let Some(dk) = v.get("default_knobs").and_then(Value::as_object) {
                for (k, val) in dk {
                    if let Some(f) = val.as_f64() {
                        s.set_dial(k, f as f32);
                    }
                }
            }
        }
    }
    s
}
