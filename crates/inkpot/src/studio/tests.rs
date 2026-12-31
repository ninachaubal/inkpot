//! Unit and end-to-end integration tests for `inkpot studio`.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use serde_json::json;

use super::app::{
    AbMode, App, CharPane, ChatFocus, LeftItem, MULTI_PAD_HOT_NORM, Modal, RightItem, TopFlow,
    is_pad_overdrive,
};
use super::client::{ChatMsg, Client};
use super::dump::{DUMP_COLS, DUMP_ROWS, dump_demo_screens, render_to_buffer};
use super::parse_args;
use super::spec::{
    CharacterSpec, KNOB_KEYS, PadTab, import_v2_card_json, import_v2_card_path,
    synthesize_character, synthesize_character_with_basis,
};

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn key_mod(code: KeyCode, mods: KeyModifiers) -> KeyEvent {
    KeyEvent::new(code, mods)
}

fn tmp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "inkpot-studio-{tag}-{}-{}",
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
fn spec_json_schema_defaults_and_roundtrip() {
    // Sparse JSON must deserialize cleanly via #[serde(default)] everywhere.
    let sparse: CharacterSpec = serde_json::from_str("{}").unwrap();
    assert_eq!(sparse.target_trunk, "instruct");
    // Legacy `"mini"` normalizes cleanly to `"instruct"`.
    let legacy: CharacterSpec = serde_json::from_str(r#"{"target_trunk":"mini"}"#).unwrap();
    assert_eq!(legacy.target_trunk, "instruct");
    assert_eq!(sparse.world.fourth_wall, "strict");
    assert!(sparse.samples.is_empty());
    assert!(sparse.uce_tags.is_empty());

    // Exact 8 canonical knob keys match Rung 2 spec verbatim.
    assert_eq!(
        KNOB_KEYS,
        [
            "warmth",
            "pushback",
            "thinking_economy",
            "rigor",
            "boldness",
            "candor",
            "custom_x",
            "custom_y"
        ]
    );

    // Full demo spec roundtrips cleanly through disk.
    let dir = tmp_dir("spec");
    let spec = CharacterSpec::demo_orbital_salvage_engineer();
    let path = dir.join("spec.json");
    spec.save(&path).unwrap();
    let loaded = CharacterSpec::load(&path).unwrap();
    assert_eq!(loaded, spec);
    let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    for field in [
        "id",
        "name",
        "description",
        "target_trunk",
        "resting_dials",
        "pad_defaults",
        "world",
        "samples",
        "custom_pad",
        "uce_tags",
    ] {
        assert!(raw.get(field).is_some(), "spec.json missing required field {field}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn import_v2_and_v1_character_cards() {
    let v2 = r#"{
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": {
            "name": "Captain Maren",
            "description": "Seasoned harbor pilot who speaks plainly.",
            "personality": "Warm but blunt",
            "scenario": "North Sea fog, 1924",
            "first_mes": "Mind the hawser, friend; tide turns in twenty minutes.",
            "mes_example": "<START>\n{{user}}: Is it safe to sail?\n{{char}}: Not with this barometer dropping. Drop anchor.\n<START>\n{{user}}: Coffee?\n{{char}}: Black and boiled twice.",
            "tags": ["nautical", "plain spoken"]
        }
    }"#;
    let spec = import_v2_card_json(v2).unwrap();
    assert_eq!(spec.id, "captain_maren");
    assert_eq!(spec.name, "Captain Maren");
    assert_eq!(spec.world.era, "North Sea fog, 1924");
    assert_eq!(spec.uce_tags, vec!["nautical", "plain-spoken"]);
    assert_eq!(spec.samples.len(), 3);
    assert!(spec.samples.iter().all(|s| s.kind == "gold"));
    assert!(spec.samples[1].reply.contains("barometer dropping"));

    // V1 flat card works too
    let v1 = r#"{"name": "Archivist", "description": "Quiet librarian."}"#;
    let s1 = import_v2_card_json(v1).unwrap();
    assert_eq!(s1.id, "archivist");

    // Missing name fails cleanly
    assert!(import_v2_card_json(r#"{"data": {"description": "no name"}}"#).is_err());
}

#[test]
fn chat_composer_never_blocks_plain_english_letters() {
    let mut app = App::demo_live_chat();
    assert_eq!(app.flow, TopFlow::Chat);
    assert_eq!(app.chat_focus, ChatFocus::Composer);

    // Every single hotkey letter ('a', 'r', 'e', 't', 'g', 'x', '0', '1', '[', ']') must type verbatim!
    let sentence = "a great rare text 120 [exact]";
    for ch in sentence.chars() {
        app.on_key(key(KeyCode::Char(ch)));
    }
    assert_eq!(app.composer, sentence);
    assert!(!app.ab_split, "typing 'a' must NOT trigger A/B split");
    assert!(!app.show_thinking, "typing 't' must NOT toggle thinking");
    assert!(app.modal.is_none(), "typing 'e' must NOT open export modal");
    assert_eq!(app.active_pad, PadTab::Tone, "typing '1'/'2'/'[' must NOT switch pads");

    // Modifier hotkeys DO work regardless of composer focus
    app.on_key(key_mod(KeyCode::Char('a'), KeyModifiers::CONTROL));
    assert!(app.ab_split);
    app.on_key(key_mod(KeyCode::Char('2'), KeyModifiers::ALT));
    assert_eq!(app.active_pad, PadTab::Mind);
    app.on_key(key_mod(KeyCode::Char('3'), KeyModifiers::ALT));
    assert_eq!(app.active_pad, PadTab::Stance);
    app.on_key(key_mod(KeyCode::Char('4'), KeyModifiers::ALT));
    assert_eq!(app.active_pad, PadTab::Custom);
    app.on_key(key_mod(KeyCode::Char('1'), KeyModifiers::ALT));
    assert_eq!(app.active_pad, PadTab::Tone);
    app.on_key(key_mod(KeyCode::Char('0'), KeyModifiers::ALT));
    assert_eq!(app.active_pad_xy(), (0.0, 0.0));
}

#[test]
fn pad_keyboard_steering_and_mouse_drag_and_pinning() {
    let mut app = App::demo_live_chat();
    // Render once so `app.hits` rectangles are populated accurately
    let _buf = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let pr = app.hits.pad_rect;
    assert!(pr.width >= 15 && pr.height >= 7, "pad_rect too small: {pr:?}");

    // Mouse down at top-right corner of pad -> (+2.0, +2.0)
    app.on_mouse(MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: pr.x + pr.width - 1,
        row: pr.y,
        modifiers: KeyModifiers::NONE,
    });
    assert_eq!(app.chat_focus, ChatFocus::PadRail);
    assert_eq!(app.active_pad_xy(), (2.0, 2.0));

    // Mouse drag to bottom-left corner of pad -> (-2.0, -2.0)
    app.on_mouse(MouseEvent {
        kind: MouseEventKind::Drag(MouseButton::Left),
        column: pr.x,
        row: pr.y + pr.height - 1,
        modifiers: KeyModifiers::NONE,
    });
    assert_eq!(app.active_pad_xy(), (-2.0, -2.0));

    // Keyboard arrow nudge when PadRail focused
    app.on_key(key(KeyCode::Right));
    app.on_key(key_mod(KeyCode::Up, KeyModifiers::SHIFT));
    assert_eq!(app.active_pad_xy(), (-1.9, -1.5));

    // Zero reset with '0' in PadRail focus
    app.on_key(key(KeyCode::Char('0')));
    assert_eq!(app.active_pad_xy(), (0.0, 0.0));

    // Clicking `[+ pin gold]` appends a gold anchor and marks dirty = true
    let before = app.spec.samples.len();
    let gbtn = app.hits.btn_pin_gold;
    assert!(gbtn.width > 0);
    app.on_mouse(MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: gbtn.x + 1,
        row: gbtn.y,
        modifiers: KeyModifiers::NONE,
    });
    assert_eq!(app.spec.samples.len(), before + 1);
    assert_eq!(app.spec.samples.last().unwrap().kind, "gold");
    assert!(app.dirty);

    // Tab switches to Character workbench and back
    app.on_key(key(KeyCode::Tab));
    assert_eq!(app.flow, TopFlow::Character);
    app.on_key(key(KeyCode::Tab));
    assert_eq!(app.flow, TopFlow::Chat);
}

#[test]
fn ab_split_keep_a_and_keep_b_adoption() {
    let mut app = App::demo_ab_split();
    assert!(app.ab_split);
    assert!(app.split.is_some());
    assert_eq!(app.turns.len(), 1);

    // Press '2' with empty composer -> keeps B (Live Cartridge + Pads)
    app.on_key(key(KeyCode::Char('2')));
    assert!(app.split.is_none());
    assert_eq!(app.turns.len(), 2);
    assert_eq!(app.turns[1].role, "assistant");
    assert!(app.turns[1].content.contains("intact airlock"));

    // Press '1' on a fresh split -> keeps A (Unsteered)
    let mut app2 = App::demo_ab_split();
    app2.on_key(key(KeyCode::Char('1')));
    assert!(app2.split.is_none());
    assert_eq!(app2.turns.len(), 2);
    assert!(app2.turns[1].content.contains("five key safety considerations"));
}

#[test]
fn character_workbench_editing_and_export_modal_real_export() {
    let dir = tmp_dir("export");
    let chars_dir = dir.join("chars");
    let char_dir = chars_dir.join("vex");
    std::fs::create_dir_all(&char_dir).unwrap();

    // Build a real synthetic cartridge on disk so crate::export::run exports real BF16 files!
    let cfg_json = r#"{"text_config":{"hidden_size":2304,"num_hidden_layers":24,
        "vocab_size":201024,"unpadded_vocab_size":200058,"num_attention_heads":24,"num_key_value_heads":8,
        "head_dim":128,"d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,"log_scaling_alpha":0.1,
        "rms_norm_eps":1e-06,"qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,
        "local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],"sconv_kernel_size":4,
        "final_logit_softcapping":30.0,"swa_head_dim":128,"swa_num_attention_heads":24,
        "swa_num_key_value_heads":8,"sliding_window_size":1024,"n_layers_per_attn_res_block":6,
        "n_routed_experts":128,"num_experts_per_tok":8,"intermediate_size":1152,"mlp_gate_softcap":4.0,
        "mlp_up_softcap":25.0,"route_scale":8.0,
        "loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}"#;
    let cfg = crate::reference::config::TextConfig::from_json(cfg_json).unwrap();
    let mut cart = crate::cartridge::synthetic_all_targets_cartridge(&cfg);
    cart.manifest.id = "vex".into();
    cart.manifest.name = "Vex Calder".into();
    std::fs::write(
        char_dir.join("character.json"),
        serde_json::to_string_pretty(&cart.manifest.to_json_value()).unwrap(),
    )
    .unwrap();
    let mut knob_entries = Vec::new();
    for (kname, map) in &cart.knobs {
        for (&(layer, target), pair) in map {
            let pref = format!("knob.{kname}.layers.{layer}.{}", target.knob_proj_name());
            knob_entries.push((
                format!("{pref}.A"),
                crate::safetensors::Dtype::F32,
                vec![pair.rank as u64, pair.in_dim as u64],
                pair.a.to_f32().iter().flat_map(|x| x.to_le_bytes()).collect(),
            ));
            knob_entries.push((
                format!("{pref}.B"),
                crate::safetensors::Dtype::F32,
                vec![pair.out_dim as u64, pair.rank as u64],
                pair.b.to_f32().iter().flat_map(|x| x.to_le_bytes()).collect(),
            ));
        }
    }
    crate::export::write_safetensors(&char_dir.join("knobs.safetensors"), &knob_entries, &[]).unwrap();

    let mut app = App::new(None, chars_dir.clone(), dir.clone()).with_experimental_base(true);
    assert_eq!(app.active_character_id(), "vex");

    // Edit dial on Character workbench
    app.flow = TopFlow::Character;
    app.char_pane = CharPane::Left;
    app.left_cursor = app
        .left_items()
        .iter()
        .position(|it| *it == LeftItem::Trunk)
        .unwrap();
    app.on_key(key(KeyCode::Right));
    assert_eq!(app.spec.target_trunk, "base");
    assert!(app.dirty);

    // Open Export modal via Ctrl+E, point output to temp dir, and run export
    app.on_key(key_mod(KeyCode::Char('e'), KeyModifiers::CONTROL));
    let out_dir = dir.join("out-peft-vllm");
    if let Some(Modal::Export(ref mut ex)) = app.modal {
        ex.out_path = out_dir.display().to_string();
    } else {
        panic!("expected export modal");
    }
    // Render modal via TestBackend to ensure it draws cleanly without panic
    let _mbuf = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    app.on_key(key(KeyCode::Enter));
    if let Some(Modal::Export(ref ex)) = app.modal {
        let ok_msg = ex.result_msg.as_ref().unwrap().as_ref().unwrap();
        assert!(ok_msg.contains("peft-vllm"), "{ok_msg}");
    } else {
        panic!("modal closed unexpectedly");
    }
    assert!(out_dir.join("adapter_model.safetensors").is_file());
    assert!(out_dir.join("adapter_config.json").is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dump_screens_produces_valid_svg_and_png_with_exact_palette() {
    let dir = tmp_dir("dump");
    let dumped = dump_demo_screens(&dir).unwrap();
    assert_eq!(dumped.len(), 4);
    for (d, expected_tokens) in [
        (&dumped[0], vec!["[CHAT]", "Character (Tab)"]),
        (&dumped[1], vec!["[CHAT", "A/B SPLIT]", "Keep A", "Keep B"]),
        (
            &dumped[2],
            vec![
                "[CHARACTER",
                "unsynthesized changes",
                "RESTING IDENTITY",
                "VOICE ANCHORS",
            ],
        ),
        (
            &dumped[3],
            vec![
                "[CHARACTER",
                "RESTING IDENTITY",
                "✦ Inkblot",
                "(inkling-2-mini)",
                "→ Chat with Vex Calder",
                "set_dials",
                "add_dialogue_anchor",
                "synthesize_character",
                "Ask Inkblot to sculpt",
                "[^W Inkblot]",
            ],
        ),
    ] {
        let svg = std::fs::read_to_string(&d.svg_path).unwrap();
        assert!(svg.contains("#0e1116"), "{}: missing Deep Midnight Slate bg", d.name);
        assert!(svg.contains("#fb7185"), "{}: missing Coral-Rose accent", d.name);
        assert!(svg.contains("#34d399"), "{}: missing Moss-Mint accent", d.name);
        for tok in expected_tokens {
            assert!(svg.contains(tok), "{}: missing {tok:?}", d.name);
        }

        let png = std::fs::read(&d.png_path).unwrap();
        assert!(png.len() > 10_000, "{}: PNG too small", d.name);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "{}: invalid PNG signature", d.name);
    }
    // Verify 4-tab pad labels and telemetry are never clipped in chat_live buffer & SVG
    let mut live = App::demo_live_chat();
    let buf = render_to_buffer(&mut live, DUMP_COLS, DUMP_ROWS).unwrap();
    let full_text: String = (0..DUMP_ROWS)
        .map(|y| {
            (0..DUMP_COLS)
                .map(|x| buf[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    for needle in [
        "1·Tone",
        "2·Mind",
        "3·Stance",
        "4·Custom",
        "↑ Blunt",
        "↓ Agreeable",
        "← Clinical",
        "Warm →",
        "Warmth -0.2 · Pushback +0.9",
        "29.1 tok/s",
        "kv 3.8k",
        "[^G pin gold]",
        "[^X anti-slop]",
        "[^R retake]",
        "<think 29 tok ▸ ^T>",
        "[+ New]",
        "^L Tools",
    ] {
        assert!(full_text.contains(needle), "chat_live buffer missing {needle:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn mouse_click(col: u16, row: u16) -> MouseEvent {
    MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: col,
        row,
        modifiers: KeyModifiers::NONE,
    }
}

fn mouse_drag(col: u16, row: u16) -> MouseEvent {
    MouseEvent {
        kind: MouseEventKind::Drag(MouseButton::Left),
        column: col,
        row,
        modifiers: KeyModifiers::NONE,
    }
}

fn mouse_up(col: u16, row: u16) -> MouseEvent {
    MouseEvent {
        kind: MouseEventKind::Up(MouseButton::Left),
        column: col,
        row,
        modifiers: KeyModifiers::NONE,
    }
}

#[test]
fn p4_mouse_first_character_sliders_toggles_anchor_delete_and_focus_persistence() {
    let mut app = App::demo_character_sheet();
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();

    // 1. Click & drag a spark-slider bar ("warmth") to left edge (-2.0) then right edge (+2.0)
    let &(warmth_rect, _) = app
        .hits
        .char_sliders
        .iter()
        .find(|(_, k)| *k == "warmth")
        .expect("warmth slider rect");
    app.on_mouse(mouse_click(warmth_rect.x, warmth_rect.y));
    assert_eq!(app.spec.dial("warmth"), -2.0);
    app.on_mouse(mouse_drag(
        warmth_rect.x + warmth_rect.width - 1,
        warmth_rect.y,
    ));
    assert_eq!(app.spec.dial("warmth"), 2.0);
    app.on_mouse(mouse_up(warmth_rect.x + warmth_rect.width - 1, warmth_rect.y));

    // 2. Clicking Trunk (when experimental_base is enabled), FourthWall, Agent Policy, V2 Fields toggles them directly
    app.experimental_base = true;
    let click_left = |app: &mut App, target: LeftItem| {
        let _ = render_to_buffer(app, DUMP_COLS, DUMP_ROWS).unwrap();
        let rect = app
            .hits
            .char_left_rows
            .iter()
            .find(|(_, it)| *it == target)
            .map(|(r, _)| *r)
            .unwrap_or_else(|| panic!("missing left row {target:?}"));
        app.on_mouse(mouse_click(rect.x + 1, rect.y));
    };
    assert_eq!(app.spec.target_trunk, "instruct");
    click_left(&mut app, LeftItem::Trunk);
    assert_eq!(app.spec.target_trunk, "base");
    click_left(&mut app, LeftItem::Trunk);
    assert_eq!(app.spec.target_trunk, "instruct");

    assert_eq!(app.spec.world.fourth_wall, "strict");
    click_left(&mut app, LeftItem::FourthWall);
    assert_eq!(app.spec.world.fourth_wall, "permeable");

    assert!(!app.show_agent_policy);
    click_left(&mut app, LeftItem::ToggleAgentPolicy);
    assert!(app.show_agent_policy);
    // Collapse back so V2 fields stays visible in viewport without scrolling
    click_left(&mut app, LeftItem::ToggleAgentPolicy);
    assert!(!app.show_agent_policy);

    assert!(!app.show_v2_fields);
    click_left(&mut app, LeftItem::ToggleV2Fields);
    assert!(app.show_v2_fields);

    // 3. Clicking right-pane UCE/Voice opens UCE Picker; Esc closes cleanly
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let uce_rect = app
        .hits
        .char_right_rows
        .iter()
        .find(|(_, it)| *it == RightItem::UceVoice)
        .unwrap()
        .0;
    app.on_mouse(mouse_click(uce_rect.x + 1, uce_rect.y));
    assert!(matches!(app.modal, Some(Modal::UcePicker(_))));
    app.on_key(key(KeyCode::Esc));
    assert!(app.modal.is_none());

    // 4. Clicking `[×]` delete pill removes that exact anchor immediately
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let before = app.spec.samples.len();
    let (del_rect, del_idx) = app.hits.char_anchor_deletes[0];
    let removed_reply = app.spec.samples[del_idx].reply.clone();
    app.on_mouse(mouse_click(del_rect.x + 1, del_rect.y));
    assert_eq!(app.spec.samples.len(), before - 1);
    assert!(!app.spec.samples.iter().any(|s| s.reply == removed_reply));

    // 5. Clicking `4 · CUSTOM PAD` toggles custom_pad.enabled
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let c_rect = app
        .hits
        .char_right_rows
        .iter()
        .find(|(_, it)| *it == RightItem::CustomEnabled)
        .unwrap()
        .0;
    let was_enabled = app.spec.custom_pad.enabled;
    app.on_mouse(mouse_click(c_rect.x + 1, c_rect.y));
    assert_eq!(app.spec.custom_pad.enabled, !was_enabled);

    // 6. Clicking `[CHAT]` tab returns to Chat with Composer focused; clicking transcript keeps Composer focused
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let tab_chat = app.hits.tab_chat;
    app.on_mouse(mouse_click(tab_chat.x + 1, tab_chat.y));
    assert_eq!(app.flow, TopFlow::Chat);
    assert_eq!(app.chat_focus, ChatFocus::Composer);

    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    // Clicking `<think>` pill toggles show_thinking AND keeps Composer focused!
    assert!(!app.show_thinking);
    let tp = app.hits.think_pills[0];
    app.on_mouse(mouse_click(tp.x + 1, tp.y));
    assert!(app.show_thinking);
    assert_eq!(app.chat_focus, ChatFocus::Composer);

    // Clicking empty area in Chat transcript keeps Composer focused for immediate typing
    app.chat_focus = ChatFocus::PadRail;
    let ca = app.hits.chat_area;
    app.on_mouse(mouse_click(ca.x + ca.width - 2, ca.y + 1));
    assert_eq!(app.chat_focus, ChatFocus::Composer);
    app.on_key(key(KeyCode::Char('h')));
    app.on_key(key(KeyCode::Char('i')));
    assert_eq!(app.composer, "hi");
}

#[test]
fn p4_character_switcher_modal_and_new_button() {
    let mut app = App::demo_live_chat();
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();

    // Clicking `● <id> ▾` opens Character Switcher modal
    let sel_r = app.hits.char_selector;
    app.on_mouse(mouse_click(sel_r.x + 2, sel_r.y));
    assert!(matches!(app.modal, Some(Modal::CharSwitcher(_))));
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();

    // Navigate down to `wandering_bard` and press Enter
    app.on_key(key(KeyCode::Down));
    app.on_key(key(KeyCode::Enter));
    assert!(app.modal.is_none());
    assert_eq!(app.active_character_id(), "wandering_bard");

    // Ctrl+K reopens Character Switcher; clicking base model selects `inkling-2-mini`
    app.on_key(key_mod(KeyCode::Char('k'), KeyModifiers::CONTROL));
    assert!(matches!(app.modal, Some(Modal::CharSwitcher(_))));
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    // Row 2 is base model (`inkling-2-mini`)
    let row2 = app
        .hits
        .modal_hits
        .iter()
        .find(|(_, a)| matches!(a, super::app::ModalAction::SelectCharRow(2)))
        .unwrap()
        .0;
    app.on_mouse(mouse_click(row2.x + 2, row2.y));
    assert_eq!(app.active_character_id(), "inkling-2-mini");

    // Clicking `[+ New]` opens New Character modal
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let new_r = app.hits.btn_new_char;
    app.on_mouse(mouse_click(new_r.x + 1, new_r.y));
    assert!(matches!(app.modal, Some(Modal::Prompt(_))));
    app.on_key(key(KeyCode::Esc));

    // `/switch` slash command opens Character Switcher too
    app.send_user_message("/switch".into());
    assert!(matches!(app.modal, Some(Modal::CharSwitcher(_))));
}

#[test]
fn p4_overdrive_hot_badge_and_four_pole_layout() {
    assert!(!is_pad_overdrive(0.0, 0.0));
    assert!(!is_pad_overdrive(1.0, 1.0)); // sqrt(2) = 1.414 <= 1.45
    assert!(is_pad_overdrive(0.8, 1.5)); // sqrt(2.89) = 1.70 > 1.45
    assert!(is_pad_overdrive(1.6, 0.0)); // x.abs() > 1.5
    assert!(is_pad_overdrive(0.0, -1.6)); // y.abs() > 1.5

    let render_text = |app: &mut App| -> String {
        let buf = render_to_buffer(app, DUMP_COLS, DUMP_ROWS).unwrap();
        (0..DUMP_ROWS)
            .map(|y| (0..DUMP_COLS).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    };

    // 1. Neutral across all pads -> no HOT badge
    let mut app = App::demo_live_chat();
    for v in app.knobs.values_mut() {
        *v = 0.0;
    }
    app.set_active_pad_xy(0.3, -0.4);
    assert!((app.total_knobs_norm() - 0.5).abs() < 1e-4);
    assert!(!app.is_multi_pad_overdrive());
    let text = render_text(&mut app);
    assert!(text.contains("Warmth +0.3 · Pushback -0.4"), "{text}");
    assert!(!text.contains(" HOT "));
    assert!(!text.contains("HOT Σr="));

    // 2. Single-pad overdrive only (active pad r = 1.70 > 1.45, total_r = 1.70 <= 2.2) -> plain ` HOT ` badge
    app.set_active_pad_xy(0.8, 1.5);
    assert!(is_pad_overdrive(0.8, 1.5));
    assert!(app.total_knobs_norm() <= MULTI_PAD_HOT_NORM);
    assert!(!app.is_multi_pad_overdrive());
    let text_single = render_text(&mut app);
    assert!(text_single.contains(" HOT "), "{text_single}");
    assert!(!text_single.contains("HOT Σr="), "{text_single}");

    // 3. Multi-pad stacking overdrive: every individual pad is below single-pad threshold (r = 1.41 <= 1.45),
    //    but combined norm across 3 pads = sqrt(6) ≈ 2.45 > MULTI_PAD_HOT_NORM (2.2) -> `HOT Σr=2.4`
    for v in app.knobs.values_mut() {
        *v = 0.0;
    }
    app.knobs.insert("warmth".into(), 1.0);
    app.knobs.insert("pushback".into(), 1.0);
    app.knobs.insert("thinking_economy".into(), 1.0);
    app.knobs.insert("rigor".into(), 1.0);
    app.knobs.insert("boldness".into(), 1.0);
    app.knobs.insert("candor".into(), 1.0);
    assert!(!is_pad_overdrive(1.0, 1.0));
    assert!((app.total_knobs_norm() - 6.0f32.sqrt()).abs() < 1e-4);
    assert!(app.is_multi_pad_overdrive());
    let text_multi = render_text(&mut app);
    assert!(text_multi.contains("HOT Σr=2.4"), "{text_multi}");
}

#[test]
fn p4_uce_labels_fuzzy_filter_picker_modal_and_synthesis_pins() {
    let dir = tmp_dir("uce-pins");
    let csv_path = dir.join("labels.csv");
    std::fs::write(
        &csv_path,
        "id,label,discussion\n\
         100,Topic about cats,ignored semantic\n\
         58704,\"Formal prose from older books, letters\",lang struct\n\
         59012,Crisp technical imperatives,lang struct\n\
         60100,Blunt skeptical interrogation,lang struct\n",
    )
    .unwrap();

    let concepts = crate::synth::uce::load_language_structure_labels_from(&csv_path).unwrap();
    assert_eq!(concepts.len(), 3);
    assert_eq!(concepts[0].0, 58704);

    let filtered = crate::synth::uce::filter_language_structure(&concepts, "older", 10);
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].0, 58704);

    // Open UCE picker modal with concepts, fuzzy filter, and toggle via Space and mouse click
    let mut app = App::demo_character_sheet();
    app.spec.uce_pins.clear();
    app.open_uce_picker_with_concepts(concepts.clone());
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    // Toggle first pinned archetype (`archaic_literary`) with Space
    app.on_key(key(KeyCode::Char(' ')));
    assert_eq!(app.spec.uce_pins, vec!["archaic_literary"]);

    // Type "58704" to fuzzy-filter straight to concept [58704] and press Enter to toggle
    for ch in "58704".chars() {
        app.on_key(key(KeyCode::Char(ch)));
    }
    app.on_key(key(KeyCode::Enter));
    assert_eq!(app.spec.uce_pins.len(), 2);
    assert!(app.spec.uce_pins[1].starts_with("[58704]"));

    // Wire `uce_pins` into real 24-layer synthesis with ZERO dialogue samples!
    let basis_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/inkpot-basis-v1.safetensors");
    let cfg = crate::synth::compile::default_text_config();
    let basis = crate::synth::basis::BasisBank::load(&basis_path, &cfg).unwrap();
    let mut sspec = crate::synth::spec::SynthSpec::default();
    sspec.id = "pinned_voice_only".into();
    sspec.name = "Pinned Voice Only".into();
    sspec.uce_pins = vec![
        "archaic_literary".into(),
        "[58704] Formal prose from older books".into(),
    ];
    assert!(sspec.samples.is_empty());

    let out_dir = dir.join("out_cart");
    let rep = crate::synth::compile::synthesize_cartridge(
        &sspec,
        &basis,
        None,
        None,
        None,
        4,
        &out_dir,
    )
    .unwrap();
    let arch_w = rep
        .voice_weights
        .iter()
        .find(|(n, _)| n == "archaic_literary")
        .map(|(_, w)| *w)
        .unwrap_or(0.0);
    assert!(
        arch_w >= 0.85,
        "expected archaic_literary direct pin weight >= 0.85, got {arch_w}"
    );
    assert!(
        rep.adapter_bytes > 0,
        "expected non-empty synthesized static adapter from uce_pins alone"
    );
    // Reload spec.json and confirm uce_pins were preserved verbatim
    let reloaded = crate::synth::spec::SynthSpec::load(&out_dir.join("spec.json")).unwrap();
    assert_eq!(reloaded.uce_pins, sspec.uce_pins);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p4_ab_split_three_modes_snapshot_and_char_vs_char_routing() {
    let mut app = App::demo_ab_split();
    let msgs = vec![ChatMsg::simple("user", "Hello")];

    // 1. Unsteered vs Live
    app.set_ab_mode(AbMode::BaseVsLive);
    let ((la, _, ra), (lb, _, rb)) = app.build_ab_requests(msgs.clone());
    assert!(la.contains("UNSTEERED"), "{la}");
    assert_eq!(ra.model, "inkling-2-mini");
    assert!(ra.ignore_character_system);
    assert!(ra.knobs.is_empty());
    assert!(lb.contains("LIVE"));
    assert_eq!(rb.model, "orbital_salvage_engineer");
    assert!(!rb.ignore_character_system);

    // 2. Snap A vs Live B: auto-snapshots current knobs (-0.2, +0.9), then drag pad to (-1.2, -0.5)
    app.set_ab_mode(AbMode::SnapAVsLiveB);
    assert!(app.ab_snap_a.is_some());
    app.set_active_pad_xy(-1.2, -0.5);
    let ((la, _, ra), (lb, _, rb)) = app.build_ab_requests(msgs.clone());
    assert!(la.contains("SNAP (-0.2, +0.9)"), "{la}");
    assert!(lb.contains("LIVE (-1.2, -0.5)"), "{lb}");
    assert_eq!(ra.model, "orbital_salvage_engineer");
    assert_eq!(rb.model, "orbital_salvage_engineer");
    assert!((ra.knobs["warmth"] - -0.2).abs() < 1e-4);
    assert!((rb.knobs["warmth"] - -1.2).abs() < 1e-4);

    // Clicking `[Pin Snap A]` re-freezes current (-1.2, -0.5)
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let pin_r = app.hits.btn_ab_action;
    app.on_mouse(mouse_click(pin_r.x + 1, pin_r.y));
    assert!((app.ab_snap_a.as_ref().unwrap().knobs["warmth"] - -1.2).abs() < 1e-4);

    // 3. Char A vs Char B
    app.set_ab_mode(AbMode::CharAVsCharB);
    let ((la, sp_a, ra), (lb, _, rb)) = app.build_ab_requests(msgs);
    assert_eq!(ra.model, "wandering_bard");
    assert_eq!(sp_a, "wandering_bard");
    assert_eq!(rb.model, "orbital_salvage_engineer");
    assert!(la.contains("wandering_bard"));
    assert!(lb.contains("orbital_salvage_engineer"));
}

#[test]
fn p4_v2_png_card_import_extra_fields_and_v2_json_export() {
    let dir = tmp_dir("v2-png");
    let v2_card = json!({
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": {
            "name": "Sister Isolde",
            "description": "Keeper of the Abbey Scriptorium.",
            "personality": "Dry, exacting, protective of vellum.",
            "scenario": "Candlelit scriptorium in 1348 York.",
            "first_mes": "Wipe your ink-stained thumbs before touching that psalter.",
            "mes_example": "<START>\n{{user}}: May I borrow the chronicle?\n{{char}}: You may read it at the lectern under my gaze.",
            "creator_notes": "Test card with lorebook and alternate greetings.",
            "post_history_instructions": "Stay terse and medieval.",
            "alternate_greetings": ["Quiet in the cloister.", "State your errand."],
            "creator": "nina",
            "character_version": "2.1",
            "tags": ["medieval", "scholarly"],
            "character_book": {
                "name": "Abbey Lore",
                "entries": [
                    {"keys": ["psalter"], "content": "The 12th-century illuminated psalter."},
                    {"keys": ["vellum"], "content": "Prepared calfskin sheets."}
                ]
            },
            "extensions": {
                "inkpot": {
                    "uce_pins": ["archaic_literary"]
                }
            }
        }
    });
    let card_json_str = serde_json::to_string(&v2_card).unwrap();
    let png_bytes = crate::synth::card_v2::write_png_chara_json(
        &crate::synth::card_v2::minimal_png_1x1(),
        &card_json_str,
    )
    .unwrap();
    let png_path = dir.join("isolde.png");
    std::fs::write(&png_path, &png_bytes).unwrap();

    // 1. Studio PNG import preserves all V2Extra fields & uce_pins
    let spec = import_v2_card_path(&png_path).unwrap();
    assert_eq!(spec.id, "sister_isolde");
    assert_eq!(spec.v2_extra.creator, "nina");
    assert_eq!(spec.v2_extra.character_version, "2.1");
    assert_eq!(spec.v2_extra.alternate_greetings.len(), 2);
    assert_eq!(spec.v2_extra.lorebook_entry_count(), 2);
    assert_eq!(spec.v2_extra.post_history_instructions, "Stay terse and medieval.");
    assert_eq!(spec.uce_pins, vec!["archaic_literary"]);

    // 2. SynthSpec PNG import (`inkpot synth --import-card-v2 file.png`) works identically!
    let sspec = crate::synth::spec::SynthSpec::import_card_v2(&png_path).unwrap();
    assert_eq!(sspec.id, "sister_isolde");
    assert_eq!(sspec.v2_extra.lorebook_entry_count(), 2);
    assert_eq!(sspec.uce_pins, vec!["archaic_literary"]);

    // 3. Export modal `v2-json` exports full V2 card preserving V2Extra + data.extensions.inkpot
    let mut app = App::demo_character_sheet();
    app.spec = spec;
    app.open_export_modal();
    let out_v2 = dir.join("isolde.export.v2.json");
    if let Some(Modal::Export(ref mut ex)) = app.modal {
        ex.format_idx = super::app::ExportFmt::ALL
            .iter()
            .position(|f| *f == super::app::ExportFmt::V2Json)
            .unwrap();
        ex.out_path = out_v2.display().to_string();
    }
    app.on_key(key(KeyCode::Enter));
    let exported: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_v2).unwrap()).unwrap();
    assert_eq!(exported["spec"], "chara_card_v2");
    assert_eq!(exported["data"]["creator"], "nina");
    assert_eq!(exported["data"]["character_version"], "2.1");
    assert_eq!(exported["data"]["alternate_greetings"].as_array().unwrap().len(), 2);
    assert_eq!(
        exported["data"]["character_book"]["entries"].as_array().unwrap().len(),
        2
    );
    assert_eq!(
        exported["data"]["extensions"]["inkpot"]["uce_pins"][0],
        "archaic_literary"
    );

    // 4. Lossless Studio + SynthSpec Card V2 JSON & PNG round-trip on real orbital_salvage_engineer
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let orbital_path = repo_root.join("examples/characters/orbital_salvage_engineer/spec.json");
    let orig_studio = CharacterSpec::load(&orbital_path).unwrap();
    assert!(orig_studio.custom_pad.enabled);
    let card_json = serde_json::to_string_pretty(&orig_studio.to_card_v2_json()).unwrap();
    let re_studio = import_v2_card_json(&card_json).unwrap();
    assert_eq!(re_studio.id, orig_studio.id);
    assert_eq!(re_studio.target_trunk, orig_studio.target_trunk);
    assert_eq!(re_studio.resting_dials, orig_studio.resting_dials);
    assert_eq!(re_studio.pad_defaults, orig_studio.pad_defaults);
    assert_eq!(re_studio.world, orig_studio.world);
    assert_eq!(re_studio.custom_pad, orig_studio.custom_pad);
    assert_eq!(re_studio.uce_pins, orig_studio.uce_pins);
    assert_eq!(re_studio.uce_tags, orig_studio.uce_tags);
    assert_eq!(re_studio.samples, orig_studio.samples);

    // Also via PNG tEXt chara chunk through both Studio and SynthSpec!
    let orb_png = dir.join("orbital.png");
    let orb_png_bytes = crate::synth::card_v2::write_png_chara_json(
        &crate::synth::card_v2::minimal_png_1x1(),
        &card_json,
    )
    .unwrap();
    std::fs::write(&orb_png, &orb_png_bytes).unwrap();
    let re_png_studio = import_v2_card_path(&orb_png).unwrap();
    assert_eq!(re_png_studio.custom_pad, orig_studio.custom_pad);
    assert_eq!(re_png_studio.pad_defaults, orig_studio.pad_defaults);
    assert_eq!(re_png_studio.resting_dials, orig_studio.resting_dials);
    let re_png_synth = crate::synth::spec::SynthSpec::import_card_v2(&orb_png).unwrap();
    let orig_synth = crate::synth::spec::SynthSpec::load(&orbital_path).unwrap();
    assert_eq!(re_png_synth.custom_pad, orig_synth.custom_pad);
    assert_eq!(re_png_synth.pad_defaults, orig_synth.pad_defaults);
    assert_eq!(re_png_synth.resting_dials, orig_synth.resting_dials);
    assert_eq!(re_png_synth.samples, orig_synth.samples);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p4_sandbox_tools_drawer_and_streaming_tool_call_loop_over_loopback() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    // Mock server: /health, /v1/models, POST #1 emits streamed delta.tool_calls (calculator),
    // POST #2 verifies role="tool" message with result 42 and replies with final content!
    let server = std::thread::spawn(move || {
        for _ in 0..4 {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let _ = s.set_read_timeout(Some(Duration::from_millis(300)));
            let mut target_len: Option<usize> = None;
            loop {
                match s.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if target_len.is_none() {
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                let head = String::from_utf8_lossy(&buf[..pos]);
                                let cl = head
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        k.eq_ignore_ascii_case("content-length")
                                            .then(|| v.trim().parse::<usize>().ok())
                                            .flatten()
                                    })
                                    .unwrap_or(0);
                                target_len = Some(pos + 4 + cl);
                            }
                        }
                        if let Some(t) = target_len {
                            if buf.len() >= t {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let req = String::from_utf8_lossy(&buf);
            let first = req.lines().next().unwrap_or("");
            if first.starts_with("GET /health ") {
                let body = json!({"status": "ok", "backend": "mock", "model": "inkling-2-mini", "characters": ["vex"], "max_ctx": 8192}).to_string();
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            } else if first.starts_with("GET /v1/models ") {
                let body = json!({"object": "list", "data": [
                    {"id": "inkling-2-mini", "available_knobs": []},
                    {"id": "vex", "name": "Vex Calder", "available_knobs": ["warmth"]}
                ]}).to_string();
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            } else if first.starts_with("POST /v1/chat/completions ") {
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
                assert!(req.contains(r#""tools":"#), "expected tools attached: {req}");
                if !req.contains(r#""role":"tool""#) {
                    // Exact wire format emitted by `serve/server.rs` lines 1592-1594!
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1_0","type":"function","function":{"name":"calculator","arguments":""}}]}}]}));
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":r#"{"expr":"(12+9)*2"}"#}}]}}]}));
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}));
                    let _ = write!(s, "data: [DONE]\n\n");
                } else {
                    assert!(req.contains(r#""tool_call_id":"call_1_0""#), "missing tool_call_id: {req}");
                    assert!(req.contains("42"), "missing calculator result 42 in tool message: {req}");
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"content":"The weight is 42 drams."}}]}));
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"stop"}]}));
                    let _ = write!(s, "data: [DONE]\n\n");
                }
            }
        }
    });

    let dir = tmp_dir("tools-loop");
    let client = Client::from_addr(addr);
    let mut app = App::new(Some(client), dir.clone(), dir.clone());
    assert_eq!(app.tools.enabled_count(), 0, "tools must be OFF by default");

    // Open Tools modal via Ctrl+L, toggle calculator via Space, close with Esc
    app.on_key(key_mod(KeyCode::Char('l'), KeyModifiers::CONTROL));
    assert!(matches!(app.modal, Some(Modal::Tools(_))));
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    app.on_key(key(KeyCode::Char(' ')));
    app.on_key(key(KeyCode::Esc));
    assert_eq!(app.tools.enabled_count(), 1);

    app.send_user_message("Compute (12+9)*2".into());
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        app.poll_bg();
        if !app.is_streaming() && app.turns.len() >= 4 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    assert_eq!(app.turns.len(), 4, "expected user -> assistant(tool_call) -> tool -> assistant(final)");
    assert_eq!(app.turns[1].tool_calls.len(), 1);
    assert_eq!(app.turns[1].tool_calls[0].name, "calculator");
    assert_eq!(app.turns[2].role, "tool");
    assert!(app.turns[2].content.contains("42"));
    assert_eq!(app.turns[3].role, "assistant");
    assert_eq!(app.turns[3].content, "The weight is 42 drams.");

    // Render chat with tool call & tool result blocks to verify clean rendering
    let buf = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let rendered: String = (0..DUMP_ROWS)
        .map(|y| (0..DUMP_COLS).map(|x| buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(rendered.contains("calculator"), "{rendered}");
    assert!(rendered.contains("^L Tools (1)"), "{rendered}");

    server.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_flag_parsing_matches_spec() {
    let v = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
    let a = parse_args(&v(
        "model.safetensors --characters chars --workspace ws_dir --server http://127.0.0.1:18431 --ckpt ckpt --no-pack --kv half --max-ctx 4096 --backend ref --threads 8 --dump-screens out",
    ))
    .unwrap();
    assert_eq!(a.model, Some(PathBuf::from("model.safetensors")));
    assert_eq!(a.characters, PathBuf::from("chars"));
    assert_eq!(a.workspace, PathBuf::from("ws_dir"));
    assert_eq!(a.server.as_deref(), Some("http://127.0.0.1:18431"));
    assert_eq!(a.ckpt, Some(PathBuf::from("ckpt")));
    assert!(a.no_pack);
    assert_eq!(a.kv.as_deref(), Some("half"));
    assert_eq!(a.max_ctx, 4096);
    assert_eq!(a.backend.as_deref(), Some("ref"));
    assert_eq!(a.threads, 8);
    assert_eq!(a.dump_screens, Some(PathBuf::from("out")));
    assert!(parse_args(&v("--pack a --no-pack")).is_err());
    assert!(parse_args(&v("--backend cuda")).is_err());
}

#[test]
fn synthesize_character_writes_spec_and_validated_manifest() {
    let dir = tmp_dir("synth-bridge");
    let char_dir = dir.join("apothecary");
    let spec = CharacterSpec::demo_orbital_salvage_engineer();
    let out = synthesize_character(&char_dir, &spec).unwrap();
    assert!(out.spec_path.is_file());
    assert!(char_dir.join("character.json").is_file());
    let manifest_txt = std::fs::read_to_string(char_dir.join("character.json")).unwrap();
    let mv: serde_json::Value = serde_json::from_str(&manifest_txt).unwrap();
    assert_eq!(mv["id"], "orbital_salvage_engineer");
    assert_eq!(mv["name"], "Vex Calder");
    assert!(mv["system_prompt"].as_str().unwrap().contains("L4 ring station"));
    // Without knobs.safetensors on disk, default_knobs must stay empty so Cartridge::load never rejects it.
    assert!(mv["default_knobs"].as_object().unwrap().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn synthesize_character_with_real_24_layer_basis_compiles_cartridge_and_knobs() {
    let dir = tmp_dir("synth-real-basis");
    let char_dir = dir.join("apothecary");
    let spec = CharacterSpec::demo_orbital_salvage_engineer();
    let out = synthesize_character_with_basis(&char_dir, &spec).unwrap();
    assert!(out.used_real_synth);
    assert!(char_dir.join("adapter_model.safetensors").is_file());
    assert!(char_dir.join("knobs.safetensors").is_file());
    let cfg = crate::synth::compile::default_text_config();
    let cart = crate::cartridge::Cartridge::load(&char_dir, &cfg).unwrap();
    assert_eq!(cart.manifest.id, "orbital_salvage_engineer");
    for k in ["warmth", "pushback", "thinking_economy", "rigor", "boldness", "candor"] {
        assert!(cart.knobs.contains_key(k), "missing synthesized pad knob {k}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Platform-independent loopback HTTP/SSE client test (runs on BOTH Linux and macOS!).
#[test]
fn client_streams_parallel_ab_sse_and_reload_over_loopback() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    // Serve 5 requests: /health, /v1/models, 2 concurrent /v1/chat/completions SSE, /v1/characters/reload
    let server = std::thread::spawn(move || {
        let mut handles = Vec::new();
        for _ in 0..5 {
            let (mut s, _) = listener.accept().unwrap();
            handles.push(std::thread::spawn(move || {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let _ = s.set_read_timeout(Some(Duration::from_millis(200)));
                let mut target_len: Option<usize> = None;
                loop {
                    match s.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&tmp[..n]);
                            if target_len.is_none() {
                                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                    let head = String::from_utf8_lossy(&buf[..pos]);
                                    let cl = head
                                        .lines()
                                        .find_map(|l| {
                                            let (k, v) = l.split_once(':')?;
                                            k.eq_ignore_ascii_case("content-length")
                                                .then(|| v.trim().parse::<usize>().ok())
                                                .flatten()
                                        })
                                        .unwrap_or(0);
                                    target_len = Some(pos + 4 + cl);
                                }
                            }
                            if let Some(t) = target_len {
                                if buf.len() >= t {
                                    break;
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                let req = String::from_utf8_lossy(&buf);
                let first = req.lines().next().unwrap_or("");
                if first.starts_with("GET /health ") {
                    let body = json!({"status": "ok", "backend": "mock", "model": "inkling-2-mini", "characters": ["vex"], "max_ctx": 8192}).to_string();
                    let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                } else if first.starts_with("GET /v1/models ") {
                    let body = json!({"object": "list", "data": [
                        {"id": "inkling-2-mini", "available_knobs": []},
                        {"id": "vex", "name": "Vex Calder", "description": "Salvage engineer", "default_knobs": {"warmth": 0.5}, "available_knobs": ["warmth", "pushback"], "param_bytes": 4194304}
                    ]}).to_string();
                    let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                } else if first.starts_with("POST /v1/characters/reload ") {
                    let body = json!({"status": "ok", "characters": ["vex"], "characters_count": 1}).to_string();
                    let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                } else if first.starts_with("POST /v1/chat/completions ") {
                    let is_live = req.contains(r#""model":"vex""#);
                    let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
                    if is_live {
                        let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"reasoning_content":"check premise"}}]}));
                        let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"content":"Live reply"}}]}));
                    } else {
                        let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"content":"Base reply"}}]}));
                    }
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"predicted_per_second":31.4}}));
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8,"completion_tokens_details":{"reasoning_tokens":3}}}));
                    let _ = write!(s, "data: [DONE]\n\n");
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let dir = tmp_dir("loopback");
    let client = Client::from_addr(addr);
    let mut app = App::new(Some(client.clone()), dir.clone(), dir.clone());
    assert_eq!(app.active_character_id(), "vex");
    assert!((app.telemetry.cartridge_mb - 4.0).abs() < 0.01);

    // Run A/B split streaming against the mock server
    app.ab_split = true;
    app.send_user_message("Test prompt".into());
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        app.poll_bg();
        if let Some(sp) = &app.split {
            if sp.a.done && sp.b.done {
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let sp = app.split.as_ref().unwrap();
    assert_eq!(sp.a.content, "Base reply");
    assert_eq!(sp.b.content, "Live reply");
    assert_eq!(sp.b.thinking, "check premise");
    assert!((app.telemetry.tok_per_sec - 31.4).abs() < 0.05);

    // Reload endpoint works
    let reloaded = client.reload_characters().unwrap();
    assert_eq!(reloaded, vec!["vex"]);

    server.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Full end-to-end integration test on Linux: starts real in-process `refserver::start_ephemeral`
/// on the tiny model, connects `studio::App`, runs live streaming, synthesizes a brand-new
/// character, reloads via `POST /v1/characters/reload`, and streams from the new character!
#[cfg(not(target_os = "macos"))]
#[test]
fn end_to_end_studio_with_in_process_refserver_and_live_reload() {
    use crate::reference::forward::tests::{TINY, tiny_model};

    let dir = tmp_dir("e2e-ref");
    let chars_dir = dir.join("chars");
    std::fs::create_dir_all(&chars_dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), tiny_model()).unwrap();
    std::fs::write(dir.join("config.json"), TINY).unwrap();

    let mut pieces: Vec<(u32, Vec<u8>, bool)> = b"abcdefghijklmnopqrstuvwxyz ."
        .iter()
        .enumerate()
        .map(|(i, &b)| (i as u32, vec![b], false))
        .collect();
    for (k, s) in [
        "<|message_user|>",
        "<|message_model|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<|content_invoke_tool_json|>",
        "<|content_invoke_tool_text|>",
        "<|content_tool_error|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ]
    .iter()
    .enumerate()
    {
        pieces.push((28 + k as u32, s.as_bytes().to_vec(), true));
    }
    let tok = crate::serve::tokenizer::Tokenizer::from_pieces(&pieces);
    let tpl = crate::serve::template::ChatTemplate::from_source(
        "{%- for m in messages -%}<|message_user|>{{ m.content }}<|end_message|>{%- endfor -%}",
    )
    .unwrap();

    let sargs = crate::serve::refserver::Args {
        model: dir.join("model.safetensors"),
        ckpt: dir.clone(),
        port: 0,
        max_ctx: 64,
        threads: 1,
        chunk: 16,
        trunk: "instruct".into(),
        experimental_base: false,
        edit: None,
        cartridge: None,
        characters: Some(chars_dir.clone()),
        model_id: Some("tiny".into()),
        max_lifetime: None,
        pidfile: None,
        record: None,
        f32_sampler: true,
        keepalive: None,
        profile: None,
        bandwidth: None,
        max_body: 1 << 20,
        quiet: true,
    };
    let addr = crate::serve::refserver::start_ephemeral_with(
        sargs,
        tok,
        Some(tpl),
        crate::serve::Trunk::Instruct,
    )
    .unwrap();
    let client = Client::from_addr(addr);
    let mut app = App::new(Some(client.clone()), chars_dir.clone(), dir.clone());
    assert_eq!(app.models.len(), 1);
    assert_eq!(app.active_character_id(), "tiny");

    // Synthesize a new character ("vex") via studio's synthesis bridge & live-reload the server
    let mut spec = CharacterSpec::default();
    spec.id = "vex".into();
    spec.name = "Vex Calder".into();
    spec.description = "Salvage engineer".into();
    let outcome = synthesize_character(&chars_dir.join("vex"), &spec).unwrap();
    assert!(outcome.spec_path.is_file());
    assert!(chars_dir.join("vex").join("character.json").is_file());

    let chars = client.reload_characters().unwrap();
    assert_eq!(chars, vec!["vex"]);
    app.refresh_from_server_and_disk();
    assert_eq!(app.models.len(), 2);
    assert_eq!(app.active_character_id(), "vex");

    // Stream a real chat completion from the freshly reloaded character
    assert!(app.effective_request_knobs().is_empty(), "knobs filtered to available_knobs");
    app.send_user_message("the cat sat".into());
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline && app.is_streaming() {
        app.poll_bg();
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(!app.is_streaming());
    assert_eq!(app.turns.len(), 2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p5_char_agent_end_to_end_loopback_multi_tool_loop() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    // Mock server: /health, /v1/models, POST #1 emits multi-tool delta.tool_calls
    // (set_identity + set_dials + add_dialogue_anchor), POST #2 verifies role="tool"
    // results + live updated CharacterSpec in system prompt and streams final summary!
    let server = std::thread::spawn(move || {
        for _ in 0..4 {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let _ = s.set_read_timeout(Some(Duration::from_millis(400)));
            let mut target_len: Option<usize> = None;
            loop {
                match s.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if target_len.is_none() {
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                let head = String::from_utf8_lossy(&buf[..pos]);
                                let cl = head
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        k.eq_ignore_ascii_case("content-length")
                                            .then(|| v.trim().parse::<usize>().ok())
                                            .flatten()
                                    })
                                    .unwrap_or(0);
                                target_len = Some(pos + 4 + cl);
                            }
                        }
                        if let Some(t) = target_len {
                            if buf.len() >= t {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let req = String::from_utf8_lossy(&buf);
            let first = req.lines().next().unwrap_or("");
            if first.starts_with("GET /health ") {
                let body = json!({"status": "ok", "backend": "mock", "model": "inkling-2-mini", "characters": ["vex"], "max_ctx": 8192}).to_string();
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            } else if first.starts_with("GET /v1/models ") {
                let body = json!({"object": "list", "data": [
                    {"id": "inkling-2-mini", "available_knobs": []},
                    {"id": "vex", "name": "Vex Calder", "available_knobs": ["warmth", "pushback"]}
                ]}).to_string();
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            } else if first.starts_with("POST /v1/chat/completions ") {
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
                // Must always target stock baseline inkling-2-mini with ignore_character_system: true and tools
                assert!(req.contains(r#""model":"inkling-2-mini""#), "expected baseline model: {req}");
                assert!(req.contains(r#""ignore_character_system":true"#), "expected ignore_character_system: {req}");
                assert!(req.contains(r#""name":"set_identity""#), "expected char agent tools: {req}");
                assert!(req.contains(r#""name":"synthesize_character""#), "expected synthesize tool: {req}");

                if !req.contains(r#""role":"tool""#) {
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"tool_calls":[
                        {"index":0,"id":"call_id_0","type":"function","function":{"name":"set_identity","arguments":r#"{"name":"Captain Maren","id":"Captain Maren","description":"Dry North Sea harbor pilot."}"#}},
                        {"index":1,"id":"call_id_1","type":"function","function":{"name":"set_dials","arguments":r#"{"dials":{"warmth":0.6,"pushback":1.1}}"#}},
                        {"index":2,"id":"call_id_2","type":"function","function":{"name":"add_dialogue_anchor","arguments":r#"{"kind":"gold","user":"Clear to sail?","reply":"Barometer's falling fast; double the bow lines and wait for dawn."}"#}}
                    ]}}]}));
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}));
                    let _ = write!(s, "data: [DONE]\n\n");
                } else {
                    assert!(req.contains(r#""tool_call_id":"call_id_0""#), "missing tool_call_id 0: {req}");
                    assert!(req.contains(r#""tool_call_id":"call_id_1""#), "missing tool_call_id 1: {req}");
                    assert!(req.contains(r#""tool_call_id":"call_id_2""#), "missing tool_call_id 2: {req}");
                    // Live snapshot in system prompt must already reflect Captain Maren!
                    assert!(req.contains("Captain Maren"), "system prompt missing live updated spec: {req}");
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"content":"Sculpted Captain Maren with warmth +0.6, pushback +1.1, and a crisp harbor gold anchor."}}]}));
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"stop"}]}));
                    let _ = write!(s, "data: [DONE]\n\n");
                }
            }
        }
    });

    let dir = tmp_dir("char-agent-loop");
    let client = Client::from_addr(addr);
    let mut app = App::new(Some(client), dir.clone(), dir.clone());
    app.switch_flow(TopFlow::Character);
    app.char_agent_tab_open = true;
    app.char_pane = CharPane::Agent;
    assert!(!app.dirty);

    app.send_char_agent_message("Build Captain Maren, a dry harbor pilot".into());
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        app.poll_bg();
        if !app.agent_streaming && app.agent_turns.len() >= 6 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    assert!(!app.agent_streaming);
    assert!(app.dirty, "tool edits must mark app.dirty = true");
    assert_eq!(app.spec.name, "Captain Maren");
    assert_eq!(app.spec.id, "captain_maren");
    assert_eq!(app.spec.dial("warmth"), 0.6);
    assert_eq!(app.spec.dial("pushback"), 1.1);
    assert_eq!(app.knobs["warmth"], 0.6, "pad_defaults must sync app.knobs live");
    assert_eq!(app.knobs["pushback"], 1.1);
    assert_eq!(app.spec.samples.len(), 1);
    assert_eq!(app.spec.samples[0].kind, "gold");
    assert_eq!(app.agent_edit_count(), 3);
    assert_eq!(
        app.agent_turns.last().unwrap().content,
        "Sculpted Captain Maren with warmth +0.6, pushback +1.1, and a crisp harbor gold anchor."
    );

    // `/clear` resets agent chat cleanly
    app.send_char_agent_message("/clear".into());
    assert!(app.agent_turns.is_empty());

    server.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p5_char_agent_focus_safety_typing_never_triggers_character_shortcuts() {
    let mut app = App::demo_character_agent();
    assert_eq!(app.flow, TopFlow::Character);
    assert_eq!(app.char_pane, CharPane::Agent);
    let before_samples = app.spec.samples.len();
    let before_left_cursor = app.left_cursor;
    let before_right_cursor = app.right_cursor;

    // Type every single-letter Character shortcut including "hij+kl-I" + "se0da"
    let payload = "hij+kl-I se0da";
    for ch in payload.chars() {
        app.on_key(key(KeyCode::Char(ch)));
    }
    assert_eq!(app.agent_composer, payload);
    assert_eq!(app.char_pane, CharPane::Agent, "h/l must NOT switch panes");
    assert_eq!(app.left_cursor, before_left_cursor, "j/k must NOT move cursor");
    assert_eq!(app.right_cursor, before_right_cursor);
    assert_eq!(app.spec.samples.len(), before_samples, "+/-/d must NOT touch anchors");
    assert!(app.modal.is_none(), "i/I/e must NOT open import or export modal");
    assert!(!app.synthesizing, "plain s must NOT trigger synthesize");

    // Backspace edits agent composer cleanly
    app.on_key(key(KeyCode::Backspace));
    assert_eq!(app.agent_composer, "hij+kl-I se0d");

    // Global shortcuts still work from CharPane::Agent!
    app.on_key(key_mod(KeyCode::Char('e'), KeyModifiers::CONTROL));
    assert!(matches!(app.modal, Some(Modal::Export(_))));
    app.on_key(key(KeyCode::Esc));
    assert!(app.modal.is_none());

    // Esc returns focus from Agent to Left pane
    app.on_key(key(KeyCode::Esc));
    assert_eq!(app.char_pane, CharPane::Left);

    // Ctrl+W jumps back into Agent pane
    app.on_key(key_mod(KeyCode::Char('w'), KeyModifiers::CONTROL));
    assert_eq!(app.char_pane, CharPane::Agent);

    // Tab switches to Chat cleanly
    app.on_key(key(KeyCode::Tab));
    assert_eq!(app.flow, TopFlow::Chat);
}

#[test]
fn p5_char_agent_mouse_toggles_tabs_adaptive_wide_and_per_char_history() {
    let mut app = App::demo_character_sheet();

    // 1. Standard width (128x38): Anchors & UCE active by default, clickable 2-tab header & footer pill
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    assert!(!app.char_agent_tab_open);
    assert!(app.hits.char_tab_anchors.width > 0);
    assert!(app.hits.char_tab_agent.width > 0);
    assert!(app.hits.btn_char_agent_toggle.width > 0);

    // Click `[✦ Agent Chat]` tab -> switches right pane to Agent Chat and focuses Agent
    let tab_agent = app.hits.char_tab_agent;
    app.on_mouse(mouse_click(tab_agent.x + 1, tab_agent.y));
    assert!(app.char_agent_tab_open);
    assert_eq!(app.char_pane, CharPane::Agent);

    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    assert!(app.hits.char_agent_pane.width > 0);
    assert!(app.hits.char_agent_composer.width > 0);

    // Click `[Anchors & UCE]` tab -> switches back to Anchors & UCE
    let tab_anch = app.hits.char_tab_anchors;
    app.on_mouse(mouse_click(tab_anch.x + 1, tab_anch.y));
    assert!(!app.char_agent_tab_open);
    assert_eq!(app.char_pane, CharPane::Right);

    // Click `[✦ Agent]` footer pill -> opens Agent Chat, click again -> closes back to Anchors
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let pill = app.hits.btn_char_agent_toggle;
    app.on_mouse(mouse_click(pill.x + 1, pill.y));
    assert!(app.char_agent_tab_open);
    assert_eq!(app.char_pane, CharPane::Agent);
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let pill2 = app.hits.btn_char_agent_toggle;
    app.on_mouse(mouse_click(pill2.x + 1, pill2.y));
    assert!(!app.char_agent_tab_open);
    assert_eq!(app.char_pane, CharPane::Right);

    // 2. Wide terminal (160x40): 3-column workbench renders cleanly without overlap or panic
    let mut wide_app = App::demo_character_agent();
    let wide_buf = render_to_buffer(&mut wide_app, 160, 40).unwrap();
    assert_eq!(wide_app.last_char_width, 160);
    assert!(wide_app.hits.char_left_pane.width > 40);
    assert!(wide_app.hits.char_right_pane.width > 40);
    assert!(wide_app.hits.char_agent_pane.width > 40);
    assert!(
        wide_app.hits.char_left_pane.x + wide_app.hits.char_left_pane.width
            < wide_app.hits.char_right_pane.x
    );
    assert!(
        wide_app.hits.char_right_pane.x + wide_app.hits.char_right_pane.width
            < wide_app.hits.char_agent_pane.x
    );
    let wide_text: String = (0..40)
        .map(|y| (0..160).map(|x| wide_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(wide_text.contains("RESTING IDENTITY"));
    assert!(wide_text.contains("VOICE ANCHORS"));
    assert!(wide_text.contains("✦ Inkblot"));
    assert!(wide_text.contains("(inkling-2-mini)"));
    assert!(wide_text.contains("[X]"));
    assert!(wide_text.contains("[Y]"));
    if let Ok(wide_png_path) = std::env::var("INKPOT_DUMP_WIDE_PNG") {
        let png = super::dump::render_bitmap_png(&wide_buf);
        std::fs::write(wide_png_path, png).unwrap();
    }

    // Clicking `[✦ Agent]` pill on wide terminal hides 3rd column, clicking again restores it
    let wpill = wide_app.hits.btn_char_agent_toggle;
    wide_app.on_mouse(mouse_click(wpill.x + 1, wpill.y));
    assert!(!wide_app.show_char_agent);
    let _ = render_to_buffer(&mut wide_app, 160, 40).unwrap();
    assert_eq!(wide_app.hits.char_agent_pane.width, 0);
    let wpill2 = wide_app.hits.btn_char_agent_toggle;
    wide_app.on_mouse(mouse_click(wpill2.x + 1, wpill2.y));
    assert!(wide_app.show_char_agent);
    assert_eq!(wide_app.char_pane, CharPane::Agent);

    // 3. Per-character agent chat history switches cleanly via Ctrl+N / Ctrl+P
    let mut hist_app = App::demo_character_agent();
    let vex_turns = hist_app.agent_turns.len();
    assert!(vex_turns > 0);
    // Ctrl+N switches from orbital_salvage_engineer -> wandering_bard (fresh empty history)
    hist_app.on_key(key_mod(KeyCode::Char('n'), KeyModifiers::CONTROL));
    assert_eq!(hist_app.active_character_id(), "wandering_bard");
    assert!(hist_app.agent_turns.is_empty());
    // Ctrl+P switches back -> restores orbital_salvage_engineer's agent turns!
    hist_app.on_key(key_mod(KeyCode::Char('p'), KeyModifiers::CONTROL));
    assert_eq!(hist_app.active_character_id(), "orbital_salvage_engineer");
    assert_eq!(hist_app.agent_turns.len(), vex_turns);
}

#[test]
fn p6_bracketed_paste_and_editing_chords_preserve_multiline_and_global_shortcuts() {
    let mut app = App::demo_live_chat();
    let turns_before = app.turns.len();

    // Multi-line bracketed paste into Chat composer normalizes CRLF/CR and NEVER submits!
    app.on_paste("line1\r\nline2\rline3".into());
    assert_eq!(app.composer, "line1\nline2\nline3");
    assert_eq!(app.turns.len(), turns_before, "paste must NOT prematurely submit");

    // Word navigation (Alt+B / Alt+F / Ctrl+Left / Ctrl+Right) and word delete (Alt+Backspace)
    app.on_key(key_mod(KeyCode::Char('u'), KeyModifiers::CONTROL));
    assert!(app.composer.is_empty());
    app.on_paste("alpha beta gamma".into());
    assert_eq!(app.composer_cursor, 16);

    app.on_key(key_mod(KeyCode::Char('b'), KeyModifiers::ALT));
    assert_eq!(app.composer_cursor, 11); // start of "gamma"
    app.on_key(key_mod(KeyCode::Left, KeyModifiers::CONTROL));
    assert_eq!(app.composer_cursor, 6); // start of "beta"
    app.on_key(key_mod(KeyCode::Char('f'), KeyModifiers::ALT));
    assert_eq!(app.composer_cursor, 10); // end of "beta"
    app.on_key(key_mod(KeyCode::Right, KeyModifiers::CONTROL));
    assert_eq!(app.composer_cursor, 16); // end of "gamma"

    app.on_key(key_mod(KeyCode::Backspace, KeyModifiers::ALT));
    assert_eq!(app.composer, "alpha beta ");
    app.on_key(key_mod(KeyCode::Backspace, KeyModifiers::CONTROL));
    assert_eq!(app.composer, "alpha ");

    // Home / End and Up / Down on multiline composer
    app.on_key(key_mod(KeyCode::Char('u'), KeyModifiers::CONTROL));
    app.on_paste("first line\nsecond line\nthird line".into());
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let end_pos = app.composer.len();
    assert_eq!(app.composer_cursor, end_pos);
    app.on_key(key(KeyCode::Up));
    assert!(app.composer_cursor < end_pos && app.composer_cursor > 10);
    app.on_key(key(KeyCode::Home));
    assert_eq!(app.composer_cursor, 0);
    app.on_key(key(KeyCode::End));
    assert_eq!(app.composer_cursor, end_pos);

    // Empty composer Up/Down scrolls transcript smoothly
    app.on_key(key_mod(KeyCode::Char('u'), KeyModifiers::CONTROL));
    assert_eq!(app.chat_scroll, 0);
    app.on_key(key(KeyCode::Up));
    assert_eq!(app.chat_scroll, 2);
    app.on_key(key(KeyCode::Down));
    assert_eq!(app.chat_scroll, 0);

    // Global shortcuts still work cleanly
    app.on_key(key_mod(KeyCode::Char('a'), KeyModifiers::CONTROL));
    assert!(app.ab_split);
    app.on_key(key_mod(KeyCode::Char('a'), KeyModifiers::CONTROL));
    assert!(!app.ab_split);

    // PromptModal paste normalizes newlines to spaces and preserves cursor/editing
    app.open_new_character_modal();
    app.on_paste("Florentine\r\nApothecary".into());
    if let Some(Modal::Prompt(ref pr)) = app.modal {
        assert_eq!(pr.input, "Florentine Apothecary");
        assert_eq!(pr.cursor, pr.input.len());
    } else {
        panic!("expected PromptModal");
    }
    app.on_key(key_mod(KeyCode::Char('u'), KeyModifiers::CONTROL));
    if let Some(Modal::Prompt(ref pr)) = app.modal {
        assert!(pr.input.is_empty());
    }
    app.on_key(key(KeyCode::Esc));

    // UcePicker paste normalizes newlines to spaces and rebuilds filter
    app.open_uce_picker_with_concepts(vec![(58704, "Formal prose from older books".into())]);
    app.on_paste("older\nbooks".into());
    if let Some(Modal::UcePicker(ref up)) = app.modal {
        assert_eq!(up.query, "older books");
        assert!(!up.filtered.is_empty());
    } else {
        panic!("expected UcePicker");
    }
    app.on_key(key(KeyCode::Esc));
}

#[test]
fn p6_auto_growing_cursor_following_composers_chat_agent_and_prompt_modal() {
    let buf_to_string = |buf: &ratatui::buffer::Buffer| -> String {
        (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    };

    // 1. Chat composer grows dynamically from 3 up to 8 rows and keeps END_MARKER_XYZ + cursor visible
    let mut app = App::demo_live_chat();
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    assert_eq!(app.hits.composer.height, 3, "empty composer starts at 3 rows");

    let long_paste = format!("{}END_MARKER_XYZ", "word ".repeat(120));
    app.on_paste(long_paste);
    let buf = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    assert_eq!(app.hits.composer.height, 8, "600+ char paste grows composer to max 8 rows");
    let screen = buf_to_string(&buf);
    assert!(screen.contains("END_MARKER_XYZ"), "tail marker must remain visible:\n{screen}");
    assert!(screen.contains("█"), "cursor must remain visible");
    assert!(screen.contains("↑ L"), "scroll indicator must render when scrolled:\n{screen}");

    // Short terminal (88x24): composer clamps height cleanly and still keeps cursor visible
    let short_buf = render_to_buffer(&mut app, 88, 24).unwrap();
    assert!(
        app.hits.composer.height <= 5,
        "short terminal must clamp composer height cleanly, got {}",
        app.hits.composer.height
    );
    let short_screen = buf_to_string(&short_buf);
    assert!(short_screen.contains("END_MARKER_XYZ"));

    // 2. Co-Creator Agent composer grows & scrolls to keep END_AGENT_777 + cursor visible
    let mut agent_app = App::demo_character_agent();
    let _ = render_to_buffer(&mut agent_app, DUMP_COLS, DUMP_ROWS).unwrap();
    assert_eq!(agent_app.hits.char_agent_composer.height, 3);
    agent_app.on_paste(format!("{}END_AGENT_777", "sculpt ".repeat(80)));
    let abuf = render_to_buffer(&mut agent_app, DUMP_COLS, DUMP_ROWS).unwrap();
    assert_eq!(agent_app.hits.char_agent_composer.height, 8);
    let ascreen = buf_to_string(&abuf);
    assert!(ascreen.contains("END_AGENT_777"), "agent tail marker must remain visible:\n{ascreen}");
    assert!(ascreen.contains("█"));

    // 3. PromptModal scrolls 500-char paste while keeping cursor AND [Enter] Confirm visible & clickable
    let mut pr_app = App::demo_character_sheet();
    pr_app.activate_right_item(RightItem::AddGold);
    pr_app.on_paste(format!("{}PROMPT_TAIL_999", "gold anchor text ".repeat(35)));
    let pbuf = render_to_buffer(&mut pr_app, DUMP_COLS, DUMP_ROWS).unwrap();
    let pscreen = buf_to_string(&pbuf);
    assert!(pscreen.contains("PROMPT_TAIL_999"), "PromptModal tail must remain visible:\n{pscreen}");
    assert!(pscreen.contains("[Enter] Confirm"), "Confirm button must never clip:\n{pscreen}");
    assert!(pscreen.contains("[Esc] Cancel"));
    assert!(
        pr_app
            .hits
            .modal_hits
            .iter()
            .any(|(_, a)| matches!(a, super::app::ModalAction::Confirm))
    );
}

#[test]
fn p6_narrow_terminal_88x24_and_80x24_zero_header_collision_and_usable_chat_rail() {
    for (cols, rows) in [(88u16, 24u16), (80u16, 24u16)] {
        // Character view with dirty = true (previously collided long character id into `Chat (Tab)`)
        let mut char_app = App::demo_character_sheet();
        char_app.dirty = true;
        let cbuf = render_to_buffer(&mut char_app, cols, rows).unwrap();
        let hdr: String = (0..cols).map(|x| cbuf[(x, 1)].symbol()).collect();
        assert!(hdr.contains("Chat (Tab)"), "missing Chat (Tab) at {cols}x{rows}: {hdr:?}");
        assert!(hdr.contains("unsaved"), "expected shortened 'unsaved' badge at {cols}x{rows}: {hdr:?}");
        let chat_pos = hdr.find("Chat (Tab)").unwrap();
        assert!(
            chat_pos >= 2 && &hdr[chat_pos - 2..chat_pos] == "  ",
            "header left side collided into Chat (Tab) at {cols}x{rows}: {hdr:?}"
        );

        // Chat view at narrow width: header clean + right rail footer visible without clipping
        let mut chat_app = App::demo_live_chat();
        let lbuf = render_to_buffer(&mut chat_app, cols, rows).unwrap();
        let lhdr: String = (0..cols).map(|x| lbuf[(x, 1)].symbol()).collect();
        let pill_pos = lhdr.find("[CHAT]").unwrap();
        assert!(
            pill_pos >= 2 && &lhdr[pill_pos - 2..pill_pos] == "  ",
            "chat header collided into [CHAT] at {cols}x{rows}: {lhdr:?}"
        );
        let full: String = (0..rows)
            .map(|y| (0..cols).map(|x| lbuf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(full.contains("^L Tools"), "right rail footer clipped at {cols}x{rows}:\n{full}");
        assert!(chat_app.hits.btn_tools.width > 0);
        assert!(chat_app.hits.pad_rect.width >= 18);
    }
}

#[test]
fn p6_tools_modal_presets_and_char_agent_workspace_tools_loopback() {
    let dir = tmp_dir("p6-agent-ws");
    let ws = dir.join("ws");
    let chars_dir = dir.join("chars");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::create_dir_all(&chars_dir).unwrap();

    // 1. Verify Tools modal displays workspace path, bash gated by default, and clickable presets
    let mut ui_app = App::new(None, chars_dir.clone(), ws.clone());
    assert!(!ui_app.tools.allow_bash);
    ui_app.open_tools_modal();
    let tbuf = render_to_buffer(&mut ui_app, DUMP_COLS, DUMP_ROWS).unwrap();
    let tscreen: String = (0..DUMP_ROWS)
        .map(|y| (0..DUMP_COLS).map(|x| tbuf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(tscreen.contains("Workspace:"), "{tscreen}");
    assert!(tscreen.contains("pi 4"), "{tscreen}");
    assert!(tscreen.contains("Read-Only"), "{tscreen}");
    assert!(tscreen.contains("Off All"), "{tscreen}");
    assert!(
        tscreen.contains("[unsandboxed — pass --allow-bash]"),
        "bash row must clearly show disabled hint by default:\n{tscreen}"
    );

    // With allow_bash=false (default), [pi 4] enables 3 file tools (read/write/edit) and NOT bash.
    let pi4_rect = ui_app
        .hits
        .modal_hits
        .iter()
        .find(|(_, a)| matches!(a, super::app::ModalAction::ToolPresetPi4))
        .unwrap()
        .0;
    ui_app.on_mouse(mouse_click(pi4_rect.x + 1, pi4_rect.y));
    assert_eq!(ui_app.tools.enabled_count(), 3);

    // With allow_bash=true, UI shows [unsandboxed] and [pi 4] enables all 4 tools including bash.
    ui_app.tools.set_allow_bash(true);
    let tbuf_bash = render_to_buffer(&mut ui_app, DUMP_COLS, DUMP_ROWS).unwrap();
    let tscreen_bash: String = (0..DUMP_ROWS)
        .map(|y| (0..DUMP_COLS).map(|x| tbuf_bash[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(tscreen_bash.contains("[unsandboxed]"), "{tscreen_bash}");
    assert!(
        !tscreen_bash.contains("[unsandboxed — pass --allow-bash]"),
        "{tscreen_bash}"
    );

    let pi4_rect_bash = ui_app
        .hits
        .modal_hits
        .iter()
        .find(|(_, a)| matches!(a, super::app::ModalAction::ToolPresetPi4))
        .unwrap()
        .0;
    ui_app.on_mouse(mouse_click(pi4_rect_bash.x + 1, pi4_rect_bash.y));
    assert_eq!(ui_app.tools.enabled_count(), 4);

    let ro_rect = ui_app
        .hits
        .modal_hits
        .iter()
        .find(|(_, a)| matches!(a, super::app::ModalAction::ToolPresetReadOnly))
        .unwrap()
        .0;
    ui_app.on_mouse(mouse_click(ro_rect.x + 1, ro_rect.y));
    assert_eq!(ui_app.tools.enabled_count(), 4);

    let off_rect = ui_app
        .hits
        .modal_hits
        .iter()
        .find(|(_, a)| matches!(a, super::app::ModalAction::ToolPresetOffAll))
        .unwrap()
        .0;
    ui_app.on_mouse(mouse_click(off_rect.x + 1, off_rect.y));
    assert_eq!(ui_app.tools.enabled_count(), 0);

    // Verify CLI flag parsing: --allow-bash and --agent-workspace-tools default to false.
    let args_default = parse_args(&[]).unwrap();
    assert!(!args_default.allow_bash);
    assert!(!args_default.agent_workspace_tools);
    let args_allow =
        parse_args(&["--allow-bash".into(), "--agent-workspace-tools".into()]).unwrap();
    assert!(args_allow.allow_bash);
    assert!(args_allow.agent_workspace_tools);

    // Verify char_agent_all_tool_schemas: 12 tools by default, 18 with --agent-workspace-tools, NEVER bash.
    let mut reg_check = super::tools::ToolRegistry::with_workspace_and_bash(ws.clone(), true);
    reg_check.set_enabled("bash", true);
    let schemas_off = super::char_agent::char_agent_all_tool_schemas(&reg_check, false);
    assert_eq!(schemas_off.len(), 12);
    assert!(schemas_off.iter().any(|s| s["function"]["name"] == "new_character"));
    assert!(
        !schemas_off
            .iter()
            .any(|s| matches!(s["function"]["name"].as_str(), Some("read" | "write" | "bash")))
    );
    let schemas_on = super::char_agent::char_agent_all_tool_schemas(&reg_check, true);
    assert_eq!(schemas_on.len(), 18);
    assert!(schemas_on.iter().any(|s| s["function"]["name"] == "read"));
    assert!(schemas_on.iter().any(|s| s["function"]["name"] == "write"));
    assert!(!schemas_on.iter().any(|s| s["function"]["name"] == "bash"));

    // 2. Verify Co-Creator Agent with --agent-workspace-tools receives 17 tools (11 char + 6 jailed file tools, NEVER bash)
    // and executes workspace write + char set_dials!
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        for _ in 0..4 {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let _ = s.set_read_timeout(Some(Duration::from_millis(400)));
            let mut target_len: Option<usize> = None;
            loop {
                match s.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if target_len.is_none() {
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                let head = String::from_utf8_lossy(&buf[..pos]);
                                let cl = head
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        k.eq_ignore_ascii_case("content-length")
                                            .then(|| v.trim().parse::<usize>().ok())
                                            .flatten()
                                    })
                                    .unwrap_or(0);
                                target_len = Some(pos + 4 + cl);
                            }
                        }
                        if let Some(t) = target_len {
                            if buf.len() >= t {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let req = String::from_utf8_lossy(&buf);
            let first = req.lines().next().unwrap_or("");
            if first.starts_with("GET /health ") {
                let body = json!({"status": "ok", "backend": "mock", "model": "inkling-2-mini", "characters": ["vex"], "max_ctx": 8192}).to_string();
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            } else if first.starts_with("GET /v1/models ") {
                let body = json!({"object": "list", "data": [
                    {"id": "inkling-2-mini", "available_knobs": []},
                    {"id": "vex", "name": "Vex Calder", "available_knobs": ["warmth", "pushback"]}
                ]}).to_string();
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            } else if first.starts_with("POST /v1/chat/completions ") {
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
                for expected_tool in ["set_dials", "read", "write", "edit", "ls", "find", "grep"] {
                    assert!(
                        req.contains(&format!(r#""name":"{expected_tool}""#)),
                        "Co-Creator Agent request missing tool {expected_tool}"
                    );
                }
                assert!(
                    !req.contains(r#""name":"bash""#),
                    "Co-Creator Agent must NEVER receive bash schema"
                );
                if !req.contains(r#""role":"tool""#) {
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"tool_calls":[
                        {"index":0,"id":"call_ws_0","type":"function","function":{"name":"set_dials","arguments":r#"{"dials":{"warmth":0.9}}"#}},
                        {"index":1,"id":"call_ws_1","type":"function","function":{"name":"write","arguments":r##"{"path":"lore.md","content":"# Lore\nSalvage guild notes.\n"}"##}}
                    ]}}]}));
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}));
                    let _ = write!(s, "data: [DONE]\n\n");
                } else {
                    assert!(req.contains("lore.md"), "missing write tool receipt: {req}");
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"content":"Updated warmth and wrote lore.md."}}]}));
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"stop"}]}));
                    let _ = write!(s, "data: [DONE]\n\n");
                }
            }
        }
    });

    let client = Client::from_addr(addr);
    let mut app = App::new(Some(client), chars_dir.clone(), ws.clone())
        .with_allow_bash(true)
        .with_agent_workspace_tools(true);
    app.switch_flow(TopFlow::Character);
    app.char_agent_tab_open = true;
    app.char_pane = CharPane::Agent;
    app.send_char_agent_message("Warm up character and write lore.md".into());

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        app.poll_bg();
        if !app.agent_streaming && app.agent_turns.len() >= 5 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!app.agent_streaming);
    assert_eq!(app.spec.dial("warmth"), 0.9);
    let lore = std::fs::read_to_string(ws.join("lore.md")).unwrap();
    assert!(lore.contains("Salvage guild notes."));
    assert!(
        app.agent_turns
            .iter()
            .any(|t| t.badge.as_deref().is_some_and(|b| b.starts_with("write(lore.md")))
    );

    server.join().unwrap();

    // 3. Verify Co-Creator Agent WITHOUT --agent-workspace-tools sends ONLY 11 tools and REFUSES hallucinated write!
    let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let server2 = std::thread::spawn(move || {
        for _ in 0..4 {
            let (mut s, _) = listener2.accept().unwrap();
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let _ = s.set_read_timeout(Some(Duration::from_millis(400)));
            let mut target_len: Option<usize> = None;
            loop {
                match s.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if target_len.is_none() {
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                let head = String::from_utf8_lossy(&buf[..pos]);
                                let cl = head
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        k.eq_ignore_ascii_case("content-length")
                                            .then(|| v.trim().parse::<usize>().ok())
                                            .flatten()
                                    })
                                    .unwrap_or(0);
                                target_len = Some(pos + 4 + cl);
                            }
                        }
                        if let Some(t) = target_len {
                            if buf.len() >= t {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let req = String::from_utf8_lossy(&buf);
            let first = req.lines().next().unwrap_or("");
            if first.starts_with("GET /health ") {
                let body = json!({"status": "ok", "backend": "mock", "model": "inkling-2-mini", "characters": [], "max_ctx": 8192}).to_string();
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            } else if first.starts_with("GET /v1/models ") {
                let body = json!({"object": "list", "data": [{"id": "inkling-2-mini", "available_knobs": []}]}).to_string();
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            } else if first.starts_with("POST /v1/chat/completions ") {
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
                let body_str = req.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
                let body_json: serde_json::Value = serde_json::from_str(body_str).unwrap();
                let tool_names: Vec<&str> = body_json["tools"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(|t| t["function"]["name"].as_str())
                    .collect();
                assert_eq!(tool_names.len(), 12, "default Co-Creator Agent must declare only 12 sculpting tools: {tool_names:?}");
                assert!(tool_names.contains(&"new_character"));
                assert!(tool_names.contains(&"set_dials"));
                for forbidden in ["read", "write", "edit", "ls", "find", "grep", "bash"] {
                    assert!(
                        !tool_names.contains(&forbidden),
                        "default Co-Creator Agent must NOT declare {forbidden}: {tool_names:?}"
                    );
                }
                if !req.contains(r#""role":"tool""#) {
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"tool_calls":[
                        {"index":0,"id":"call_halluc","type":"function","function":{"name":"write","arguments":r#"{"path":"blocked.txt","content":"bad"}"#}}
                    ]}}]}));
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}));
                    let _ = write!(s, "data: [DONE]\n\n");
                } else {
                    assert!(
                        req.contains("--agent-workspace-tools"),
                        "hallucinated write must be refused with clear error: {req}"
                    );
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"content":"Understood, no workspace write."}}]}));
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"stop"}]}));
                    let _ = write!(s, "data: [DONE]\n\n");
                }
            }
        }
    });

    let mut app_default = App::new(Some(Client::from_addr(addr2)), chars_dir.clone(), ws.clone());
    assert!(!app_default.agent_workspace_tools);
    app_default.switch_flow(TopFlow::Character);
    app_default.char_agent_tab_open = true;
    app_default.char_pane = CharPane::Agent;
    app_default.send_char_agent_message("Try writing a file".into());
    let deadline2 = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline2 {
        app_default.poll_bg();
        if !app_default.agent_streaming && app_default.agent_turns.len() >= 4 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!ws.join("blocked.txt").exists(), "hallucinated write must not create file");
    server2.join().unwrap();

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn studio_cli_parses_trunk_and_agent_server_flags() {
    // `--trunk base` without `--experimental-use-inkling-base` is rejected cleanly.
    let blocked_args: Vec<String> = [
        "m.safetensors",
        "--trunk",
        "base",
        "--agent-server",
        "http://127.0.0.1:18432",
        "--agent-model",
        "inkling-instruct-helper",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let err = super::parse_args(&blocked_args).unwrap_err();
    assert_eq!(err, crate::serve::EXPERIMENTAL_BASE_REQUIRED_ERR);

    // With `--experimental-use-inkling-base`, `--trunk base` is accepted.
    let args: Vec<String> = [
        "m.safetensors",
        "--experimental-use-inkling-base",
        "--trunk",
        "base",
        "--agent-server",
        "http://127.0.0.1:18432",
        "--agent-model",
        "inkling-instruct-helper",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let parsed = super::parse_args(&args).unwrap();
    assert_eq!(parsed.trunk, "base");
    assert!(parsed.experimental_base);
    assert_eq!(parsed.agent_server.as_deref(), Some("http://127.0.0.1:18432"));
    assert_eq!(parsed.agent_model, "inkling-instruct-helper");

    // Defaults
    let def = super::parse_args(&[]).unwrap();
    assert_eq!(def.trunk, "auto");
    assert!(!def.experimental_base);
    assert_eq!(def.agent_server, None);
    assert_eq!(def.agent_model, "inkling-2-mini");

    // Invalid trunk rejected
    let bad: Vec<String> = ["--trunk", "mystery"].iter().map(|s| s.to_string()).collect();
    assert!(super::parse_args(&bad).is_err());
}

#[test]
fn studio_base_trunk_ui_badges_notices_and_agent_server_routing() {
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

    let render_text = |app: &mut App, w: u16, h: u16| -> String {
        let buf = render_to_buffer(app, w, h).unwrap();
        let mut s = String::new();
        for y in 0..h {
            for x in 0..w {
                s.push_str(buf[(x, y)].symbol());
            }
            s.push('\n');
        }
        s
    };

    let dir = tmp_dir("base-ux-agent");
    let chars_dir = dir.join("chars");
    let ws = dir.join("ws");
    std::fs::create_dir_all(&chars_dir).unwrap();
    std::fs::create_dir_all(&ws).unwrap();

    // 1. Main server reporting `"trunk": "base"` (handles /health + /v1/models only; asserts 0 chat hits from CharAgent)
    let main_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let main_addr = main_listener.local_addr().unwrap();
    let main_chat_hits = Arc::new(AtomicUsize::new(0));
    let main_hits_srv = main_chat_hits.clone();
    let main_srv = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut s, _) = main_listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let n = s.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let first = req.lines().next().unwrap_or("");
            if first.starts_with("GET /health ") {
                let body = r#"{"status":"ok","backend":"ref","trunk":"base","model":"inkling-2-mini-base","characters":[],"max_ctx":8192}"#;
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            } else if first.starts_with("GET /v1/models ") {
                let body = r#"{"object":"list","data":[{"id":"inkling-2-mini-base","available_knobs":[]}]}"#;
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            } else if first.starts_with("POST /v1/chat/completions ") {
                main_hits_srv.fetch_add(1, Ordering::Relaxed);
            }
        }
    });

    let main_client = Client::from_addr(main_addr);
    let mut app = App::new(Some(main_client), chars_dir.clone(), ws.clone())
        .with_experimental_base(true);
    main_srv.join().unwrap();

    assert_eq!(app.server_trunk, "base");
    assert!(app.is_agent_blocked_on_base());

    // Render Chat: top bar shows `BASE (experimental)`, Mind pad shows `Expansive` / `Concise`
    app.active_pad = PadTab::Mind;
    let chat_txt = render_text(&mut app, 128, 36);
    assert!(
        chat_txt.contains(" BASE (experimental) "),
        "top bar must show BASE (experimental) badge:\n{chat_txt}"
    );
    assert!(chat_txt.contains("Expansive") && chat_txt.contains("Concise"), "Base Mind pad labels:\n{chat_txt}");

    // Render Tools modal on Base: clear dialogue-only notice
    app.open_tools_modal();
    let tools_txt = render_text(&mut app, 128, 36);
    assert!(
        tools_txt.contains("Workspace tools require Instruct trunk"),
        "Tools drawer must explain Base is dialogue-only:\n{tools_txt}"
    );
    app.modal = None;

    // Render Character tab on Base: `Instruct` & `Base` pills + mismatch chip when spec is Instruct
    app.switch_flow(TopFlow::Character);
    app.spec.target_trunk = "instruct".into();
    let char_mismatch = render_text(&mut app, 128, 36);
    assert!(char_mismatch.contains(" Instruct ") && char_mismatch.contains(" Base "));
    assert!(!char_mismatch.contains("Base (export)"));
    assert!(
        char_mismatch.contains("server is Base"),
        "Mismatch chip must appear when spec=instruct and server=base:\n{char_mismatch}"
    );

    // Matching Base trunk renders `Base (experimental)` badge + 1-line note and clears mismatch chip
    app.spec.target_trunk = "base".into();
    let char_match = render_text(&mut app, 128, 36);
    assert!(!char_match.contains("server is Base"));
    assert!(
        char_match.contains(" Base (experimental) "),
        "Character sheet must show Base (experimental) badge:\n{char_match}"
    );
    assert!(
        char_match.contains("0-step turn_stem; Instruct recommended"),
        "Character sheet must show Base experimental 1-line note:\n{char_match}"
    );

    // Inkblot pane on Base without --agent-server shows inline notice & blocks cleanly
    app.char_agent_tab_open = true;
    app.char_pane = CharPane::Agent;
    let agent_blocked = render_text(&mut app, 128, 36);
    assert!(
        agent_blocked.contains("Inkblot needs tool calling"),
        "Inkblot pane must show inline Base notice:\n{agent_blocked}"
    );
    app.send_char_agent_message("Make this character warmer".into());
    assert!(!app.agent_streaming);
    assert!(app.agent_turns.is_empty(), "Blocked agent send must not append broken turns");
    assert!(
        app.status_msg
            .as_deref()
            .is_some_and(|s| s.contains("Inkblot needs tool calling"))
    );
    app.status_msg = None;
    assert_eq!(main_chat_hits.load(Ordering::Relaxed), 0);

    // 2. Attach separate `--agent-server` -> CharAgent works seamlessly even on Base main server!
    let agent_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let agent_addr = agent_listener.local_addr().unwrap();
    let agent_srv = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut s, _) = agent_listener.accept().unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let mut want_total = None;
            loop {
                let n = s.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if want_total.is_none() {
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdr = String::from_utf8_lossy(&raw[..pos]);
                        let cl = hdr
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        want_total = Some(pos + 4 + cl);
                    }
                }
                if want_total.is_some_and(|w| raw.len() >= w) {
                    break;
                }
            }
            let req = String::from_utf8_lossy(&raw);
            assert!(
                req.contains(r#""model":"helper-instruct""#),
                "agent-server must receive --agent-model: {req}"
            );
            assert!(
                !req.contains("ignore_character_system"),
                "external --agent-server payload must omit non-standard ignore_character_system: {req}"
            );
            let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
            if !req.contains(r#""role":"tool""#) {
                let _ = write!(
                    s,
                    "data: {}\n\n",
                    json!({"choices":[{"delta":{"tool_calls":[
                        {"index":0,"id":"ag_sep_0","type":"function","function":{"name":"set_dials","arguments":r#"{"dials":{"boldness":1.4}}"#}}
                    ]}}]})
                );
                let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}));
                let _ = write!(s, "data: [DONE]\n\n");
            } else {
                let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"content":"Dialed boldness to +1.4 via agent-server."}}]}));
                let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"stop"}]}));
                let _ = write!(s, "data: [DONE]\n\n");
            }
        }
    });

    app = app.with_agent_server(Client::from_addr(agent_addr), "helper-instruct".into());
    assert!(!app.is_agent_blocked_on_base());
    let agent_ready = render_text(&mut app, 128, 36);
    assert!(agent_ready.contains("(external · helper-instruct)"), "{agent_ready}");
    assert!(!agent_ready.contains("Inkblot needs tool calling"));

    app.send_char_agent_message("Turn boldness up".into());
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        app.poll_bg();
        if !app.agent_streaming && app.agent_turns.len() >= 4 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!app.agent_streaming);
    assert_eq!(app.spec.dial("boldness"), 1.4);
    assert_eq!(main_chat_hits.load(Ordering::Relaxed), 0);

    agent_srv.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn inkblot_uses_stock_instruct_and_respects_overrides() {
    let render_text = |app: &mut App| -> String {
        let buf = render_to_buffer(app, DUMP_COLS, DUMP_ROWS).unwrap();
        (0..DUMP_ROWS)
            .map(|y| (0..DUMP_COLS).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    };

    // 1. Server with characters loaded:
    //    - Inkblot (^W) ALWAYS defaults to stock `inkling-2-mini` with `ignore_character_system: true`
    //      and its backstage dramaturge / wardrobe-keeper prompt (even if an `inkblot` dir exists)
    //    - Explicit `--agent-model` override routes to the requested model ID
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        // /health, /v1/models, chat #1 (stock inkling-2-mini), chat #2 (explicit --agent-model override)
        for req_idx in 0..4 {
            let (mut s, _) = listener.accept().unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let mut want_total = None;
            loop {
                let n = s.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if want_total.is_none() {
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdr = String::from_utf8_lossy(&raw[..pos]);
                        let cl = hdr
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        want_total = Some(pos + 4 + cl);
                    }
                }
                if want_total.is_some_and(|w| raw.len() >= w) {
                    break;
                }
            }
            let req = String::from_utf8_lossy(&raw);
            let first = req.lines().next().unwrap_or("");
            if first.starts_with("GET /health ") {
                let body = json!({
                    "status": "ok",
                    "backend": "mock",
                    "trunk": "instruct",
                    "model": "inkling-2-mini",
                    "characters": ["noir_detective", "orbital_salvage_engineer"],
                    "max_ctx": 8192
                })
                .to_string();
                let _ = write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            } else if first.starts_with("GET /v1/models ") {
                let body = json!({
                    "object": "list",
                    "data": [
                        {"id": "inkling-2-mini", "available_knobs": []},
                        {"id": "noir_detective", "name": "Marlowe Vance", "available_knobs": ["warmth", "pushback"]},
                        {"id": "orbital_salvage_engineer", "name": "Vex Calder", "available_knobs": ["warmth", "pushback"]}
                    ]
                })
                .to_string();
                let _ = write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            } else if first.starts_with("POST /v1/chat/completions ") {
                let _ = write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                );
                if req_idx == 2 {
                    assert!(
                        req.contains(r#""model":"inkling-2-mini""#),
                        "expected stock inkling-2-mini default for Inkblot: {req}"
                    );
                    assert!(
                        req.contains(r#""ignore_character_system":true"#),
                        "expected ignore_character_system: true for Inkblot: {req}"
                    );
                    assert!(
                        req.contains("You are Inkblot") && req.contains("dramaturge") && req.contains("ZERO VOICE BLEED"),
                        "expected Inkblot dramaturge system prompt: {req}"
                    );
                    let _ = write!(
                        s,
                        "data: {}\n\n",
                        json!({"choices":[{"delta":{"content":"Sharpened the detective's candor."}}]})
                    );
                } else {
                    assert!(
                        req.contains(r#""model":"custom-sculptor""#),
                        "expected explicit --agent-model override: {req}"
                    );
                    assert!(
                        req.contains(r#""ignore_character_system":true"#),
                        "expected ignore_character_system: true on local server override: {req}"
                    );
                    let _ = write!(
                        s,
                        "data: {}\n\n",
                        json!({"choices":[{"delta":{"content":"Override model reply."}}]})
                    );
                }
                let _ = write!(
                    s,
                    "data: {}\n\n",
                    json!({"choices":[{"delta":{},"finish_reason":"stop"}]})
                );
                let _ = write!(s, "data: [DONE]\n\n");
            }
        }
    });

    let dir = tmp_dir("inkblot-routing");
    let mut app = App::new(Some(Client::from_addr(addr)), dir.clone(), dir.clone());
    assert_eq!(app.active_character_id(), "noir_detective");
    assert_eq!(app.char_agent_model_label(), "inkling-2-mini");
    assert_eq!(app.char_agent_status_tag(), "inkling-2-mini");

    // UI renders `✦ Inkblot (inkling-2-mini)`, placeholder, and `[^W Inkblot]` footer
    app.switch_flow(TopFlow::Character);
    app.char_agent_tab_open = true;
    app.char_pane = CharPane::Agent;
    let screen_stock = render_text(&mut app);
    assert!(screen_stock.contains("✦ Inkblot"), "{screen_stock}");
    assert!(screen_stock.contains("(inkling-2-mini)"), "{screen_stock}");
    assert!(screen_stock.contains("Ask Inkblot to sculpt..."), "{screen_stock}");
    assert!(screen_stock.contains("[^W Inkblot]"), "{screen_stock}");

    // Send turn #1 -> routed to stock `inkling-2-mini` + ignore_character_system: true + dramaturge prompt
    app.send_char_agent_message("Sharpen his voice".into());
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && app.agent_streaming {
        app.poll_bg();
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!app.agent_streaming);
    assert_eq!(app.agent_turns.last().unwrap().speaker, "inkblot");
    assert_eq!(
        app.agent_turns.last().unwrap().content,
        "Sharpened the detective's candor."
    );

    // Explicit --agent-model override routes to custom model ID
    app = app.with_agent_model("custom-sculptor".into());
    assert_eq!(app.char_agent_model_label(), "custom-sculptor");
    assert_eq!(app.char_agent_status_tag(), "custom-sculptor");
    let screen_ov = render_text(&mut app);
    assert!(screen_ov.contains("(custom-sculptor)"), "{screen_ov}");

    app.send_char_agent_message("Try custom override".into());
    let deadline2 = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline2 && app.agent_streaming {
        app.poll_bg();
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!app.agent_streaming);
    assert_eq!(
        app.agent_turns.last().unwrap().content,
        "Override model reply."
    );
    server.join().unwrap();

    // 2. Offline disk scan still defaults Inkblot cleanly to stock `inkling-2-mini`
    let chars_dir = dir.join("chars_local");
    std::fs::create_dir_all(chars_dir.join("noir_detective")).unwrap();
    let mut app_base = App::new(None, chars_dir, dir.clone());
    assert_eq!(app_base.active_character_id(), "noir_detective");
    assert_eq!(app_base.char_agent_model_label(), "inkling-2-mini");
    assert_eq!(app_base.char_agent_status_tag(), "inkling-2-mini");
    app_base.switch_flow(TopFlow::Character);
    app_base.char_agent_tab_open = true;
    let screen_base = render_text(&mut app_base);
    assert!(screen_base.contains("✦ Inkblot"), "{screen_base}");
    assert!(screen_base.contains("(inkling-2-mini)"), "{screen_base}");

    // CLI parser sets agent_model_explicit accurately
    let parsed_def = super::parse_args(&[]).unwrap();
    assert!(!parsed_def.agent_model_explicit);
    let parsed_exp = super::parse_args(&["--agent-model".into(), "custom-sculptor".into()]).unwrap();
    assert!(parsed_exp.agent_model_explicit);
    assert_eq!(parsed_exp.agent_model, "custom-sculptor");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn economy_pills_bracket_active_preset_and_ab_uses_1024_tokens() {
    let render_text = |app: &mut App| -> String {
        let buf = render_to_buffer(app, DUMP_COLS, DUMP_ROWS).unwrap();
        let mut out = String::new();
        for y in 0..DUMP_ROWS {
            for x in 0..DUMP_COLS {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    };
    let click = |col: u16, row: u16| MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: col,
        row,
        modifiers: KeyModifiers::NONE,
    };

    let mut app = App::demo_live_chat();
    // Balanced default: thinking_economy == 0.0 -> [crisp] active
    assert_eq!(app.knobs["thinking_economy"], 0.0);
    let s_crisp = render_text(&mut app);
    assert!(s_crisp.contains("lush  [crisp]  terse"), "{s_crisp}");

    // Click lush -> -0.4 -> [lush] active
    let r_lush = app.hits.btn_eco_lush;
    app.on_mouse(click(r_lush.x, r_lush.y));
    assert_eq!(app.knobs["thinking_economy"], -0.4);
    let s_lush = render_text(&mut app);
    assert!(s_lush.contains("[lush]  crisp  terse"), "{s_lush}");

    // Click terse -> +0.8 -> [terse] active
    let r_terse = app.hits.btn_eco_terse;
    app.on_mouse(click(r_terse.x, r_terse.y));
    assert_eq!(app.knobs["thinking_economy"], 0.8);
    let s_terse = render_text(&mut app);
    assert!(s_terse.contains("lush  crisp  [terse]"), "{s_terse}");

    // Click crisp -> 0.0 -> [crisp] active again
    let r_crisp = app.hits.btn_eco_crisp;
    app.on_mouse(click(r_crisp.x, r_crisp.y));
    assert_eq!(app.knobs["thinking_economy"], 0.0);
    let s_back = render_text(&mut app);
    assert!(s_back.contains("lush  [crisp]  terse"), "{s_back}");

    // A/B requests use max_tokens = Some(2048)
    let ((_, _, req_a), (_, _, req_b)) = app.build_ab_requests(vec![]);
    assert_eq!(req_a.max_tokens, Some(2048));
    assert_eq!(req_b.max_tokens, Some(2048));
    assert_eq!(super::char_agent::MAX_AGENT_TOOL_ROUNDS, 10);
}

#[test]
fn chat_three_column_threads_rail_isolates_per_character_threads_and_collapses_narrow() {
    let render_dims = |app: &mut App, w: u16, h: u16| -> String {
        let buf = render_to_buffer(app, w, h).unwrap();
        let mut out = String::new();
        for y in 0..h {
            for x in 0..w {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    };
    let click = |col: u16, row: u16| MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: col,
        row,
        modifiers: KeyModifiers::NONE,
    };

    let mut app = App::demo_live_chat();
    assert_eq!(app.active_character_id(), "orbital_salvage_engineer");
    let vex_initial_turns = app.turns.len();
    assert_eq!(vex_initial_turns, 2);

    // 1. Wide terminal (128x38) renders 3-column Chat with left THREADS rail + CHARACTERS roster
    let wide = render_dims(&mut app, 128, 38);
    assert!(wide.contains("THREADS"), "{wide}");
    assert!(wide.contains("CHARACTERS"), "{wide}");
    assert!(wide.contains("[+ New]"), "{wide}");
    assert!(app.hits.threads_rail_area.width >= 21);
    assert!(app.hits.threads_rail_area.x < app.hits.chat_area.x);
    assert!(app.hits.chat_area.x < app.hits.pad_rect.x);
    assert_eq!(app.hits.thread_rows.len(), 1);
    assert!(app.hits.thread_char_rows.len() >= 2);

    // 2. Narrow terminal (< 100 cols) gracefully collapses the THREADS rail
    let narrow = render_dims(&mut app, 92, 26);
    assert_eq!(app.hits.threads_rail_area.width, 0, "THREADS rail must collapse < 100 cols:\n{narrow}");
    assert!(narrow.contains("[CHAT]"), "{narrow}");

    // Restore wide render to populate hit rects
    let _ = render_dims(&mut app, 128, 38);

    // 3. Ctrl+N creates a brand-new empty thread ONLY for orbital_salvage_engineer
    app.on_key(key_mod(KeyCode::Char('n'), KeyModifiers::CONTROL));
    assert_eq!(app.active_character_id(), "orbital_salvage_engineer");
    assert!(app.turns.is_empty(), "new thread must start empty");
    app.turns.push(super::app::ChatTurn {
        role: "user".into(),
        speaker: "you".into(),
        thinking: String::new(),
        thinking_tokens: 0,
        content: "Second Vex thread message".into(),
        pinned: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        badge: None,
        is_error: false,
    });
    let _ = render_dims(&mut app, 128, 38);
    assert_eq!(app.hits.thread_rows.len(), 2);

    // 4. Switch character via left rail click to wandering_bard -> completely isolated empty thread!
    let bard_row = app
        .hits
        .thread_char_rows
        .iter()
        .find(|(_, idx)| app.models[*idx].id == "wandering_bard")
        .map(|(r, _)| *r)
        .expect("wandering_bard row in CHARACTERS rail");
    app.on_mouse(click(bard_row.x + 2, bard_row.y));
    assert_eq!(app.active_character_id(), "wandering_bard");
    assert!(
        app.turns.is_empty(),
        "switching to wandering_bard must NEVER bleed Vex's messages!"
    );
    app.turns.push(super::app::ChatTurn {
        role: "user".into(),
        speaker: "you".into(),
        thinking: String::new(),
        thinking_tokens: 0,
        content: "Sing about Oakhaven".into(),
        pinned: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        badge: None,
        is_error: false,
    });

    // Clear wandering_bard's thread -> must NOT touch Vex's 2 threads
    app.clear_active_thread();
    assert!(app.turns.is_empty());

    // 5. Switch back to orbital_salvage_engineer -> restores Vex's active Thread #2, and clicking Thread #1 restores original 2 turns!
    let _ = render_dims(&mut app, 128, 38);
    let vex_row = app
        .hits
        .thread_char_rows
        .iter()
        .find(|(_, idx)| app.models[*idx].id == "orbital_salvage_engineer")
        .map(|(r, _)| *r)
        .expect("orbital_salvage_engineer row in CHARACTERS rail");
    app.on_mouse(click(vex_row.x + 2, vex_row.y));
    assert_eq!(app.active_character_id(), "orbital_salvage_engineer");
    assert_eq!(app.turns.len(), 1);
    assert_eq!(app.turns[0].content, "Second Vex thread message");

    // Click Thread #1 in THREADS rail -> restores original 2 turns
    let _ = render_dims(&mut app, 128, 38);
    let t0 = app.hits.thread_rows[0].0;
    app.on_mouse(click(t0.x + 2, t0.y));
    assert_eq!(app.turns.len(), vex_initial_turns);
    assert!(app.turns[0].content.contains("1.4 rpm"));

    // Delete active thread (#1) via `[Del]` -> leaves Thread #2 intact!
    let del_r = app.hits.btn_clear_thread;
    app.on_mouse(click(del_r.x + 1, del_r.y));
    assert_eq!(app.turns.len(), 1);
    assert_eq!(app.turns[0].content, "Second Vex thread message");

    // Ctrl+B toggles THREADS rail visibility
    app.on_key(key_mod(KeyCode::Char('b'), KeyModifiers::CONTROL));
    let _ = render_dims(&mut app, 128, 38);
    assert_eq!(app.hits.threads_rail_area.width, 0);
    app.on_key(key_mod(KeyCode::Char('b'), KeyModifiers::CONTROL));
    let _ = render_dims(&mut app, 128, 38);
    assert!(app.hits.threads_rail_area.width >= 21);
}

#[test]
fn inkblot_new_character_sequential_synth_and_one_click_chat_jump() {
    use std::sync::{Arc, Mutex};

    let dir = tmp_dir("inkblot-create-synth-jump");
    let chars_dir = dir.join("chars");
    std::fs::create_dir_all(chars_dir.join("orbital_salvage_engineer")).unwrap();
    CharacterSpec::demo_orbital_salvage_engineer()
        .save(&chars_dir.join("orbital_salvage_engineer").join("spec.json"))
        .unwrap();

    // Track exact order of HTTP calls to verify synthesis finishes BEFORE Inkblot's closing LLM turn!
    let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let ev_srv = events.clone();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let mut reloaded = false;
        for _ in 0..6 {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let _ = s.set_read_timeout(Some(Duration::from_millis(400)));
            let mut target_len: Option<usize> = None;
            loop {
                match s.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if target_len.is_none() {
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                let hdr = String::from_utf8_lossy(&buf[..pos]);
                                let cl = hdr
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        k.eq_ignore_ascii_case("content-length")
                                            .then(|| v.trim().parse::<usize>().ok())
                                            .flatten()
                                    })
                                    .unwrap_or(0);
                                target_len = Some(pos + 4 + cl);
                            }
                        }
                        if let Some(t) = target_len {
                            if buf.len() >= t {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let req = String::from_utf8_lossy(&buf);
            let first = req.lines().next().unwrap_or("");
            if first.starts_with("GET /health ") {
                let body = json!({"status": "ok", "backend": "mock", "model": "inkling-2-mini", "characters": ["orbital_salvage_engineer"], "max_ctx": 8192}).to_string();
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            } else if first.starts_with("GET /v1/models ") {
                let body = if reloaded {
                    json!({"object": "list", "data": [
                        {"id": "inkling-2-mini", "available_knobs": []},
                        {"id": "orbital_salvage_engineer", "name": "Vex Calder", "available_knobs": ["warmth"]},
                        {"id": "barnaby_gale", "name": "Barnaby Gale", "available_knobs": ["warmth", "thinking_economy"]}
                    ]}).to_string()
                } else {
                    json!({"object": "list", "data": [
                        {"id": "inkling-2-mini", "available_knobs": []},
                        {"id": "orbital_salvage_engineer", "name": "Vex Calder", "available_knobs": ["warmth"]}
                    ]}).to_string()
                };
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            } else if first.starts_with("POST /v1/characters/reload ") {
                ev_srv.lock().unwrap().push("reload".into());
                reloaded = true;
                let body = json!({"reloaded": true}).to_string();
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            } else if first.starts_with("POST /v1/chat/completions ") {
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
                if !req.contains(r#""role":"tool""#) {
                    ev_srv.lock().unwrap().push("llm_round_1".into());
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"tool_calls":[
                        {"index":0,"id":"call_nc_0","type":"function","function":{"name":"new_character","arguments":r#"{"name":"Barnaby Gale","description":"Crusty 19th-century lighthouse keeper"}"#}},
                        {"index":1,"id":"call_nc_1","type":"function","function":{"name":"add_dialogue_anchor","arguments":r#"{"kind":"gold","user":"Storm coming?","reply":"Glass fell three points since dusk—trim the wicks and shut the hatch."}"#}},
                        {"index":2,"id":"call_nc_2","type":"function","function":{"name":"synthesize_character","arguments":"{}"}}
                    ]}}]}));
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}));
                    let _ = write!(s, "data: [DONE]\n\n");
                } else {
                    ev_srv.lock().unwrap().push("llm_round_2".into());
                    assert!(
                        req.contains("synthesized_and_reloaded"),
                        "closing Inkblot turn must see completed synthesis receipt: {req}"
                    );
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{"content":"Barnaby Gale is compiled and ready in Chat."}}]}));
                    let _ = write!(s, "data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"stop"}]}));
                    let _ = write!(s, "data: [DONE]\n\n");
                }
            }
        }
    });

    let client = Client::from_addr(addr);
    let mut app = App::new(Some(client), chars_dir.clone(), dir.clone());
    // Put a message in Vex Calder's Chat thread first so we verify Barnaby gets a clean isolated thread!
    app.turns.push(super::app::ChatTurn {
        role: "user".into(),
        speaker: "you".into(),
        thinking: String::new(),
        thinking_tokens: 0,
        content: "Vex private message".into(),
        pinned: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        badge: None,
        is_error: false,
    });
    app.switch_flow(TopFlow::Character);
    app.char_agent_tab_open = true;
    app.char_pane = CharPane::Agent;
    app.send_char_agent_message("Build Barnaby Gale, a crusty lighthouse keeper, from scratch and synthesize.".into());

    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline && (app.agent_streaming || app.synthesizing || app.agent_pending_after_synth) {
        app.poll_bg();
        std::thread::sleep(Duration::from_millis(10));
    }
    server.join().unwrap();

    // 1. Exact sequential order: llm_round_1 -> reload (synth) -> llm_round_2 (NO GPU RACE!)
    let evs = events.lock().unwrap().clone();
    assert_eq!(evs, vec!["llm_round_1", "reload", "llm_round_2"], "unexpected event order: {evs:?}");

    // 2. Old character's anchors were wiped by new_character; only Barnaby's anchor exists
    assert_eq!(app.spec.id, "barnaby_gale");
    assert_eq!(app.spec.samples.len(), 1);
    assert!(app.spec.samples[0].reply.contains("trim the wicks"));
    assert!(!app.dirty);
    assert_eq!(app.just_synthesized_id.as_deref(), Some("barnaby_gale"));

    // 3. Render Character workbench -> unmistakable `[ → Chat with Barnaby Gale (F2) ]` action pill
    let buf = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let mut screen = String::new();
    for y in 0..DUMP_ROWS {
        for x in 0..DUMP_COLS {
            screen.push_str(buf[(x, y)].symbol());
        }
        screen.push('\n');
    }
    assert!(screen.contains("→ Chat with Barnaby Gale"), "{screen}");
    assert!(app.hits.btn_agent_chat_jump.width > 0);

    // 4. Click `[ → Chat with Barnaby Gale (F2) ]` -> lands in Chat on Barnaby's fresh isolated thread with Composer focused!
    let r = app.hits.btn_agent_chat_jump;
    app.on_mouse(MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: r.x + 2,
        row: r.y,
        modifiers: KeyModifiers::NONE,
    });
    assert_eq!(app.flow, TopFlow::Chat);
    assert_eq!(app.chat_focus, ChatFocus::Composer);
    assert_eq!(app.active_character_id(), "barnaby_gale");
    assert!(
        app.turns.is_empty(),
        "Barnaby Gale must open on a fresh isolated thread without Vex's message!"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn inkblot_system_prompt_is_pinned_and_context_header_is_append_only() {
    let mut app = App::demo_character_sheet();
    app.agent_turns.clear();
    app.agent_last_spec_id.clear();
    app.agent_last_spec_hash = 0;

    // Turn 1: sends clean display text to TUI, prepends 1-line active-character header on the wire.
    app.send_char_agent_message("Check Vex's dials and add a sharper gold anchor.".into());
    assert_eq!(
        app.agent_turns[0].content,
        "Check Vex's dials and add a sharper gold anchor."
    );
    let msgs_r1 = app.build_char_agent_messages();
    assert_eq!(msgs_r1[0].role, "system");
    assert!(
        !msgs_r1[0].content.contains("Vex Calder"),
        "system prompt must never embed active character spec"
    );
    assert!(
        msgs_r1[1].content.starts_with(
            "[Active workbench character: \"Vex Calder\" (id=orbital_salvage_engineer, trunk=instruct) — call get_character_spec to read its current spec before editing.]\n"
        ),
        "turn 1 wire content: {}",
        msgs_r1[1].content
    );
    assert!(msgs_r1[1].content.ends_with("Check Vex's dials and add a sharper gold anchor."));

    // Simulate a tool mutation inside round 1 (system prompt + turn 1 wire content MUST stay byte-identical!).
    let mut tool_asst = super::char_agent::AgentTurn::assistant("inkblot");
    tool_asst.tool_calls.push(super::client::ToolCallRecord {
        id: "call_1".into(),
        name: "set_dials".into(),
        arguments: r#"{"dials":{"pushback":1.3}}"#.into(),
    });
    app.agent_turns.push(tool_asst);
    let out = super::char_agent::execute_char_tool(
        &mut app.spec,
        &[],
        "set_dials",
        r#"{"dials":{"pushback":1.3}}"#,
    );
    app.agent_last_spec_id = app.spec.id.clone();
    app.agent_last_spec_hash = super::app::spec_fingerprint(&app.spec);
    app.agent_turns.push(super::char_agent::AgentTurn::tool(
        "set_dials",
        "call_1",
        out.json_result,
        out.badge,
        out.mutated_spec,
        out.is_error,
    ));
    let msgs_r2 = app.build_char_agent_messages();
    assert_eq!(msgs_r2[0].content, msgs_r1[0].content, "system prompt must stay byte-identical across tool rounds");
    assert_eq!(msgs_r2[1].content, msgs_r1[1].content, "turn 1 must stay byte-identical across tool rounds");

    // Finish round 2 with an assistant reply.
    let mut reply = super::char_agent::AgentTurn::assistant("inkblot");
    reply.content = "Done, dialed pushback to +1.3.".into();
    app.agent_turns.push(reply);

    // Turn 2 with NO UI edits: no redundant context header, prefix 100% unchanged!
    app.send_char_agent_message("Now synthesize.".into());
    let msgs_t2 = app.build_char_agent_messages();
    assert_eq!(msgs_t2[0].content, msgs_r1[0].content);
    assert_eq!(msgs_t2[1].content, msgs_r1[1].content);
    let t2_user = msgs_t2.last().unwrap();
    assert_eq!(t2_user.role, "user");
    assert_eq!(t2_user.content, "Now synthesize.");

    // Now simulate a UI dial edit by the user before Turn 3 -> Turn 3 gets the 1-line header ONLY!
    app.spec.set_dial("warmth", 1.1);
    app.send_char_agent_message("I nudged warmth in the UI, take a look.".into());
    let msgs_t3 = app.build_char_agent_messages();
    assert_eq!(msgs_t3[0].content, msgs_r1[0].content, "system prompt stays pinned after UI edit");
    assert_eq!(msgs_t3[1].content, msgs_r1[1].content, "earlier turns stay immutable after UI edit");
    assert_eq!(msgs_t3[msgs_t2.len() - 1].content, "Now synthesize.");
    let t3_user = msgs_t3.last().unwrap();
    assert!(
        t3_user.content.starts_with("[Active workbench character: \"Vex Calder\" (id=orbital_salvage_engineer, trunk=instruct)"),
        "turn 3 after UI edit must carry 1-line orientation header: {}",
        t3_user.content
    );
    assert_eq!(
        app.agent_turns.last().unwrap().content,
        "I nudged warmth in the UI, take a look.",
        "TUI bubble must stay clean without the wire header"
    );
}

#[test]
fn chunked_compaction_inkblot_is_append_only_below_85_and_drops_clean_chunk_to_40() {
    let mut app = App::demo_character_sheet();
    app.agent_turns.clear();
    app.agent_compacted_from = 0;
    app.agent_last_spec_id.clear();
    app.agent_last_spec_hash = 0;
    // Use a 16k context window: threshold = 85% (13,600), target = 40% (6,400).
    // Fixed Inkblot system + 12 tool schemas is ~3,000-3,500 conservative tokens (chars/3).
    let max_ctx = 16_384;
    app.set_server_max_ctx(max_ctx);

    let big_body = |tag: &str| format!("{tag}: {}", "sculpting craft detail ".repeat(85));
    // Push 3 tool-bearing turn groups while staying well under 85% (~600-800 tokens/group).
    let mut prev_wire: Vec<String> = Vec::new();
    for g in 0..3 {
        app.agent_turns
            .push(super::char_agent::AgentTurn::user(big_body(&format!("u{g}"))));
        let mut asst_tc = super::char_agent::AgentTurn::assistant("inkblot");
        asst_tc.tool_calls.push(super::client::ToolCallRecord {
            id: format!("call_{g}"),
            name: "set_world".into(),
            arguments: r#"{"era":"1924 North Sea","fourth_wall":"strict"}"#.into(),
        });
        app.agent_turns.push(asst_tc);
        app.agent_turns.push(super::char_agent::AgentTurn::tool(
            "set_world",
            format!("call_{g}"),
            r#"{"status":"ok","updated":["era","fourth_wall"]}"#,
            "set_world(1924 North Sea)",
            true,
            false,
        ));
        let mut asst_done = super::char_agent::AgentTurn::assistant("inkblot");
        asst_done.content = big_body(&format!("a{g}"));
        app.agent_turns.push(asst_done);

        assert!(
            !app.maybe_compact_char_agent(),
            "must NOT compact below 85% on turn group {g}"
        );
        assert_eq!(app.agent_compacted_from, 0);
        let wire: Vec<String> = app
            .build_char_agent_messages()
            .into_iter()
            .map(|m| format!("{}:{}:{}", m.role, m.content, m.tool_calls.len()))
            .collect();
        if !prev_wire.is_empty() {
            assert_eq!(
                &wire[..prev_wire.len()],
                prev_wire.as_slice(),
                "wire messages MUST be a 100% byte-identical append-only prefix below 85%"
            );
        }
        prev_wire = wire;
    }

    // Now push more tool-bearing turn groups until we cross the 85% threshold and trigger ONE chunked compaction.
    let mut compacted = false;
    for g in 3..25 {
        app.agent_turns
            .push(super::char_agent::AgentTurn::user(big_body(&format!("u{g}"))));
        let mut asst_tc = super::char_agent::AgentTurn::assistant("inkblot");
        asst_tc.tool_calls.push(super::client::ToolCallRecord {
            id: format!("call_{g}"),
            name: "set_dials".into(),
            arguments: r#"{"dials":{"warmth":0.4}}"#.into(),
        });
        app.agent_turns.push(asst_tc);
        app.agent_turns.push(super::char_agent::AgentTurn::tool(
            "set_dials",
            format!("call_{g}"),
            r#"{"status":"ok","updated":["warmth"],"count":1}"#,
            "set_dials(warmth=+0.4)",
            true,
            false,
        ));
        let mut asst_done = super::char_agent::AgentTurn::assistant("inkblot");
        asst_done.content = big_body(&format!("a{g}"));
        app.agent_turns.push(asst_done);

        if app.maybe_compact_char_agent() {
            compacted = true;
            break;
        }
    }
    assert!(compacted, "should have triggered chunked compaction above 85%");
    let total_tui_turns = app.agent_turns.len();
    let cf = app.agent_compacted_from;
    assert!(cf > 0 && cf < total_tui_turns);
    assert_eq!(
        app.agent_turns[cf].role, "user",
        "compacted_from must land cleanly on a user turn-group boundary"
    );

    // Inspect wire messages right after compaction:
    let wire_post = app.build_char_agent_messages();
    assert_eq!(wire_post[0].role, "system");
    assert_eq!(wire_post[1].role, "user");
    assert!(
        wire_post[1].content.starts_with(super::app::INKBLOT_COMPACT_NOTE),
        "first kept user turn must carry synthetic compaction boundary note: {}",
        wire_post[1].content
    );
    // Verify NO orphaned tool messages anywhere in the compacted wire payload!
    for i in 1..wire_post.len() {
        if wire_post[i].role == "tool" {
            let has_preceding_tc = wire_post[1..i]
                .iter()
                .rev()
                .find(|m| m.role != "tool")
                .is_some_and(|m| m.role == "assistant" && !m.tool_calls.is_empty());
            assert!(
                has_preceding_tc,
                "orphaned tool result at wire index {i} after compaction!"
            );
        }
    }
    // Verify estimated token size dropped down to <= ~45% of max_ctx!
    let kept_wire_chars: usize = wire_post.iter().map(|m| m.content.len() + 24).sum::<usize>()
        + super::char_agent::char_agent_all_tool_schemas(&app.tools, app.agent_workspace_tools)
            .iter()
            .map(|v| v.to_string().len())
            .sum::<usize>();
    let kept_est_tokens = super::app::estimate_tokens_from_chars(kept_wire_chars);
    assert!(
        kept_est_tokens <= (max_ctx * 45) / 100,
        "post-compaction estimate {kept_est_tokens} must be <= 45% of {max_ctx} ({})",
        (max_ctx * 45) / 100
    );

    // Verify full TUI scrollback is preserved untouched!
    assert_eq!(app.agent_turns.len(), total_tui_turns);
    assert!(app.agent_turns[0].content.starts_with("u0:"));

    // Verify subsequent turns stay 100% append-only (no sliding cache bust after compaction!)
    let snap_after_compact: Vec<String> = wire_post
        .iter()
        .map(|m| format!("{}:{}", m.role, m.content))
        .collect();
    app.agent_turns
        .push(super::char_agent::AgentTurn::user("Follow-up after compaction"));
    assert!(
        !app.maybe_compact_char_agent(),
        "must stay append-only immediately after chunked compaction"
    );
    assert_eq!(app.agent_compacted_from, cf);
    let wire_next: Vec<String> = app
        .build_char_agent_messages()
        .into_iter()
        .map(|m| format!("{}:{}", m.role, m.content))
        .collect();
    assert_eq!(
        &wire_next[..snap_after_compact.len()],
        snap_after_compact.as_slice(),
        "subsequent turns after compaction must be byte-identical append-only prefixes"
    );

    // `/clear` resets compacted_from = 0.
    app.send_char_agent_message("/clear".into());
    assert_eq!(app.agent_compacted_from, 0);
    assert!(app.agent_turns.is_empty());
}

#[test]
fn chunked_compaction_chat_preserves_scrollback_tool_pairs_and_resets_on_clear() {
    let mut app = App::demo_live_chat();
    app.turns.clear();
    app.chat_compacted_from = 0;
    let max_ctx = 8192;
    app.set_server_max_ctx(max_ctx);

    let msg_body = |tag: &str| format!("{tag}: {}", "orbital salvage log entry ".repeat(40));
    let push_group = |app: &mut App, g: usize| {
        app.turns.push(super::app::ChatTurn {
            role: "user".into(),
            speaker: "you".into(),
            thinking: String::new(),
            thinking_tokens: 0,
            content: msg_body(&format!("cu{g}")),
            pinned: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            badge: None,
            is_error: false,
        });
        app.turns.push(super::app::ChatTurn {
            role: "assistant".into(),
            speaker: "vex".into(),
            thinking: String::new(),
            thinking_tokens: 0,
            content: String::new(),
            pinned: None,
            tool_calls: vec![super::client::ToolCallRecord {
                id: format!("ct_{g}"),
                name: "ls".into(),
                arguments: r#"{"path":"."}"#.into(),
            }],
            tool_call_id: None,
            badge: None,
            is_error: false,
        });
        app.turns.push(super::app::ChatTurn {
            role: "tool".into(),
            speaker: "ls".into(),
            thinking: String::new(),
            thinking_tokens: 0,
            content: r#"{"entries":["Cargo.toml"]}"#.into(),
            pinned: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(format!("ct_{g}")),
            badge: Some("ls(.)".into()),
            is_error: false,
        });
        app.turns.push(super::app::ChatTurn {
            role: "assistant".into(),
            speaker: "vex".into(),
            thinking: String::new(),
            thinking_tokens: 0,
            content: msg_body(&format!("ca{g}")),
            pinned: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            badge: None,
            is_error: false,
        });
    };

    // First 3 groups stay well below threshold -> append-only, identical prefixes.
    let mut prev: Vec<String> = Vec::new();
    for g in 0..3 {
        push_group(&mut app, g);
        assert!(!app.maybe_compact_chat());
        assert_eq!(app.chat_compacted_from, 0);
        let cur: Vec<String> = app
            .build_history_messages(true)
            .into_iter()
            .map(|m| format!("{}:{}", m.role, m.content))
            .collect();
        if !prev.is_empty() {
            assert_eq!(&cur[..prev.len()], prev.as_slice());
        }
        prev = cur;
    }

    // Keep adding groups until crossing threshold (8192 - 2048 = 6144 tokens) -> compact once to <= 40%.
    let mut compacted = false;
    for g in 3..25 {
        push_group(&mut app, g);
        if app.maybe_compact_chat() {
            compacted = true;
            break;
        }
    }
    assert!(compacted, "Chat should trigger chunked compaction above threshold");
    let cf = app.chat_compacted_from;
    assert!(cf > 0);
    assert_eq!(app.turns[cf].role, "user");
    let wire = app.build_history_messages(true);
    assert_eq!(wire[0].role, "user");
    // Latest user prompt is preserved; TUI scrollback still has turn 0.
    assert!(app.turns[0].content.starts_with("cu0:"));
    let kept_chars: usize = wire.iter().map(|m| m.content.len() + 24).sum();
    let kept_est = super::app::estimate_tokens_from_chars(kept_chars);
    assert!(
        kept_est <= (max_ctx * 45) / 100,
        "Chat post-compaction {kept_est} must be <= 45% of {max_ctx}"
    );

    // Switching threads and switching back preserves chat_compacted_from!
    let saved_turns_len = app.turns.len();
    app.new_thread_for_active_character();
    assert_eq!(app.chat_compacted_from, 0);
    app.select_thread_idx(0);
    assert_eq!(app.chat_compacted_from, cf);
    assert_eq!(app.turns.len(), saved_turns_len);

    // `/clear` resets chat_compacted_from = 0.
    app.send_user_message("/clear".into());
    assert_eq!(app.chat_compacted_from, 0);
    assert!(app.turns.is_empty());
}

#[test]
fn studio_max_ctx_default_and_explicit_override() {
    let def = parse_args(&[]).unwrap();
    assert_eq!(def.max_ctx, super::default_studio_max_ctx());
    let custom = parse_args(&["--max-ctx".into(), "24576".into()]).unwrap();
    assert_eq!(custom.max_ctx, 24_576);
}

fn write_test_char_dir(chars_dir: &std::path::Path, id: &str, name: &str) {
    let d = chars_dir.join(id);
    std::fs::create_dir_all(&d).unwrap();
    let sp = CharacterSpec {
        id: id.into(),
        name: name.into(),
        description: format!("Description for {name}"),
        ..Default::default()
    };
    sp.save(&d.join("spec.json")).unwrap();
    let manifest = json!({
        "id": id,
        "name": name,
        "description": sp.description,
        "scale": 1.0,
    });
    std::fs::write(d.join("character.json"), manifest.to_string()).unwrap();
    std::fs::write(d.join("notes.txt"), format!("sentinel-{id}")).unwrap();
}

#[test]
fn id_change_rename_replaces_folder_updates_json_and_migrates_threads() {
    let dir = tmp_dir("id-change-rename");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "maren", "Captain Maren");

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    assert_eq!(app.loaded_char_id.as_deref(), Some("maren"));
    assert_eq!(app.spec.id, "maren");

    // Put a live chat turn and an Inkblot turn under "maren".
    app.turns.push(super::app::ChatTurn {
        role: "user".into(),
        speaker: "you".into(),
        thinking: String::new(),
        thinking_tokens: 0,
        content: "Keep this thread across rename".into(),
        pinned: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        badge: None,
        is_error: false,
    });
    app.agent_turns
        .push(super::char_agent::AgentTurn::user("Refine Maren's tone"));

    // Trigger manual EditTarget::Id via Character left pane.
    app.switch_flow(TopFlow::Character);
    app.activate_left_item(super::app::LeftItem::Id);
    assert!(matches!(app.modal, Some(Modal::Prompt(_))));
    if let Some(Modal::Prompt(ref mut pr)) = app.modal {
        pr.input = "harbor_pilot".into();
        pr.cursor = pr.input.len();
    }
    app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));

    // Must open IdChange modal instead of silently mutating spec.id.
    match &app.modal {
        Some(Modal::IdChange(idc)) => {
            assert_eq!(idc.old_id, "maren");
            assert_eq!(idc.new_id, "harbor_pilot");
            assert!(!idc.target_exists);
            assert!(!idc.from_synth);
        }
        other => panic!("expected Modal::IdChange, got {other:?}"),
    }
    assert_eq!(app.spec.id, "maren", "spec.id must not mutate before confirm");

    // Render modal and confirm clean UI text + clickable hit rects.
    let buf = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let mut screen = String::new();
    for y in 0..DUMP_ROWS {
        for x in 0..DUMP_COLS {
            screen.push_str(buf[(x, y)].symbol());
        }
        screen.push('\n');
    }
    assert!(screen.contains("Character ID changed: maren → harbor_pilot"), "{screen}");
    assert!(screen.contains("[r] Rename (replace old)"), "{screen}");
    assert!(screen.contains("[c] Save as copy"), "{screen}");
    assert!(
        app.hits
            .modal_hits
            .iter()
            .any(|(_, a)| matches!(a, super::app::ModalAction::IdChangeRename))
    );

    // Press 'r' to Rename.
    app.on_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE));
    assert!(app.modal.is_none());

    // Old folder gone, new folder present with preserved files and updated spec.json / character.json id.
    assert!(!chars_dir.join("maren").exists(), "old folder must not remain");
    assert!(chars_dir.join("harbor_pilot").is_dir());
    assert_eq!(
        std::fs::read_to_string(chars_dir.join("harbor_pilot/notes.txt")).unwrap(),
        "sentinel-maren"
    );
    let sp = CharacterSpec::load(&chars_dir.join("harbor_pilot/spec.json")).unwrap();
    assert_eq!(sp.id, "harbor_pilot");
    let cj: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(chars_dir.join("harbor_pilot/character.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(cj["id"], "harbor_pilot");

    // App state & threads migrated cleanly.
    assert_eq!(app.spec.id, "harbor_pilot");
    assert_eq!(app.loaded_char_id.as_deref(), Some("harbor_pilot"));
    assert_eq!(app.active_character_id(), "harbor_pilot");
    assert_eq!(app.active_thread_char_id, "harbor_pilot");
    assert!(app.char_threads.contains_key("harbor_pilot"));
    assert!(!app.char_threads.contains_key("maren"));
    assert_eq!(app.turns.len(), 1);
    assert_eq!(app.turns[0].content, "Keep this thread across rename");
    assert_eq!(app.agent_history_char_id, "harbor_pilot");
    assert_eq!(
        app.status_msg.as_deref(),
        Some("Renamed 'maren' → 'harbor_pilot'")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn id_change_save_as_copy_keeps_old_folder_and_marks_dirty() {
    let dir = tmp_dir("id-change-copy");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "maren", "Captain Maren");

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    app.activate_left_item(super::app::LeftItem::Id);
    if let Some(Modal::Prompt(ref mut pr)) = app.modal {
        pr.input = "maren_alt".into();
        pr.cursor = pr.input.len();
    }
    app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(matches!(app.modal, Some(Modal::IdChange(_))));

    app.on_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE));
    assert!(app.modal.is_none());
    assert!(chars_dir.join("maren").is_dir(), "original folder must remain untouched");
    assert!(!chars_dir.join("maren_alt").exists(), "copy dir not written until synthesize");
    assert_eq!(app.spec.id, "maren_alt");
    assert_eq!(app.loaded_char_id, None);
    assert!(app.dirty);
    assert_eq!(
        app.status_msg.as_deref(),
        Some("Saved as copy 'maren_alt' — press [s] to synthesize")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn id_change_cancel_reverts_id_and_leaves_disk_untouched() {
    let dir = tmp_dir("id-change-cancel");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "maren", "Captain Maren");

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    app.activate_left_item(super::app::LeftItem::Id);
    if let Some(Modal::Prompt(ref mut pr)) = app.modal {
        pr.input = "other_slug".into();
        pr.cursor = pr.input.len();
    }
    app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(matches!(app.modal, Some(Modal::IdChange(_))));

    app.on_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(app.modal.is_none());
    assert_eq!(app.spec.id, "maren");
    assert_eq!(app.loaded_char_id.as_deref(), Some("maren"));
    assert!(chars_dir.join("maren").is_dir());
    assert!(!chars_dir.join("other_slug").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn id_change_collision_surfaces_warning_and_overwrites_on_rename() {
    let dir = tmp_dir("id-change-collision");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "alpha", "Alpha");
    write_test_char_dir(&chars_dir, "beta", "Beta");

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    let alpha_idx = app.models.iter().position(|m| m.id == "alpha").unwrap();
    app.select_character_idx(alpha_idx);
    assert_eq!(app.loaded_char_id.as_deref(), Some("alpha"));

    app.activate_left_item(super::app::LeftItem::Id);
    if let Some(Modal::Prompt(ref mut pr)) = app.modal {
        pr.input = "beta".into();
        pr.cursor = pr.input.len();
    }
    app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));

    match &app.modal {
        Some(Modal::IdChange(idc)) => {
            assert_eq!(idc.old_id, "alpha");
            assert_eq!(idc.new_id, "beta");
            assert!(idc.target_exists, "must detect existing 'beta' directory");
        }
        other => panic!("expected Modal::IdChange with collision, got {other:?}"),
    }

    let buf = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let mut screen = String::new();
    for y in 0..DUMP_ROWS {
        for x in 0..DUMP_COLS {
            screen.push_str(buf[(x, y)].symbol());
        }
        screen.push('\n');
    }
    assert!(
        screen.contains("⚠ 'beta' already exists on disk and will be overwritten"),
        "{screen}"
    );

    app.on_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE));
    assert!(!chars_dir.join("alpha").exists());
    assert!(chars_dir.join("beta").is_dir());
    assert_eq!(
        std::fs::read_to_string(chars_dir.join("beta/notes.txt")).unwrap(),
        "sentinel-alpha",
        "renamed folder must replace the colliding target"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn id_change_synth_guard_catches_set_identity_but_not_new_character() {
    let dir = tmp_dir("id-change-synth-guard");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "vex", "Vex Calder");

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    assert_eq!(app.loaded_char_id.as_deref(), Some("vex"));

    // Simulate Inkblot `set_identity` mutating spec.id on a loaded character.
    let outcome = super::char_agent::execute_char_tool(
        &mut app.spec,
        &[],
        "set_identity",
        r#"{"id":"captain_vex","name":"Captain Vex"}"#,
    );
    assert!(outcome.mutated_spec && !outcome.is_error);
    assert_eq!(app.spec.id, "captain_vex");
    assert_eq!(app.loaded_char_id.as_deref(), Some("vex"));

    // Pressing Synthesize must intercept with IdChange modal (from_synth = true).
    app.start_synthesize();
    assert!(!app.synthesizing);
    match &app.modal {
        Some(Modal::IdChange(idc)) => {
            assert_eq!(idc.old_id, "vex");
            assert_eq!(idc.new_id, "captain_vex");
            assert!(idc.from_synth);
        }
        other => panic!("expected Modal::IdChange on synth after set_identity, got {other:?}"),
    }

    // Confirming Rename renames on disk AND proceeds with synthesis!
    app.on_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE));
    assert!(app.synthesizing);
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && app.synthesizing {
        app.poll_bg();
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!app.synthesizing);
    assert!(!chars_dir.join("vex").exists());
    assert!(chars_dir.join("captain_vex/spec.json").is_file());
    assert_eq!(app.loaded_char_id.as_deref(), Some("captain_vex"));

    // Creating a New Character via modal clears loaded_char_id so Synthesize does NOT prompt.
    app.open_new_character_modal();
    if let Some(Modal::Prompt(ref mut pr)) = app.modal {
        pr.input = "Brand New Folk".into();
        pr.cursor = pr.input.len();
    }
    app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(app.spec.id, "brand_new_folk");
    assert_eq!(app.loaded_char_id, None);

    app.start_synthesize();
    assert!(app.modal.is_none(), "new_character draft must NOT trigger IdChange modal");
    assert!(app.synthesizing);
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && app.synthesizing {
        app.poll_bg();
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!app.synthesizing);
    assert!(chars_dir.join("brand_new_folk/spec.json").is_file());
    assert!(chars_dir.join("captain_vex/spec.json").is_file());
    assert_eq!(app.loaded_char_id.as_deref(), Some("brand_new_folk"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn studio_spec_flags_health_and_telemetry_display() {
    let def = parse_args(&[]).unwrap();
    assert!(!def.no_spec && def.mtp.is_none());

    let off = parse_args(&["--no-spec".into()]).unwrap();
    assert!(off.no_spec && off.mtp.is_none());

    let explicit = parse_args(&["--mtp".into(), "/tmp/mtp.safetensors".into()]).unwrap();
    assert!(!explicit.no_spec);
    assert_eq!(explicit.mtp.as_deref(), Some(std::path::Path::new("/tmp/mtp.safetensors")));

    assert!(parse_args(&["--no-spec".into(), "--mtp".into(), "/tmp/mtp.safetensors".into()]).is_err());

    // Loopback mock serving `/health` with spec enabled and SSE `timings.spec.tokens_per_cycle`.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let n = s.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let first = req.lines().next().unwrap_or("");
            if first.starts_with("GET /health ") {
                let body = json!({
                    "status": "ok",
                    "backend": "metal",
                    "model": "inkling-2-mini",
                    "characters": [],
                    "max_ctx": 65536,
                    "spec": { "enabled": true, "kind": "mtp", "draft_k": 7 }
                })
                .to_string();
                let _ = write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            } else if first.starts_with("POST /v1/chat/completions ") {
                let _ = write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                );
                let _ = write!(
                    s,
                    "data: {}\n\n",
                    json!({"choices":[{"delta":{"content":"Ahoy!"}}]})
                );
                let _ = write!(
                    s,
                    "data: {}\n\n",
                    json!({
                        "choices":[{"delta":{},"finish_reason":"stop"}],
                        "timings":{
                            "predicted_per_second": 41.8,
                            "spec":{"cycles":10,"drafted":70,"accepted":28,"accept_rate":0.4,"tokens_per_cycle":3.8}
                        }
                    })
                );
                let _ = write!(s, "data: [DONE]\n\n");
            }
        }
    });

    let client = Client::from_addr(addr);
    let h = client.health().unwrap();
    assert!(h.spec_enabled);

    let (tx, rx) = std::sync::mpsc::channel();
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    client.stream_chat(
        super::client::StreamLane::Single,
        super::client::StreamChatReq {
            model: "inkling-2-mini".into(),
            messages: vec![super::client::ChatMsg::simple("user", "hi")],
            knobs: std::collections::BTreeMap::new(),
            ignore_character_system: false,
            temperature: 0.7,
            max_tokens: Some(16),
            seed: None,
            tools: Vec::new(),
        },
        tx,
        cancel,
    );
    server.join().unwrap();

    let mut seen_tpc = None;
    for ev in rx.try_iter() {
        if let super::client::StreamEvent::Done { spec_tpc, tok_per_sec, .. } = ev {
            assert_eq!(tok_per_sec, Some(41.8));
            seen_tpc = spec_tpc;
        }
    }
    assert_eq!(seen_tpc, Some(3.8));

    // Render Chat telemetry rail with spec_tpc active and verify compact formatting.
    let mut app = App::demo_live_chat();
    app.telemetry.tok_per_sec = 41.8;
    app.telemetry.spec_tpc = Some(3.8);
    let buf = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let mut screen = String::new();
    for y in 0..DUMP_ROWS {
        for x in 0..DUMP_COLS {
            screen.push_str(buf[(x, y)].symbol());
        }
        screen.push('\n');
    }
    assert!(screen.contains("41.8 tok/s (3.8×)"), "{screen}");
}

#[test]
fn char_delete_inactive_removes_disk_and_switcher_keeps_active() {
    let dir = tmp_dir("char-delete-inactive");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "alpha", "Alpha Sage");
    write_test_char_dir(&chars_dir, "beta", "Beta Tinker");

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    let alpha_idx = app.models.iter().position(|m| m.id == "alpha").unwrap();
    app.select_character_idx(alpha_idx);
    app.turns.push(super::app::ChatTurn {
        role: "user".into(),
        speaker: "you".into(),
        thinking: String::new(),
        thinking_tokens: 0,
        content: "Keep Alpha alive".into(),
        pinned: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        badge: None,
        is_error: false,
    });
    // Seed saved thread & agent history for beta so we verify both are removed.
    app.char_threads
        .insert("beta".into(), vec![super::app::Thread::new(99, "Beta chat")]);
    app.active_thread_idx.insert("beta".into(), 0);
    app.agent_histories.insert(
        "beta".into(),
        super::app::AgentThreadState {
            turns: vec![super::char_agent::AgentTurn::user("Sculpt beta")],
            ..Default::default()
        },
    );
    app.health_characters = vec!["alpha".into(), "beta".into()];

    // Open Character Switcher, highlight "beta", press 'd'.
    app.open_char_switcher_modal();
    let beta_row = match &app.modal {
        Some(Modal::CharSwitcher(cs)) => cs
            .rows
            .iter()
            .position(|r| matches!(r, super::app::CharSwitcherRow::Model(mi) if app.models[*mi].id == "beta"))
            .unwrap(),
        other => panic!("expected CharSwitcher, got {other:?}"),
    };
    if let Some(Modal::CharSwitcher(ref mut cs)) = app.modal {
        cs.cursor = beta_row;
    }
    let buf_sw = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let mut screen_sw = String::new();
    for y in 0..DUMP_ROWS {
        for x in 0..DUMP_COLS {
            screen_sw.push_str(buf_sw[(x, y)].symbol());
        }
        screen_sw.push('\n');
    }
    assert!(screen_sw.contains("[d] Delete"), "{screen_sw}");

    app.on_key(key(KeyCode::Char('d')));
    match &app.modal {
        Some(Modal::ConfirmDeleteCharacter { id, name }) => {
            assert_eq!(id, "beta");
            assert_eq!(name, "Beta Tinker");
        }
        other => panic!("expected ConfirmDeleteCharacter, got {other:?}"),
    }

    // Verify confirm modal copy & clickable confirm hit rect.
    let buf = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    let mut screen = String::new();
    for y in 0..DUMP_ROWS {
        for x in 0..DUMP_COLS {
            screen.push_str(buf[(x, y)].symbol());
        }
        screen.push('\n');
    }
    assert!(
        screen.contains("Delete character 'Beta Tinker' (beta)?"),
        "{screen}"
    );
    assert!(
        screen.contains("Removes beta/ from characters directory on disk."),
        "{screen}"
    );
    assert!(screen.contains("[y] Delete"), "{screen}");
    assert!(screen.contains("[Esc] Cancel"), "{screen}");
    assert!(
        app.hits
            .modal_hits
            .iter()
            .any(|(_, a)| matches!(a, super::app::ModalAction::ConfirmDeleteChar))
    );

    // Confirm with 'y'.
    app.on_key(key(KeyCode::Char('y')));
    assert!(app.modal.is_none());
    assert!(!chars_dir.join("beta").exists(), "beta dir must be deleted");
    assert!(chars_dir.join("alpha").is_dir(), "alpha dir must stay intact");
    assert_eq!(app.active_character_id(), "alpha");
    assert_eq!(app.spec.id, "alpha");
    assert_eq!(app.turns.len(), 1);
    assert_eq!(app.turns[0].content, "Keep Alpha alive");
    assert!(!app.models.iter().any(|m| m.id == "beta"));
    assert!(!app.health_characters.iter().any(|c| c == "beta"));
    assert!(!app.char_threads.contains_key("beta"));
    assert!(!app.active_thread_idx.contains_key("beta"));
    assert!(!app.agent_histories.contains_key("beta"));
    assert_eq!(app.status_msg.as_deref(), Some("Deleted 'beta'"));

    // Reopen switcher: beta must be gone.
    app.open_char_switcher_modal();
    if let Some(Modal::CharSwitcher(cs)) = &app.modal {
        assert!(!cs.rows.iter().any(|r| {
            matches!(r, super::app::CharSwitcherRow::Model(mi) if app.models[*mi].id == "beta")
        }));
    } else {
        panic!("expected CharSwitcher");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn char_delete_active_switches_cleanly_and_cleans_histories() {
    let dir = tmp_dir("char-delete-active");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "alpha", "Alpha Sage");
    write_test_char_dir(&chars_dir, "beta", "Beta Tinker");

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    // Put a message on beta first, then switch to alpha and put messages there.
    let beta_idx = app.models.iter().position(|m| m.id == "beta").unwrap();
    app.select_character_idx(beta_idx);
    app.turns.push(super::app::ChatTurn {
        role: "user".into(),
        speaker: "you".into(),
        thinking: String::new(),
        thinking_tokens: 0,
        content: "Beta survivor thread".into(),
        pinned: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        badge: None,
        is_error: false,
    });
    let alpha_idx = app.models.iter().position(|m| m.id == "alpha").unwrap();
    app.select_character_idx(alpha_idx);
    app.turns.push(super::app::ChatTurn {
        role: "user".into(),
        speaker: "you".into(),
        thinking: String::new(),
        thinking_tokens: 0,
        content: "Alpha doomed thread".into(),
        pinned: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        badge: None,
        is_error: false,
    });
    app.agent_turns
        .push(super::char_agent::AgentTurn::user("Sculpt alpha"));

    // Open switcher (cursor starts on active character "alpha"), press Delete key, confirm 'y'.
    app.open_char_switcher_modal();
    app.on_key(key(KeyCode::Delete));
    assert!(matches!(
        &app.modal,
        Some(Modal::ConfirmDeleteCharacter { id, .. }) if id == "alpha"
    ));
    app.on_key(key(KeyCode::Char('y')));

    assert!(app.modal.is_none());
    assert!(!chars_dir.join("alpha").exists());
    assert!(chars_dir.join("beta").is_dir());
    assert!(!app.char_threads.contains_key("alpha"));
    assert!(!app.active_thread_idx.contains_key("alpha"));
    assert!(!app.agent_histories.contains_key("alpha"));
    assert_eq!(app.active_character_id(), "beta");
    assert_eq!(app.spec.id, "beta");
    assert_eq!(app.loaded_char_id.as_deref(), Some("beta"));
    assert_eq!(app.active_thread_char_id, "beta");
    assert_eq!(app.agent_history_char_id, "beta");
    assert_eq!(app.turns.len(), 1);
    assert_eq!(app.turns[0].content, "Beta survivor thread");
    assert_eq!(app.status_msg.as_deref(), Some("Deleted 'alpha'"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn char_delete_last_character_falls_back_to_base_without_panicking() {
    let dir = tmp_dir("char-delete-last");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "solo", "Solo Wanderer");

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    assert_eq!(app.active_character_id(), "solo");
    assert_eq!(app.loaded_char_id.as_deref(), Some("solo"));

    app.open_char_switcher_modal();
    app.on_key(key(KeyCode::Char('d')));
    assert!(matches!(
        &app.modal,
        Some(Modal::ConfirmDeleteCharacter { id, .. }) if id == "solo"
    ));
    app.on_key(key(KeyCode::Char('y')));

    assert!(app.modal.is_none());
    assert!(!chars_dir.join("solo").exists());
    assert_eq!(app.active_character_id(), app.base_model_id);
    assert_eq!(app.loaded_char_id, None);
    assert!(app.active_model().is_some_and(|m| m.is_base));
    assert_eq!(app.active_thread_char_id, app.base_model_id);
    assert_eq!(app.agent_history_char_id, app.base_model_id);
    assert_eq!(app.status_msg.as_deref(), Some("Deleted 'solo'"));

    // Rendering both flows must work cleanly with zero custom characters remaining.
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    app.switch_flow(TopFlow::Character);
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn char_delete_refuses_stock_base_model() {
    let dir = tmp_dir("char-delete-base");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "maren", "Captain Maren");

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    app.open_char_switcher_modal();
    let base_row = match &app.modal {
        Some(Modal::CharSwitcher(cs)) => cs
            .rows
            .iter()
            .position(|r| matches!(r, super::app::CharSwitcherRow::Model(mi) if app.models[*mi].is_base))
            .unwrap(),
        other => panic!("expected CharSwitcher, got {other:?}"),
    };
    if let Some(Modal::CharSwitcher(ref mut cs)) = app.modal {
        cs.cursor = base_row;
    }

    app.on_key(key(KeyCode::Char('d')));
    assert!(
        matches!(app.modal, Some(Modal::CharSwitcher(_))),
        "base delete refusal must NOT open ConfirmDeleteCharacter"
    );
    assert_eq!(
        app.status_msg.as_deref(),
        Some("Cannot delete the stock base model")
    );
    assert!(app.models.iter().any(|m| m.is_base));
    assert!(chars_dir.join("maren").is_dir());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn char_delete_cancel_with_esc_leaves_disk_untouched() {
    let dir = tmp_dir("char-delete-cancel");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "maren", "Captain Maren");

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    app.open_char_switcher_modal();
    app.on_key(key(KeyCode::Char('d')));
    assert!(matches!(
        &app.modal,
        Some(Modal::ConfirmDeleteCharacter { id, .. }) if id == "maren"
    ));

    app.on_key(key(KeyCode::Esc));
    assert!(app.modal.is_none());
    assert!(chars_dir.join("maren").is_dir());
    assert_eq!(app.active_character_id(), "maren");
    assert!(app.models.iter().any(|m| m.id == "maren"));

    let _ = std::fs::remove_dir_all(&dir);
}

fn set_file_mtime_ms(path: &std::path::Path, unix_ms: u64) {
    let f = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    f.set_modified(std::time::UNIX_EPOCH + Duration::from_millis(unix_ms))
        .unwrap();
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn non_base_model_ids(app: &App) -> Vec<String> {
    app.models
        .iter()
        .filter(|m| !m.is_base)
        .map(|m| m.id.clone())
        .collect()
}

#[test]
fn mru_startup_orders_by_mru_and_disk_mtime_not_alphabetically() {
    // 1. Persisted .inkpot-mru.json governs startup order without clobbering timestamps.
    let dir = tmp_dir("mru-startup-json");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "alpha", "Alpha Sage");
    write_test_char_dir(&chars_dir, "middle", "Middle Tinker");
    write_test_char_dir(&chars_dir, "zebra", "Zebra Oracle");

    let base_ts = now_unix_ms() + 60_000;
    let mut seed = std::collections::BTreeMap::new();
    seed.insert("alpha".to_string(), base_ts + 10);
    seed.insert("middle".to_string(), base_ts + 20);
    seed.insert("zebra".to_string(), base_ts + 30);
    super::app::save_mru_map(&chars_dir, &seed);

    let app = App::new(None, chars_dir.clone(), dir.clone());
    assert!(app.models[0].is_base, "base model must stay at index 0");
    assert_eq!(non_base_model_ids(&app), vec!["zebra", "middle", "alpha"]);
    assert_eq!(app.active_character_id(), "zebra");
    // Passive startup must NOT clobber persisted MRU timestamps.
    assert_eq!(super::app::load_mru_map(&chars_dir), seed);

    let _ = std::fs::remove_dir_all(&dir);

    // 2. With no .inkpot-mru.json, disk mtime descending governs startup order.
    let dir2 = tmp_dir("mru-startup-mtime");
    let chars_dir2 = dir2.join("characters");
    write_test_char_dir(&chars_dir2, "alpha", "Alpha Sage");
    write_test_char_dir(&chars_dir2, "middle", "Middle Tinker");
    write_test_char_dir(&chars_dir2, "zebra", "Zebra Oracle");

    let future = now_unix_ms() + 60_000;
    set_file_mtime_ms(&chars_dir2.join("alpha").join("spec.json"), future + 1_000);
    set_file_mtime_ms(&chars_dir2.join("zebra").join("spec.json"), future + 2_000);
    set_file_mtime_ms(&chars_dir2.join("middle").join("spec.json"), future + 3_000);

    let app2 = App::new(None, chars_dir2.clone(), dir2.clone());
    assert!(app2.models[0].is_base);
    assert_eq!(non_base_model_ids(&app2), vec!["middle", "zebra", "alpha"]);
    assert_eq!(app2.active_character_id(), "middle");

    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn mru_switch_updates_models_switcher_threads_rail_persists_and_survives_restart() {
    let dir = tmp_dir("mru-switch-persist");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "alpha", "Alpha Sage");
    write_test_char_dir(&chars_dir, "middle", "Middle Tinker");
    write_test_char_dir(&chars_dir, "zebra", "Zebra Oracle");

    let base_ts = now_unix_ms() + 60_000;
    let mut seed = std::collections::BTreeMap::new();
    seed.insert("alpha".to_string(), base_ts + 10);
    seed.insert("middle".to_string(), base_ts + 20);
    seed.insert("zebra".to_string(), base_ts + 30);
    super::app::save_mru_map(&chars_dir, &seed);

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    assert_eq!(non_base_model_ids(&app), vec!["zebra", "middle", "alpha"]);

    // 1. Switch to oldest character ("alpha") via Character Switcher -> jumps to #1 everywhere.
    app.open_char_switcher_modal();
    let alpha_row = match &app.modal {
        Some(Modal::CharSwitcher(cs)) => cs
            .rows
            .iter()
            .position(|r| matches!(r, super::app::CharSwitcherRow::Model(mi) if app.models[*mi].id == "alpha"))
            .unwrap(),
        other => panic!("expected CharSwitcher, got {other:?}"),
    };
    if let Some(Modal::CharSwitcher(ref mut cs)) = app.modal {
        cs.cursor = alpha_row;
    }
    app.on_key(key(KeyCode::Enter));
    assert_eq!(app.active_character_id(), "alpha");
    assert_eq!(non_base_model_ids(&app), vec!["alpha", "zebra", "middle"]);

    // Verify CharSwitcher lists non-base models in MRU order with alpha at top.
    app.open_char_switcher_modal();
    let switcher_ids: Vec<String> = match &app.modal {
        Some(Modal::CharSwitcher(cs)) => cs
            .rows
            .iter()
            .filter_map(|r| match r {
                super::app::CharSwitcherRow::Model(mi) if !app.models[*mi].is_base => {
                    Some(app.models[*mi].id.clone())
                }
                _ => None,
            })
            .collect(),
        other => panic!("expected CharSwitcher, got {other:?}"),
    };
    assert_eq!(switcher_ids, vec!["alpha", "zebra", "middle"]);
    app.on_key(key(KeyCode::Esc));

    // Verify left THREADS rail lists characters in MRU order with alpha at top.
    let _ = render_to_buffer(&mut app, 128, 38).unwrap();
    let rail_ids: Vec<String> = app
        .hits
        .thread_char_rows
        .iter()
        .map(|(_, idx)| app.models[*idx].id.clone())
        .collect();
    assert_eq!(rail_ids, vec!["alpha", "zebra", "middle"]);

    // 2. Click "middle" in the left THREADS rail -> bumps "middle" to #1 and persists.
    let middle_rect = app
        .hits
        .thread_char_rows
        .iter()
        .find(|(_, idx)| app.models[*idx].id == "middle")
        .unwrap()
        .0;
    app.on_mouse(mouse_click(middle_rect.x + 2, middle_rect.y));
    assert_eq!(app.active_character_id(), "middle");
    assert_eq!(non_base_model_ids(&app), vec!["middle", "alpha", "zebra"]);

    let persisted = super::app::load_mru_map(&chars_dir);
    assert!(persisted["middle"] > persisted["alpha"]);
    assert!(persisted["alpha"] > persisted["zebra"]);

    // 3. Fresh App::new restart opens directly on "middle" in exact persisted MRU order.
    let restarted = App::new(None, chars_dir.clone(), dir.clone());
    assert_eq!(restarted.active_character_id(), "middle");
    assert_eq!(non_base_model_ids(&restarted), vec!["middle", "alpha", "zebra"]);
    assert!(
        !restarted
            .models
            .iter()
            .any(|m| m.id.contains("inkpot-mru")),
        "dotfile must never be loaded as a character"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mru_synthesize_new_z_character_places_it_at_top() {
    let dir = tmp_dir("mru-synth-new");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "alpha", "Alpha Sage");
    write_test_char_dir(&chars_dir, "beta", "Beta Tinker");

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    app.touch_character_mru("alpha");
    assert_eq!(non_base_model_ids(&app)[0], "alpha");

    // Draft & synthesize a Z-named character ("zara_oracle").
    app.spec = CharacterSpec::default();
    app.spec.id = "zara_oracle".into();
    app.spec.name = "Zara Oracle".into();
    app.spec.description = "Cryptic desert seer".into();
    app.loaded_char_id = None;
    app.dirty = true;
    app.start_synthesize();

    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline && app.synthesizing {
        app.poll_bg();
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!app.synthesizing);
    assert_eq!(app.active_character_id(), "zara_oracle");
    assert_eq!(non_base_model_ids(&app)[0], "zara_oracle");

    let persisted = super::app::load_mru_map(&chars_dir);
    assert!(persisted["zara_oracle"] > persisted["alpha"]);

    // Fresh restart opens directly on zara_oracle.
    let restarted = App::new(None, chars_dir.clone(), dir.clone());
    assert_eq!(restarted.active_character_id(), "zara_oracle");
    assert_eq!(non_base_model_ids(&restarted)[0], "zara_oracle");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mru_edit_rename_and_delete_update_order_and_persistence() {
    let dir = tmp_dir("mru-edit-rename-delete");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "alpha", "Alpha Sage");
    write_test_char_dir(&chars_dir, "beta", "Beta Tinker");
    write_test_char_dir(&chars_dir, "gamma", "Gamma Scout");

    let base_ts = now_unix_ms() + 60_000;
    let mut seed = std::collections::BTreeMap::new();
    seed.insert("alpha".to_string(), base_ts + 10);
    seed.insert("beta".to_string(), base_ts + 20);
    seed.insert("gamma".to_string(), base_ts + 30);
    super::app::save_mru_map(&chars_dir, &seed);

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    assert_eq!(non_base_model_ids(&app), vec!["gamma", "beta", "alpha"]);

    // Point active directly to alpha (without touching MRU) so we test that editing alone bumps MRU.
    let alpha_idx = app.models.iter().position(|m| m.id == "alpha").unwrap();
    app.active_char_idx = alpha_idx;
    app.sync_active_character();
    assert_eq!(non_base_model_ids(&app), vec!["gamma", "beta", "alpha"]);

    // Edit alpha's description on the Character sheet -> bumps alpha to #1 without disrupting editing.
    app.switch_flow(TopFlow::Character);
    app.activate_left_item(super::app::LeftItem::Description);
    if let Some(Modal::Prompt(ref mut pr)) = app.modal {
        pr.input = "Updated description for Alpha".into();
        pr.cursor = pr.input.len();
    }
    app.on_key(key(KeyCode::Enter));
    assert!(app.dirty);
    assert_eq!(app.loaded_char_id.as_deref(), Some("alpha"));
    assert_eq!(app.spec.description, "Updated description for Alpha");
    assert_eq!(non_base_model_ids(&app)[0], "alpha");

    // Touch gamma so alpha is no longer #1, then rename alpha -> zephyr.
    app.touch_character_mru("gamma");
    assert_eq!(non_base_model_ids(&app)[0], "gamma");
    assert_eq!(app.active_character_id(), "alpha");

    app.activate_left_item(super::app::LeftItem::Id);
    if let Some(Modal::Prompt(ref mut pr)) = app.modal {
        pr.input = "zephyr".into();
        pr.cursor = pr.input.len();
    }
    app.on_key(key(KeyCode::Enter));
    assert!(matches!(app.modal, Some(Modal::IdChange(_))));
    app.on_key(key(KeyCode::Char('r')));

    assert_eq!(app.active_character_id(), "zephyr");
    assert_eq!(non_base_model_ids(&app)[0], "zephyr");
    let persisted = super::app::load_mru_map(&chars_dir);
    assert!(
        !persisted.contains_key("alpha"),
        "old ID must be removed from .inkpot-mru.json on rename"
    );
    assert!(persisted["zephyr"] > persisted["gamma"]);

    // Delete zephyr via Character Switcher -> removes zephyr from .inkpot-mru.json & falls back to gamma.
    app.open_char_switcher_modal();
    app.on_key(key(KeyCode::Char('d')));
    assert!(matches!(
        &app.modal,
        Some(Modal::ConfirmDeleteCharacter { id, .. }) if id == "zephyr"
    ));
    app.on_key(key(KeyCode::Char('y')));

    let persisted_after_del = super::app::load_mru_map(&chars_dir);
    assert!(
        !persisted_after_del.contains_key("zephyr"),
        "deleted ID must be removed from .inkpot-mru.json"
    );
    assert_eq!(app.active_character_id(), "gamma");
    assert_eq!(non_base_model_ids(&app), vec!["gamma", "beta"]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mru_preserves_active_and_ab_char_a_indices_and_bumps_on_chat_and_retake() {
    let dir = tmp_dir("mru-indices-chat-retake");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "alpha", "Alpha Sage");
    write_test_char_dir(&chars_dir, "beta", "Beta Tinker");
    write_test_char_dir(&chars_dir, "gamma", "Gamma Scout");

    let base_ts = now_unix_ms() + 60_000;
    let mut seed = std::collections::BTreeMap::new();
    seed.insert("alpha".to_string(), base_ts + 10);
    seed.insert("beta".to_string(), base_ts + 20);
    seed.insert("gamma".to_string(), base_ts + 30);
    super::app::save_mru_map(&chars_dir, &seed);

    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    // Set active to "beta" and A/B Lane A to "gamma".
    app.active_char_idx = app.models.iter().position(|m| m.id == "beta").unwrap();
    app.ab_char_a_idx = app.models.iter().position(|m| m.id == "gamma").unwrap();
    app.sync_active_character();

    // Touch "alpha" -> moves "alpha" to index 1, shifting "gamma" and "beta".
    app.touch_character_mru("alpha");
    assert_eq!(non_base_model_ids(&app), vec!["alpha", "gamma", "beta"]);
    assert_eq!(
        app.active_character_id(),
        "beta",
        "active_char_idx must stay pinned to beta across re-sort"
    );
    assert_eq!(
        app.ab_lane_a_model().map(|m| m.id.as_str()),
        Some("gamma"),
        "ab_char_a_idx must stay pinned to gamma across re-sort"
    );

    // Sending a chat message on active "beta" bumps "beta" to #1 while keeping Lane A pinned to "gamma".
    app.send_user_message("hello from beta".into());
    assert_eq!(non_base_model_ids(&app)[0], "beta");
    assert_eq!(app.active_character_id(), "beta");
    assert_eq!(app.ab_lane_a_model().map(|m| m.id.as_str()), Some("gamma"));

    // Bump "alpha" back above "beta", then trigger retake on "beta" -> bumps "beta" to #1 again!
    app.touch_character_mru("alpha");
    assert_eq!(non_base_model_ids(&app)[0], "alpha");
    app.retake_latest();
    assert_eq!(non_base_model_ids(&app)[0], "beta");
    assert_eq!(app.active_character_id(), "beta");
    assert_eq!(app.ab_lane_a_model().map(|m| m.id.as_str()), Some("gamma"));

    // Touch "alpha" again, then jump_to_chat_with_active_character on "beta" -> bumps "beta" to #1!
    app.touch_character_mru("alpha");
    assert_eq!(non_base_model_ids(&app)[0], "alpha");
    app.jump_to_chat_with_active_character();
    assert_eq!(non_base_model_ids(&app)[0], "beta");
    assert_eq!(app.active_character_id(), "beta");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mru_external_cli_modification_sorts_to_top_and_handles_malformed_file() {
    let dir = tmp_dir("mru-external-cli");
    let chars_dir = dir.join("characters");
    write_test_char_dir(&chars_dir, "alpha", "Alpha Sage");
    write_test_char_dir(&chars_dir, "beta", "Beta Tinker");

    // Malformed .inkpot-mru.json falls back cleanly to empty map.
    std::fs::write(chars_dir.join(super::app::MRU_FILENAME), "{not valid json").unwrap();
    assert!(super::app::load_mru_map(&chars_dir).is_empty());

    // Missing dir on save_mru_map is a silent no-op.
    super::app::save_mru_map(&dir.join("does-not-exist"), &std::collections::BTreeMap::new());

    // Seed .inkpot-mru.json where alpha is newer than beta.
    let base_ts = now_unix_ms() + 10_000;
    let mut seed = std::collections::BTreeMap::new();
    seed.insert("alpha".to_string(), base_ts + 2_000);
    seed.insert("beta".to_string(), base_ts + 1_000);
    super::app::save_mru_map(&chars_dir, &seed);

    let app1 = App::new(None, chars_dir.clone(), dir.clone());
    assert_eq!(non_base_model_ids(&app1), vec!["alpha", "beta"]);
    assert_eq!(app1.active_character_id(), "alpha");

    // Simulate external CLI modification: beta/spec.json gets a newer mtime than .inkpot-mru.json's alpha!
    set_file_mtime_ms(&chars_dir.join("beta").join("spec.json"), base_ts + 30_000);
    let app2 = App::new(None, chars_dir.clone(), dir.clone());
    assert_eq!(non_base_model_ids(&app2), vec!["beta", "alpha"]);
    assert_eq!(app2.active_character_id(), "beta");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn studio_experimental_base_default_hides_trunk_handles_legacy_base_and_normalizes_on_synth() {
    let render_text = |app: &mut App, w: u16, h: u16| -> String {
        let buf = render_to_buffer(app, w, h).unwrap();
        (0..h)
            .map(|y| (0..w).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    };

    let dir = tmp_dir("exp-base-studio");
    let chars_dir = dir.join("characters");
    std::fs::create_dir_all(&chars_dir).unwrap();

    // Seed one normal Instruct character and two legacy Base characters on disk.
    write_test_char_dir(&chars_dir, "instruct_vex", "Vex Calder");
    for (id, name) in [
        ("legacy_base", "Old Base Apothecary"),
        ("legacy_delete", "Disposable Base Char"),
    ] {
        let cdir = chars_dir.join(id);
        std::fs::create_dir_all(&cdir).unwrap();
        let mut sp = CharacterSpec::default();
        sp.id = id.into();
        sp.name = name.into();
        sp.description = "Leftover Base trunk character".into();
        sp.target_trunk = "base".into();
        sp.save(&cdir.join("spec.json")).unwrap();
        std::fs::write(
            cdir.join("character.json"),
            serde_json::to_string_pretty(&json!({
                "id": id,
                "name": name,
                "description": "Leftover Base trunk character",
                "target_trunk": "base",
                "scale": 1.0,
                "default_knobs": {}
            }))
            .unwrap(),
        )
        .unwrap();
    }

    // 1. Default App (`experimental_base == false`) omits TargetTrunk from Character sheet & Inkblot.
    let mut app = App::new(None, chars_dir.clone(), dir.clone());
    assert!(!app.experimental_base);
    assert!(
        !app.left_items().contains(&LeftItem::Trunk),
        "LeftItem::Trunk must be omitted when experimental_base is false"
    );

    // Top bar has no INSTRUCT/BASE trunk pill by default; Character sheet hides Trunk row.
    let chat_txt = render_text(&mut app, DUMP_COLS, DUMP_ROWS);
    assert!(!chat_txt.contains(" BASE (experimental) "), "{chat_txt}");
    assert!(!chat_txt.contains(" INSTRUCT "), "{chat_txt}");
    app.switch_flow(TopFlow::Character);
    let char_txt = render_text(&mut app, DUMP_COLS, DUMP_ROWS);
    assert!(!char_txt.contains("Trunk  "), "{char_txt}");
    assert!(!char_txt.contains("Base (experimental)"), "{char_txt}");

    // Inkblot schemas omit `target_trunk` when `experimental_base == false` and reject `"base"`.
    let schemas_off = super::char_agent::char_agent_all_tool_schemas_for(&app.tools, false, false);
    for tool_name in ["new_character", "set_identity"] {
        let tool = schemas_off
            .iter()
            .find(|v| v["function"]["name"] == tool_name)
            .expect("tool present");
        assert!(
            tool["function"]["parameters"]["properties"]
                .get("target_trunk")
                .is_none(),
            "{tool_name} must omit target_trunk when experimental_base is false: {tool}"
        );
    }
    let mut tmp_spec = CharacterSpec::default();
    let rej_set = super::char_agent::execute_char_tool_for(
        &mut tmp_spec,
        &[],
        "set_identity",
        r#"{"target_trunk":"base"}"#,
        false,
    );
    assert!(rej_set.is_error && !rej_set.mutated_spec);
    assert!(rej_set.json_result.contains("--experimental-use-inkling-base"));
    let rej_new = super::char_agent::execute_char_tool_for(
        &mut tmp_spec,
        &[],
        "new_character",
        r#"{"name":"Raw Base Hero","target_trunk":"base"}"#,
        false,
    );
    assert!(rej_new.is_error && !rej_new.mutated_spec);
    assert!(rej_new.json_result.contains("--experimental-use-inkling-base"));

    // 2. Legacy `"base"` characters load, switch, and display cleanly without crashing.
    let legacy_idx = app
        .models
        .iter()
        .position(|m| m.id == "legacy_base")
        .expect("legacy_base must be loaded");
    app.select_character_idx(legacy_idx);
    assert_eq!(app.active_character_id(), "legacy_base");
    assert_eq!(app.spec.target_trunk, "base");
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();
    app.switch_flow(TopFlow::Chat);
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();

    // 3. Re-synthesizing a legacy `"base"` character while `experimental_base == false`
    //    normalizes `spec.target_trunk` to `"instruct"` cleanly!
    app.switch_flow(TopFlow::Character);
    app.start_synthesize();
    assert_eq!(app.spec.target_trunk, "instruct");
    assert!(
        app.status_msg
            .as_deref()
            .is_some_and(|s| s.contains("normalized target_trunk -> instruct")),
        "status_msg: {:?}",
        app.status_msg
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while app.synthesizing && Instant::now() < deadline {
        app.poll_bg();
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!app.synthesizing, "synthesis timed out");
    let saved_spec = CharacterSpec::load(&chars_dir.join("legacy_base/spec.json")).unwrap();
    assert_eq!(saved_spec.target_trunk, "instruct");
    let saved_char: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(chars_dir.join("legacy_base/character.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(saved_char["target_trunk"], "instruct");

    // 4. Deleting a legacy `"base"` character via `[d]` in Character Switcher works cleanly.
    let del_idx = app
        .models
        .iter()
        .position(|m| m.id == "legacy_delete")
        .expect("legacy_delete must be loaded");
    app.select_character_idx(del_idx);
    assert_eq!(app.spec.target_trunk, "base");
    app.open_char_switcher_modal();
    app.on_key(key(KeyCode::Char('d')));
    assert!(
        matches!(
            &app.modal,
            Some(Modal::ConfirmDeleteCharacter { id, .. }) if id == "legacy_delete"
        ),
        "expected ConfirmDeleteCharacter for legacy_delete, got {:?}",
        app.modal
    );
    app.on_key(key(KeyCode::Char('y')));
    assert!(!chars_dir.join("legacy_delete").exists());
    assert!(!app.models.iter().any(|m| m.id == "legacy_delete"));
    let _ = render_to_buffer(&mut app, DUMP_COLS, DUMP_ROWS).unwrap();

    // 5. Enabling `experimental_base = true` restores `LeftItem::Trunk` and Inkblot `"target_trunk"`.
    app.experimental_base = true;
    assert!(app.left_items().contains(&LeftItem::Trunk));
    let schemas_on = super::char_agent::char_agent_all_tool_schemas_for(&app.tools, false, true);
    for tool_name in ["new_character", "set_identity"] {
        let tool = schemas_on
            .iter()
            .find(|v| v["function"]["name"] == tool_name)
            .expect("tool present");
        assert!(
            tool["function"]["parameters"]["properties"]
                .get("target_trunk")
                .is_some(),
            "{tool_name} must expose target_trunk when experimental_base is true: {tool}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
