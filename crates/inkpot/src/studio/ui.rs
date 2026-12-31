//! Minimalist borderless `ratatui` UI views for `inkpot studio` (`Chat`, `Chat A/B Split`,
//! `Character` workbench, and clickable+keyboard modals: Character Switcher, Searchable UCE
//! Voice Picker, Sandbox Tools Drawer, Export, and Prompt/Edit).
//!
//! Palette: Deep Midnight Slate `#0e1116`, faint `#232a36` hairlines, Coral-Rose `#fb7185`,
//! Moss-Mint `#34d399`, Warm Amber `#f59e0b`.

use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph, Wrap};

use super::app::{
    AbMode, App, CharPane, CharSwitcherModal, CharSwitcherRow, ChatFocus, ExportFmt, ExportModal,
    IdChangeModal, LayoutHits, LeftItem, Modal, ModalAction, PromptModal, RightItem, ToolsModal,
    TopFlow, UcePickerModal, UcePickerRow, is_pad_overdrive,
};
use super::spec::{AGENT_POLICY_DIALS, CORE_DIALS, PadTab};
use super::theme;
use super::tools::{MAX_TOOL_ROUNDS, ToolRegistry};

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub fn render(f: &mut Frame, app: &mut App) {
    let area = f.area();
    fill_bg(f.buffer_mut(), area, theme::BG);
    app.hits = LayoutHits::default();

    if area.width < 40 || area.height < 14 {
        let p = Paragraph::new("Terminal too small for inkpot studio (need >= 40x14)")
            .style(theme::muted());
        f.render_widget(p, area);
        return;
    }

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Top bar + hairline
            Constraint::Min(10),   // Main flow body
        ])
        .split(area);

    render_header(f, rows[0], app);

    match app.flow {
        TopFlow::Chat => render_chat_flow(f, rows[1], app),
        TopFlow::Character => render_character_flow(f, rows[1], app),
    }

    if let Some(modal) = app.modal.clone() {
        match modal {
            Modal::Export(ex) => render_export_modal(f, area, app, &ex),
            Modal::Prompt(pr) => render_prompt_modal(f, area, app, &pr),
            Modal::CharSwitcher(cs) => render_char_switcher_modal(f, area, app, &cs),
            Modal::ConfirmDeleteCharacter { id, name } => {
                render_confirm_delete_char_modal(f, area, app, &id, &name)
            }
            Modal::UcePicker(up) => render_uce_picker_modal(f, area, app, &up),
            Modal::Tools(tm) => render_tools_modal(f, area, app, &tm),
            Modal::IdChange(idc) => render_id_change_modal(f, area, app, &idc),
        }
    }
}

fn render_header(f: &mut Frame, area: Rect, app: &mut App) {
    let bar = Rect {
        x: area.x + 2,
        y: area.y + 1,
        width: area.width.saturating_sub(4),
        height: 1,
    };

    let (chat_span, char_span) = match (app.flow, app.ab_split, app.dirty) {
        (TopFlow::Chat, false, _) => (
            Span::styled(" [CHAT] ", theme::badge_coral_solid()),
            Span::styled("  Character (Tab)", theme::muted()),
        ),
        (TopFlow::Chat, true, _) => (
            Span::styled(" [CHAT · A/B SPLIT] ", theme::badge_coral_soft()),
            Span::styled("  Character (Tab)", theme::muted()),
        ),
        (TopFlow::Character, _, true) => (
            Span::styled("Chat (Tab)  ", theme::muted()),
            Span::styled(
                if area.width < 105 {
                    " [CHARACTER · unsaved ●] "
                } else {
                    " [CHARACTER · unsynthesized changes ●] "
                },
                theme::badge_coral_soft(),
            ),
        ),
        (TopFlow::Character, _, false) => (
            Span::styled("Chat (Tab)  ", theme::muted()),
            Span::styled(" [CHARACTER] ", theme::badge_coral_solid()),
        ),
    };

    let chat_w = chat_span.width() as u16;
    let char_w = char_span.width() as u16;
    let right_w = chat_w + char_w;
    let right_x = bar.x + bar.width.saturating_sub(right_w);

    // Strictly budget left-header width from `area.width - right_w - 4` with a guaranteed >=2-col gap
    // inside `bar` so `● inkpot // <id>` NEVER collides with `Chat (Tab)` / `[CHAT]` even at 80×24.
    let left_avail_w = area
        .width
        .saturating_sub(right_w + 4)
        .min(bar.width.saturating_sub(right_w + 2));

    let char_id = app.active_character_id().to_string();
    let id_style = if app.ab_split || app.flow == TopFlow::Character {
        theme::text_bold()
    } else {
        theme::muted()
    };
    let show_trunk_badge = app.experimental_base || app.server_trunk == "base";
    let (trunk_txt, trunk_st) = if app.server_trunk == "base" {
        (" BASE (experimental) ", theme::badge_coral_soft())
    } else {
        (" INSTRUCT ", theme::badge_mint_soft())
    };
    let brand_w: usize = 9; // "● inkpot "
    let badge_w: usize = if show_trunk_badge {
        trunk_txt.chars().count()
    } else {
        0
    };
    let sep_w: usize = 4; // " // "
    let left_line = if (left_avail_w as usize) > brand_w + badge_w + sep_w + 1 {
        let id_budget = (left_avail_w as usize).saturating_sub(brand_w + badge_w + sep_w);
        let shown_id = truncate_chars(&char_id, id_budget);
        let mut spans = vec![
            Span::styled("● ", theme::mint()),
            Span::styled("inkpot ", theme::text_bold()),
        ];
        if show_trunk_badge {
            spans.push(Span::styled(trunk_txt, trunk_st));
        }
        spans.push(Span::styled(" // ", theme::faint()));
        spans.push(Span::styled(shown_id, id_style));
        Line::from(spans)
    } else if show_trunk_badge && (left_avail_w as usize) >= brand_w + badge_w {
        Line::from(vec![
            Span::styled("● ", theme::mint()),
            Span::styled("inkpot ", theme::text_bold()),
            Span::styled(trunk_txt, trunk_st),
        ])
    } else if left_avail_w >= 4 {
        let brand = truncate_chars("inkpot", (left_avail_w as usize).saturating_sub(2));
        Line::from(vec![
            Span::styled("● ", theme::mint()),
            Span::styled(brand, theme::text_bold()),
        ])
    } else {
        Line::from("")
    };

    if left_avail_w > 0 {
        f.render_widget(
            Paragraph::new(left_line),
            Rect {
                x: bar.x,
                y: bar.y,
                width: left_avail_w,
                height: 1,
            },
        );
    }
    f.render_widget(
        Paragraph::new(Line::from(vec![chat_span, char_span])),
        Rect {
            x: right_x,
            y: bar.y,
            width: right_w.min(bar.width),
            height: 1,
        },
    );

    app.hits.tab_chat = Rect {
        x: right_x,
        y: bar.y,
        width: chat_w,
        height: 1,
    };
    app.hits.tab_character = Rect {
        x: right_x + chat_w,
        y: bar.y,
        width: char_w,
        height: 1,
    };

    draw_h_hairline(f.buffer_mut(), area.x, area.y + 2, area.width);
}

fn render_chat_flow(f: &mut Frame, area: Rect, app: &mut App) {
    // 3-column Chat layout on wide terminals (>= 100 cols) when not in A/B Split:
    //   [THREADS rail | Main Chat + Composer | Live Pads + Economy + Telemetry]
    // Gracefully collapses the left THREADS rail on narrow terminals (< 100 cols) or in A/B Split.
    let show_left = app.show_threads_rail && !app.ab_split && area.width >= 100;
    let left_rail_w = if show_left {
        ((area.width as f32 * 0.19).round() as u16).clamp(21, 26)
    } else {
        0
    };
    let min_rail = if area.width < 96 { 32 } else if show_left && area.width < 118 { 32 } else { 34 };
    let rail_w = ((area.width as f32 * 0.295).round() as u16)
        .clamp(min_rail, 40)
        .min(area.width / 2);

    let mut cur_x = area.x;
    let mut rem_w = area.width;

    if show_left {
        let threads_area = Rect {
            x: cur_x,
            y: area.y,
            width: left_rail_w,
            height: area.height,
        };
        app.hits.threads_rail_area = threads_area;
        render_threads_rail(f, threads_area, app);
        cur_x += left_rail_w;
        rem_w = rem_w.saturating_sub(left_rail_w);
        if rem_w > 0 {
            draw_v_hairline(f.buffer_mut(), cur_x, area.y, area.height);
            cur_x += 1;
            rem_w = rem_w.saturating_sub(1);
        }
    }

    let center_w = rem_w.saturating_sub(rail_w + 1);
    let center_area = Rect {
        x: cur_x,
        y: area.y,
        width: center_w,
        height: area.height,
    };
    let div_x = cur_x + center_w;
    let rail_area = Rect {
        x: div_x + 1,
        y: area.y,
        width: rem_w.saturating_sub(center_w + 1),
        height: area.height,
    };

    draw_v_hairline(f.buffer_mut(), div_x, area.y, area.height);

    if app.ab_split {
        render_ab_split_pane(f, center_area, app);
    } else {
        render_live_chat_pane(f, center_area, app);
    }

    render_performance_rail(f, rail_area, app);
}

fn render_threads_rail(f: &mut Frame, area: Rect, app: &mut App) {
    let inner = Rect {
        x: area.x + 1,
        y: area.y + 1,
        width: area.width.saturating_sub(2),
        height: area.height.saturating_sub(2),
    };
    if inner.width < 12 || inner.height < 8 {
        return;
    }

    let mut y = inner.y;
    let bottom_y = inner.y + inner.height;

    // 1. Header: THREADS (active character's isolated threads)
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            " THREADS",
            theme::muted().add_modifier(Modifier::BOLD),
        ))),
        Rect { x: inner.x, y, width: inner.width, height: 1 },
    );
    y += 1;

    // Active character's threads list (reserve space for buttons + divider + characters roster + footer)
    let threads = app.active_character_threads_summary();
    let max_threads_y = (y + 8).min(bottom_y.saturating_sub(8).max(y + 2));
    for (tidx, title, count, is_active) in &threads {
        if y >= max_threads_y {
            break;
        }
        let count_s = format!(" ({count})");
        let title_budget = (inner.width as usize)
            .saturating_sub(3 + count_s.len())
            .max(4);
        let shown = truncate_chars(title, title_budget);
        let row_rect = Rect {
            x: inner.x,
            y,
            width: inner.width,
            height: 1,
        };
        app.hits.thread_rows.push((row_rect, *tidx));
        if *is_active {
            let used = 3 + shown.chars().count() + count_s.len();
            let pad = (inner.width as usize).saturating_sub(used);
            f.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(
                        " ▸ ",
                        Style::default()
                            .fg(theme::MINT)
                            .bg(theme::MINT_BG)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        shown,
                        Style::default()
                            .fg(theme::TEXT)
                            .bg(theme::MINT_BG)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        count_s,
                        Style::default().fg(theme::MINT).bg(theme::MINT_BG),
                    ),
                    Span::styled(" ".repeat(pad), Style::default().bg(theme::MINT_BG)),
                ])),
                row_rect,
            );
        } else {
            f.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(" · ", theme::faint()),
                    Span::styled(shown, theme::muted()),
                    Span::styled(count_s, theme::faint()),
                ])),
                row_rect,
            );
        }
        y += 1;
    }

    // Action pills: `[+ New]` and `[Clear]`/`[Del]`
    y += 1;
    if y < bottom_y {
        let new_lbl = " [+ New] ";
        let clr_lbl = if threads.len() > 1 { " [Del] " } else { " [Clear] " };
        let nw = new_lbl.chars().count() as u16;
        let cw = clr_lbl.chars().count() as u16;
        app.hits.btn_new_thread = Rect {
            x: inner.x + 1,
            y,
            width: nw,
            height: 1,
        };
        let mut spans = vec![
            Span::styled(" ", theme::canvas()),
            Span::styled(new_lbl, theme::badge_surface()),
        ];
        if nw + cw + 2 <= inner.width {
            app.hits.btn_clear_thread = Rect {
                x: inner.x + 1 + nw + 1,
                y,
                width: cw,
                height: 1,
            };
            spans.push(Span::styled(" ", theme::canvas()));
            spans.push(Span::styled(clr_lbl, theme::badge_surface()));
        }
        f.render_widget(
            Paragraph::new(Line::from(spans)),
            Rect { x: inner.x, y, width: inner.width, height: 1 },
        );
        y += 2;
    }

    // Divider between active character's Threads and Character Roster
    if y < bottom_y.saturating_sub(2) {
        draw_h_hairline(f.buffer_mut(), inner.x, y, inner.width);
        y += 1;
    }

    // 2. CHARACTERS roster (click to switch character + isolated thread)
    if y < bottom_y.saturating_sub(2) {
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(
                " CHARACTERS",
                theme::faint().add_modifier(Modifier::BOLD),
            ))),
            Rect { x: inner.x, y, width: inner.width, height: 1 },
        );
        y += 1;
    }

    let mut display_indices: Vec<usize> = app
        .models
        .iter()
        .enumerate()
        .filter(|(_, m)| !m.is_base)
        .map(|(i, _)| i)
        .collect();
    if display_indices.is_empty() && !app.models.is_empty() {
        display_indices.push(0);
    }

    let max_char_y = bottom_y.saturating_sub(2);
    for idx in display_indices {
        if y >= max_char_y {
            break;
        }
        let m = &app.models[idx];
        let is_active = idx == app.active_char_idx;
        let count = app.character_message_count(&m.id);
        let count_s = format!(" ({count})");
        let name_budget = (inner.width as usize)
            .saturating_sub(3 + count_s.len())
            .max(4);
        let name = if is_active && !app.spec.name.trim().is_empty() {
            app.spec.name.trim().to_string()
        } else if !m.name.trim().is_empty() {
            m.name.trim().to_string()
        } else {
            m.id.clone()
        };
        let shown = truncate_chars(&name, name_budget);
        let row_rect = Rect {
            x: inner.x,
            y,
            width: inner.width,
            height: 1,
        };
        app.hits.thread_char_rows.push((row_rect, idx));

        if is_active {
            let used = 3 + shown.chars().count() + count_s.len();
            let pad = (inner.width as usize).saturating_sub(used);
            f.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(
                        " ● ",
                        Style::default()
                            .fg(theme::CORAL)
                            .bg(theme::CORAL_BG)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        shown,
                        Style::default()
                            .fg(theme::TEXT)
                            .bg(theme::CORAL_BG)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        count_s,
                        Style::default().fg(theme::CORAL).bg(theme::CORAL_BG),
                    ),
                    Span::styled(" ".repeat(pad), Style::default().bg(theme::CORAL_BG)),
                ])),
                row_rect,
            );
        } else {
            f.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(" ○ ", theme::faint()),
                    Span::styled(shown, theme::muted()),
                    Span::styled(count_s, theme::faint()),
                ])),
                row_rect,
            );
        }
        y += 1;
    }

    // Subtle footer hint at bottom of rail
    let foot_y = bottom_y.saturating_sub(1);
    if foot_y > y {
        let hint = truncate_chars(" ^N new · ^B hide", inner.width as usize);
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(hint, theme::faint()))),
            Rect { x: inner.x, y: foot_y, width: inner.width, height: 1 },
        );
    }
}

fn render_live_chat_pane(f: &mut Frame, area: Rect, app: &mut App) {
    let term_h = f.area().height;
    let comp_text_w = area.width.saturating_sub(5).max(8) as usize;
    app.last_chat_composer_width = comp_text_w;
    let cur = app.composer_cursor.min(app.composer.len());
    let (wrapped_comp_lines, _) = wrap_composer_lines(
        "> ",
        &app.composer[..cur],
        &app.composer[cur..],
        comp_text_w,
    );
    let comp_h = composer_box_height(wrapped_comp_lines.len(), area.height, term_h);

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(6),        // Borderless zen conversation
            Constraint::Length(1),     // Faint hairline divider
            Constraint::Length(comp_h), // Auto-growing scrollable `> ` composer (3..=8 rows)
        ])
        .split(area);

    app.hits.chat_area = rows[0];
    draw_h_hairline(f.buffer_mut(), rows[1].x, rows[1].y, rows[1].width);
    app.hits.composer = rows[2];

    let inner = Rect {
        x: rows[0].x + 3,
        y: rows[0].y + 1,
        width: rows[0].width.saturating_sub(6),
        height: rows[0].height.saturating_sub(2),
    };

    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut think_line_positions: Vec<(usize, u16)> = Vec::new();
    let mut action_line_meta: Option<(usize, u16, u16, u16)> = None;

    if app.turns.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("● {} ready", app.active_character_id()),
            theme::mint(),
        )));
        lines.push(Line::from(""));
        for wl in wrap_text(
            "Type below to converse live, drag the 2D X/Y pad on the right to steer weights in real time,",
            inner.width as usize,
        ) {
            lines.push(Line::from(Span::styled(wl, theme::muted())));
        }
        for wl in wrap_text(
            "or press Ctrl+A for A/B Audition Split, Ctrl+K to switch characters, Ctrl+L for workspace tools.",
            inner.width as usize,
        ) {
            lines.push(Line::from(Span::styled(wl, theme::faint())));
        }
    } else {
        let last_asst = app.turns.iter().rposition(|t| t.role == "assistant");
        for (idx, turn) in app.turns.iter().enumerate() {
            if idx > 0 {
                lines.push(Line::from(""));
            }
            if app.chat_compacted_from > 0 && idx == app.chat_compacted_from {
                lines.push(Line::from(Span::styled(
                    "── earlier turns compacted from context ──",
                    theme::faint(),
                )));
                lines.push(Line::from(""));
            }
            if turn.role == "user" {
                lines.push(Line::from(Span::styled(turn.speaker.clone(), theme::muted())));
                lines.push(Line::from(""));
                for wline in wrap_text(&turn.content, inner.width as usize) {
                    lines.push(Line::from(Span::styled(wline, theme::text())));
                }
            } else if turn.role == "tool" {
                if let Some(badge) = &turn.badge {
                    let (icon, icon_st, pill_st) = if turn.is_error {
                        ("  ✗ ", theme::coral(), theme::badge_coral_soft())
                    } else if ToolRegistry::is_workspace_tool(&turn.speaker) {
                        ("  ⚙ ", theme::mint(), theme::badge_mint_soft())
                    } else {
                        ("  ⚙ ", theme::amber(), theme::badge_surface())
                    };
                    let shown = truncate_chars(badge, inner.width.saturating_sub(8) as usize);
                    lines.push(Line::from(vec![
                        Span::styled(icon, icon_st),
                        Span::styled(format!(" {shown} "), pill_st),
                    ]));
                } else {
                    let preview =
                        truncate_chars(&turn.content, inner.width.saturating_sub(14) as usize);
                    lines.push(Line::from(vec![
                        Span::styled("  ↳ ", theme::mint()),
                        Span::styled(format!("{} ", turn.speaker), theme::badge_surface()),
                        Span::styled(format!(" {preview}"), theme::muted()),
                    ]));
                }
            } else {
                // Header: ` <think N tok ▸ ^T>   <speaker>`
                let mut hdr = Vec::new();
                if turn.thinking_tokens > 0 || !turn.thinking.is_empty() {
                    let tok_n = turn.thinking_tokens.max(1);
                    let arrow = if app.show_thinking { "▾" } else { "▸" };
                    let pill_txt = format!(" <think {tok_n} tok {arrow} ^T> ");
                    let pw = pill_txt.chars().count() as u16;
                    think_line_positions.push((lines.len(), pw));
                    hdr.push(Span::styled(pill_txt, theme::badge_surface()));
                    hdr.push(Span::styled("  ", theme::canvas()));
                }
                hdr.push(Span::styled(turn.speaker.clone(), theme::muted()));
                if app.streaming_single && Some(idx) == last_asst {
                    let sp = SPINNER[app.spinner_tick % SPINNER.len()];
                    hdr.push(Span::styled(format!("  {sp} streaming"), theme::mint()));
                }
                lines.push(Line::from(hdr));

                if app.show_thinking && !turn.thinking.is_empty() {
                    lines.push(Line::from(""));
                    for tline in wrap_text(&turn.thinking, inner.width.saturating_sub(2) as usize) {
                        lines.push(Line::from(Span::styled(format!("  {tline}"), theme::faint())));
                    }
                }

                if !turn.tool_calls.is_empty() {
                    lines.push(Line::from(""));
                    for tc in &turn.tool_calls {
                        let args_preview =
                            truncate_chars(&tc.arguments, inner.width.saturating_sub(18) as usize);
                        lines.push(Line::from(vec![
                            Span::styled("  ⚙ ", theme::amber()),
                            Span::styled(format!(" {} ", tc.name), theme::badge_hot()),
                            Span::styled(format!(" {args_preview}"), theme::muted()),
                        ]));
                    }
                }

                if !turn.content.is_empty() {
                    lines.push(Line::from(""));
                    for wline in wrap_text(&turn.content, inner.width as usize) {
                        lines.push(Line::from(Span::styled(wline, theme::text())));
                    }
                }

                // Inline action pills on the latest assistant turn with honest `Ctrl+` labels
                if Some(idx) == last_asst && !app.streaming_single && !turn.content.is_empty() {
                    lines.push(Line::from(""));
                    let gold_label = if turn.pinned == Some("gold") {
                        " [✓ pinned gold] "
                    } else {
                        " [^G pin gold] "
                    };
                    let slop_label = if turn.pinned == Some("anti_slop") {
                        " [✓ anti-slop] "
                    } else {
                        " [^X anti-slop] "
                    };
                    let retake_label = " [^R retake] ";
                    let s_gold = Span::styled(gold_label, theme::badge_mint_soft());
                    let s_slop = Span::styled(slop_label, theme::badge_coral_soft());
                    let s_retake = Span::styled(retake_label, theme::badge_coral_soft());
                    let w_gold = s_gold.width() as u16;
                    let w_slop = s_slop.width() as u16;
                    let w_retake = s_retake.width() as u16;
                    action_line_meta = Some((lines.len(), w_gold, w_slop, w_retake));
                    lines.push(Line::from(vec![
                        s_gold,
                        Span::styled("  ", theme::canvas()),
                        s_slop,
                        Span::styled("  ", theme::canvas()),
                        s_retake,
                    ]));
                }
            }
        }
    }

    let total_lines = lines.len() as u16;
    let max_scroll = total_lines.saturating_sub(inner.height);
    let scroll_y = max_scroll.saturating_sub(app.chat_scroll.min(max_scroll));

    // Record exact hit rects for every visible `<think>` pill
    for (line_idx, pw) in think_line_positions {
        let li = line_idx as u16;
        if li >= scroll_y && li < scroll_y + inner.height {
            app.hits.think_pills.push(Rect {
                x: inner.x,
                y: inner.y + (li - scroll_y),
                width: pw,
                height: 1,
            });
        }
    }

    // Record exact hit rects for inline action pills
    if let Some((al, w_gold, w_slop, w_retake)) = action_line_meta {
        let al_u16 = al as u16;
        if al_u16 >= scroll_y && al_u16 < scroll_y + inner.height {
            let py = inner.y + (al_u16 - scroll_y);
            app.hits.btn_pin_gold = Rect {
                x: inner.x,
                y: py,
                width: w_gold,
                height: 1,
            };
            app.hits.btn_pin_slop = Rect {
                x: inner.x + w_gold + 2,
                y: py,
                width: w_slop,
                height: 1,
            };
            app.hits.btn_retake = Rect {
                x: inner.x + w_gold + 2 + w_slop + 2,
                y: py,
                width: w_retake,
                height: 1,
            };
        }
    }

    f.render_widget(
        Paragraph::new(lines).scroll((scroll_y, 0)).style(theme::canvas()),
        inner,
    );

    render_composer(f, rows[2], app);
}

fn render_ab_split_pane(f: &mut Frame, area: Rect, app: &mut App) {
    let term_h = f.area().height;
    let comp_text_w = area.width.saturating_sub(5).max(8) as usize;
    app.last_chat_composer_width = comp_text_w;
    let show_keep_bar = app.split.is_some() && app.composer.is_empty();
    let comp_h = if show_keep_bar {
        3
    } else {
        let cur = app.composer_cursor.min(app.composer.len());
        let (wl, _) = wrap_composer_lines(
            "> ",
            &app.composer[..cur],
            &app.composer[cur..],
            comp_text_w,
        );
        composer_box_height(wl.len(), area.height.saturating_sub(7), term_h)
    };

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),      // Clickable A/B Mode Selector bar + hairline
            Constraint::Length(4),      // Top prompt header
            Constraint::Length(1),      // Hairline
            Constraint::Min(6),         // A | B parallel columns
            Constraint::Length(1),      // Hairline
            Constraint::Length(comp_h), // Keep A/B bar or auto-growing composer
        ])
        .split(area);

    app.hits.chat_area = rows[3];

    // Row 0: Clickable A/B mode selector bar (`Unsteered vs Live` · `Snap A vs Live B` · `Char A vs Char B`)
    let compact_ab = rows[0].width < 68;
    let mode_y = rows[0].y;
    let mut cur_x = rows[0].x + 3;
    let mut mode_spans: Vec<Span<'static>> = Vec::new();
    for (i, mode) in AbMode::ALL.iter().enumerate() {
        let active = app.ab_mode == *mode;
        let lbl = if compact_ab {
            match mode {
                AbMode::BaseVsLive => " Unsteered ".to_string(),
                AbMode::SnapAVsLiveB => " Snap/Live ".to_string(),
                AbMode::CharAVsCharB => " Char A/B ".to_string(),
            }
        } else {
            format!(" {} ", mode.label())
        };
        let st = if active {
            theme::badge_coral_solid()
        } else {
            theme::badge_surface()
        };
        let sp = Span::styled(lbl, st);
        let w = sp.width() as u16;
        app.hits.btn_ab_modes[i] = Rect {
            x: cur_x,
            y: mode_y,
            width: w,
            height: 1,
        };
        mode_spans.push(sp);
        mode_spans.push(Span::styled(" ", theme::canvas()));
        cur_x = cur_x.saturating_add(w + 1);
    }

    // Contextual action pill on the right of the mode bar
    match app.ab_mode {
        AbMode::SnapAVsLiveB => {
            let lbl = if compact_ab {
                " [Pin A] ".to_string()
            } else {
                " [Pin Snap A] ".to_string()
            };
            let sp = Span::styled(lbl, theme::badge_mint_soft());
            let w = sp.width() as u16;
            mode_spans.push(Span::styled(" ", theme::canvas()));
            cur_x = cur_x.saturating_add(1);
            app.hits.btn_ab_action = Rect {
                x: cur_x,
                y: mode_y,
                width: w,
                height: 1,
            };
            mode_spans.push(sp);
        }
        AbMode::CharAVsCharB => {
            let a_id = app
                .ab_lane_a_model()
                .map(|m| m.id.as_str())
                .unwrap_or(&app.base_model_id);
            let lbl = format!(
                " [Char A: {} ▾] ",
                truncate_chars(a_id, if compact_ab { 10 } else { 16 })
            );
            let sp = Span::styled(lbl, theme::badge_mint_soft());
            let w = sp.width() as u16;
            mode_spans.push(Span::styled(" ", theme::canvas()));
            cur_x = cur_x.saturating_add(1);
            app.hits.btn_ab_action = Rect {
                x: cur_x,
                y: mode_y,
                width: w,
                height: 1,
            };
            mode_spans.push(sp);
        }
        AbMode::BaseVsLive => {}
    }

    f.render_widget(
        Paragraph::new(Line::from(mode_spans)).style(theme::canvas()),
        Rect {
            x: rows[0].x + 3,
            y: mode_y,
            width: rows[0].width.saturating_sub(4),
            height: 1,
        },
    );
    draw_h_hairline(f.buffer_mut(), rows[0].x, rows[0].y + 1, rows[0].width);

    // Top prompt
    let prompt_inner = Rect {
        x: rows[1].x + 3,
        y: rows[1].y,
        width: rows[1].width.saturating_sub(6),
        height: rows[1].height,
    };
    let prompt_text = app
        .split
        .as_ref()
        .map(|s| s.prompt.as_str())
        .or_else(|| {
            app.turns
                .iter()
                .rev()
                .find(|t| t.role == "user")
                .map(|t| t.content.as_str())
        })
        .unwrap_or("Send a prompt below to audition A vs B simultaneously.");
    let mut plines = vec![Line::from(Span::styled("you", theme::muted()))];
    for wl in wrap_text(prompt_text, prompt_inner.width as usize) {
        plines.push(Line::from(Span::styled(wl, theme::text())));
    }
    f.render_widget(Paragraph::new(plines).style(theme::canvas()), prompt_inner);
    draw_h_hairline(f.buffer_mut(), rows[2].x, rows[2].y, rows[2].width);

    // Side-by-side A | B split separated by 1 faint vertical hairline
    let half_w = rows[3].width / 2;
    let col_a = Rect {
        x: rows[3].x,
        y: rows[3].y,
        width: half_w,
        height: rows[3].height,
    };
    let div_x = rows[3].x + half_w;
    let col_b = Rect {
        x: div_x + 1,
        y: rows[3].y,
        width: rows[3].width.saturating_sub(half_w + 1),
        height: rows[3].height,
    };
    draw_v_hairline(f.buffer_mut(), div_x, rows[3].y, rows[3].height);

    let (px, py) = app.active_pad_xy();
    let pad_a_inner = Rect {
        x: col_a.x + 3,
        y: col_a.y + 1,
        width: col_a.width.saturating_sub(5),
        height: col_a.height.saturating_sub(2),
    };
    let pad_b_inner = Rect {
        x: col_b.x + 3,
        y: col_b.y + 1,
        width: col_b.width.saturating_sub(5),
        height: col_b.height.saturating_sub(2),
    };

    if let Some(sp) = &app.split {
        // Column A
        let mut la = vec![Line::from(vec![
            Span::styled(sp.a.label.clone(), theme::muted()),
            if sp.a.streaming {
                Span::styled(
                    format!("  {}", SPINNER[app.spinner_tick % SPINNER.len()]),
                    theme::faint(),
                )
            } else {
                Span::raw("")
            },
        ])];
        la.push(Line::from(""));
        if let Some(err) = &sp.a.error {
            la.push(Line::from(Span::styled(err.clone(), theme::coral())));
        } else {
            for wl in wrap_text(&sp.a.content, pad_a_inner.width as usize) {
                la.push(Line::from(Span::styled(wl, theme::muted())));
            }
        }
        f.render_widget(Paragraph::new(la).style(theme::canvas()), pad_a_inner);

        // Column B
        let mut lb = vec![Line::from(vec![
            Span::styled("● ", theme::mint()),
            Span::styled(sp.b.label.clone(), theme::coral_bold()),
            if sp.b.streaming {
                Span::styled(
                    format!("  {}", SPINNER[app.spinner_tick % SPINNER.len()]),
                    theme::mint(),
                )
            } else {
                Span::raw("")
            },
        ])];
        if sp.b.thinking_tokens > 0 || !sp.b.thinking.is_empty() {
            lb.push(Line::from(""));
            let arrow = if app.show_thinking { "▾" } else { "▸" };
            let pill = format!(" <think {} tok {arrow} ^T> ", sp.b.thinking_tokens.max(1));
            let pw = pill.chars().count() as u16;
            let py_pill = pad_b_inner.y + lb.len() as u16;
            if py_pill < pad_b_inner.y + pad_b_inner.height {
                app.hits.think_pills.push(Rect {
                    x: pad_b_inner.x,
                    y: py_pill,
                    width: pw,
                    height: 1,
                });
            }
            lb.push(Line::from(Span::styled(pill, theme::badge_surface())));
            if app.show_thinking && !sp.b.thinking.is_empty() {
                for tl in wrap_text(&sp.b.thinking, pad_b_inner.width as usize) {
                    lb.push(Line::from(Span::styled(tl, theme::faint())));
                }
            }
        }
        lb.push(Line::from(""));
        if let Some(err) = &sp.b.error {
            lb.push(Line::from(Span::styled(err.clone(), theme::coral())));
        } else {
            for wl in wrap_text(&sp.b.content, pad_b_inner.width as usize) {
                lb.push(Line::from(Span::styled(wl, theme::text())));
            }
        }
        f.render_widget(Paragraph::new(lb).style(theme::canvas()), pad_b_inner);
    } else {
        let (a_title, a_desc) = match app.ab_mode {
            AbMode::BaseVsLive => (
                format!("A · UNSTEERED ({})", app.base_model_id),
                "Unsteered model will stream here.".to_string(),
            ),
            AbMode::SnapAVsLiveB => {
                let (kx, ky) = app.active_pad.keys();
                let (sx, sy) = app
                    .ab_snap_a
                    .as_ref()
                    .map(|s| {
                        (
                            s.knobs.get(kx).copied().unwrap_or(0.0),
                            s.knobs.get(ky).copied().unwrap_or(0.0),
                        )
                    })
                    .unwrap_or((px, py));
                (
                    format!("A · SNAP ({sx:+.1}, {sy:+.1})"),
                    "Frozen snapshot knobs will stream here. Drag pad to diverge B!".to_string(),
                )
            }
            AbMode::CharAVsCharB => {
                let a_id = app
                    .ab_lane_a_model()
                    .map(|m| m.id.as_str())
                    .unwrap_or(&app.base_model_id);
                (
                    format!("A · {a_id}"),
                    format!("Character {a_id} will stream here."),
                )
            }
        };
        let la = vec![
            Line::from(Span::styled(a_title, theme::muted())),
            Line::from(""),
            Line::from(Span::styled(a_desc, theme::faint())),
        ];
        let lb = vec![
            Line::from(vec![
                Span::styled("● ", theme::mint()),
                Span::styled(
                    format!("B · LIVE ({px:+.1}, {py:+.1})"),
                    theme::coral_bold(),
                ),
            ]),
            Line::from(""),
            Line::from(Span::styled(
                "Active cartridge + live pad offsets will stream in parallel here.",
                theme::faint(),
            )),
        ];
        f.render_widget(Paragraph::new(la).style(theme::canvas()), pad_a_inner);
        f.render_widget(Paragraph::new(lb).style(theme::canvas()), pad_b_inner);
    }

    draw_h_hairline(f.buffer_mut(), rows[4].x, rows[4].y, rows[4].width);

    app.hits.composer = rows[5];
    if app.split.is_some() && app.composer.is_empty() {
        let bar_y = rows[5].y + 1;
        let x0 = rows[5].x + 3;
        let metric = format!(
            "drift {:.2} • slop {}%",
            app.telemetry.drift, app.telemetry.slop_pct
        );
        let sep = "  ·  ";
        let keep_a = "[1] Keep A";
        let keep_b = "[2] Keep B";
        let exit_s = "[^A] Exit Split";
        let line = Line::from(vec![
            Span::styled(metric.clone(), theme::mint()),
            Span::styled(sep, theme::faint()),
            Span::styled(keep_a, theme::text_bold()),
            Span::styled("   ", theme::canvas()),
            Span::styled(keep_b, theme::coral_bold()),
            Span::styled("   ", theme::canvas()),
            Span::styled(exit_s, theme::muted()),
        ]);
        let ax = x0 + metric.chars().count() as u16 + sep.chars().count() as u16;
        let bx = ax + keep_a.len() as u16 + 3;
        app.hits.btn_keep_a = Rect {
            x: ax,
            y: bar_y,
            width: keep_a.len() as u16,
            height: 1,
        };
        app.hits.btn_keep_b = Rect {
            x: bx,
            y: bar_y,
            width: keep_b.len() as u16,
            height: 1,
        };
        f.render_widget(
            Paragraph::new(line).style(theme::canvas()),
            Rect {
                x: x0,
                y: bar_y,
                width: rows[5].width.saturating_sub(4),
                height: 1,
            },
        );
    } else {
        render_composer(f, rows[5], app);
    }
}

fn render_composer(f: &mut Frame, area: Rect, app: &App) {
    let text_w = area.width.saturating_sub(5).max(8);
    let text_h = area.height.saturating_sub(2).max(1);
    let inner = Rect {
        x: area.x + 3,
        y: area.y + 1,
        width: text_w,
        height: text_h,
    };
    let focused = app.chat_focus == ChatFocus::Composer;
    let prompt_style = if focused {
        theme::coral_bold()
    } else {
        theme::muted()
    };

    if app.composer.is_empty() {
        let cursor_span = if focused {
            Span::styled("█", theme::coral())
        } else {
            Span::styled("  (Shift+Tab or click to type)", theme::faint())
        };
        let mut spans = vec![Span::styled("> ", prompt_style), cursor_span];
        if let Some(msg) = &app.status_msg {
            let max_m = (text_w as usize).saturating_sub(6);
            if max_m > 4 {
                spans.push(Span::styled(
                    format!("   {}", truncate_chars(msg, max_m)),
                    theme::faint(),
                ));
            }
        }
        f.render_widget(Paragraph::new(Line::from(spans)).style(theme::canvas()), inner);
        return;
    }

    let cur = app.composer_cursor.min(app.composer.len());
    let (lines, cursor_row) = wrap_composer_lines_styled(
        "> ",
        &app.composer[..cur],
        &app.composer[cur..],
        text_w as usize,
        focused,
        prompt_style,
        theme::text(),
        theme::coral(),
        theme::canvas(),
    );
    let total_lines = lines.len();
    let vis_rows = inner.height as usize;
    let scroll_y = composer_viewport_scroll(total_lines, vis_rows, cursor_row);
    f.render_widget(
        Paragraph::new(lines)
            .scroll((scroll_y, 0))
            .style(theme::canvas()),
        inner,
    );

    if let Some(ind) = scroll_indicator_text(scroll_y as usize, vis_rows, total_lines, cursor_row) {
        let ind_y = area.y + area.height.saturating_sub(1);
        let ind_w = ind.chars().count() as u16;
        if ind_y > inner.y && area.width > ind_w + 4 {
            f.render_widget(
                Paragraph::new(Line::from(Span::styled(ind, theme::faint())))
                    .style(theme::canvas()),
                Rect {
                    x: area.x + area.width.saturating_sub(ind_w + 2),
                    y: ind_y,
                    width: ind_w,
                    height: 1,
                },
            );
        }
    }
}

fn render_performance_rail(f: &mut Frame, area: Rect, app: &mut App) {
    let inner = Rect {
        x: area.x + 2,
        y: area.y + 1,
        width: area.width.saturating_sub(4),
        height: area.height.saturating_sub(2),
    };
    if inner.width < 18 || inner.height < 14 {
        return;
    }

    // 1. Obvious clickable Character Switcher pill ` ● <id> ▾ ` + `[+ New]` button
    let char_y = inner.y;
    let new_lbl = " [+ New] ";
    let new_w = new_lbl.chars().count() as u16;
    let max_sel_w = inner.width.saturating_sub(new_w + 1);
    let max_id_chars = max_sel_w.saturating_sub(6) as usize;
    let shown_id = truncate_chars(app.active_character_id(), max_id_chars.max(4));
    let sel_text = format!(" ● {shown_id} ▾ ");
    let sel_w = sel_text.chars().count() as u16;
    let new_x = inner.x + inner.width.saturating_sub(new_w);

    f.render_widget(
        Paragraph::new(Line::from(Span::styled(sel_text, theme::badge_mint_soft()))),
        Rect {
            x: inner.x,
            y: char_y,
            width: sel_w.min(max_sel_w),
            height: 1,
        },
    );
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(new_lbl, theme::badge_coral_soft()))),
        Rect {
            x: new_x,
            y: char_y,
            width: new_w,
            height: 1,
        },
    );
    app.hits.char_selector = Rect {
        x: inner.x,
        y: char_y,
        width: sel_w.min(max_sel_w),
        height: 1,
    };
    app.hits.btn_new_char = Rect {
        x: new_x,
        y: char_y,
        width: new_w,
        height: 1,
    };

    // Subtle switcher hint line
    let hint_y = inner.y + 1;
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            format!("^K switch · ^N new thread · v{}", app.char_version),
            theme::faint(),
        ))),
        Rect {
            x: inner.x,
            y: hint_y,
            width: inner.width,
            height: 1,
        },
    );

    // 2. 4 Tabbable Pad Tabs (`1·Tone` `2·Mind` `3·Stance` `4·Custom`, compact on narrow rails)
    let tabs_y = inner.y + 2;
    let compact_tabs = inner.width < 33;
    let mut tab_spans = Vec::new();
    let mut cur_x = inner.x;
    for (idx, tab) in PadTab::ALL.iter().enumerate() {
        let lbl = if compact_tabs {
            match tab {
                PadTab::Tone => "1·Tone",
                PadTab::Mind => "2·Mind",
                PadTab::Stance => "3·Stnc",
                PadTab::Custom => "4·Cust",
            }
        } else {
            tab.short_label()
        };
        let active = app.active_pad == *tab;
        let style = if active {
            theme::badge_coral_soft()
        } else {
            theme::faint()
        };
        let text = if active {
            format!(" {lbl} ")
        } else {
            lbl.to_string()
        };
        let w = text.chars().count() as u16;
        app.hits.pad_tabs[tab.index()] = Rect {
            x: cur_x,
            y: tabs_y,
            width: w,
            height: 1,
        };
        tab_spans.push(Span::styled(text, style));
        if idx + 1 < PadTab::ALL.len() {
            tab_spans.push(Span::styled(" ", theme::canvas()));
            cur_x = cur_x.saturating_add(w + 1);
        } else {
            cur_x = cur_x.saturating_add(w);
        }
    }
    f.render_widget(
        Paragraph::new(Line::from(tab_spans)),
        Rect {
            x: inner.x,
            y: tabs_y,
            width: inner.width,
            height: 1,
        },
    );

    // 3. Readable 4-pole 2D XY Pad + subtle overdrive `HOT` indicator
    let (xn, xp, yn, yp, x_axis, y_axis) =
        app.active_pad.axis_labels_for_trunk(&app.spec.custom_pad, &app.server_trunk);
    let y_top_y = if inner.height < 22 {
        tabs_y + 1
    } else {
        tabs_y + 2
    };
    let pad_top_y = y_top_y + 1;
    let (px, py) = app.active_pad_xy();
    let pad_hot = is_pad_overdrive(px, py);
    let multi_hot = app.is_multi_pad_overdrive();
    let total_r = app.total_knobs_norm();
    let hot_badge = if multi_hot {
        Some(format!(" HOT Σr={total_r:.1} "))
    } else if pad_hot {
        Some(" HOT ".to_string())
    } else {
        None
    };
    let x_short = truncate_chars(&title_case_axis(&x_axis), 8);
    let y_short = truncate_chars(&title_case_axis(&y_axis), 8);
    let coord_txt = format!("{x_short} {px:+.1} · {y_short} {py:+.1}");
    let extra_hot_row = hot_badge
        .as_ref()
        .is_some_and(|b| coord_txt.chars().count() + 1 + b.chars().count() > inner.width as usize);

    // Bottom rows after pad: ↓ Y- (1), ← X- ... X+ → (1), coords (1), optional multi-HOT row (0|1), div1 (1), eco (1), tel (1), div2 (1), footer (1)
    let bottom_reserved = if extra_hot_row { 9u16 } else { 8u16 };
    let min_pad_h = if inner.height < 20 { 5 } else { 7 };
    let pad_h = inner
        .y
        .saturating_add(inner.height)
        .saturating_sub(pad_top_y + bottom_reserved)
        .clamp(min_pad_h, 13);
    let pad_w = inner.width;

    // Above pad: centered `↑ <Y+ pole>` in high-contrast Coral/Ice
    let y_top_plain = format!("↑ {yp}");
    let y_top_pad = (pad_w as usize).saturating_sub(y_top_plain.chars().count()) / 2;
    f.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(" ".repeat(y_top_pad), theme::canvas()),
            Span::styled("↑ ", theme::coral_bold()),
            Span::styled(yp, theme::text_bold()),
        ])),
        Rect {
            x: inner.x,
            y: y_top_y,
            width: pad_w,
            height: 1,
        },
    );

    let pad_rect = Rect {
        x: inner.x,
        y: pad_top_y,
        width: pad_w,
        height: pad_h,
    };
    app.hits.pad_rect = pad_rect;
    render_xy_pad(
        f.buffer_mut(),
        pad_rect,
        px,
        py,
        app.chat_focus == ChatFocus::PadRail,
        pad_hot || multi_hot,
    );

    // Below pad: centered `↓ <Y- pole>` in high-contrast Mint/Ice
    let y_bot_y = pad_rect.y + pad_rect.height;
    let y_bot_plain = format!("↓ {yn}");
    let y_bot_pad = (pad_w as usize).saturating_sub(y_bot_plain.chars().count()) / 2;
    if y_bot_y < inner.y + inner.height {
        f.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(" ".repeat(y_bot_pad), theme::canvas()),
                Span::styled("↓ ", theme::mint_bold()),
                Span::styled(yn, theme::text()),
            ])),
            Rect {
                x: inner.x,
                y: y_bot_y,
                width: pad_w,
                height: 1,
            },
        );
    }

    // Below that: left-aligned `← <X- pole>` and right-aligned `<X+ pole> →` on the same row
    let x_poles_y = y_bot_y + 1;
    if x_poles_y < inner.y + inner.height {
        let half = (pad_w as usize).saturating_sub(3) / 2;
        let left_pole = truncate_chars(&xn, half.saturating_sub(2).max(4));
        let right_pole = truncate_chars(&xp, half.saturating_sub(2).max(4));
        let left_len = 2 + left_pole.chars().count();
        let right_len = right_pole.chars().count() + 2;
        let gap = (pad_w as usize).saturating_sub(left_len + right_len).max(1);
        f.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled("← ", theme::mint_bold()),
                Span::styled(left_pole, theme::text()),
                Span::styled(" ".repeat(gap), theme::canvas()),
                Span::styled(right_pole, theme::text()),
                Span::styled(" →", theme::coral_bold()),
            ])),
            Rect {
                x: inner.x,
                y: x_poles_y,
                width: pad_w,
                height: 1,
            },
        );
    }

    // Coordinate line: `<X-axis> +0.8 · <Y-axis> +1.5` + subtle warm coral-amber `HOT` badge
    let coord_y = x_poles_y + 1;
    if coord_y < inner.y + inner.height {
        let mut coord_spans = vec![Span::styled(coord_txt, theme::muted())];
        if !extra_hot_row {
            if let Some(ref badge) = hot_badge {
                coord_spans.push(Span::styled(" ", theme::canvas()));
                coord_spans.push(Span::styled(badge.clone(), theme::badge_hot()));
            }
        }
        f.render_widget(
            Paragraph::new(Line::from(coord_spans)),
            Rect {
                x: inner.x,
                y: coord_y,
                width: pad_w,
                height: 1,
            },
        );
    }

    let mut next_y = coord_y + 1;
    if extra_hot_row {
        if let Some(ref badge) = hot_badge {
            if next_y < inner.y + inner.height {
                let mut hot_spans = vec![Span::styled(badge.clone(), theme::badge_hot())];
                if multi_hot {
                    hot_spans.push(Span::styled(" ", theme::canvas()));
                    hot_spans.push(Span::styled("multi-pad overdrive", theme::muted()));
                }
                f.render_widget(
                    Paragraph::new(Line::from(hot_spans)),
                    Rect {
                        x: inner.x,
                        y: next_y,
                        width: pad_w,
                        height: 1,
                    },
                );
            }
        }
        next_y += 1;
    }

    // Subtle divider + quick clickable Economy selector
    let div1_y = next_y;
    if div1_y < inner.y + inner.height {
        draw_h_hairline(f.buffer_mut(), inner.x, div1_y, inner.width);
    }

    let eco_y = div1_y + 1;
    if eco_y < inner.y + inner.height {
        let eco_val = app.knobs.get("thinking_economy").copied().unwrap_or(0.0);
        let is_lush = eco_val < -0.2;
        let is_terse = eco_val > 0.35;
        let is_crisp = !is_lush && !is_terse;
        let s_lush = if is_lush { theme::badge_mint_soft() } else { theme::muted() };
        let s_crisp = if is_crisp { theme::badge_mint_soft() } else { theme::muted() };
        let s_terse = if is_terse { theme::badge_mint_soft() } else { theme::muted() };
        let prefix = "ECONOMY: ";
        let lbl_lush = if is_lush { "[lush]" } else { "lush" };
        let lbl_crisp = if is_crisp { "[crisp]" } else { "crisp" };
        let lbl_terse = if is_terse { "[terse]" } else { "terse" };
        let eco_line = Line::from(vec![
            Span::styled(prefix, theme::faint()),
            Span::styled(lbl_lush, s_lush),
            Span::styled("  ", theme::canvas()),
            Span::styled(lbl_crisp, s_crisp),
            Span::styled("  ", theme::canvas()),
            Span::styled(lbl_terse, s_terse),
        ]);
        f.render_widget(
            Paragraph::new(eco_line),
            Rect {
                x: inner.x,
                y: eco_y,
                width: inner.width,
                height: 1,
            },
        );
        let lx = inner.x + prefix.len() as u16;
        let cx = lx + lbl_lush.len() as u16 + 2;
        let tx = cx + lbl_crisp.len() as u16 + 2;
        app.hits.btn_eco_lush = Rect { x: lx, y: eco_y, width: lbl_lush.len() as u16, height: 1 };
        app.hits.btn_eco_crisp = Rect { x: cx, y: eco_y, width: lbl_crisp.len() as u16, height: 1 };
        app.hits.btn_eco_terse = Rect { x: tx, y: eco_y, width: lbl_terse.len() as u16, height: 1 };
    }

    // Live telemetry line: `48MB BF16 • 29.5 tok/s • kv 3.8k`
    let tel_y = eco_y + 1;
    if tel_y < inner.y + inner.height {
        let mb_str = if app.telemetry.cartridge_mb >= 1.0 {
            format!("{:.0}MB BF16", app.telemetry.cartridge_mb)
        } else if app.telemetry.cartridge_mb > 0.0 {
            format!("{:.1}MB BF16", app.telemetry.cartridge_mb)
        } else {
            "BF16 live".into()
        };
        let tps_str = if app.telemetry.tok_per_sec > 0.0 {
            if let Some(tpc) = app.telemetry.spec_tpc {
                format!("{:.1} tok/s ({:.1}×)", app.telemetry.tok_per_sec, tpc)
            } else {
                format!("{:.1} tok/s", app.telemetry.tok_per_sec)
            }
        } else {
            "-- tok/s".into()
        };
        let kv_str = if app.telemetry.kv_tokens >= 1000 {
            format!("{:.1}k", app.telemetry.kv_tokens as f64 / 1000.0)
        } else {
            format!("{}", app.telemetry.kv_tokens)
        };
        let tel_line = Line::from(vec![
            Span::styled(mb_str, theme::muted()),
            Span::styled(" • ", theme::faint()),
            Span::styled(tps_str, theme::mint()),
            Span::styled(" • kv ", theme::muted()),
            Span::styled(kv_str, theme::mint()),
        ]);
        f.render_widget(
            Paragraph::new(tel_line),
            Rect {
                x: inner.x,
                y: tel_y,
                width: inner.width,
                height: 1,
            },
        );
    }

    // Footer clickable pills: `^A A/B` · `^L Tools` (or `^L Tools (N)`) · `^E Export`
    let div2_y = tel_y + 1;
    if div2_y < inner.y + inner.height {
        draw_h_hairline(f.buffer_mut(), inner.x, div2_y, inner.width);
    }
    let foot_y = div2_y + 1;
    if foot_y < inner.y + inner.height {
        let ab_btn = if app.ab_split { "^A A/B*" } else { "^A A/B" };
        let enabled_tools = app.tools.enabled_count();
        let tools_btn = if enabled_tools > 0 {
            format!("^L Tools ({enabled_tools})")
        } else {
            "^L Tools".to_string()
        };
        let compact_foot = (ab_btn.chars().count() + tools_btn.chars().count() + 15) > inner.width as usize;
        let exp_btn = if compact_foot { "^E Exp" } else { "^E Export" };
        let sep = if compact_foot { " · " } else { " · " };
        let sep = if (ab_btn.chars().count() + tools_btn.chars().count() + exp_btn.chars().count() + 6)
            > inner.width as usize
        {
            " "
        } else {
            sep
        };
        let ab_style = if app.ab_split {
            theme::mint_bold()
        } else {
            theme::muted()
        };
        let tools_style = if enabled_tools > 0 {
            theme::mint_bold()
        } else {
            theme::muted()
        };
        let foot_line = Line::from(vec![
            Span::styled(ab_btn, ab_style),
            Span::styled(sep, theme::faint()),
            Span::styled(tools_btn.clone(), tools_style),
            Span::styled(sep, theme::faint()),
            Span::styled(exp_btn, theme::muted()),
        ]);
        f.render_widget(
            Paragraph::new(foot_line),
            Rect {
                x: inner.x,
                y: foot_y,
                width: inner.width,
                height: 1,
            },
        );
        let ab_w = ab_btn.chars().count() as u16;
        let sep_w = sep.chars().count() as u16;
        let tools_w = tools_btn.chars().count() as u16;
        let exp_w = exp_btn.chars().count() as u16;
        app.hits.btn_ab_toggle = Rect {
            x: inner.x,
            y: foot_y,
            width: ab_w,
            height: 1,
        };
        app.hits.btn_tools = Rect {
            x: inner.x + ab_w + sep_w,
            y: foot_y,
            width: tools_w,
            height: 1,
        };
        app.hits.btn_export = Rect {
            x: inner.x + ab_w + sep_w + tools_w + sep_w,
            y: foot_y,
            width: exp_w,
            height: 1,
        };
    }
}

/// Crisp 2D XY pad using Unicode dot-grid, central axes, and Coral-Rose crosshair.
fn render_xy_pad(buf: &mut Buffer, r: Rect, x: f32, y: f32, focused: bool, hot: bool) {
    if r.width < 5 || r.height < 5 {
        return;
    }
    let mid_x = r.x + r.width / 2;
    let mid_y = r.y + r.height / 2;
    let dot_style = Style::default().fg(theme::GRID_DOT).bg(theme::BG);
    let axis_style = Style::default()
        .fg(if focused { theme::MUTED } else { theme::GRID_AXIS })
        .bg(theme::BG);

    for row in r.y..r.y + r.height {
        for col in r.x..r.x + r.width {
            let (ch, st) = if col == mid_x && row == mid_y {
                ("┼", axis_style)
            } else if col == mid_x {
                ("│", axis_style)
            } else if row == mid_y {
                ("─", axis_style)
            } else if (col - r.x) % 2 == 0 {
                ("·", dot_style)
            } else {
                (" ", theme::canvas())
            };
            buf[(col, row)].set_symbol(ch).set_style(st);
        }
    }

    let nx = ((x.clamp(-2.0, 2.0) + 2.0) / 4.0).clamp(0.0, 1.0);
    let ny = (1.0 - (y.clamp(-2.0, 2.0) + 2.0) / 4.0).clamp(0.0, 1.0);
    let cx = r.x + (nx * (r.width - 1) as f32).round() as u16;
    let cy = r.y + (ny * (r.height - 1) as f32).round() as u16;

    let cross_style = if hot {
        Style::default()
            .fg(theme::AMBER)
            .bg(theme::BG)
            .add_modifier(Modifier::BOLD)
    } else {
        theme::coral_bold()
    };
    buf[(cx, cy)].set_symbol("╋").set_style(cross_style);

    // Coordinate label `(+0.8, +1.5)` placed cleanly inside active quadrant
    let coord = format!("({x:+.1}, {y:+.1})");
    let cw = coord.len() as u16;
    let ly = if cy + 1 < r.y + r.height {
        cy + 1
    } else {
        cy.saturating_sub(1).max(r.y)
    };
    let mut lx = cx
        .saturating_sub(cw / 2)
        .clamp(r.x, (r.x + r.width).saturating_sub(cw));
    if x > 0.05 && lx <= mid_x && mid_x + 1 + cw <= r.x + r.width {
        lx = mid_x + 1;
    } else if x < -0.05 && lx + cw > mid_x && mid_x >= r.x + cw {
        lx = mid_x - cw;
    }
    for (i, ch) in coord.chars().enumerate() {
        let col = lx + i as u16;
        if col < r.x + r.width {
            buf[(col, ly)].set_symbol(&ch.to_string()).set_style(theme::coral());
        }
    }
}

fn render_character_flow(f: &mut Frame, area: Rect, app: &mut App) {
    app.last_char_width = area.width;
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(10),   // Workbench body (adaptive 2-col or 3-col)
            Constraint::Length(1), // Faint hairline
            Constraint::Length(3), // Bottom action bar
        ])
        .split(area);

    let body = rows[0];
    if body.width >= 150 && app.show_char_agent {
        // Wide terminal 3-column workbench: Left (35%) | Middle (31%) | Right Agent (34%)
        let usable = body.width.saturating_sub(2);
        let left_w = ((usable as f32) * 0.35).round() as u16;
        let mid_w = ((usable as f32) * 0.31).round() as u16;
        let agent_w = usable.saturating_sub(left_w + mid_w);

        let left_area = Rect {
            x: body.x,
            y: body.y,
            width: left_w,
            height: body.height,
        };
        let div1_x = body.x + left_w;
        let mid_area = Rect {
            x: div1_x + 1,
            y: body.y,
            width: mid_w,
            height: body.height,
        };
        let div2_x = mid_area.x + mid_w;
        let agent_area = Rect {
            x: div2_x + 1,
            y: body.y,
            width: agent_w,
            height: body.height,
        };

        app.hits.char_left_pane = left_area;
        app.hits.char_right_pane = mid_area;
        app.hits.char_agent_pane = agent_area;

        draw_v_hairline(f.buffer_mut(), div1_x, body.y, body.height);
        draw_v_hairline(f.buffer_mut(), div2_x, body.y, body.height);
        render_character_left(f, left_area, app);
        render_character_right(f, mid_area, app, false);
        render_character_agent(f, agent_area, app, false);
    } else if body.width >= 150 {
        // Wide terminal with Agent column toggled OFF -> spacious 2-column workbench
        let half_w = body.width / 2;
        let left_area = Rect {
            x: body.x,
            y: body.y,
            width: half_w,
            height: body.height,
        };
        let div_x = body.x + half_w;
        let right_area = Rect {
            x: div_x + 1,
            y: body.y,
            width: body.width.saturating_sub(half_w + 1),
            height: body.height,
        };

        app.hits.char_left_pane = left_area;
        app.hits.char_right_pane = right_area;

        draw_v_hairline(f.buffer_mut(), div_x, body.y, body.height);
        render_character_left(f, left_area, app);
        render_character_right(f, right_area, app, false);
    } else {
        // Standard terminal (< 150, including 128x38):
        // Left (50%) ALWAYS stays visible so sliders/World update live;
        // Right (50%) hosts clickable 2-tab header: `[Anchors & UCE]` | `[✦ Inkblot]`.
        let half_w = body.width / 2;
        let left_area = Rect {
            x: body.x,
            y: body.y,
            width: half_w,
            height: body.height,
        };
        let div_x = body.x + half_w;
        let right_area = Rect {
            x: div_x + 1,
            y: body.y,
            width: body.width.saturating_sub(half_w + 1),
            height: body.height,
        };

        app.hits.char_left_pane = left_area;
        draw_v_hairline(f.buffer_mut(), div_x, body.y, body.height);
        render_character_left(f, left_area, app);

        let right_rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3), // Top margin + 2-tab bar + hairline
                Constraint::Min(7),    // Active tab body
            ])
            .split(right_area);

        render_character_right_tab_bar(f, right_rows[0], app);

        if app.char_agent_tab_open {
            app.hits.char_agent_pane = right_rows[1];
            render_character_agent(f, right_rows[1], app, true);
        } else {
            app.hits.char_right_pane = right_rows[1];
            render_character_right(f, right_rows[1], app, true);
        }
    }

    draw_h_hairline(f.buffer_mut(), rows[1].x, rows[1].y, rows[1].width);
    render_character_footer(f, rows[2], app);
}

fn render_character_right_tab_bar(f: &mut Frame, area: Rect, app: &mut App) {
    let tab_y = area.y + 1;
    let x0 = area.x + 3;
    let anchors_active = !app.char_agent_tab_open;
    let agent_active = app.char_agent_tab_open;

    let anchors_lbl = " [Anchors & UCE] ";
    let edit_count = app.agent_edit_count();
    let agent_lbl = if app.agent_streaming {
        let sp = SPINNER[app.spinner_tick % SPINNER.len()];
        format!(" [✦ Inkblot {sp}] ")
    } else if edit_count > 0 {
        format!(" [✦ Inkblot · {edit_count}] ")
    } else {
        " [✦ Inkblot] ".to_string()
    };

    let anchors_st = if anchors_active {
        if app.char_pane == CharPane::Right {
            theme::badge_coral_solid()
        } else {
            theme::badge_coral_soft()
        }
    } else {
        theme::badge_surface()
    };
    let agent_st = if agent_active {
        if app.char_pane == CharPane::Agent {
            theme::badge_coral_solid()
        } else {
            theme::badge_coral_soft()
        }
    } else if app.agent_streaming || edit_count > 0 {
        theme::badge_mint_soft()
    } else {
        theme::badge_surface()
    };

    let aw = anchors_lbl.chars().count() as u16;
    let gw = agent_lbl.chars().count() as u16;
    let sep = "  ";
    let sw = sep.len() as u16;

    app.hits.char_tab_anchors = Rect {
        x: x0,
        y: tab_y,
        width: aw,
        height: 1,
    };
    app.hits.char_tab_agent = Rect {
        x: x0 + aw + sw,
        y: tab_y,
        width: gw,
        height: 1,
    };

    let mut spans = vec![
        Span::styled(anchors_lbl, anchors_st),
        Span::styled(sep, theme::canvas()),
        Span::styled(agent_lbl, agent_st),
    ];
    let used = aw + sw + gw;
    if area.width.saturating_sub(6) > used + 8 {
        spans.push(Span::styled("   ^W", theme::faint()));
    }

    f.render_widget(
        Paragraph::new(Line::from(spans)).style(theme::canvas()),
        Rect {
            x: x0,
            y: tab_y,
            width: area.width.saturating_sub(4),
            height: 1,
        },
    );
    draw_h_hairline(f.buffer_mut(), area.x, area.y + 2, area.width);
}

fn render_character_left(f: &mut Frame, area: Rect, app: &mut App) {
    let hpad: u16 = if area.width < 58 { 2 } else { 3 };
    let inner = Rect {
        x: area.x + hpad,
        y: area.y + 1,
        width: area.width.saturating_sub(hpad * 2),
        height: area.height.saturating_sub(2),
    };
    let items = app.left_items();
    let is_focused = app.char_pane == CharPane::Left;
    let (pad_x_key, pad_y_key) = app.active_pad.keys();

    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut row_items: Vec<(usize, LeftItem)> = Vec::new();
    let mut slider_rows: Vec<(usize, u16, u16, &'static str)> = Vec::new();

    lines.push(Line::from(Span::styled(
        "RESTING IDENTITY & POLICY",
        if is_focused {
            theme::text_bold()
        } else {
            theme::muted()
        },
    )));
    lines.push(Line::from(""));

    let title_w: usize = if inner.width < 52 { 16 } else { 18 };
    let slider_w = inner
        .width
        .saturating_sub((title_w + 15) as u16)
        .clamp(8, 24) as usize;
    let slider_off_x = (2 + title_w + 1) as u16;
    let val_max_w = inner.width.saturating_sub(11) as usize;

    for (idx, item) in items.iter().enumerate() {
        let sel = is_focused && idx == app.left_cursor;
        let marker = if sel { "▸ " } else { "  " };
        let label_st = if sel {
            theme::coral_bold()
        } else {
            theme::text()
        };

        match item {
            LeftItem::Name => {
                row_items.push((lines.len(), item.clone()));
                lines.push(Line::from(vec![
                    Span::styled(marker, label_st),
                    Span::styled("Name   ", theme::muted()),
                    Span::styled(
                        truncate_chars(&app.spec.name, val_max_w),
                        if sel { theme::text_bold() } else { theme::text() },
                    ),
                ]));
            }
            LeftItem::Id => {
                row_items.push((lines.len(), item.clone()));
                lines.push(Line::from(vec![
                    Span::styled(marker, label_st),
                    Span::styled("ID     ", theme::muted()),
                    Span::styled(truncate_chars(&app.spec.id, val_max_w), theme::mint()),
                ]));
            }
            LeftItem::Description => {
                row_items.push((lines.len(), item.clone()));
                let desc = if app.spec.description.is_empty() {
                    "(click or Enter to add description)".to_string()
                } else {
                    truncate_chars(&app.spec.description, val_max_w)
                };
                lines.push(Line::from(vec![
                    Span::styled(marker, label_st),
                    Span::styled("Desc   ", theme::muted()),
                    Span::styled(
                        desc,
                        if app.spec.description.is_empty() {
                            theme::faint()
                        } else {
                            theme::muted()
                        },
                    ),
                ]));
                if !app.experimental_base {
                    lines.push(Line::from(""));
                }
            }
            LeftItem::Trunk => {
                let is_base = app.spec.target_trunk == "base";
                let instruct_st = if !is_base {
                    theme::badge_mint_soft()
                } else {
                    theme::faint()
                };
                let base_st = if is_base {
                    theme::badge_coral_soft()
                } else {
                    theme::faint()
                };
                let base_lbl = if is_base {
                    " Base (experimental) "
                } else {
                    " Base "
                };
                row_items.push((lines.len(), item.clone()));
                let mut trunk_spans = vec![
                    Span::styled(marker, label_st),
                    Span::styled("Trunk  ", theme::muted()),
                    Span::styled(" Instruct ", instruct_st),
                    Span::styled(" ", theme::canvas()),
                    Span::styled(base_lbl, base_st),
                ];
                if app.spec.target_trunk != app.server_trunk {
                    let srv_lbl = if app.server_trunk == "base" {
                        " server is Base "
                    } else {
                        " server is Instruct "
                    };
                    trunk_spans.push(Span::styled(" ", theme::canvas()));
                    trunk_spans.push(Span::styled(srv_lbl, theme::badge_hot()));
                }
                lines.push(Line::from(trunk_spans));
                if is_base {
                    let note = truncate_chars(
                        "0-step turn_stem; Instruct recommended for most characters",
                        val_max_w,
                    );
                    lines.push(Line::from(vec![
                        Span::styled("         ", theme::canvas()),
                        Span::styled(note, theme::faint()),
                    ]));
                }
                lines.push(Line::from(""));
            }
            LeftItem::Dial(key) => {
                let title = CORE_DIALS
                    .iter()
                    .chain(AGENT_POLICY_DIALS.iter())
                    .find(|(k, _, _, _)| k == key)
                    .map(|(_, t, _, _)| *t)
                    .unwrap_or(*key);
                let title_shown = truncate_chars(title, title_w);
                let val = app.spec.dial(key);
                let line_idx = lines.len();
                row_items.push((line_idx, item.clone()));
                slider_rows.push((line_idx, slider_off_x, slider_w as u16, *key));

                let mut spans = vec![
                    Span::styled(marker, label_st),
                    Span::styled(format!("{title_shown:<title_w$}"), label_st),
                    Span::styled(" ", theme::canvas()),
                ];
                spans.extend(spark_slider_spans(val, slider_w, sel));
                spans.push(Span::styled(format!(" {val:+4.1}"), theme::muted()));
                if *key == pad_x_key {
                    spans.push(Span::styled(" ", theme::canvas()));
                    spans.push(Span::styled("[X]", theme::badge_coral_soft()));
                } else if *key == pad_y_key {
                    spans.push(Span::styled(" ", theme::canvas()));
                    spans.push(Span::styled("[Y]", theme::badge_coral_soft()));
                }
                lines.push(Line::from(spans));
            }
            LeftItem::ToggleAgentPolicy => {
                lines.push(Line::from(""));
                let arrow = if app.show_agent_policy { "▾" } else { "▸" };
                row_items.push((lines.len(), item.clone()));
                lines.push(Line::from(vec![
                    Span::styled(marker, label_st),
                    Span::styled(
                        format!("{arrow} Agent / Tool Policy (4 dials)"),
                        if sel {
                            theme::coral_bold()
                        } else {
                            theme::muted()
                        },
                    ),
                ]));
            }
            LeftItem::Era => {
                lines.push(Line::from(Span::styled(
                    "─".repeat(inner.width as usize),
                    theme::hairline(),
                )));
                lines.push(Line::from(Span::styled("WORLD ENVELOPE", theme::muted())));
                row_items.push((lines.len(), item.clone()));
                lines.push(Line::from(vec![
                    Span::styled(marker, label_st),
                    Span::styled("Era: ", theme::faint()),
                    Span::styled(truncate_chars(&app.spec.world.era, val_max_w), theme::text()),
                ]));
            }
            LeftItem::Role => {
                let wrapped = wrap_text_first_second(
                    &app.spec.world.role,
                    inner.width.saturating_sub(8) as usize,
                    inner.width.saturating_sub(8) as usize,
                );
                for (wi, wl) in wrapped.into_iter().take(2).enumerate() {
                    row_items.push((lines.len(), item.clone()));
                    if wi == 0 {
                        lines.push(Line::from(vec![
                            Span::styled(marker, label_st),
                            Span::styled("Role: ", theme::faint()),
                            Span::styled(wl, theme::text()),
                        ]));
                    } else {
                        lines.push(Line::from(vec![
                            Span::styled("        ", theme::canvas()),
                            Span::styled(wl, theme::text()),
                        ]));
                    }
                }
            }
            LeftItem::FourthWall => {
                let fw_st = if app.spec.world.fourth_wall == "strict" {
                    theme::badge_coral_soft()
                } else {
                    theme::badge_mint_soft()
                };
                row_items.push((lines.len(), item.clone()));
                lines.push(Line::from(vec![
                    Span::styled(marker, label_st),
                    Span::styled("4th Wall: ", theme::faint()),
                    Span::styled(format!(" {} ", app.spec.world.fourth_wall), fw_st),
                ]));
            }
            LeftItem::Notes => {
                let wrapped = wrap_text_first_second(
                    &app.spec.world.notes,
                    inner.width.saturating_sub(9) as usize,
                    inner.width.saturating_sub(9) as usize,
                );
                for (wi, wl) in wrapped.into_iter().take(2).enumerate() {
                    row_items.push((lines.len(), item.clone()));
                    if wi == 0 {
                        lines.push(Line::from(vec![
                            Span::styled(marker, label_st),
                            Span::styled("Notes: ", theme::faint()),
                            Span::styled(wl, theme::muted()),
                        ]));
                    } else {
                        lines.push(Line::from(vec![
                            Span::styled("         ", theme::canvas()),
                            Span::styled(wl, theme::muted()),
                        ]));
                    }
                }
            }
            LeftItem::ToggleV2Fields => {
                let arrow = if app.show_v2_fields { "▾" } else { "▸" };
                let alts = app.spec.v2_extra.alternate_greetings.len();
                let lore = app.spec.v2_extra.lorebook_entry_count();
                row_items.push((lines.len(), item.clone()));
                lines.push(Line::from(vec![
                    Span::styled(marker, label_st),
                    Span::styled(
                        format!("{arrow} Character Card V2 Fields ({alts} alt · {lore} lore)"),
                        if sel {
                            theme::coral_bold()
                        } else {
                            theme::muted()
                        },
                    ),
                ]));
            }
            LeftItem::V2Personality => {
                row_items.push((lines.len(), item.clone()));
                lines.push(v2_field_line(
                    marker,
                    label_st,
                    "Personality: ",
                    &app.spec.v2_extra.personality,
                    inner.width,
                ));
            }
            LeftItem::V2Scenario => {
                row_items.push((lines.len(), item.clone()));
                lines.push(v2_field_line(
                    marker,
                    label_st,
                    "Scenario:    ",
                    &app.spec.v2_extra.scenario,
                    inner.width,
                ));
            }
            LeftItem::V2CreatorNotes => {
                row_items.push((lines.len(), item.clone()));
                lines.push(v2_field_line(
                    marker,
                    label_st,
                    "Notes(V2):   ",
                    &app.spec.v2_extra.creator_notes,
                    inner.width,
                ));
            }
            LeftItem::V2PostHistory => {
                row_items.push((lines.len(), item.clone()));
                lines.push(v2_field_line(
                    marker,
                    label_st,
                    "Post-Hist:   ",
                    &app.spec.v2_extra.post_history_instructions,
                    inner.width,
                ));
            }
            LeftItem::V2Creator => {
                row_items.push((lines.len(), item.clone()));
                lines.push(v2_field_line(
                    marker,
                    label_st,
                    "Creator:     ",
                    &app.spec.v2_extra.creator,
                    inner.width,
                ));
            }
            LeftItem::V2Version => {
                row_items.push((lines.len(), item.clone()));
                lines.push(v2_field_line(
                    marker,
                    label_st,
                    "Version:     ",
                    &app.spec.v2_extra.character_version,
                    inner.width,
                ));
            }
            LeftItem::V2CountsInfo => {
                row_items.push((lines.len(), item.clone()));
                let summary = format!(
                    "{} alt greetings · {} lorebook entries",
                    app.spec.v2_extra.alternate_greetings.len(),
                    app.spec.v2_extra.lorebook_entry_count()
                );
                lines.push(Line::from(vec![
                    Span::styled(marker, label_st),
                    Span::styled("Extras:      ", theme::faint()),
                    Span::styled(summary, theme::mint()),
                ]));
            }
        }
    }

    let max_scroll = (lines.len() as u16).saturating_sub(inner.height);
    // Keep keyboard-selected row visible if Left pane is focused.
    if is_focused {
        if let Some(sel_item) = items.get(app.left_cursor) {
            if let Some((sel_line, _)) = row_items.iter().find(|(_, it)| it == sel_item) {
                let sl = *sel_line as u16;
                if sl < app.left_scroll {
                    app.left_scroll = sl;
                } else if sl >= app.left_scroll.saturating_add(inner.height) {
                    app.left_scroll = sl.saturating_sub(inner.height.saturating_sub(1));
                }
            }
        }
    }
    let scroll_y = app.left_scroll.min(max_scroll);
    app.left_scroll = scroll_y;

    for (line_idx, item) in row_items {
        let li = line_idx as u16;
        if li >= scroll_y && li < scroll_y + inner.height {
            app.hits.char_left_rows.push((
                Rect {
                    x: inner.x,
                    y: inner.y + (li - scroll_y),
                    width: inner.width,
                    height: 1,
                },
                item,
            ));
        }
    }
    for (line_idx, off_x, w, key) in slider_rows {
        let li = line_idx as u16;
        if li >= scroll_y && li < scroll_y + inner.height {
            app.hits.char_sliders.push((
                Rect {
                    x: inner.x + off_x,
                    y: inner.y + (li - scroll_y),
                    width: w,
                    height: 1,
                },
                key,
            ));
        }
    }

    f.render_widget(
        Paragraph::new(lines).scroll((scroll_y, 0)).style(theme::canvas()),
        inner,
    );
}

fn v2_field_line(
    marker: &'static str,
    label_st: Style,
    label: &'static str,
    value: &str,
    width: u16,
) -> Line<'static> {
    let max_v = width.saturating_sub(label.len() as u16 + 3) as usize;
    let shown = if value.trim().is_empty() {
        "(empty)".to_string()
    } else {
        truncate_chars(value, max_v)
    };
    let st = if value.trim().is_empty() {
        theme::faint()
    } else {
        theme::text()
    };
    Line::from(vec![
        Span::styled(marker, label_st),
        Span::styled(label, theme::faint()),
        Span::styled(shown, st),
    ])
}

fn render_character_right(f: &mut Frame, area: Rect, app: &mut App, compact_top: bool) {
    let hpad: u16 = if area.width < 54 { 2 } else { 3 };
    let top_pad: u16 = if compact_top { 0 } else { 1 };
    let inner = Rect {
        x: area.x + hpad,
        y: area.y + top_pad,
        width: area.width.saturating_sub(hpad * 2),
        height: area.height.saturating_sub(top_pad + 1),
    };
    let items = app.right_items();
    let is_focused = app.char_pane == CharPane::Right;

    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut right_row_hits: Vec<(usize, u16, u16, RightItem)> = Vec::new();
    let mut anchor_del_hits: Vec<(usize, u16, u16, usize)> = Vec::new();

    lines.push(Line::from(Span::styled(
        "VOICE ANCHORS & UCE FINGERPRINT",
        if is_focused {
            theme::text_bold()
        } else {
            theme::muted()
        },
    )));
    lines.push(Line::from(""));

    // Clickable UCE / Voice section (opens searchable UCE Picker modal!)
    let uce_sel = is_focused && matches!(items.get(app.right_cursor), Some(RightItem::UceVoice));
    let uce_start_line = lines.len();
    lines.push(Line::from(vec![
        Span::styled(if uce_sel { "▸ " } else { "" }, theme::coral_bold()),
        Span::styled(
            "UCE / VOICE ",
            if uce_sel {
                theme::coral_bold()
            } else {
                theme::text_bold()
            },
        ),
        Span::styled(" [Search / Pick ▾] ", theme::badge_mint_soft()),
    ]));

    if app.spec.uce_pins.is_empty() && app.spec.uce_tags.is_empty() {
        lines.push(Line::from(Span::styled(
            "  (none — click or press Enter to pick voice archetypes / UCE concepts)",
            theme::faint(),
        )));
    } else {
        let mut cur_spans: Vec<Span<'static>> = Vec::new();
        let mut cur_w = 0usize;
        let max_pill_rows = 3usize;
        let mut pill_rows_emitted = 0usize;

        for pin in &app.spec.uce_pins {
            let short_pin = truncate_chars(pin, 24);
            let pill = format!(" ★ {short_pin} ");
            let pw = pill.chars().count();
            if cur_w > 0 && cur_w + 1 + pw > inner.width as usize {
                lines.push(Line::from(cur_spans));
                cur_spans = Vec::new();
                cur_w = 0;
                pill_rows_emitted += 1;
                if pill_rows_emitted >= max_pill_rows {
                    break;
                }
            }
            if cur_w > 0 {
                cur_spans.push(Span::styled(" ", theme::canvas()));
                cur_w += 1;
            }
            cur_spans.push(Span::styled(pill, theme::badge_coral_soft()));
            cur_w += pw;
        }
        if pill_rows_emitted < max_pill_rows {
            for tag in &app.spec.uce_tags {
                let short_tag = truncate_chars(tag, 22);
                let pill = format!(" [{short_tag}] ");
                let pw = pill.chars().count();
                if cur_w > 0 && cur_w + 1 + pw > inner.width as usize {
                    lines.push(Line::from(cur_spans));
                    cur_spans = Vec::new();
                    cur_w = 0;
                    pill_rows_emitted += 1;
                    if pill_rows_emitted >= max_pill_rows {
                        break;
                    }
                }
                if cur_w > 0 {
                    cur_spans.push(Span::styled(" ", theme::canvas()));
                    cur_w += 1;
                }
                cur_spans.push(Span::styled(pill, theme::badge_mint_soft()));
                cur_w += pw;
            }
        }
        if !cur_spans.is_empty() {
            lines.push(Line::from(cur_spans));
        }
    }
    for l in uce_start_line..lines.len() {
        right_row_hits.push((l, 0, inner.width, RightItem::UceVoice));
    }

    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled("DIALOGUE ANCHORS", theme::faint())));

    let add_gold_idx = items.iter().position(|it| matches!(it, RightItem::AddGold));
    let add_slop_idx = items
        .iter()
        .position(|it| matches!(it, RightItem::AddAntiSlop));

    for (idx, item) in items.iter().enumerate() {
        let sel = is_focused && idx == app.right_cursor;
        match item {
            RightItem::Sample(si) => {
                if let Some(s) = app.spec.samples.get(*si) {
                    let prefix_str = if s.is_gold() {
                        "[+ GOLD] "
                    } else {
                        "[- ANTI-SLOP] "
                    };
                    let prefix_style = if s.is_gold() {
                        theme::mint()
                    } else {
                        theme::coral()
                    };
                    let body_style = if s.is_gold() {
                        if sel {
                            theme::text_bold()
                        } else {
                            theme::text()
                        }
                    } else {
                        theme::anti_slop_strike()
                    };
                    let del_pill = " [×] ";
                    let del_w = del_pill.chars().count() as u16;
                    let quoted = format!("\"{}\"", s.reply);
                    let avail_w = inner.width.saturating_sub(2) as usize;
                    let marker_str = if sel { "▸ " } else { "" };
                    let first_avail = avail_w
                        .saturating_sub(marker_str.chars().count() + prefix_str.len() + del_w as usize + 1)
                        .max(10);
                    let mut wrapped = wrap_text_first_second(&quoted, first_avail, avail_w);
                    if wrapped.len() > 2 {
                        wrapped.truncate(2);
                        if let Some(last) = wrapped.last_mut() {
                            let trim_to = avail_w.saturating_sub(2).max(4);
                            let mut s: String = last.chars().take(trim_to).collect();
                            while s.ends_with(' ') || s.ends_with('"') {
                                s.pop();
                            }
                            s.push_str("…\"");
                            *last = s;
                        }
                    }
                    lines.push(Line::from(""));
                    for (li, wline) in wrapped.into_iter().enumerate() {
                        let line_idx = lines.len();
                        if li == 0 {
                            let used = marker_str.chars().count()
                                + prefix_str.len()
                                + wline.chars().count();
                            let pad_gap = (inner.width as usize)
                                .saturating_sub(used + del_w as usize)
                                .max(1);
                            let del_off = (used + pad_gap) as u16;
                            anchor_del_hits.push((line_idx, del_off, del_w, *si));
                            right_row_hits.push((
                                line_idx,
                                0,
                                del_off.min(inner.width),
                                RightItem::Sample(*si),
                            ));
                            lines.push(Line::from(vec![
                                Span::styled(marker_str, theme::coral_bold()),
                                Span::styled(prefix_str, prefix_style),
                                Span::styled(wline, body_style),
                                Span::styled(" ".repeat(pad_gap), theme::canvas()),
                                Span::styled(del_pill, theme::badge_surface()),
                            ]));
                        } else {
                            right_row_hits.push((line_idx, 0, inner.width, RightItem::Sample(*si)));
                            lines.push(Line::from(Span::styled(wline, body_style)));
                        }
                    }
                }
            }
            RightItem::AddGold => {
                let gold_sel = is_focused && add_gold_idx == Some(app.right_cursor);
                let slop_sel = is_focused && add_slop_idx == Some(app.right_cursor);
                let gst = if gold_sel {
                    theme::badge_coral_solid()
                } else {
                    theme::badge_mint_soft()
                };
                let sst = if slop_sel {
                    theme::badge_coral_solid()
                } else {
                    theme::badge_coral_soft()
                };
                lines.push(Line::from(""));
                let line_idx = lines.len();
                let g_txt = " [+ Add Gold] ";
                let s_txt = " [- Add Anti-Slop] ";
                let gw = g_txt.chars().count() as u16;
                let sw = s_txt.chars().count() as u16;
                right_row_hits.push((line_idx, 0, gw, RightItem::AddGold));
                right_row_hits.push((line_idx, gw + 2, sw, RightItem::AddAntiSlop));
                lines.push(Line::from(vec![
                    Span::styled(g_txt, gst),
                    Span::styled("  ", theme::canvas()),
                    Span::styled(s_txt, sst),
                ]));
            }
            RightItem::AddAntiSlop => {}
            RightItem::CustomEnabled => {
                lines.push(Line::from(Span::styled(
                    "─".repeat(inner.width as usize),
                    theme::hairline(),
                )));
                let state_s = if app.spec.custom_pad.enabled {
                    "ENABLED"
                } else {
                    "OFF"
                };
                let state_st = if app.spec.custom_pad.enabled {
                    theme::mint()
                } else {
                    theme::faint()
                };
                right_row_hits.push((lines.len(), 0, inner.width, RightItem::CustomEnabled));
                lines.push(Line::from(vec![
                    Span::styled(if sel { "▸ " } else { "" }, theme::coral_bold()),
                    Span::styled(
                        "4 · CUSTOM PAD  ",
                        if sel { theme::coral_bold() } else { theme::faint() },
                    ),
                    Span::styled(state_s, state_st),
                ]));
            }
            RightItem::CustomXLabel => {
                right_row_hits.push((lines.len(), 0, inner.width, RightItem::CustomXLabel));
                lines.push(Line::from(vec![
                    Span::styled(if sel { "▸ " } else { "  " }, theme::coral_bold()),
                    Span::styled("X Axis: ", theme::faint()),
                    Span::styled(app.spec.custom_pad.x_label.clone(), theme::text()),
                ]));
            }
            RightItem::CustomYLabel => {
                right_row_hits.push((lines.len(), 0, inner.width, RightItem::CustomYLabel));
                lines.push(Line::from(vec![
                    Span::styled(if sel { "▸ " } else { "  " }, theme::coral_bold()),
                    Span::styled("Y Axis: ", theme::faint()),
                    Span::styled(app.spec.custom_pad.y_label.clone(), theme::text()),
                ]));
            }
            RightItem::UceVoice => {}
        }
    }

    let max_scroll = (lines.len() as u16).saturating_sub(inner.height);
    if is_focused {
        if let Some(sel_item) = items.get(app.right_cursor) {
            if let Some((sel_line, _, _, _)) = right_row_hits.iter().find(|(_, _, _, it)| it == sel_item) {
                let sl = *sel_line as u16;
                if sl < app.right_scroll {
                    app.right_scroll = sl;
                } else if sl >= app.right_scroll.saturating_add(inner.height) {
                    app.right_scroll = sl.saturating_sub(inner.height.saturating_sub(1));
                }
            }
        }
    }
    let scroll_y = app.right_scroll.min(max_scroll);
    app.right_scroll = scroll_y;

    for (line_idx, off_x, w, idx) in anchor_del_hits {
        let li = line_idx as u16;
        if li >= scroll_y && li < scroll_y + inner.height {
            app.hits.char_anchor_deletes.push((
                Rect {
                    x: inner.x + off_x,
                    y: inner.y + (li - scroll_y),
                    width: w,
                    height: 1,
                },
                idx,
            ));
        }
    }
    for (line_idx, off_x, w, item) in right_row_hits {
        let li = line_idx as u16;
        if li >= scroll_y && li < scroll_y + inner.height {
            app.hits.char_right_rows.push((
                Rect {
                    x: inner.x + off_x,
                    y: inner.y + (li - scroll_y),
                    width: w,
                    height: 1,
                },
                item,
            ));
        }
    }

    f.render_widget(
        Paragraph::new(lines).scroll((scroll_y, 0)).style(theme::canvas()),
        inner,
    );
}

fn render_character_agent(f: &mut Frame, area: Rect, app: &mut App, compact_top: bool) {
    let term_h = f.area().height;
    let hpad: u16 = if area.width < 54 { 2 } else { 3 };
    let comp_text_w = area.width.saturating_sub(hpad * 2).max(8) as usize;
    app.last_agent_composer_width = comp_text_w;
    let cur = app.agent_composer_cursor.min(app.agent_composer.len());
    let (wrapped_agent_lines, _) = wrap_composer_lines(
        "▸ ",
        &app.agent_composer[..cur],
        &app.agent_composer[cur..],
        comp_text_w,
    );
    let comp_h = composer_box_height(wrapped_agent_lines.len(), area.height, term_h);

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(if compact_top { 2 } else { 3 }), // Header + quick action pill bar
            Constraint::Min(5),                                   // Scrollable Agent transcript
            Constraint::Length(1),                                // Faint hairline
            Constraint::Length(comp_h),                           // Auto-growing scrollable Agent composer (3..=8 rows)
        ])
        .split(area);

    let top_pad: u16 = if compact_top { 0 } else { 1 };
    let hdr_y = rows[0].y + top_pad;
    let act_y = hdr_y + 1;
    let hdr_x = rows[0].x + hpad;
    let hdr_w = rows[0].width.saturating_sub(hpad * 2).max(8);
    let inner = Rect {
        x: rows[1].x + hpad,
        y: rows[1].y,
        width: rows[1].width.saturating_sub(hpad * 2),
        height: rows[1].height.saturating_sub(1).max(1),
    };
    let is_focused = app.char_pane == CharPane::Agent;
    let edit_count = app.agent_edit_count();

    // Header: `✦ Inkblot (<inkling-2-mini|external · model|override>)`
    let status_tag = app.char_agent_status_tag();
    let tag_style = theme::faint();
    let mut hdr_spans = vec![
        Span::styled(
            "✦ Inkblot ",
            if is_focused {
                theme::coral_bold()
            } else {
                theme::text_bold()
            },
        ),
        Span::styled(format!("({status_tag})"), tag_style),
    ];
    if app.agent_streaming {
        let sp = SPINNER[app.spinner_tick % SPINNER.len()];
        hdr_spans.push(Span::styled(format!("  {sp} sculpting"), theme::mint()));
    } else if edit_count > 0 {
        hdr_spans.push(Span::styled(
            format!("  · {edit_count} edit{}", if edit_count == 1 { "" } else { "s" }),
            theme::mint(),
        ));
    }
    f.render_widget(
        Paragraph::new(Line::from(hdr_spans)).style(theme::canvas()),
        Rect { x: hdr_x, y: hdr_y, width: hdr_w, height: 1 },
    );

    // Pinned quick-action bar right under Inkblot header: unmistakable one-click Synth/Chat jump!
    if act_y < rows[0].y + rows[0].height {
        let char_disp = if app.spec.name.trim().is_empty() {
            app.active_character_id().to_string()
        } else {
            app.spec.name.trim().to_string()
        };
        if app.synthesizing {
            let sp = SPINNER[app.spinner_tick % SPINNER.len()];
            let lbl = truncate_chars(
                &format!("{sp} Synthesizing {char_disp}..."),
                hdr_w as usize,
            );
            f.render_widget(
                Paragraph::new(Line::from(Span::styled(lbl, theme::mint()))).style(theme::canvas()),
                Rect { x: hdr_x, y: act_y, width: hdr_w, height: 1 },
            );
        } else if app.dirty {
            let btn = " [^S Synthesize & Chat] ";
            let bw = (btn.chars().count() as u16).min(hdr_w);
            app.hits.btn_agent_synth_chat = Rect { x: hdr_x, y: act_y, width: bw, height: 1 };
            let mut spans = vec![Span::styled(btn, theme::badge_coral_solid())];
            if hdr_w > bw + 10 {
                spans.push(Span::styled("  unsaved draft ●", theme::muted()));
            }
            f.render_widget(
                Paragraph::new(Line::from(spans)).style(theme::canvas()),
                Rect { x: hdr_x, y: act_y, width: hdr_w, height: 1 },
            );
        } else {
            let short_name = truncate_chars(&char_disp, (hdr_w as usize).saturating_sub(20).max(8));
            let btn = format!(" [ → Chat with {short_name} (F2) ] ");
            let bw = (btn.chars().count() as u16).min(hdr_w);
            app.hits.btn_agent_chat_jump = Rect { x: hdr_x, y: act_y, width: bw, height: 1 };
            let btn_st = if app.just_synthesized_id.is_some() {
                theme::badge_mint_soft()
            } else {
                theme::badge_surface()
            };
            f.render_widget(
                Paragraph::new(Line::from(Span::styled(btn, btn_st))).style(theme::canvas()),
                Rect { x: hdr_x, y: act_y, width: hdr_w, height: 1 },
            );
        }
    }

    let mut lines: Vec<Line<'static>> = Vec::new();

    if app.is_agent_blocked_on_base() {
        for wl in wrap_text(
            "Inkblot needs tool calling — pass --agent-server <url> or run Studio on Instruct trunk.",
            inner.width as usize,
        ) {
            lines.push(Line::from(Span::styled(wl, theme::amber())));
        }
        lines.push(Line::from(""));
    }

    if app.agent_turns.is_empty() {
        for wl in wrap_text(
            "Chat with Inkblot (character creator agent) to sculpt this character live: dials, world, UCE voice, gold & anti-slop anchors, custom pad, V2 fields, and synthesis.",
            inner.width as usize,
        ) {
            lines.push(Line::from(Span::styled(wl, theme::muted())));
        }
        lines.push(Line::from(""));
        for tip in [
            "Try: \"Build a dry 1924 North Sea harbor pilot with 3 gold anchors and synthesize\"",
            "Try: \"Search UCE concepts for sharp literary prose and dial up candor\"",
            "Commands: /clear · Esc return to Left · ^W toggle Inkblot",
        ] {
            for wl in wrap_text(tip, inner.width as usize) {
                lines.push(Line::from(Span::styled(wl, theme::faint())));
            }
        }
    } else {
        let last_idx = app.agent_turns.len().saturating_sub(1);
        let mut need_gap = false;
        let mut prev_was_tool = false;
        for (idx, turn) in app.agent_turns.iter().enumerate() {
            if app.agent_compacted_from > 0 && idx == app.agent_compacted_from {
                if need_gap {
                    lines.push(Line::from(""));
                }
                lines.push(Line::from(Span::styled(
                    "── earlier turns compacted from context ──",
                    theme::faint(),
                )));
                need_gap = true;
                prev_was_tool = false;
            }
            if turn.role == "user" {
                if need_gap {
                    lines.push(Line::from(""));
                }
                lines.push(Line::from(Span::styled("you", theme::muted())));
                for wl in wrap_text(&turn.content, inner.width as usize) {
                    lines.push(Line::from(Span::styled(wl, theme::text())));
                }
                need_gap = true;
                prev_was_tool = false;
            } else if turn.role == "tool" {
                if need_gap && !prev_was_tool {
                    lines.push(Line::from(""));
                }
                let badge = turn.badge.as_deref().unwrap_or(&turn.speaker);
                let max_b = inner.width.saturating_sub(6) as usize;
                let shown = truncate_chars(badge, max_b);
                let (icon, icon_st, pill_st) = if turn.is_error {
                    ("  ✗ ", theme::coral(), theme::badge_coral_soft())
                } else if turn.speaker == "synthesize_character"
                    || ToolRegistry::is_workspace_tool(&turn.speaker)
                {
                    ("  ⚙ ", theme::mint(), theme::badge_mint_soft())
                } else if turn.mutated_spec {
                    ("  ⚙ ", theme::amber(), theme::badge_hot())
                } else {
                    ("  ⚙ ", theme::muted(), theme::badge_surface())
                };
                lines.push(Line::from(vec![
                    Span::styled(icon, icon_st),
                    Span::styled(format!(" {shown} "), pill_st),
                ]));
                need_gap = true;
                prev_was_tool = true;
            } else {
                // Assistant turn
                let is_streaming_this = app.agent_streaming && idx == last_idx;
                if turn.content.is_empty() && !is_streaming_this {
                    continue;
                }
                if need_gap {
                    lines.push(Line::from(""));
                }
                let mut ahdr = vec![
                    Span::styled("✦ ", theme::coral_bold()),
                    Span::styled(turn.speaker.clone(), theme::muted()),
                ];
                if is_streaming_this {
                    let sp = SPINNER[app.spinner_tick % SPINNER.len()];
                    ahdr.push(Span::styled(format!("  {sp} streaming"), theme::mint()));
                }
                lines.push(Line::from(ahdr));
                if !turn.content.is_empty() {
                    for wl in wrap_text(&turn.content, inner.width as usize) {
                        lines.push(Line::from(Span::styled(wl, theme::text())));
                    }
                }
                need_gap = true;
                prev_was_tool = false;
            }
        }
    }

    let total_lines = lines.len() as u16;
    let max_scroll = total_lines.saturating_sub(inner.height);
    let scroll_y = max_scroll.saturating_sub(app.agent_scroll.min(max_scroll));

    f.render_widget(
        Paragraph::new(lines).scroll((scroll_y, 0)).style(theme::canvas()),
        inner,
    );

    // Hairline + Auto-growing scrollable Agent composer
    draw_h_hairline(f.buffer_mut(), rows[2].x, rows[2].y, rows[2].width);
    app.hits.char_agent_composer = rows[3];
    let comp_inner = Rect {
        x: rows[3].x + hpad,
        y: rows[3].y + 1,
        width: rows[3].width.saturating_sub(hpad * 2).max(8),
        height: rows[3].height.saturating_sub(2).max(1),
    };
    let prompt_st = if is_focused {
        theme::coral_bold()
    } else {
        theme::muted()
    };
    if app.agent_composer.is_empty() {
        let mut comp_spans = vec![Span::styled("▸ ", prompt_st)];
        if is_focused {
            comp_spans.push(Span::styled("█", theme::coral()));
            let hint = truncate_chars(
                " Ask Inkblot to sculpt...",
                (comp_inner.width as usize).saturating_sub(3),
            );
            comp_spans.push(Span::styled(hint, theme::faint()));
        } else {
            let hint = truncate_chars(
                "Ask Inkblot to sculpt... (^W)",
                (comp_inner.width as usize).saturating_sub(2),
            );
            comp_spans.push(Span::styled(hint, theme::faint()));
        }
        f.render_widget(
            Paragraph::new(Line::from(comp_spans)).style(theme::canvas()),
            comp_inner,
        );
    } else {
        let cur = app.agent_composer_cursor.min(app.agent_composer.len());
        let (comp_lines, cursor_row) = wrap_composer_lines_styled(
            "▸ ",
            &app.agent_composer[..cur],
            &app.agent_composer[cur..],
            comp_inner.width as usize,
            is_focused,
            prompt_st,
            theme::text(),
            theme::coral(),
            theme::canvas(),
        );
        let total_lines = comp_lines.len();
        let vis_rows = comp_inner.height as usize;
        let comp_scroll = composer_viewport_scroll(total_lines, vis_rows, cursor_row);
        f.render_widget(
            Paragraph::new(comp_lines)
                .scroll((comp_scroll, 0))
                .style(theme::canvas()),
            comp_inner,
        );
        if let Some(ind) =
            scroll_indicator_text(comp_scroll as usize, vis_rows, total_lines, cursor_row)
        {
            let ind_y = rows[3].y + rows[3].height.saturating_sub(1);
            let ind_w = ind.chars().count() as u16;
            if ind_y > comp_inner.y && rows[3].width > ind_w + hpad + 2 {
                f.render_widget(
                    Paragraph::new(Line::from(Span::styled(ind, theme::faint())))
                        .style(theme::canvas()),
                    Rect {
                        x: rows[3].x + rows[3].width.saturating_sub(ind_w + hpad),
                        y: ind_y,
                        width: ind_w,
                        height: 1,
                    },
                );
            }
        }
    }
}

fn render_character_footer(f: &mut Frame, area: Rect, app: &mut App) {
    let y = area.y + 1;
    let x0 = area.x + 3;
    let synth_lbl = if app.synthesizing {
        let sp = SPINNER[app.spinner_tick % SPINNER.len()];
        format!("{sp} Synthesizing Cartridge...")
    } else if app.dirty {
        if area.width >= 140 {
            " [^S Synthesize & Chat ●] ".into()
        } else {
            " [^S Synth & Chat ●] ".into()
        }
    } else if area.width >= 140 {
        "[^S] Synthesize Cartridge → Chat".into()
    } else {
        "[^S] Synthesize → Chat".into()
    };
    let synth_st = if app.dirty && !app.synthesizing {
        theme::badge_coral_solid()
    } else {
        theme::coral_bold()
    };
    let import_lbl = "[I] Import V2";
    let export_lbl = "[^E] Export";
    let agent_on = if area.width >= 150 {
        app.show_char_agent
    } else {
        app.char_agent_tab_open
    };
    let agent_lbl = " [^W Inkblot] ";
    let agent_st = if agent_on {
        theme::badge_coral_soft()
    } else {
        theme::badge_surface()
    };

    let mut spans = vec![
        Span::styled(synth_lbl.clone(), synth_st),
        Span::styled("   ", theme::canvas()),
        Span::styled(import_lbl, theme::text()),
        Span::styled("   ", theme::canvas()),
        Span::styled(export_lbl, theme::muted()),
        Span::styled("   ", theme::canvas()),
        Span::styled(agent_lbl, agent_st),
    ];

    let sw = synth_lbl.chars().count() as u16;
    let iw = import_lbl.chars().count() as u16;
    let ew = export_lbl.chars().count() as u16;
    let gw = agent_lbl.chars().count() as u16;
    app.hits.btn_synth = Rect { x: x0, y, width: sw, height: 1 };
    app.hits.btn_import = Rect { x: x0 + sw + 3, y, width: iw, height: 1 };
    app.hits.btn_export = Rect { x: x0 + sw + 3 + iw + 3, y, width: ew, height: 1 };
    app.hits.btn_char_agent_toggle = Rect {
        x: x0 + sw + 3 + iw + 3 + ew + 3,
        y,
        width: gw,
        height: 1,
    };

    let used_w = sw + 3 + iw + 3 + ew + 3 + gw;
    let avail_w = area.width.saturating_sub(6);
    if let Some(msg) = &app.status_msg {
        let rem = avail_w.saturating_sub(used_w + 5) as usize;
        if rem > 4 {
            spans.push(Span::styled(
                format!("   · {}", truncate_chars(msg, rem)),
                theme::mint(),
            ));
        }
    } else if avail_w > used_w + 30 {
        spans.push(Span::styled(
            "   [Click/Drag] Dials · [Enter] Edit",
            theme::faint(),
        ));
    }

    f.render_widget(
        Paragraph::new(Line::from(spans)).style(theme::canvas()),
        Rect {
            x: x0,
            y,
            width: avail_w,
            height: 1,
        },
    );
}

fn render_export_modal(f: &mut Frame, area: Rect, app: &mut App, ex: &ExportModal) {
    let popup = centered_rect(area, 78, 16);
    f.render_widget(Clear, popup);
    fill_bg(f.buffer_mut(), popup, theme::MODAL_BG);
    draw_thin_frame(f.buffer_mut(), popup, theme::GRID_AXIS, theme::MODAL_BG);
    app.hits.modal_rect = popup;

    let inner = Rect {
        x: popup.x + 3,
        y: popup.y + 1,
        width: popup.width.saturating_sub(6),
        height: popup.height.saturating_sub(2),
    };
    let modal_bg = Style::default().fg(theme::TEXT).bg(theme::MODAL_BG);
    let muted_bg = Style::default().fg(theme::MUTED).bg(theme::MODAL_BG);

    // Format pills (clickable!)
    let fmt_y = inner.y + 2;
    let mut fmt_spans = vec![Span::styled("Format:  ", muted_bg)];
    let mut fx = inner.x + 9;
    for (i, fmt) in ExportFmt::ALL.iter().enumerate() {
        let st = if i == ex.format_idx {
            theme::badge_coral_solid()
        } else {
            Style::default().fg(theme::MUTED).bg(theme::SURFACE)
        };
        let txt = format!(" {} ", fmt.label());
        let w = txt.chars().count() as u16;
        app.hits.modal_hits.push((
            Rect { x: fx, y: fmt_y, width: w, height: 1 },
            ModalAction::ExportFormat(i),
        ));
        fmt_spans.push(Span::styled(txt, st));
        fmt_spans.push(Span::styled(" ", modal_bg));
        fx = fx.saturating_add(w + 1);
    }

    // Output path row (clickable to edit)
    app.hits.modal_hits.push((
        Rect { x: inner.x, y: inner.y + 4, width: inner.width, height: 1 },
        ModalAction::ExportEditPath,
    ));
    // Tier-B toggle row (clickable)
    app.hits.modal_hits.push((
        Rect { x: inner.x, y: inner.y + 5, width: inner.width, height: 1 },
        ModalAction::ExportToggleTierB,
    ));

    let active_knobs = app.effective_request_knobs();
    let knob_str = if active_knobs.is_empty() {
        "none (base adapter)".to_string()
    } else {
        active_knobs
            .iter()
            .map(|(k, v)| format!("{k}={v:+.1}"))
            .collect::<Vec<_>>()
            .join(", ")
    };

    let mut lines = vec![
        Line::from(vec![
            Span::styled(
                "EXPORT CARTRIDGE  ",
                Style::default()
                    .fg(theme::CORAL)
                    .bg(theme::MODAL_BG)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                app.active_character_id().to_string(),
                Style::default().fg(theme::MINT).bg(theme::MODAL_BG),
            ),
        ]),
        Line::from(""),
        Line::from(fmt_spans),
        Line::from(""),
        Line::from(vec![
            Span::styled("Output:  ", muted_bg),
            Span::styled(
                if ex.editing_path {
                    format!("{}█", ex.out_path)
                } else {
                    ex.out_path.clone()
                },
                if ex.editing_path {
                    Style::default()
                        .fg(theme::CORAL)
                        .bg(theme::MODAL_BG)
                        .add_modifier(Modifier::BOLD)
                } else {
                    modal_bg
                },
            ),
        ]),
        Line::from(vec![
            Span::styled("Tier-B:  ", muted_bg),
            Span::styled(
                if ex.include_tier_b {
                    "[x] include controllers/router"
                } else {
                    "[ ] Tier-A attention only (default)"
                },
                modal_bg,
            ),
        ]),
        Line::from(vec![
            Span::styled("Pads:    ", muted_bg),
            Span::styled(knob_str, Style::default().fg(theme::MINT).bg(theme::MODAL_BG)),
        ]),
        Line::from(""),
    ];

    let btn_y = inner.y + lines.len() as u16;
    let export_pill = " [Enter] Export ";
    let close_pill = " [Esc] Close ";
    let ew = export_pill.chars().count() as u16;
    let cw = close_pill.chars().count() as u16;
    app.hits.modal_hits.push((
        Rect { x: inner.x, y: btn_y, width: ew, height: 1 },
        ModalAction::Confirm,
    ));
    app.hits.modal_hits.push((
        Rect { x: inner.x + ew + 2, y: btn_y, width: cw, height: 1 },
        ModalAction::Close,
    ));
    lines.push(Line::from(vec![
        Span::styled(export_pill, theme::badge_coral_solid()),
        Span::styled("  ", modal_bg),
        Span::styled(close_pill, theme::badge_surface()),
    ]));

    if let Some(res) = &ex.result_msg {
        lines.push(Line::from(""));
        match res {
            Ok(msg) => lines.push(Line::from(Span::styled(
                format!("✓ {msg}"),
                Style::default()
                    .fg(theme::MINT)
                    .bg(theme::MODAL_BG)
                    .add_modifier(Modifier::BOLD),
            ))),
            Err(err) => lines.push(Line::from(Span::styled(
                format!("✗ {err}"),
                Style::default().fg(theme::CORAL).bg(theme::MODAL_BG),
            ))),
        }
    }

    f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn render_prompt_modal(f: &mut Frame, area: Rect, app: &mut App, pr: &PromptModal) {
    let popup_w = 74u16.min(area.width.saturating_sub(4));
    let inner_w = popup_w.saturating_sub(6).max(10) as usize;
    app.last_prompt_input_width = inner_w;

    let modal_bg = Style::default().fg(theme::TEXT).bg(theme::MODAL_BG);
    let muted_bg = Style::default().fg(theme::MUTED).bg(theme::MODAL_BG);
    let coral_bg = Style::default().fg(theme::CORAL).bg(theme::MODAL_BG);

    let cur = pr.cursor.min(pr.input.len());
    let (input_lines, cursor_row) = wrap_composer_lines_styled(
        "> ",
        &pr.input[..cur],
        &pr.input[cur..],
        inner_w,
        true,
        coral_bg,
        modal_bg,
        coral_bg,
        modal_bg,
    );
    let total_input_lines = input_lines.len();
    let max_input_h = if area.height < 22 { 3usize } else { 6usize };
    let input_h = total_input_lines.clamp(1, max_input_h) as u16;
    let err_rows: u16 = if pr.error.is_some() { 2 } else { 0 };
    // Frame top/bot (2) + title (1) + hint (1) + gap (1) + input (input_h) + gap (1) + buttons (1) + err_rows
    let popup_h = (2 + 3 + input_h + 2 + err_rows).min(area.height.saturating_sub(2));
    let popup = centered_rect(area, popup_w, popup_h);
    f.render_widget(Clear, popup);
    fill_bg(f.buffer_mut(), popup, theme::MODAL_BG);
    draw_thin_frame(f.buffer_mut(), popup, theme::GRID_AXIS, theme::MODAL_BG);
    app.hits.modal_rect = popup;

    let inner = Rect {
        x: popup.x + 3,
        y: popup.y + 1,
        width: popup.width.saturating_sub(6),
        height: popup.height.saturating_sub(2),
    };

    // Header: title + hint
    let hdr_lines = vec![
        Line::from(Span::styled(
            truncate_chars(&pr.title, inner.width as usize),
            coral_bg.add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            truncate_chars(&pr.hint, inner.width as usize),
            muted_bg,
        )),
    ];
    f.render_widget(
        Paragraph::new(hdr_lines).style(modal_bg),
        Rect {
            x: inner.x,
            y: inner.y,
            width: inner.width,
            height: 2.min(inner.height),
        },
    );

    // Cursor-following scrollable input viewport
    let input_y = inner.y + 3;
    let vis_input_h = input_h
        .min(inner.height.saturating_sub(5 + err_rows))
        .max(1);
    let scroll_y = composer_viewport_scroll(total_input_lines, vis_input_h as usize, cursor_row);
    f.render_widget(
        Paragraph::new(input_lines)
            .scroll((scroll_y, 0))
            .style(modal_bg),
        Rect {
            x: inner.x,
            y: input_y,
            width: inner.width,
            height: vis_input_h,
        },
    );

    // Optional scroll indicator on the spacer line below the input viewport
    let spacer_y = input_y + vis_input_h;
    if let Some(ind) =
        scroll_indicator_text(scroll_y as usize, vis_input_h as usize, total_input_lines, cursor_row)
    {
        let ind_w = ind.chars().count() as u16;
        if spacer_y < inner.y + inner.height && inner.width >= ind_w {
            f.render_widget(
                Paragraph::new(Line::from(Span::styled(ind, muted_bg))).style(modal_bg),
                Rect {
                    x: inner.x + inner.width.saturating_sub(ind_w),
                    y: spacer_y,
                    width: ind_w,
                    height: 1,
                },
            );
        }
    }

    // Buttons ALWAYS visible & clickable below the input viewport
    let btn_y = spacer_y + 1;
    if btn_y < inner.y + inner.height {
        let ok_pill = " [Enter] Confirm ";
        let esc_pill = " [Esc] Cancel ";
        let ow = ok_pill.chars().count() as u16;
        let cw = esc_pill.chars().count() as u16;
        app.hits.modal_hits.push((
            Rect { x: inner.x, y: btn_y, width: ow, height: 1 },
            ModalAction::Confirm,
        ));
        app.hits.modal_hits.push((
            Rect { x: inner.x + ow + 2, y: btn_y, width: cw, height: 1 },
            ModalAction::Close,
        ));
        f.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(ok_pill, theme::badge_coral_solid()),
                Span::styled("  ", modal_bg),
                Span::styled(esc_pill, theme::badge_surface()),
            ]))
            .style(modal_bg),
            Rect {
                x: inner.x,
                y: btn_y,
                width: inner.width,
                height: 1,
            },
        );
    }

    if let Some(err) = &pr.error {
        let err_y = btn_y + 2;
        if err_y < inner.y + inner.height {
            f.render_widget(
                Paragraph::new(Line::from(Span::styled(
                    format!("✗ {}", truncate_chars(err, inner.width.saturating_sub(2) as usize)),
                    coral_bg,
                )))
                .style(modal_bg),
                Rect {
                    x: inner.x,
                    y: err_y,
                    width: inner.width,
                    height: 1,
                },
            );
        }
    }
}

fn render_char_switcher_modal(f: &mut Frame, area: Rect, app: &mut App, cs: &CharSwitcherModal) {
    let h = (cs.rows.len() as u16 + 7).clamp(10, 22);
    let popup = centered_rect(area, 70, h);
    f.render_widget(Clear, popup);
    fill_bg(f.buffer_mut(), popup, theme::MODAL_BG);
    draw_thin_frame(f.buffer_mut(), popup, theme::GRID_AXIS, theme::MODAL_BG);
    app.hits.modal_rect = popup;

    let inner = Rect {
        x: popup.x + 3,
        y: popup.y + 1,
        width: popup.width.saturating_sub(6),
        height: popup.height.saturating_sub(2),
    };
    let modal_bg = Style::default().fg(theme::TEXT).bg(theme::MODAL_BG);
    let muted_bg = Style::default().fg(theme::MUTED).bg(theme::MODAL_BG);

    let mut lines = vec![
        Line::from(vec![
            Span::styled(
                "CHARACTER SWITCHER  ",
                Style::default()
                    .fg(theme::CORAL)
                    .bg(theme::MODAL_BG)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("({} loaded)", app.models.len()),
                Style::default().fg(theme::MINT).bg(theme::MODAL_BG),
            ),
        ]),
        Line::from(Span::styled(
            "Click or use ↑/↓ + Enter to switch active character / base model:",
            muted_bg,
        )),
        Line::from(""),
    ];

    for (row_idx, row) in cs.rows.iter().enumerate() {
        let sel = row_idx == cs.cursor;
        let line_y = inner.y + lines.len() as u16;
        if line_y + 2 >= inner.y + inner.height {
            break;
        }
        app.hits.modal_hits.push((
            Rect { x: inner.x, y: line_y, width: inner.width, height: 1 },
            ModalAction::SelectCharRow(row_idx),
        ));
        let marker = if sel { "▸ " } else { "  " };
        match row {
            CharSwitcherRow::Model(mi) => {
                if let Some(m) = app.models.get(*mi) {
                    let is_active = *mi == app.active_char_idx;
                    let dot = if is_active { "● " } else { "  " };
                    let mb = if m.is_base {
                        "base model".to_string()
                    } else if m.param_bytes > 0 {
                        format!("{:.1} MB", m.param_bytes as f64 / (1024.0 * 1024.0))
                    } else {
                        "spec".to_string()
                    };
                    let name_shown = truncate_chars(&m.name, 26);
                    let id_shown = truncate_chars(&m.id, 22);
                    let st = if sel {
                        Style::default()
                            .fg(theme::TEXT)
                            .bg(theme::SURFACE)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        modal_bg
                    };
                    lines.push(Line::from(vec![
                        Span::styled(marker, Style::default().fg(theme::CORAL).bg(theme::MODAL_BG)),
                        Span::styled(
                            dot,
                            Style::default().fg(theme::MINT).bg(if sel {
                                theme::SURFACE
                            } else {
                                theme::MODAL_BG
                            }),
                        ),
                        Span::styled(format!("{name_shown:<26} "), st),
                        Span::styled(
                            format!("{id_shown:<22} "),
                            Style::default().fg(theme::MINT).bg(if sel {
                                theme::SURFACE
                            } else {
                                theme::MODAL_BG
                            }),
                        ),
                        Span::styled(
                            mb,
                            Style::default().fg(theme::MUTED).bg(if sel {
                                theme::SURFACE
                            } else {
                                theme::MODAL_BG
                            }),
                        ),
                    ]));
                }
            }
            CharSwitcherRow::NewCharacter => {
                let st = if sel {
                    theme::badge_coral_solid()
                } else {
                    theme::badge_coral_soft()
                };
                lines.push(Line::from(vec![
                    Span::styled(marker, Style::default().fg(theme::CORAL).bg(theme::MODAL_BG)),
                    Span::styled(" [+ New Character] ", st),
                ]));
            }
        }
    }

    lines.push(Line::from(""));
    let close_y = inner.y + lines.len() as u16;
    let del_pill = " [d] Delete ";
    let close_pill = " [Esc] Close ";
    let dw = del_pill.chars().count() as u16;
    let cw = close_pill.chars().count() as u16;
    let can_delete_cur = matches!(
        cs.rows.get(cs.cursor),
        Some(CharSwitcherRow::Model(mi))
            if app.models.get(*mi).is_some_and(|m| !m.is_base && m.id != "base" && m.id != "__base__")
    );
    app.hits.modal_hits.push((
        Rect {
            x: inner.x,
            y: close_y,
            width: dw,
            height: 1,
        },
        ModalAction::RequestDeleteCharRow(cs.cursor),
    ));
    app.hits.modal_hits.push((
        Rect {
            x: inner.x + dw + 2,
            y: close_y,
            width: cw,
            height: 1,
        },
        ModalAction::Close,
    ));
    let del_style = if can_delete_cur {
        theme::badge_coral_soft()
    } else {
        theme::badge_surface()
    };
    lines.push(Line::from(vec![
        Span::styled(del_pill, del_style),
        Span::styled("  ", modal_bg),
        Span::styled(close_pill, theme::badge_surface()),
        Span::styled("   ↑/↓ · Enter switch · d / Del delete", muted_bg),
    ]));

    f.render_widget(Paragraph::new(lines), inner);
}

fn render_confirm_delete_char_modal(
    f: &mut Frame,
    area: Rect,
    app: &mut App,
    id: &str,
    name: &str,
) {
    let popup_w = 68u16.min(area.width.saturating_sub(4));
    let popup_h = 8u16.min(area.height.saturating_sub(2));
    let popup = centered_rect(area, popup_w, popup_h);
    f.render_widget(Clear, popup);
    fill_bg(f.buffer_mut(), popup, theme::MODAL_BG);
    draw_thin_frame(f.buffer_mut(), popup, theme::GRID_AXIS, theme::MODAL_BG);
    app.hits.modal_rect = popup;

    let inner = Rect {
        x: popup.x + 3,
        y: popup.y + 1,
        width: popup.width.saturating_sub(6),
        height: popup.height.saturating_sub(2),
    };

    let modal_bg = Style::default().fg(theme::TEXT).bg(theme::MODAL_BG);
    let muted_bg = Style::default().fg(theme::MUTED).bg(theme::MODAL_BG);
    let coral_bg = Style::default().fg(theme::CORAL).bg(theme::MODAL_BG);

    let mut lines = Vec::new();
    lines.push(Line::from(Span::styled(
        "Delete Character",
        coral_bg.add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(Span::styled(
        truncate_chars(
            &format!("Delete character '{name}' ({id})?"),
            inner.width as usize,
        ),
        modal_bg.add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        truncate_chars(
            &format!("Removes {id}/ from characters directory on disk."),
            inner.width as usize,
        ),
        muted_bg,
    )));
    lines.push(Line::from(""));

    let btn_y = inner.y + lines.len() as u16;
    let del_pill = " [y] Delete ";
    let esc_pill = " [Esc] Cancel ";
    let dw = del_pill.chars().count() as u16;
    let ew = esc_pill.chars().count() as u16;
    if btn_y < inner.y + inner.height {
        app.hits.modal_hits.push((
            Rect { x: inner.x, y: btn_y, width: dw, height: 1 },
            ModalAction::ConfirmDeleteChar,
        ));
        app.hits.modal_hits.push((
            Rect { x: inner.x + dw + 2, y: btn_y, width: ew, height: 1 },
            ModalAction::Close,
        ));
    }
    lines.push(Line::from(vec![
        Span::styled(del_pill, theme::badge_coral_solid()),
        Span::styled("  ", modal_bg),
        Span::styled(esc_pill, theme::badge_surface()),
    ]));

    f.render_widget(Paragraph::new(lines).style(modal_bg), inner);
}

fn render_uce_picker_modal(f: &mut Frame, area: Rect, app: &mut App, up: &UcePickerModal) {
    let popup = centered_rect(area, 86, 26);
    f.render_widget(Clear, popup);
    fill_bg(f.buffer_mut(), popup, theme::MODAL_BG);
    draw_thin_frame(f.buffer_mut(), popup, theme::GRID_AXIS, theme::MODAL_BG);
    app.hits.modal_rect = popup;

    let inner = Rect {
        x: popup.x + 3,
        y: popup.y + 1,
        width: popup.width.saturating_sub(6),
        height: popup.height.saturating_sub(2),
    };
    let modal_bg = Style::default().fg(theme::TEXT).bg(theme::MODAL_BG);
    let muted_bg = Style::default().fg(theme::MUTED).bg(theme::MODAL_BG);

    let concept_status = if up.all_concepts.is_empty() {
        "8 archetypes (labels.csv not found — set INKPOT_UCE_DIR for 3,964 concepts)".to_string()
    } else {
        format!(
            "8 archetypes + {} language_structure concepts · {} match(es)",
            up.all_concepts.len(),
            up.filtered.len()
        )
    };

    let mut lines = vec![
        Line::from(vec![
            Span::styled(
                "UCE / VOICE PICKER  ",
                Style::default()
                    .fg(theme::CORAL)
                    .bg(theme::MODAL_BG)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("({} pinned)", app.spec.uce_pins.len()),
                Style::default().fg(theme::MINT).bg(theme::MODAL_BG),
            ),
        ]),
        Line::from(Span::styled(concept_status, muted_bg)),
        Line::from(vec![
            Span::styled("Filter: ", muted_bg),
            Span::styled(up.query.clone(), modal_bg),
            Span::styled("█", Style::default().fg(theme::CORAL).bg(theme::MODAL_BG)),
        ]),
        Line::from(Span::styled(
            "─".repeat(inner.width as usize),
            Style::default().fg(theme::HAIRLINE).bg(theme::MODAL_BG),
        )),
    ];

    // Reserve 2 bottom rows for blank + footer buttons
    let list_h = inner.height.saturating_sub(lines.len() as u16 + 2) as usize;
    let mut scroll = up.scroll;
    if up.cursor >= scroll + list_h && list_h > 0 {
        scroll = up.cursor + 1 - list_h;
    } else if up.cursor < scroll {
        scroll = up.cursor;
    }

    let visible_end = (scroll + list_h).min(up.filtered.len());
    for idx in scroll..visible_end {
        let row = &up.filtered[idx];
        let sel = idx == up.cursor;
        let pin = row.pin_value();
        let checked = app.spec.uce_pins.iter().any(|p| p == pin);
        let line_y = inner.y + lines.len() as u16;
        app.hits.modal_hits.push((
            Rect { x: inner.x, y: line_y, width: inner.width, height: 1 },
            ModalAction::ToggleUceRow(idx),
        ));
        let row_bg = if sel { theme::SURFACE } else { theme::MODAL_BG };
        let marker = if sel { "▸ " } else { "  " };
        let box_s = if checked { "[x] " } else { "[ ] " };
        let box_st = if checked {
            Style::default()
                .fg(theme::MINT)
                .bg(row_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(theme::MUTED).bg(row_bg)
        };
        match row {
            UcePickerRow::Archetype(name) => {
                lines.push(Line::from(vec![
                    Span::styled(marker, Style::default().fg(theme::CORAL).bg(row_bg)),
                    Span::styled(box_s, box_st),
                    Span::styled(" ARCHETYPE ", theme::badge_coral_soft()),
                    Span::styled(
                        format!(" {name}"),
                        Style::default()
                            .fg(theme::TEXT)
                            .bg(row_bg)
                            .add_modifier(Modifier::BOLD),
                    ),
                ]));
            }
            UcePickerRow::Concept { id, label, .. } => {
                let max_l = inner.width.saturating_sub(18) as usize;
                let shown = truncate_chars(label, max_l);
                lines.push(Line::from(vec![
                    Span::styled(marker, Style::default().fg(theme::CORAL).bg(row_bg)),
                    Span::styled(box_s, box_st),
                    Span::styled(
                        format!("[{id}] "),
                        Style::default().fg(theme::MINT).bg(row_bg),
                    ),
                    Span::styled(shown, Style::default().fg(theme::TEXT).bg(row_bg)),
                ]));
            }
        }
    }

    if up.filtered.is_empty() {
        lines.push(Line::from(Span::styled("  (no matching concepts)", muted_bg)));
    }

    while lines.len() + 2 < inner.height as usize {
        lines.push(Line::from(""));
    }
    lines.push(Line::from(""));
    let foot_y = inner.y + lines.len() as u16;
    let done_pill = " [Esc] Done ";
    let dw = done_pill.chars().count() as u16;
    app.hits.modal_hits.push((
        Rect { x: inner.x, y: foot_y, width: dw, height: 1 },
        ModalAction::Close,
    ));
    lines.push(Line::from(vec![
        Span::styled(done_pill, theme::badge_coral_solid()),
        Span::styled(
            "   [Click / Enter / Space] Toggle pin  ·  Type to fuzzy filter",
            muted_bg,
        ),
    ]));

    f.render_widget(Paragraph::new(lines), inner);
}

fn render_tools_modal(f: &mut Frame, area: Rect, app: &mut App, tm: &ToolsModal) {
    let desired_h = (app.tools.entries.len() as u16 + 11).clamp(16, 26);
    let popup = centered_rect(area, 82, desired_h);
    f.render_widget(Clear, popup);
    fill_bg(f.buffer_mut(), popup, theme::MODAL_BG);
    draw_thin_frame(f.buffer_mut(), popup, theme::GRID_AXIS, theme::MODAL_BG);
    app.hits.modal_rect = popup;

    let inner = Rect {
        x: popup.x + 3,
        y: popup.y + 1,
        width: popup.width.saturating_sub(6),
        height: popup.height.saturating_sub(2),
    };
    let modal_bg = Style::default().fg(theme::TEXT).bg(theme::MODAL_BG);
    let muted_bg = Style::default().fg(theme::MUTED).bg(theme::MODAL_BG);
    let mint_bg = Style::default().fg(theme::MINT).bg(theme::MODAL_BG);

    let ws_raw = app.tools.workspace_display();
    let ws_budget = inner.width.saturating_sub(12) as usize;
    let ws_shown = truncate_left_chars(&ws_raw, ws_budget);

    let mut lines = vec![
        Line::from(vec![
            Span::styled(
                "TOOLS & WORKSPACE  ",
                Style::default()
                    .fg(theme::CORAL)
                    .bg(theme::MODAL_BG)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "({} enabled · max {MAX_TOOL_ROUNDS} rounds/turn)",
                    app.tools.enabled_count()
                ),
                mint_bg,
            ),
        ]),
        Line::from(vec![
            Span::styled("Workspace: ", muted_bg),
            Span::styled(ws_shown, modal_bg),
        ]),
    ];

    if app.server_trunk == "base" {
        lines.push(Line::from(Span::styled(
            truncate_chars(
                "Workspace tools require Instruct trunk (Base trunk is dialogue-only).",
                inner.width as usize,
            ),
            Style::default()
                .fg(theme::AMBER)
                .bg(theme::MODAL_BG)
                .add_modifier(Modifier::BOLD),
        )));
    }

    // Quick clickable preset buttons row
    let preset_y = inner.y + lines.len() as u16;
    let compact_presets = inner.width < 72;
    let pi4_lbl = if compact_presets {
        " [pi 4] "
    } else if app.tools.allow_bash {
        " [pi 4: read/write/edit/bash] "
    } else {
        " [pi 4: read/write/edit] "
    };
    let ro_lbl = if compact_presets {
        " [Read-Only] "
    } else {
        " [Read-Only: read/ls/find/grep] "
    };
    let off_lbl = " [Off All] ";
    let w_pi4 = pi4_lbl.chars().count() as u16;
    let w_ro = ro_lbl.chars().count() as u16;
    let w_off = off_lbl.chars().count() as u16;
    let mut px = inner.x;
    app.hits.modal_hits.push((
        Rect { x: px, y: preset_y, width: w_pi4, height: 1 },
        ModalAction::ToolPresetPi4,
    ));
    px = px.saturating_add(w_pi4 + 1);
    app.hits.modal_hits.push((
        Rect { x: px, y: preset_y, width: w_ro, height: 1 },
        ModalAction::ToolPresetReadOnly,
    ));
    px = px.saturating_add(w_ro + 1);
    app.hits.modal_hits.push((
        Rect { x: px, y: preset_y, width: w_off, height: 1 },
        ModalAction::ToolPresetOffAll,
    ));
    lines.push(Line::from(vec![
        Span::styled(pi4_lbl, theme::badge_coral_soft()),
        Span::styled(" ", modal_bg),
        Span::styled(ro_lbl, theme::badge_mint_soft()),
        Span::styled(" ", modal_bg),
        Span::styled(off_lbl, theme::badge_surface()),
    ]));
    lines.push(Line::from(Span::styled(
        "─".repeat(inner.width as usize),
        Style::default().fg(theme::HAIRLINE).bg(theme::MODAL_BG),
    )));

    // Scrollable tool rows so all 10 built-ins + custom tools work even on 24-row terminals
    let footer_rows = 4usize; // blank + load custom + blank + close
    let list_cap = (inner.height as usize).saturating_sub(lines.len() + footer_rows).max(1);
    let total_entries = app.tools.entries.len();
    let scroll_start = if tm.cursor < total_entries && tm.cursor >= list_cap {
        tm.cursor + 1 - list_cap
    } else {
        0
    };
    let visible_end = (scroll_start + list_cap).min(total_entries);

    for idx in scroll_start..visible_end {
        let entry = &app.tools.entries[idx];
        let sel = idx == tm.cursor;
        let line_y = inner.y + lines.len() as u16;
        app.hits.modal_hits.push((
            Rect { x: inner.x, y: line_y, width: inner.width, height: 1 },
            ModalAction::ToggleToolRow(idx),
        ));
        let row_bg = if sel { theme::SURFACE } else { theme::MODAL_BG };
        let marker = if sel { "▸ " } else { "  " };
        let bash_blocked = entry.name == "bash" && !app.tools.allow_bash;
        let chk = if bash_blocked {
            "[—] "
        } else if entry.enabled {
            "[x] "
        } else {
            "[ ] "
        };
        let chk_st = if entry.enabled && !bash_blocked {
            Style::default()
                .fg(theme::MINT)
                .bg(row_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(theme::MUTED).bg(row_bg)
        };
        let desc_raw = if entry.name == "bash" {
            if app.tools.allow_bash {
                "[unsandboxed] Run shell in workspace (<=30s, <=8KB)"
            } else {
                "[unsandboxed — pass --allow-bash]"
            }
        } else {
            entry.description.as_str()
        };
        let desc = truncate_chars(desc_raw, inner.width.saturating_sub(26) as usize);
        let name_st = if bash_blocked {
            Style::default().fg(theme::MUTED).bg(row_bg)
        } else {
            Style::default()
                .fg(theme::TEXT)
                .bg(row_bg)
                .add_modifier(Modifier::BOLD)
        };
        lines.push(Line::from(vec![
            Span::styled(marker, Style::default().fg(theme::CORAL).bg(row_bg)),
            Span::styled(chk, chk_st),
            Span::styled(format!("{:<16} ", entry.name), name_st),
            Span::styled(desc, Style::default().fg(theme::MUTED).bg(row_bg)),
        ]));
    }

    // Load custom OpenAI tools JSON row
    let custom_idx = app.tools.entries.len();
    let custom_sel = tm.cursor == custom_idx;
    lines.push(Line::from(""));
    let load_y = inner.y + lines.len() as u16;
    if load_y < inner.y + inner.height {
        app.hits.modal_hits.push((
            Rect { x: inner.x, y: load_y, width: inner.width, height: 1 },
            ModalAction::LoadCustomTools,
        ));
    }
    let load_st = if custom_sel {
        theme::badge_coral_solid()
    } else {
        theme::badge_surface_bright()
    };
    lines.push(Line::from(vec![
        Span::styled(
            if custom_sel { "▸ " } else { "  " },
            Style::default().fg(theme::CORAL).bg(theme::MODAL_BG),
        ),
        Span::styled(" [+ Load Custom OpenAI Tools JSON...] ", load_st),
    ]));

    lines.push(Line::from(""));
    let foot_y = inner.y + lines.len() as u16;
    let close_pill = " [Esc] Close ";
    let cw = close_pill.chars().count() as u16;
    if foot_y < inner.y + inner.height {
        app.hits.modal_hits.push((
            Rect { x: inner.x, y: foot_y, width: cw, height: 1 },
            ModalAction::Close,
        ));
    }
    lines.push(Line::from(vec![
        Span::styled(close_pill, theme::badge_surface()),
        Span::styled("   [Click / Enter / Space] Toggle", muted_bg),
    ]));

    f.render_widget(Paragraph::new(lines), inner);
}

fn render_id_change_modal(f: &mut Frame, area: Rect, app: &mut App, idc: &IdChangeModal) {
    let popup_w = 72u16.min(area.width.saturating_sub(4));
    let warn_rows: u16 = if idc.target_exists { 2 } else { 0 };
    // Frame (2) + title (1) + change line (1) + gap (1) + warn_rows + hint (1) + gap (1) + buttons (1)
    let popup_h = (8 + warn_rows).min(area.height.saturating_sub(2));
    let popup = centered_rect(area, popup_w, popup_h);
    f.render_widget(Clear, popup);
    fill_bg(f.buffer_mut(), popup, theme::MODAL_BG);
    draw_thin_frame(f.buffer_mut(), popup, theme::GRID_AXIS, theme::MODAL_BG);
    app.hits.modal_rect = popup;

    let inner = Rect {
        x: popup.x + 3,
        y: popup.y + 1,
        width: popup.width.saturating_sub(6),
        height: popup.height.saturating_sub(2),
    };

    let modal_bg = Style::default().fg(theme::TEXT).bg(theme::MODAL_BG);
    let muted_bg = Style::default().fg(theme::MUTED).bg(theme::MODAL_BG);
    let coral_bg = Style::default().fg(theme::CORAL).bg(theme::MODAL_BG);
    let amber_bg = Style::default().fg(theme::AMBER).bg(theme::MODAL_BG);

    let mut lines = Vec::new();
    lines.push(Line::from(Span::styled(
        "Character ID Changed",
        coral_bg.add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(Span::styled(
        truncate_chars(
            &format!("Character ID changed: {} → {}", idc.old_id, idc.new_id),
            inner.width as usize,
        ),
        modal_bg.add_modifier(Modifier::BOLD),
    )));
    if idc.target_exists {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            truncate_chars(
                &format!(
                    "⚠ '{}' already exists on disk and will be overwritten",
                    idc.new_id
                ),
                inner.width as usize,
            ),
            amber_bg.add_modifier(Modifier::BOLD),
        )));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        truncate_chars(
            "Rename replaces the folder on disk; Save as copy keeps the original.",
            inner.width as usize,
        ),
        muted_bg,
    )));
    lines.push(Line::from(""));

    let btn_y = inner.y + lines.len() as u16;
    let ren_pill = " [r] Rename (replace old) ";
    let copy_pill = " [c] Save as copy ";
    let esc_pill = " [Esc] Cancel ";
    let rw = ren_pill.chars().count() as u16;
    let cw = copy_pill.chars().count() as u16;
    let ew = esc_pill.chars().count() as u16;
    if btn_y < inner.y + inner.height {
        app.hits.modal_hits.push((
            Rect { x: inner.x, y: btn_y, width: rw, height: 1 },
            ModalAction::IdChangeRename,
        ));
        app.hits.modal_hits.push((
            Rect { x: inner.x + rw + 2, y: btn_y, width: cw, height: 1 },
            ModalAction::IdChangeCopy,
        ));
        app.hits.modal_hits.push((
            Rect { x: inner.x + rw + 2 + cw + 2, y: btn_y, width: ew, height: 1 },
            ModalAction::Close,
        ));
    }
    lines.push(Line::from(vec![
        Span::styled(ren_pill, theme::badge_coral_solid()),
        Span::styled("  ", modal_bg),
        Span::styled(copy_pill, theme::badge_surface_bright()),
        Span::styled("  ", modal_bg),
        Span::styled(esc_pill, theme::badge_surface()),
    ]));

    f.render_widget(Paragraph::new(lines).style(modal_bg), inner);
}

fn spark_slider_spans(val: f32, width: usize, selected: bool) -> Vec<Span<'static>> {
    let w = width.max(5);
    let mid = w / 2;
    let norm = ((val.clamp(-2.0, 2.0) + 2.0) / 4.0).clamp(0.0, 1.0);
    let pos = (norm * (w - 1) as f32).round() as usize;
    let mut out = Vec::with_capacity(w);
    for i in 0..w {
        if i == pos {
            out.push(Span::styled(
                "●",
                if selected {
                    theme::coral_bold()
                } else {
                    theme::text_bold()
                },
            ));
        } else if i == mid {
            out.push(Span::styled(
                "┼",
                Style::default().fg(theme::GRID_AXIS).bg(theme::BG),
            ));
        } else {
            out.push(Span::styled("─", theme::hairline()));
        }
    }
    out
}

fn title_case_axis(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut cap_next = true;
    for ch in s.chars() {
        if ch.is_alphabetic() {
            if cap_next {
                for uc in ch.to_uppercase() {
                    out.push(uc);
                }
                cap_next = false;
            } else {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            }
        } else {
            out.push(ch);
            cap_next = true;
        }
    }
    out
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars || max_chars == 0 {
        s.to_string()
    } else if max_chars == 1 {
        "…".to_string()
    } else {
        let mut out: String = s.chars().take(max_chars - 1).collect();
        out.push('…');
        out
    }
}

fn truncate_left_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars || max_chars == 0 {
        s.to_string()
    } else if max_chars == 1 {
        "…".to_string()
    } else {
        let tail: String = s.chars().skip(count - (max_chars - 1)).collect();
        format!("…{tail}")
    }
}

fn fill_bg(buf: &mut Buffer, area: Rect, bg: ratatui::style::Color) {
    let st = Style::default().fg(theme::TEXT).bg(bg);
    for y in area.y..area.y + area.height {
        for x in area.x..area.x + area.width {
            buf[(x, y)].set_symbol(" ").set_style(st);
        }
    }
}

fn draw_h_hairline(buf: &mut Buffer, x: u16, y: u16, w: u16) {
    let st = theme::hairline();
    for col in x..x + w {
        buf[(col, y)].set_symbol("─").set_style(st);
    }
}

fn draw_v_hairline(buf: &mut Buffer, x: u16, y: u16, h: u16) {
    let st = theme::hairline();
    for row in y..y + h {
        buf[(x, row)].set_symbol("│").set_style(st);
    }
}

fn draw_thin_frame(
    buf: &mut Buffer,
    r: Rect,
    fg: ratatui::style::Color,
    bg: ratatui::style::Color,
) {
    if r.width < 2 || r.height < 2 {
        return;
    }
    let st = Style::default().fg(fg).bg(bg);
    buf[(r.x, r.y)].set_symbol("┌").set_style(st);
    buf[(r.x + r.width - 1, r.y)].set_symbol("┐").set_style(st);
    buf[(r.x, r.y + r.height - 1)].set_symbol("└").set_style(st);
    buf[(r.x + r.width - 1, r.y + r.height - 1)]
        .set_symbol("┘")
        .set_style(st);
    for x in r.x + 1..r.x + r.width - 1 {
        buf[(x, r.y)].set_symbol("─").set_style(st);
        buf[(x, r.y + r.height - 1)].set_symbol("─").set_style(st);
    }
    for y in r.y + 1..r.y + r.height - 1 {
        buf[(r.x, y)].set_symbol("│").set_style(st);
        buf[(r.x + r.width - 1, y)].set_symbol("│").set_style(st);
    }
}

fn centered_rect(area: Rect, w: u16, h: u16) -> Rect {
    let rw = w.min(area.width.saturating_sub(4));
    let rh = h.min(area.height.saturating_sub(2));
    Rect {
        x: area.x + (area.width.saturating_sub(rw)) / 2,
        y: area.y + (area.height.saturating_sub(rh)) / 2,
        width: rw,
        height: rh,
    }
}

/// Shared wrapped-text layout + cursor-row helper used by `Chat`, `A/B Split`,
/// `Inkblot`, and `PromptModal` composers.
///
/// Wraps `prefix + before + █ + after` to exact visual lines fitting inside `width` columns,
/// honoring explicit `\n` breaks and returning `(lines, cursor_row)`.
pub fn wrap_composer_lines(
    prefix: &str,
    before: &str,
    after: &str,
    width: usize,
) -> (Vec<Line<'static>>, usize) {
    wrap_composer_lines_styled(
        prefix,
        before,
        after,
        width,
        true,
        theme::coral_bold(),
        theme::text(),
        theme::coral(),
        theme::canvas(),
    )
}

#[allow(clippy::too_many_arguments)]
fn wrap_composer_lines_styled(
    prefix: &str,
    before: &str,
    after: &str,
    width: usize,
    show_cursor: bool,
    prefix_style: Style,
    text_style: Style,
    cursor_style: Style,
    bg_style: Style,
) -> (Vec<Line<'static>>, usize) {
    let prefix_w = prefix.chars().count();
    let text_w = width.saturating_sub(prefix_w).max(4);
    let indent = " ".repeat(prefix_w);

    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut cur_spans: Vec<Span<'static>> = vec![Span::styled(prefix.to_string(), prefix_style)];
    let mut cur_buf = String::new();
    let mut col = 0usize;

    let push_line = |lines: &mut Vec<Line<'static>>,
                     cur_spans: &mut Vec<Span<'static>>,
                     cur_buf: &mut String,
                     col: &mut usize| {
        if !cur_buf.is_empty() {
            cur_spans.push(Span::styled(std::mem::take(cur_buf), text_style));
        }
        lines.push(Line::from(std::mem::take(cur_spans)));
        cur_spans.push(Span::styled(indent.clone(), bg_style));
        *col = 0;
    };

    for ch in before.chars() {
        if ch == '\n' {
            push_line(&mut lines, &mut cur_spans, &mut cur_buf, &mut col);
            continue;
        }
        if col >= text_w {
            push_line(&mut lines, &mut cur_spans, &mut cur_buf, &mut col);
        }
        cur_buf.push(ch);
        col += 1;
    }

    if !cur_buf.is_empty() {
        cur_spans.push(Span::styled(std::mem::take(&mut cur_buf), text_style));
    }

    let cursor_row;
    if show_cursor {
        if col >= text_w {
            lines.push(Line::from(std::mem::take(&mut cur_spans)));
            cur_spans.push(Span::styled(indent.clone(), bg_style));
            col = 0;
        }
        cursor_row = lines.len();
        cur_spans.push(Span::styled("█", cursor_style));
        col += 1;
    } else {
        cursor_row = lines.len();
    }

    for ch in after.chars() {
        if ch == '\n' {
            push_line(&mut lines, &mut cur_spans, &mut cur_buf, &mut col);
            continue;
        }
        if col >= text_w {
            push_line(&mut lines, &mut cur_spans, &mut cur_buf, &mut col);
        }
        cur_buf.push(ch);
        col += 1;
    }

    if !cur_buf.is_empty() {
        cur_spans.push(Span::styled(cur_buf, text_style));
    }
    lines.push(Line::from(cur_spans));

    (lines, cursor_row)
}

/// Compute auto-growing composer box height (`3..=8` rows: 1 top breathing row + `1..=6` text
/// lines + 1 bottom margin/indicator row, clamped cleanly on short terminals `< 26` rows).
pub fn composer_box_height(total_wrapped_lines: usize, pane_height: u16, term_height: u16) -> u16 {
    let cap = if term_height < 26 { 3usize } else { 6usize };
    let max_text = cap.min(pane_height.saturating_sub(9).max(1) as usize);
    let vis_text = total_wrapped_lines.clamp(1, max_text);
    (vis_text + 2) as u16
}

/// Compute `scroll_y` so `cursor_row` is ALWAYS inside `scroll_y .. scroll_y + visible_rows`.
pub fn composer_viewport_scroll(total_lines: usize, visible_rows: usize, cursor_row: usize) -> u16 {
    if visible_rows == 0 || total_lines <= visible_rows {
        return 0;
    }
    let max_scroll = total_lines - visible_rows;
    let scroll = if cursor_row < visible_rows {
        0
    } else {
        (cursor_row + 1 - visible_rows).min(max_scroll)
    };
    scroll.min(u16::MAX as usize) as u16
}

fn scroll_indicator_text(
    scroll_y: usize,
    visible_rows: usize,
    total_lines: usize,
    cursor_row: usize,
) -> Option<String> {
    if total_lines <= visible_rows {
        return None;
    }
    let has_above = scroll_y > 0;
    let has_below = scroll_y + visible_rows < total_lines;
    let arrow = match (has_above, has_below) {
        (true, true) => "↑↓",
        (true, false) => "↑",
        (false, true) => "↓",
        (false, false) => "",
    };
    Some(format!("{arrow} L{}/{}", cursor_row + 1, total_lines))
}

fn wrap_text(text: &str, width: usize) -> Vec<String> {
    wrap_text_first_second(text, width, width)
}

fn wrap_text_first_second(text: &str, first_w: usize, next_w: usize) -> Vec<String> {
    let fw = first_w.max(8);
    let nw = next_w.max(8);
    let mut out = Vec::new();
    for para in text.split('\n') {
        if para.trim().is_empty() {
            out.push(String::new());
            continue;
        }
        let mut line = String::new();
        let mut limit = if out.is_empty() { fw } else { nw };
        for word in para.split_whitespace() {
            let wlen = word.chars().count();
            let llen = line.chars().count();
            if llen == 0 {
                line.push_str(word);
            } else if llen + 1 + wlen <= limit {
                line.push(' ');
                line.push_str(word);
            } else {
                out.push(std::mem::take(&mut line));
                limit = nw;
                line.push_str(word);
            }
        }
        if !line.is_empty() {
            out.push(line);
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}
