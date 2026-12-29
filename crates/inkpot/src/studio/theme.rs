//! Minimalist TrueColor palette & styling helpers for `inkpot studio`.
//!
//! Matches the ratified Deep Midnight Slate + Coral-Rose + Moss-Mint design (`v2_01..03`).

use ratatui::style::{Color, Modifier, Style};

/// Deep Midnight Slate canvas (`#0e1116`).
pub const BG: Color = Color::Rgb(14, 17, 22);
/// Elevated pill / input surface (`#171c24`).
pub const SURFACE: Color = Color::Rgb(23, 28, 36);
/// Slightly lighter surface for modals / popups (`#1b222d`).
pub const MODAL_BG: Color = Color::Rgb(27, 34, 45);
/// Subtle tinted background for Coral-Rose badges (`#2b161c`).
pub const CORAL_BG: Color = Color::Rgb(43, 22, 28);
/// Subtle tinted background for Moss-Mint badges (`#122720`).
pub const MINT_BG: Color = Color::Rgb(18, 39, 32);
/// Subtle warm amber-coral background for overdrive `HOT` / tool badges (`#332114`).
pub const AMBER_BG: Color = Color::Rgb(51, 33, 20);

/// Single faint hairline divider (`#232a36`).
pub const HAIRLINE: Color = Color::Rgb(35, 42, 54);
/// Faint dot-grid point on the 2D X/Y pad (`#2a3342`).
pub const GRID_DOT: Color = Color::Rgb(42, 51, 66);
/// Central cross axes on the 2D X/Y pad (`#3b4659`).
pub const GRID_AXIS: Color = Color::Rgb(59, 70, 89);

/// Primary accent: Coral-Rose (`#fb7185`) — crosshair, active mode badge, anti-slop, retake, cursor.
pub const CORAL: Color = Color::Rgb(251, 113, 133);
/// Secondary accent: Moss-Mint (`#34d399`) — active dot, gold anchors, UCE tags, tok/s, B live stream.
pub const MINT: Color = Color::Rgb(52, 211, 153);
/// Warm amber for active synthesis / loading indicators (`#f59e0b`).
pub const AMBER: Color = Color::Rgb(245, 158, 11);

/// Primary crisp white/ice text (`#e6edf3`).
pub const TEXT: Color = Color::Rgb(230, 237, 243);
/// Secondary muted text (`#8b949e`).
pub const MUTED: Color = Color::Rgb(139, 148, 158);
/// Faint text for `<think>` pills, secondary hints, and strikethrough anti-slop (`#586069`).
pub const FAINT: Color = Color::Rgb(88, 96, 105);

pub fn canvas() -> Style {
    Style::default().fg(TEXT).bg(BG)
}

pub fn text() -> Style {
    Style::default().fg(TEXT).bg(BG)
}

pub fn text_bold() -> Style {
    Style::default().fg(TEXT).bg(BG).add_modifier(Modifier::BOLD)
}

pub fn muted() -> Style {
    Style::default().fg(MUTED).bg(BG)
}

pub fn faint() -> Style {
    Style::default().fg(FAINT).bg(BG)
}

pub fn hairline() -> Style {
    Style::default().fg(HAIRLINE).bg(BG)
}

pub fn coral() -> Style {
    Style::default().fg(CORAL).bg(BG)
}

pub fn coral_bold() -> Style {
    Style::default().fg(CORAL).bg(BG).add_modifier(Modifier::BOLD)
}

pub fn mint() -> Style {
    Style::default().fg(MINT).bg(BG)
}

pub fn mint_bold() -> Style {
    Style::default().fg(MINT).bg(BG).add_modifier(Modifier::BOLD)
}

pub fn badge_coral_solid() -> Style {
    Style::default().fg(BG).bg(CORAL).add_modifier(Modifier::BOLD)
}

pub fn badge_coral_soft() -> Style {
    Style::default().fg(CORAL).bg(CORAL_BG).add_modifier(Modifier::BOLD)
}

pub fn badge_mint_soft() -> Style {
    Style::default().fg(MINT).bg(MINT_BG)
}

pub fn badge_hot() -> Style {
    Style::default().fg(AMBER).bg(AMBER_BG).add_modifier(Modifier::BOLD)
}

pub fn amber() -> Style {
    Style::default().fg(AMBER).bg(BG)
}

pub fn badge_surface() -> Style {
    Style::default().fg(MUTED).bg(SURFACE)
}

pub fn badge_surface_bright() -> Style {
    Style::default().fg(TEXT).bg(SURFACE).add_modifier(Modifier::BOLD)
}

pub fn anti_slop_strike() -> Style {
    Style::default()
        .fg(FAINT)
        .bg(BG)
        .add_modifier(Modifier::CROSSED_OUT)
}

pub fn rgb_hex(c: Color) -> &'static str {
    match c {
        BG => "#0e1116",
        SURFACE => "#171c24",
        MODAL_BG => "#1b222d",
        CORAL_BG => "#2b161c",
        MINT_BG => "#122720",
        AMBER_BG => "#332114",
        HAIRLINE => "#232a36",
        GRID_DOT => "#2a3342",
        GRID_AXIS => "#3b4659",
        CORAL => "#fb7185",
        MINT => "#34d399",
        AMBER => "#f59e0b",
        TEXT => "#e6edf3",
        MUTED => "#8b949e",
        FAINT => "#586069",
        _ => "#e6edf3",
    }
}
