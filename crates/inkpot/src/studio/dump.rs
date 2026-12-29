//! Headless visual verification (`inkpot studio --dump-screens <out_dir>`).
//!
//! Renders the 4 populated demo states (`chat_live`, `chat_ab_split`, `character_sheet`,
//! `character_agent`) through `ratatui::backend::TestBackend` (`128×38` cells) and exports each
//! rendered terminal buffer to BOTH exact monospace vector `.svg` AND crisp raster `.png` (zero
//! external dependencies via embedded 5×7@2× pixel font + vector hairlines/crosshair, or external
//! SVG rasterizer when present).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::style::{Color, Modifier};

use super::app::App;
use super::theme;
use super::ui;

pub const DUMP_COLS: u16 = 128;
pub const DUMP_ROWS: u16 = 38;

#[derive(Clone, Debug)]
pub struct DumpedScreen {
    pub name: &'static str,
    pub svg_path: PathBuf,
    pub png_path: PathBuf,
}

/// Render one `App` state into a `ratatui::Buffer` via `TestBackend`.
pub fn render_to_buffer(app: &mut App, cols: u16, rows: u16) -> Result<Buffer, String> {
    let backend = TestBackend::new(cols, rows);
    let mut term = Terminal::new(backend).map_err(|e| format!("TestBackend init: {e}"))?;
    term.draw(|f| ui::render(f, app))
        .map_err(|e| format!("TestBackend draw: {e}"))?;
    Ok(term.backend().buffer().clone())
}

/// Dump all 4 ratified demo screens (`chat_live`, `chat_ab_split`, `character_sheet`,
/// `character_agent`) as `.svg` + `.png`.
pub fn dump_demo_screens(out_dir: &Path) -> Result<Vec<DumpedScreen>, String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("{}: {e}", out_dir.display()))?;

    let mut cases: [(&'static str, App); 4] = [
        ("chat_live", App::demo_live_chat()),
        ("chat_ab_split", App::demo_ab_split()),
        ("character_sheet", App::demo_character_sheet()),
        ("character_agent", App::demo_character_agent()),
    ];

    let mut dumped = Vec::new();
    for (name, app) in &mut cases {
        let buf = render_to_buffer(app, DUMP_COLS, DUMP_ROWS)?;
        let svg = buffer_to_svg(&buf);
        let svg_path = out_dir.join(format!("{name}.svg"));
        let png_path = out_dir.join(format!("{name}.png"));
        std::fs::write(&svg_path, &svg)
            .map_err(|e| format!("{}: {e}", svg_path.display()))?;
        rasterize_to_png(&svg_path, &png_path, &buf)?;
        dumped.push(DumpedScreen {
            name,
            svg_path,
            png_path,
        });
    }
    Ok(dumped)
}

fn color_to_hex(c: Color, fallback: Color) -> String {
    let c = match c {
        Color::Reset => fallback,
        other => other,
    };
    match c {
        Color::Rgb(r, g, b) => format!("#{r:02x}{g:02x}{b:02x}"),
        _ => theme::rgb_hex(fallback).to_string(),
    }
}

fn color_to_rgb(c: Color, fallback: Color) -> [u8; 3] {
    let c = match c {
        Color::Reset => fallback,
        other => other,
    };
    match c {
        Color::Rgb(r, g, b) => [r, g, b],
        _ => match fallback {
            Color::Rgb(r, g, b) => [r, g, b],
            _ => [14, 17, 22],
        },
    }
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Convert a rendered `ratatui::Buffer` into an exact monospace TrueColor SVG (`#0e1116` canvas,
/// crisp vector hairlines, Coral-Rose crosshair, Moss-Mint pills, and monospace text).
pub fn buffer_to_svg(buf: &Buffer) -> String {
    let cols = buf.area.width as usize;
    let rows = buf.area.height as usize;
    let cw = 10usize;
    let ch = 20usize;
    let pad = 18usize;
    let width = cols * cw + pad * 2;
    let height = rows * ch + pad * 2;

    let mut s = String::with_capacity(cols * rows * 28);
    let _ = writeln!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">"##
    );
    let _ = writeln!(
        s,
        r##"  <rect x="0" y="0" width="{width}" height="{height}" fill="#0e1116" rx="8" ry="8"/>"##
    );
    let _ = writeln!(
        s,
        r##"  <g font-family="Fira Code, DejaVu Sans Mono, Liberation Mono, Menlo, monospace" font-size="14" xml:space="preserve">"##
    );

    // Pass 1: cell background pills (merge adjacent cells with same non-BG fill, 2px vertical inset)
    for y in 0..rows {
        let mut x = 0;
        while x < cols {
            let bg = buf[(x as u16, y as u16)].bg;
            let bg_rgb = color_to_rgb(bg, theme::BG);
            if bg_rgb == [14, 17, 22] {
                x += 1;
                continue;
            }
            let x0 = x;
            while x < cols && color_to_rgb(buf[(x as u16, y as u16)].bg, theme::BG) == bg_rgb {
                x += 1;
            }
            let rx = pad + x0 * cw;
            let ry = pad + y * ch + 2;
            let rw = (x - x0) * cw;
            let rh = ch - 4;
            let fill = format!("#{:02x}{:02x}{:02x}", bg_rgb[0], bg_rgb[1], bg_rgb[2]);
            let _ = writeln!(
                s,
                r##"    <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="{fill}" rx="3" ry="3"/>"##
            );
        }
    }

    // Pass 2: crisp vector box-drawing, dots, crosshair, cursor, and text glyphs
    for y in 0..rows {
        let py = pad + y * ch;
        let mid_y = py + ch / 2;
        let baseline_y = py + 15;
        let mut x = 0;
        while x < cols {
            let cell = &buf[(x as u16, y as u16)];
            let sym = cell.symbol();
            let fg_hex = color_to_hex(cell.fg, theme::TEXT);
            let px = pad + x * cw;
            let mid_x = px + cw / 2;

            match sym {
                " " | "" => {
                    x += 1;
                }
                "─" => {
                    let x0 = x;
                    while x < cols
                        && buf[(x as u16, y as u16)].symbol() == "─"
                        && color_to_hex(buf[(x as u16, y as u16)].fg, theme::TEXT) == fg_hex
                    {
                        x += 1;
                    }
                    let lx0 = pad + x0 * cw;
                    let lx1 = pad + x * cw;
                    let _ = writeln!(
                        s,
                        r##"    <line x1="{lx0}" y1="{mid_y}" x2="{lx1}" y2="{mid_y}" stroke="{fg_hex}" stroke-width="1"/>"##
                    );
                }
                "│" => {
                    let _ = writeln!(
                        s,
                        r##"    <line x1="{mid_x}" y1="{py}" x2="{mid_x}" y2="{}" stroke="{fg_hex}" stroke-width="1"/>"##,
                        py + ch
                    );
                    x += 1;
                }
                "┼" => {
                    let _ = writeln!(
                        s,
                        r##"    <line x1="{px}" y1="{mid_y}" x2="{}" y2="{mid_y}" stroke="{fg_hex}" stroke-width="1"/><line x1="{mid_x}" y1="{py}" x2="{mid_x}" y2="{}" stroke="{fg_hex}" stroke-width="1"/>"##,
                        px + cw,
                        py + ch
                    );
                    x += 1;
                }
                "╋" => {
                    let _ = writeln!(
                        s,
                        r##"    <line x1="{}" y1="{mid_y}" x2="{}" y2="{mid_y}" stroke="{fg_hex}" stroke-width="2.4" stroke-linecap="round"/><line x1="{mid_x}" y1="{}" x2="{mid_x}" y2="{}" stroke="{fg_hex}" stroke-width="2.4" stroke-linecap="round"/>"##,
                        px.saturating_sub(2),
                        px + cw + 2,
                        py + 2,
                        py + ch - 2
                    );
                    x += 1;
                }
                "·" => {
                    let _ = writeln!(
                        s,
                        r##"    <circle cx="{mid_x}" cy="{mid_y}" r="1.2" fill="{fg_hex}"/>"##
                    );
                    x += 1;
                }
                "●" => {
                    let _ = writeln!(
                        s,
                        r##"    <circle cx="{mid_x}" cy="{mid_y}" r="4.0" fill="{fg_hex}"/>"##
                    );
                    x += 1;
                }
                "○" => {
                    let _ = writeln!(
                        s,
                        r##"    <circle cx="{mid_x}" cy="{mid_y}" r="3.8" fill="none" stroke="{fg_hex}" stroke-width="1.4"/>"##
                    );
                    x += 1;
                }
                "█" => {
                    let _ = writeln!(
                        s,
                        r##"    <rect x="{}" y="{}" width="8" height="16" fill="{fg_hex}" rx="1"/>"##,
                        px + 1,
                        py + 2
                    );
                    x += 1;
                }
                _ => {
                    let mods = cell.modifier;
                    let x0 = x;
                    let mut run = String::new();
                    while x < cols {
                        let c = &buf[(x as u16, y as u16)];
                        let cs = c.symbol();
                        if matches!(cs, "─" | "│" | "┼" | "╋" | "·" | "●" | "○" | "█") {
                            break;
                        }
                        if color_to_hex(c.fg, theme::TEXT) != fg_hex || c.modifier != mods {
                            break;
                        }
                        if cs.is_empty() {
                            run.push(' ');
                        } else {
                            run.push_str(cs);
                        }
                        x += 1;
                    }
                    let trimmed = run.trim_end();
                    if !trimmed.is_empty() {
                        let tx = pad + x0 * cw;
                        let weight = if mods.contains(Modifier::BOLD) {
                            r#" font-weight="700""#
                        } else {
                            ""
                        };
                        let deco = if mods.contains(Modifier::CROSSED_OUT) {
                            r#" text-decoration="line-through""#
                        } else {
                            ""
                        };
                        let _ = writeln!(
                            s,
                            r##"    <text x="{tx}" y="{baseline_y}" fill="{fg_hex}"{weight}{deco}>{}</text>"##,
                            xml_escape(trimmed)
                        );
                    }
                }
            }
        }
    }

    let _ = writeln!(s, "  </g>");
    let _ = writeln!(s, "</svg>");
    s
}

/// Rasterize `svg_path` to `png_path` using `rsvg-convert` / `resvg` if installed,
/// otherwise render directly from `buf` using our pure-Rust zero-dependency bitmap PNG renderer.
fn rasterize_to_png(svg_path: &Path, png_path: &Path, buf: &Buffer) -> Result<(), String> {
    for (tool, args) in [
        ("rsvg-convert", vec!["-o".to_string(), png_path.display().to_string(), svg_path.display().to_string()]),
        ("resvg", vec![svg_path.display().to_string(), png_path.display().to_string()]),
    ] {
        if let Ok(o) = Command::new(tool).args(&args).output() {
            if o.status.success() && png_path.is_file() {
                return Ok(());
            }
        }
    }
    let png = render_bitmap_png(buf);
    std::fs::write(png_path, png).map_err(|e| format!("{}: {e}", png_path.display()))
}

/// Pure-Rust zero-dependency crisp PNG renderer over `ratatui::Buffer`:
/// - `12×22` px per cell + `20` px Deep Midnight Slate outer margin (`1576×876` for `128×38`)
/// - Exact RGB pill fills with 2px vertical inset so adjacent-row badges stay crisp and distinct
/// - Exact pixel-aligned hairlines (`─`, `│`, `┼`), bold Coral-Rose crosshair (`╋`), dots (`·`),
///   knobs (`●`), cursor (`█`), and crisp 5×7@2× bitmap font glyphs with bold & strikethrough!
pub fn render_bitmap_png(buf: &Buffer) -> Vec<u8> {
    let cols = buf.area.width as usize;
    let rows = buf.area.height as usize;
    let cw = 12usize;
    let ch = 22usize;
    let pad = 20usize;
    let w = cols * cw + pad * 2;
    let h = rows * ch + pad * 2;
    let canvas_rgb = [14u8, 17, 22];
    let mut rgb = vec![0u8; w * h * 3];
    for px in rgb.chunks_exact_mut(3) {
        px.copy_from_slice(&canvas_rgb);
    }

    let mut set_px = |x: usize, y: usize, c: [u8; 3]| {
        if x < w && y < h {
            let i = (y * w + x) * 3;
            rgb[i] = c[0];
            rgb[i + 1] = c[1];
            rgb[i + 2] = c[2];
        }
    };

    for row in 0..rows {
        for col in 0..cols {
            let cell = &buf[(col as u16, row as u16)];
            let bg = color_to_rgb(cell.bg, theme::BG);
            let fg = color_to_rgb(cell.fg, theme::TEXT);
            let x0 = pad + col * cw;
            let y0 = pad + row * ch;

            // Fill cell background (2px vertical inset for pill colors so consecutive rows separate cleanly)
            if bg != canvas_rgb {
                for dy in 2..(ch - 2) {
                    for dx in 0..cw {
                        set_px(x0 + dx, y0 + dy, bg);
                    }
                }
            }

            let sym = cell.symbol();
            let bold = cell.modifier.contains(Modifier::BOLD);
            let strike = cell.modifier.contains(Modifier::CROSSED_OUT);

            match sym {
                " " | "" => {}
                "─" => {
                    for dx in 0..cw {
                        set_px(x0 + dx, y0 + ch / 2, fg);
                    }
                }
                "│" => {
                    for dy in 0..ch {
                        set_px(x0 + cw / 2, y0 + dy, fg);
                    }
                }
                "┼" => {
                    for dx in 0..cw {
                        set_px(x0 + dx, y0 + ch / 2, fg);
                    }
                    for dy in 0..ch {
                        set_px(x0 + cw / 2, y0 + dy, fg);
                    }
                }
                "┌" => {
                    for dx in (cw / 2)..cw { set_px(x0 + dx, y0 + ch / 2, fg); }
                    for dy in (ch / 2)..ch { set_px(x0 + cw / 2, y0 + dy, fg); }
                }
                "┐" => {
                    for dx in 0..=(cw / 2) { set_px(x0 + dx, y0 + ch / 2, fg); }
                    for dy in (ch / 2)..ch { set_px(x0 + cw / 2, y0 + dy, fg); }
                }
                "└" => {
                    for dx in (cw / 2)..cw { set_px(x0 + dx, y0 + ch / 2, fg); }
                    for dy in 0..=(ch / 2) { set_px(x0 + cw / 2, y0 + dy, fg); }
                }
                "┘" => {
                    for dx in 0..=(cw / 2) { set_px(x0 + dx, y0 + ch / 2, fg); }
                    for dy in 0..=(ch / 2) { set_px(x0 + cw / 2, y0 + dy, fg); }
                }
                "╋" => {
                    // Crisp bold Coral-Rose crosshair
                    let cy = y0 + ch / 2;
                    let cx = x0 + cw / 2;
                    for dx in x0.saturating_sub(3)..=(x0 + cw + 2) {
                        set_px(dx, cy.saturating_sub(1), fg);
                        set_px(dx, cy, fg);
                        set_px(dx, cy + 1, fg);
                    }
                    for dy in (y0 + 1)..(y0 + ch - 1) {
                        set_px(cx.saturating_sub(1), dy, fg);
                        set_px(cx, dy, fg);
                        set_px(cx + 1, dy, fg);
                    }
                }
                "·" => {
                    let cx = x0 + cw / 2;
                    let cy = y0 + ch / 2;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            set_px(cx + dx, cy + dy, fg);
                        }
                    }
                }
                "●" => {
                    let cx = (x0 + cw / 2) as isize;
                    let cy = (y0 + ch / 2) as isize;
                    for dy in -4..=4isize {
                        for dx in -4..=4isize {
                            if dx * dx + dy * dy <= 18 {
                                set_px((cx + dx) as usize, (cy + dy) as usize, fg);
                            }
                        }
                    }
                }
                "○" => {
                    let cx = (x0 + cw / 2) as isize;
                    let cy = (y0 + ch / 2) as isize;
                    for dy in -4..=4isize {
                        for dx in -4..=4isize {
                            let r2 = dx * dx + dy * dy;
                            if (7..=18).contains(&r2) {
                                set_px((cx + dx) as usize, (cy + dy) as usize, fg);
                            }
                        }
                    }
                }
                "█" => {
                    for dy in 3..(ch - 3) {
                        for dx in 1..(cw - 2) {
                            set_px(x0 + dx, y0 + dy, fg);
                        }
                    }
                }
                _ => {
                    let ch_first = sym.chars().next().unwrap_or(' ');
                    let rows7 = glyph_5x7(ch_first);
                    // Draw 5x7 glyph scaled 2x vertically & horizontally (10x14 inside 12x22 cell)
                    let gx = x0 + 1;
                    let gy = y0 + 4;
                    for (ry, &bits) in rows7.iter().enumerate() {
                        for rx in 0..5usize {
                            if (bits & (1 << (4 - rx))) != 0 {
                                let px = gx + rx * 2;
                                let py = gy + ry * 2;
                                set_px(px, py, fg);
                                set_px(px + 1, py, fg);
                                set_px(px, py + 1, fg);
                                set_px(px + 1, py + 1, fg);
                                if bold && rx < 4 {
                                    set_px(px + 2, py, fg);
                                    set_px(px + 2, py + 1, fg);
                                }
                            }
                        }
                    }
                }
            }

            if strike && sym != " " && !sym.is_empty() {
                for dx in 0..cw {
                    set_px(x0 + dx, y0 + ch / 2, fg);
                }
            }
        }
    }

    encode_rgb_png(w as u32, h as u32, &rgb)
}

/// Standard crisp 5×7 pixel bitmap font for printable ASCII + common studio symbols (`•`, `▸`, `▾`,
/// `←`, `→`, `↑`, `↓`, `—`, `✓`, `✗`). Each row uses bits 4..0 (MSB = left pixel).
fn glyph_5x7(c: char) -> [u8; 7] {
    match c {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '"' => [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '*' => [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        ';' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '?' => [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        '\\' => [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '`' => [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x08, 0x08, 0x1E, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x11],
        'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        '{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        '~' => [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
        // Common studio UI symbols
        '•' => [0x00, 0x00, 0x06, 0x0F, 0x06, 0x00, 0x00],
        '▸' => [0x00, 0x08, 0x0C, 0x0E, 0x0C, 0x08, 0x00],
        '▾' => [0x00, 0x00, 0x1F, 0x0E, 0x04, 0x00, 0x00],
        '←' => [0x00, 0x04, 0x08, 0x1F, 0x08, 0x04, 0x00],
        '→' => [0x00, 0x04, 0x02, 0x1F, 0x02, 0x04, 0x00],
        '↑' => [0x04, 0x0E, 0x15, 0x04, 0x04, 0x04, 0x00],
        '↓' => [0x00, 0x04, 0x04, 0x04, 0x15, 0x0E, 0x04],
        '↔' => [0x00, 0x04, 0x0A, 0x1F, 0x0A, 0x04, 0x00],
        '—' | '–' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '✓' => [0x00, 0x01, 0x02, 0x14, 0x08, 0x00, 0x00],
        '✗' | '×' => [0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x00],
        '★' => [0x04, 0x04, 0x1F, 0x0E, 0x0A, 0x11, 0x00],
        '✦' => [0x04, 0x04, 0x0E, 0x1F, 0x0E, 0x04, 0x04],
        '…' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x15, 0x00],
        '⚙' => [0x04, 0x15, 0x0E, 0x1B, 0x0E, 0x15, 0x04],
        '↳' => [0x10, 0x10, 0x10, 0x12, 0x1F, 0x02, 0x00],
        'Σ' => [0x1F, 0x10, 0x08, 0x04, 0x08, 0x10, 0x1F],
        _ => [0x0E, 0x11, 0x02, 0x04, 0x00, 0x04, 0x00],
    }
}

fn encode_rgb_png(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    write_png_chunk(&mut out, b"IHDR", &ihdr);

    let stride = (w as usize) * 3;
    let mut raw = Vec::with_capacity((stride + 1) * (h as usize));
    for y in 0..(h as usize) {
        raw.push(0);
        raw.extend_from_slice(&rgb[y * stride..(y + 1) * stride]);
    }
    let zlib = zlib_store(&raw);
    write_png_chunk(&mut out, b"IDAT", &zlib);
    write_png_chunk(&mut out, b"IEND", &[]);
    out
}

fn zlib_store(data: &[u8]) -> Vec<u8> {
    let mut z = Vec::with_capacity(data.len() + data.len() / 65535 * 5 + 16);
    z.push(0x78);
    z.push(0x01);
    let mut off = 0;
    while off < data.len() {
        let len = (data.len() - off).min(65535);
        let final_blk = if off + len == data.len() { 1u8 } else { 0u8 };
        z.push(final_blk);
        let l16 = len as u16;
        z.extend_from_slice(&l16.to_le_bytes());
        z.extend_from_slice(&(!l16).to_le_bytes());
        z.extend_from_slice(&data[off..off + len]);
        off += len;
    }
    let adler = adler32(data);
    z.extend_from_slice(&adler.to_be_bytes());
    z
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn write_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}
