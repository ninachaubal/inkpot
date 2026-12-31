//! inkpot: weight-space persona studio and inference engine for Inkling 2 Mini (Instruct & Base).
//!
//! Includes the exact pure-Rust CPU reference (`reference`), Apple Silicon Metal GPU backend
//! (`gpu`), OpenAI-compatible multi-character server (`serve`), deterministic 0-SGD cartridge
//! synthesizer (`synth`), portable LoRA/GGUF/V2 exporter (`export`), and interactive terminal
//! studio (`studio`).

#[cfg(target_os = "macos")]
pub mod bandwidth;
#[cfg(target_os = "macos")]
pub mod flops;
pub mod cartridge;
pub mod dist;
pub mod edit_file;
pub mod export;
pub mod formats;
#[cfg(target_os = "macos")]
pub mod gpu;
pub mod init;
pub mod inkling;
pub mod inspect;
pub mod meter;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod npy;
pub mod pack;
pub mod reference;
pub mod routes;
pub mod safetensors;
pub mod serve;
pub mod spec;
pub mod studio;
pub mod synth;
pub mod sys;
pub mod wrap;

use std::sync::atomic::{AtomicBool, Ordering};

static TUI_STDERR_SUPPRESSED: AtomicBool = AtomicBool::new(false);

/// Mark whether `inkpot studio`'s interactive alternate-screen TUI currently owns the terminal.
/// While `true`, background/runtime diagnostic prints (`eprintln!` / `println!`) across
/// `cartridge`, `serve`, `synth`, and `export` are suppressed so raw newlines never scroll
/// or corrupt the ratatui framebuffer.
pub(crate) fn set_tui_stderr_suppressed(suppressed: bool) {
    TUI_STDERR_SUPPRESSED.store(suppressed, Ordering::Relaxed);
}

/// Returns `true` while `inkpot studio`'s alternate-screen TUI is active.
#[inline]
pub(crate) fn is_tui_stderr_suppressed() -> bool {
    TUI_STDERR_SUPPRESSED.load(Ordering::Relaxed)
}
