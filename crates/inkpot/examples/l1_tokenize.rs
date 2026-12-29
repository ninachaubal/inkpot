//! Build a long real-text prompt JSON for `inkpot ref --attn-diag`.
//! The files, in the order given, each after a "\n\n# <file>\n\n" header, as plain text (no chat
//! template), through the model's own tokenizer (`serve::tokenizer`), cut at `max` tokens.
//!   cargo run --release --example l1_tokenize -- <tokenizer.json> <out.json> <id> <max> <root> <file>…
//! <file> is relative to <root> and is the header's name. Writes {"id", "prompt_ids", "gen_ids": [],
//! "files", "files_used", "text_bytes", "tokens_uncut"}.
use std::path::Path;

use inkpot::serve::tokenizer::Tokenizer;
use serde_json::json;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 6 {
        return Err("l1_tokenize <tokenizer.json> <out.json> <id> <max> <root> <file>…".into());
    }
    let tok = Tokenizer::load(Path::new(&a[0]))?;
    let max: usize = a[3].parse().map_err(|_| "bad max")?;
    let root = Path::new(&a[4]);
    let files = &a[5..];
    let mut text = String::new();
    // The prefix's token count after each file, to name the files the cut keeps.
    let mut ends = Vec::new();
    for f in files {
        let body = std::fs::read_to_string(root.join(f)).map_err(|e| format!("{f}: {e}"))?;
        text.push_str(&format!("\n\n# {f}\n\n"));
        text.push_str(&body);
        ends.push(text.len());
    }
    let ids = tok.encode(&text);
    let n = ids.len().min(max);
    // Files wholly or partly inside the cut, by re-encoding prefixes at file ends (BPE pieces never
    // cross a header's newlines, so a prefix's ids are a prefix of the whole's).
    let mut used = 0;
    for (i, &e) in ends.iter().enumerate() {
        used = i + 1;
        if tok.encode(&text[..e]).len() >= n {
            break;
        }
    }
    let out = json!({"id": a[2], "prompt_ids": &ids[..n], "gen_ids": [], "source": "l1_tokenize (plain text, no chat template)",
        "files": files, "files_used": used, "text_bytes": text.len(), "tokens_uncut": ids.len()});
    std::fs::write(&a[1], serde_json::to_string(&out).unwrap()).map_err(|e| e.to_string())?;
    println!("{}: {} files, {} bytes, {} tokens, cut at {n} (inside file {used}: {})", a[2], files.len(), text.len(), ids.len(), files[used - 1]);
    Ok(())
}
