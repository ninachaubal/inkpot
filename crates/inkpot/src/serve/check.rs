//! `inkpot prompt-check`: deliverable 1's acceptance, without the model. Each prompt goes the way a
//! request goes (the API's normalization, the template, the tokenizer) and is compared id for id
//! with the reference:
//! - saved reference prompts (`<dir>/<id>.json` `prompt_ids`), their messages from the record or, for the long ones,
//!   from `prompts.jsonl`;
//! - inkpot's own cases (tools, tool results, multi-turn, reasoning effort, unicode):
//!   `scripts/serve/reference_prompts.py`'s output, made with the venv's transformers tokenizer and
//!   template (text and ids);
//! - tokenizer-only strings from the same script.
//!
//! It also checks, per prompt, that decoding the ids gives the text back, that incremental
//! decoding (`Utf8Stream`, one token at a time) gives the same text without a broken character, and
//! that the prompt is a token prefix of the same conversation with one more assistant turn (what
//! the state reuse's checkpoint at the prompt's end relies on).

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::api::parse_request;
use super::json::J;
use super::template::ChatTemplate;
use super::tokenizer::{Tokenizer, Utf8Stream};

pub struct Args {
    pub ckpt: PathBuf,
    pub oracle: PathBuf,
    pub prompts: PathBuf,
    pub cases: Option<PathBuf>,
    pub json: Option<PathBuf>,
}

fn first_diff(a: &[u32], b: &[u32]) -> Option<usize> {
    (0..a.len().max(b.len())).find(|&i| a.get(i) != b.get(i))
}

struct Text {
    tok: Tokenizer,
    tpl: ChatTemplate,
}

impl Text {
    /// A request body → (prompt text, ids), the server's path.
    fn prompt(&self, body: &J) -> Result<(String, Vec<u32>, Vec<J>, Option<Vec<J>>, Option<J>), String> {
        let r = parse_request(body.to_compact().as_bytes()).map_err(|e| e.message)?;
        let text = self.tpl.render(&r.messages, r.tools.as_deref(), r.reasoning_effort.as_ref())?;
        let ids = self.tok.encode(&text);
        Ok((text, ids, r.messages, r.tools, r.reasoning_effort))
    }

    /// decode(ids) == text, incremental decoding == text, and the prompt is a token prefix of the
    /// conversation with an assistant turn appended.
    fn side_checks(&self, text: &str, ids: &[u32], msgs: &[J], tools: Option<&[J]>, eff: Option<&J>) -> Value {
        let roundtrip = self.tok.decode(ids) == text;
        let mut u = Utf8Stream::default();
        let mut inc = String::new();
        for &i in ids {
            inc.push_str(&u.push(self.tok.token_bytes(i)));
        }
        inc.push_str(&u.finish());
        let mut more = msgs.to_vec();
        more.push(J::Obj(vec![("role".into(), J::Str("assistant".into())), ("content".into(), J::Str("Sure.".into()))]));
        let prefix = self.tpl.render(&more, tools, eff).map(|t| self.tok.encode(&t)).is_ok_and(|m| m.len() > ids.len() && m[..ids.len()] == *ids);
        json!({"decode_roundtrip": roundtrip, "incremental_decode": inc == text, "prefix_of_next_turn": prefix})
    }
}

fn load_jsonl(p: &Path) -> Result<Vec<J>, String> {
    let s = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    s.lines().filter(|l| !l.trim().is_empty()).map(J::parse).collect()
}

pub fn run(a: &Args) -> Result<bool, String> {
    let t = Text { tok: Tokenizer::load(&a.ckpt.join("tokenizer.json"))?, tpl: ChatTemplate::load(&a.ckpt.join("chat_template.jinja"))? };
    let long = load_jsonl(&a.prompts)?;
    let mut ok = true;
    let mut rows = Vec::new();

    let mut names: Vec<(String, PathBuf)> = Vec::new();
    for id in ["short", "code", "reason", "ctx2k", "greet", "capital", "arith", "translate", "haiku", "system", "multiturn", "pycode"] {
        names.push((id.into(), a.oracle.join(format!("{id}.json"))));
    }
    for id in ["ctx8k", "ctx32k"] {
        names.push((format!("{id} (from-1121)"), a.oracle.join(format!("{id}.from-1121.json"))));
    }
    println!("oracle prompts ({}):", names.len());
    for (name, path) in &names {
        let rec = J::parse(&std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?)?;
        let id = rec.get("id").and_then(J::as_str).ok_or("record without id")?;
        let want: Vec<u32> = rec.get("prompt_ids").and_then(J::as_arr).ok_or("record without prompt_ids")?.iter().map(|x| x.as_i64().unwrap() as u32).collect();
        let messages = match rec.get("messages") {
            Some(m @ J::Arr(_)) => m.clone(),
            _ => long.iter().find(|p| p.get("id").and_then(J::as_str) == Some(id)).and_then(|p| p.get("messages")).cloned().ok_or(format!("{id}: no messages in {}", a.prompts.display()))?,
        };
        let body = J::Obj(vec![("messages".into(), messages)]);
        let (text, ids, msgs, tools, eff) = t.prompt(&body)?;
        let d = first_diff(&ids, &want);
        let side = t.side_checks(&text, &ids, &msgs, tools.as_deref(), eff.as_ref());
        let pass = d.is_none() && side.as_object().unwrap().values().all(|v| v == true);
        ok &= pass;
        println!("  {name:20} {:6} ids  {}  {side}", want.len(), if pass { "EQUAL".to_string() } else { format!("DIFFER at {d:?} (ours {}, ref {})", ids.len(), want.len()) });
        rows.push(json!({"id": name, "kind": "oracle", "ids": want.len(), "equal": d.is_none(), "first_diff": d, "side": side}));
    }

    if let Some(cp) = &a.cases {
        let cases = J::parse(&std::fs::read_to_string(cp).map_err(|e| format!("{}: {e}", cp.display()))?)?;
        let list = cases.get("cases").and_then(J::as_arr).ok_or("cases file without cases")?;
        println!("inkpot's cases against the venv's tokenizer and template ({}):", list.len());
        for c in list {
            let id = c.get("id").and_then(J::as_str).unwrap_or("?");
            let want_text = c.get("text").and_then(J::as_str).unwrap_or_default();
            let want: Vec<u32> = c.get("ids").and_then(J::as_arr).unwrap_or(&[]).iter().map(|x| x.as_i64().unwrap() as u32).collect();
            let (text, ids, msgs, tools, eff) = t.prompt(c.get("request").ok_or("case without request")?)?;
            let d = first_diff(&ids, &want);
            let side = t.side_checks(&text, &ids, &msgs, tools.as_deref(), eff.as_ref());
            // Content containing a literal special-token string makes it a special token in the
            // reference too, so the round trip holds there as well.
            let pass = d.is_none() && text == want_text && side.as_object().unwrap().values().all(|v| v == true);
            ok &= pass;
            println!(
                "  {id:28} {:5} ids  text {}  ids {}  {side}",
                want.len(),
                if text == want_text { "EQUAL" } else { "DIFFER" },
                if d.is_none() { "EQUAL".to_string() } else { format!("DIFFER at {d:?}") }
            );
            if text != want_text {
                let k = text.chars().zip(want_text.chars()).take_while(|(a, b)| a == b).count();
                let ours: String = text.chars().skip(k.saturating_sub(20)).take(60).collect();
                let theirs: String = want_text.chars().skip(k.saturating_sub(20)).take(60).collect();
                println!("      ours: {ours:?}\n      ref:  {theirs:?}");
            }
            rows.push(json!({"id": id, "kind": "case", "ids": want.len(), "text_equal": text == want_text, "equal": d.is_none(), "first_diff": d, "side": side}));
        }
        let strings = cases.get("strings").and_then(J::as_arr).unwrap_or(&[]);
        let mut sbad = 0;
        for s in strings {
            let text = s.get("text").and_then(J::as_str).unwrap_or_default();
            let want: Vec<u32> = s.get("ids").and_then(J::as_arr).unwrap_or(&[]).iter().map(|x| x.as_i64().unwrap() as u32).collect();
            let ids = t.tok.encode(text);
            if ids != want || t.tok.decode(&ids) != text {
                sbad += 1;
                println!("  string {text:?}: ours {ids:?}, ref {want:?}");
            }
        }
        println!("tokenizer-only strings: {} of {} equal", strings.len() - sbad, strings.len());
        ok &= sbad == 0;
        rows.push(json!({"kind": "strings", "n": strings.len(), "equal": strings.len() - sbad}));
    }
    println!("prompt-check: {}", if ok { "ALL EQUAL" } else { "MISMATCHES" });
    if let Some(p) = &a.json {
        let v = json!({"ok": ok, "tokenizer": a.ckpt.join("tokenizer.json"), "template": a.ckpt.join("chat_template.jinja"), "rows": rows});
        std::fs::write(p, serde_json::to_string_pretty(&v).unwrap()).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(ok)
}
