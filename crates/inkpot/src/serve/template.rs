//! The model's chat template (`chat_template.jinja` in the checkpoint), rendered in Rust with
//! minijinja the way transformers renders it (`transformers/utils/chat_template_utils.py`):
//! - `trim_blocks` and `lstrip_blocks` on, no auto-escaping, no trailing newline kept;
//! - `tojson` is Python's `json.dumps(x, ensure_ascii=False, indent=None, separators=None,
//!   sort_keys=False)` with those keyword arguments (not Jinja's HTML-escaping filter);
//! - `raise_exception(msg)` fails the render with `msg`;
//! - the `{% generation %}…{% endgeneration %}` tags (transformers' assistant-mask extension) render
//!   their body unchanged; minijinja has no such tag, so they are rewritten to `{% if true %}…{% endif %}`
//!   with the same whitespace control before parsing;
//! - the context is `messages`, `tools` (none when absent), `documents` (none),
//!   `add_generation_prompt` (false; this template has no generation prompt) and, only when the
//!   request sets it, `reasoning_effort`.
//!
//! Maps reach the template in the client's key order (`OMap`), as Python dicts would.

use std::path::Path;
use std::sync::Arc;

use minijinja::value::{Enumerator, Kwargs, Object, ObjectRepr, Value, ValueKind};
use minijinja::{AutoEscape, Environment, Error, ErrorKind};

use super::json::{J, py_float_repr, py_string};

/// A map that keeps insertion order (minijinja's own maps sort keys without its `preserve_order`
/// feature).
#[derive(Debug)]
struct OMap(Vec<(Value, Value)>);

impl Object for OMap {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }
    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
    }
    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Values(self.0.iter().map(|(k, _)| k.clone()).collect())
    }
    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.0.len())
    }
}

pub fn to_value(j: &J) -> Value {
    match j {
        J::Null => Value::from(()),
        J::Bool(b) => Value::from(*b),
        J::Int(i) => match i64::try_from(*i) {
            Ok(v) => Value::from(v),
            Err(_) => Value::from(*i),
        },
        J::Float(f) => Value::from(*f),
        J::Str(s) => Value::from(s.as_str()),
        J::Arr(a) => Value::from(a.iter().map(to_value).collect::<Vec<_>>()),
        J::Obj(m) => Value::from_object(OMap(m.iter().map(|(k, v)| (Value::from(k.as_str()), to_value(v))).collect())),
    }
}

struct Dumps {
    sort_keys: bool,
    item_sep: String,
    key_sep: String,
    ensure_ascii: bool,
}

fn not_serializable(v: &Value) -> Error {
    Error::new(ErrorKind::InvalidOperation, format!("Object of type {} is not JSON serializable", v.kind()))
}

fn dump_str(s: &str, o: &Dumps, out: &mut String) {
    if !o.ensure_ascii {
        return py_string(s, out);
    }
    let mut t = String::new();
    py_string(s, &mut t);
    for c in t.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut buf = [0u16; 2];
            for u in c.encode_utf16(&mut buf) {
                out.push_str(&format!("\\u{:04x}", u));
            }
        }
    }
}

fn dump(v: &Value, o: &Dumps, out: &mut String) -> Result<(), Error> {
    match v.kind() {
        ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            if v.is_integer() {
                out.push_str(&v.to_string());
            } else {
                let f = f64::try_from(v.clone()).map_err(|_| not_serializable(v))?;
                out.push_str(&py_float_repr(f));
            }
        }
        ValueKind::String => dump_str(v.as_str().unwrap_or_default(), o, out),
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            for (i, x) in v.try_iter()?.enumerate() {
                if i > 0 {
                    out.push_str(&o.item_sep);
                }
                dump(&x, o, out)?;
            }
            out.push(']');
        }
        ValueKind::Map => {
            let mut pairs: Vec<(String, Value)> = Vec::new();
            for k in v.try_iter()? {
                let val = v.get_item(&k)?;
                // json.dumps turns str, int, float, bool and None keys into strings.
                let key = match k.kind() {
                    ValueKind::String => k.as_str().unwrap_or_default().to_string(),
                    ValueKind::Number | ValueKind::Bool | ValueKind::None => {
                        let mut s = String::new();
                        dump(&k, o, &mut s)?;
                        s
                    }
                    _ => return Err(Error::new(ErrorKind::InvalidOperation, "keys must be str, int, float, bool or None")),
                };
                pairs.push((key, val));
            }
            if o.sort_keys {
                pairs.sort_by(|a, b| a.0.cmp(&b.0));
            }
            out.push('{');
            for (i, (k, val)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push_str(&o.item_sep);
                }
                dump_str(k, o, out);
                out.push_str(&o.key_sep);
                dump(val, o, out)?;
            }
            out.push('}');
        }
        _ => return Err(not_serializable(v)),
    }
    Ok(())
}

/// transformers' `tojson` filter: `json.dumps(x, ensure_ascii=False, indent=None, separators=None,
/// sort_keys=False)`. `indent` other than none is not supported (this template does not use it).
fn tojson(v: &Value, kwargs: Kwargs) -> Result<Value, Error> {
    let sort_keys = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let ensure_ascii = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    let indent = kwargs.get::<Option<Value>>("indent")?;
    if indent.is_some_and(|i| !i.is_none()) {
        return Err(Error::new(ErrorKind::InvalidOperation, "tojson: indent is not supported"));
    }
    let (item_sep, key_sep) = match kwargs.get::<Option<Value>>("separators")? {
        Some(s) if !s.is_none() => {
            let parts: Vec<Value> = s.try_iter()?.collect();
            match parts.as_slice() {
                [a, b] if a.kind() == ValueKind::String && b.kind() == ValueKind::String => {
                    (a.as_str().unwrap().to_string(), b.as_str().unwrap().to_string())
                }
                _ => return Err(Error::new(ErrorKind::InvalidOperation, "tojson: separators must be two strings")),
            }
        }
        _ => (", ".to_string(), ": ".to_string()),
    };
    kwargs.assert_all_used()?;
    let mut out = String::new();
    dump(v, &Dumps { sort_keys, item_sep, key_sep, ensure_ascii }, &mut out)?;
    Ok(Value::from(out))
}

fn raise_exception(msg: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, msg))
}

/// `{%- generation -%}` → `{%- if true -%}`, `{%- endgeneration -%}` → `{%- endif -%}`, keeping the
/// whitespace control marks.
fn rewrite_generation_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(i) = rest.find("{%") {
        out.push_str(&rest[..i]);
        let tag = &rest[i..];
        let Some(end) = tag.find("%}") else {
            out.push_str(tag);
            return out;
        };
        let inner = &tag[2..end];
        let (lead, body) = match inner.strip_prefix(['-', '+']) {
            Some(b) => (&inner[..1], b),
            None => ("", inner),
        };
        let (body, trail) = match body.strip_suffix(['-', '+']) {
            Some(b) => (b, &inner[inner.len() - 1..]),
            None => (body, ""),
        };
        match body.trim() {
            "generation" => out.push_str(&format!("{{%{lead} if true {trail}%}}")),
            "endgeneration" => out.push_str(&format!("{{%{lead} endif {trail}%}}")),
            _ => out.push_str(&tag[..end + 2]),
        }
        rest = &tag[end + 2..];
    }
    out.push_str(rest);
    out
}

pub struct ChatTemplate {
    env: Environment<'static>,
}

impl ChatTemplate {
    pub fn load(path: &Path) -> Result<ChatTemplate, String> {
        let src = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_source(&src)
    }

    pub fn from_source(src: &str) -> Result<ChatTemplate, String> {
        let mut env = Environment::new();
        let mut syntax = minijinja::syntax::SyntaxConfig::builder();
        syntax.trim_blocks(true).lstrip_blocks(true).keep_trailing_newline(false);
        env.set_syntax(syntax.build().map_err(|e| e.to_string())?);
        env.set_auto_escape_callback(|_| AutoEscape::None);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", raise_exception);
        env.add_template_owned("chat", rewrite_generation_tags(src)).map_err(|e| format!("chat template: {e:#}"))?;
        Ok(ChatTemplate { env })
    }

    /// The prompt text for `messages` (OpenAI-shaped, already normalized for the template: tool-call
    /// arguments as objects, reasoning under `reasoning_content`).
    pub fn render(&self, messages: &[J], tools: Option<&[J]>, reasoning_effort: Option<&J>) -> Result<String, String> {
        let t = self.env.get_template("chat").map_err(|e| e.to_string())?;
        let mut ctx = vec![
            (Value::from("messages"), Value::from(messages.iter().map(to_value).collect::<Vec<_>>())),
            (Value::from("tools"), tools.map_or(Value::from(()), |t| Value::from(t.iter().map(to_value).collect::<Vec<_>>()))),
            (Value::from("documents"), Value::from(())),
            (Value::from("add_generation_prompt"), Value::from(false)),
        ];
        if let Some(e) = reasoning_effort {
            ctx.push((Value::from("reasoning_effort"), to_value(e)));
        }
        t.render(Value::from_object(OMap(ctx))).map_err(|e| {
            // raise_exception's message is the useful part; minijinja wraps it in its own words.
            match e.detail() {
                Some(d) if e.kind() == ErrorKind::InvalidOperation => d.to_string(),
                _ => format!("{e:#}"),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn j(s: &str) -> J {
        J::parse(s).unwrap()
    }

    #[test]
    fn tojson_is_pythons_json_dumps() {
        let t = ChatTemplate::from_source(
            r#"{{ x | tojson }}|{{ x | tojson(sort_keys=true, separators=(",", ":")) }}|{{ "é\n" | tojson(ensure_ascii=true) }}"#,
        )
        .unwrap();
        let env_t = t.env.get_template("chat").unwrap();
        let x = to_value(&j(r#"{"b": [1, 2.5, null, true], "a": {"z": "é", "c": 1e-7}}"#));
        let out = env_t.render(Value::from_object(OMap(vec![(Value::from("x"), x)]))).unwrap();
        assert_eq!(
            out,
            r#"{"b": [1, 2.5, null, true], "a": {"z": "é", "c": 1e-07}}|{"a":{"c":1e-07,"z":"é"},"b":[1,2.5,null,true]}|"\u00e9\n""#
        );
    }

    #[test]
    fn generation_tags_render_their_body() {
        assert_eq!(rewrite_generation_tags("a{%- generation -%}b{% endgeneration %}c{{ x }}"), "a{%- if true -%}b{% endif %}c{{ x }}");
        let t = ChatTemplate::from_source("[{%- generation -%} x {%- endgeneration -%}]").unwrap();
        assert_eq!(t.render(&[], None, None).unwrap(), "[x]");
    }

    #[test]
    fn namespaces_set_blocks_and_raise() {
        let src = r#"{%- set ns = namespace(l=[]) -%}{%- for m in messages -%}{%- set ns.l = ns.l + [m.role] -%}{%- endfor -%}
{%- set r -%}{{ ns.l | join(",") }}{%- endset -%}{{ r }}{%- if reasoning_effort is defined -%}{{ raise_exception("bad " ~ reasoning_effort) }}{%- endif -%}"#;
        let t = ChatTemplate::from_source(src).unwrap();
        let msgs = [j(r#"{"role": "user"}"#), j(r#"{"role": "tool"}"#)];
        assert_eq!(t.render(&msgs, None, None).unwrap(), "user,tool");
        assert_eq!(t.render(&msgs, None, Some(&J::Str("x".into()))).unwrap_err(), "bad x");
    }

    #[test]
    fn maps_keep_client_order_and_dictsort_sorts() {
        let t = ChatTemplate::from_source(
            r#"{%- for k, v in messages[0].a | dictsort(case_sensitive=true) -%}{{ k }}={{ v | tojson(separators=(",", ":")) }};{%- endfor -%}"#,
        )
        .unwrap();
        let msgs = [j(r#"{"a": {"b": {"y": 1, "x": 2}, "B": 0, "a": [1.0]}}"#)];
        assert_eq!(t.render(&msgs, None, None).unwrap(), r#"B=0;a=[1.0];b={"y":1,"x":2};"#);
    }
}
