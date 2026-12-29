//! The OpenAI chat-completions surface: a request body checked field by field into a `ChatRequest`
//! (anything unknown or unsupported is a 400 naming the field, never ignored; a field sent as null
//! is the same as a field not sent), and the response and stream-chunk bodies.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use super::chat::{Message, ToolCall};
use super::json::J;

#[derive(Clone, Debug, PartialEq)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
    pub param: Option<String>,
    pub kind: &'static str,
    pub code: Option<&'static str>,
}

impl ApiError {
    pub fn bad(param: impl Into<String>, message: impl Into<String>) -> ApiError {
        ApiError { status: 400, message: message.into(), param: Some(param.into()), kind: "invalid_request_error", code: None }
    }
    pub fn new(status: u16, kind: &'static str, message: impl Into<String>) -> ApiError {
        ApiError { status, message: message.into(), param: None, kind, code: None }
    }
    pub fn model_not_found(message: impl Into<String>) -> ApiError {
        ApiError {
            status: 404,
            message: message.into(),
            param: Some("model".into()),
            kind: "model_not_found",
            code: Some("model_not_found"),
        }
    }
    pub fn body(&self) -> Value {
        json!({"error": {"message": self.message, "type": self.kind, "param": self.param, "code": self.code}})
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ToolChoice {
    Auto,
    None,
}

#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub model: Option<String>,
    /// Normalized for the template: tool-call arguments as objects, reasoning as
    /// `reasoning_content`, `developer` as `system`.
    pub messages: Vec<J>,
    pub tools: Option<Vec<J>>,
    pub tool_choice: ToolChoice,
    pub parallel_tool_calls: bool,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub seed: Option<u64>,
    pub max_tokens: Option<usize>,
    pub stop: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
    pub reasoning_effort: Option<J>,
    /// P1: per-request live behavioral knob overrides (`"knobs"` or `"inkpot_knobs"`).
    pub knobs: BTreeMap<String, f32>,
    /// P1: suppress prepending `character.system_prompt` when true.
    pub ignore_character_system: bool,
}

fn obj<'a>(j: &'a J, at: &str) -> Result<&'a [(String, J)], ApiError> {
    j.as_obj().ok_or_else(|| ApiError::bad(at, format!("{at} must be an object, not {}", j.kind())))
}

fn string(j: &J, at: &str) -> Result<String, ApiError> {
    j.as_str().map(str::to_string).ok_or_else(|| ApiError::bad(at, format!("{at} must be a string, not {}", j.kind())))
}

fn number(j: &J, at: &str) -> Result<f64, ApiError> {
    j.as_f64().ok_or_else(|| ApiError::bad(at, format!("{at} must be a number, not {}", j.kind())))
}

fn integer(j: &J, at: &str) -> Result<i64, ApiError> {
    j.as_i64().ok_or_else(|| ApiError::bad(at, format!("{at} must be an integer")))
}

fn boolean(j: &J, at: &str) -> Result<bool, ApiError> {
    j.as_bool().ok_or_else(|| ApiError::bad(at, format!("{at} must be true or false, not {}", j.kind())))
}

/// Text content: a string, or a list of `{"type": "text", "text": …}` parts (kept as given; the
/// template renders each part as its own block).
fn content(j: &J, at: &str) -> Result<J, ApiError> {
    match j {
        J::Str(_) => Ok(j.clone()),
        J::Arr(parts) => {
            for (i, p) in parts.iter().enumerate() {
                let pa = format!("{at}[{i}]");
                let o = obj(p, &pa)?;
                let ty = p.get("type").ok_or_else(|| ApiError::bad(&pa, format!("{pa}.type is required")))?;
                match ty.as_str() {
                    Some("text") => {}
                    Some(t @ ("image_url" | "input_image" | "image" | "input_audio" | "audio" | "file")) => {
                        return Err(ApiError::bad(format!("{pa}.type"), format!("{pa}: {t} parts are not supported: inkpot serves text only (the vision tower is never loaded)")));
                    }
                    _ => return Err(ApiError::bad(format!("{pa}.type"), format!("{pa}.type must be \"text\""))),
                }
                string(p.get("text").unwrap_or(&J::Null), &format!("{pa}.text"))?;
                if let Some((k, _)) = o.iter().find(|(k, _)| k != "type" && k != "text") {
                    return Err(ApiError::bad(format!("{pa}.{k}"), format!("{pa}.{k} is not supported")));
                }
            }
            Ok(j.clone())
        }
        _ => Err(ApiError::bad(at, format!("{at} must be a string or a list of text parts, not {}", j.kind()))),
    }
}

/// Fields that OpenAI clients echo back on assistant messages; accepted only as null.
const NULL_ONLY: [&str; 4] = ["refusal", "audio", "function_call", "annotations"];

fn message(m: &J, i: usize) -> Result<J, ApiError> {
    let at = format!("messages[{i}]");
    let o = obj(m, &at)?;
    let role = string(m.get("role").unwrap_or(&J::Null), &format!("{at}.role"))?;
    let role = match role.as_str() {
        "system" | "developer" => "system",
        "user" => "user",
        "assistant" => "assistant",
        "tool" => "tool",
        r => return Err(ApiError::bad(format!("{at}.role"), format!("{at}.role {r:?}: expected system, developer, user, assistant or tool"))),
    };
    let mut out: Vec<(String, J)> = vec![("role".into(), J::Str(role.into()))];
    let mut reasoning: Option<J> = None;
    for (k, v) in o {
        let ka = format!("{at}.{k}");
        if v.is_null() && k != "content" {
            continue;
        }
        match k.as_str() {
            "role" => {}
            "content" => {
                if v.is_null() {
                    if role != "assistant" {
                        return Err(ApiError::bad(&ka, format!("{ka} is required for a {role} message")));
                    }
                    out.push((k.clone(), J::Null));
                } else {
                    out.push((k.clone(), content(v, &ka)?));
                }
            }
            "name" => out.push((k.clone(), J::Str(string(v, &ka)?))),
            "tool_calls" if role == "assistant" => {
                let calls = v.as_arr().ok_or_else(|| ApiError::bad(&ka, format!("{ka} must be a list")))?;
                let mut norm = Vec::new();
                for (j, c) in calls.iter().enumerate() {
                    let ca = format!("{ka}[{j}]");
                    let co = obj(c, &ca)?;
                    let mut nc: Vec<(String, J)> = Vec::new();
                    for (ck, cv) in co {
                        let cka = format!("{ca}.{ck}");
                        match ck.as_str() {
                            "id" => nc.push((ck.clone(), J::Str(string(cv, &cka)?))),
                            "type" => {
                                if cv.as_str() != Some("function") {
                                    return Err(ApiError::bad(&cka, format!("{cka} must be \"function\"")));
                                }
                                nc.push((ck.clone(), cv.clone()));
                            }
                            "index" => {}
                            "function" => {
                                let fo = obj(cv, &cka)?;
                                let mut nf: Vec<(String, J)> = Vec::new();
                                for (fk, fv) in fo {
                                    let fka = format!("{cka}.{fk}");
                                    match fk.as_str() {
                                        "name" => nf.push((fk.clone(), J::Str(string(fv, &fka)?))),
                                        "arguments" => {
                                            let a = match fv {
                                                J::Str(s) if s.trim().is_empty() => J::Obj(vec![]),
                                                J::Str(s) => J::parse(s).map_err(|e| ApiError::bad(&fka, format!("{fka} is not JSON: {e}")))?,
                                                J::Obj(_) => fv.clone(),
                                                _ => return Err(ApiError::bad(&fka, format!("{fka} must be a JSON object (as a string)"))),
                                            };
                                            if a.as_obj().is_none() {
                                                return Err(ApiError::bad(&fka, format!("{fka} must be a JSON object")));
                                            }
                                            nf.push((fk.clone(), a));
                                        }
                                        _ => return Err(ApiError::bad(&fka, format!("{fka} is not supported"))),
                                    }
                                }
                                if !nf.iter().any(|(k, _)| k == "name") {
                                    return Err(ApiError::bad(format!("{cka}.name"), format!("{cka}.name is required")));
                                }
                                nc.push((ck.clone(), J::Obj(nf)));
                            }
                            _ => return Err(ApiError::bad(&cka, format!("{cka} is not supported"))),
                        }
                    }
                    if !nc.iter().any(|(k, _)| k == "function") {
                        return Err(ApiError::bad(format!("{ca}.function"), format!("{ca}.function is required")));
                    }
                    norm.push(J::Obj(nc));
                }
                out.push((k.clone(), J::Arr(norm)));
            }
            "tool_call_id" if role == "tool" => out.push((k.clone(), J::Str(string(v, &ka)?))),
            "reasoning_content" | "reasoning" if role == "assistant" => {
                let s = string(v, &ka)?;
                if reasoning.is_some() {
                    return Err(ApiError::bad(&ka, format!("{at}: give reasoning_content or reasoning, not both")));
                }
                reasoning = Some(J::Str(s));
            }
            k if NULL_ONLY.contains(&k) && role == "assistant" => {
                return Err(ApiError::bad(&ka, format!("{ka} is not supported (only null)")));
            }
            _ => return Err(ApiError::bad(&ka, format!("{ka} is not supported on a {role} message"))),
        }
    }
    let has_calls = out.iter().any(|(k, _)| k == "tool_calls");
    if !out.iter().any(|(k, _)| k == "content") && !(role == "assistant" && (has_calls || reasoning.is_some())) {
        return Err(ApiError::bad(format!("{at}.content"), format!("{at}.content is required")));
    }
    if let Some(r) = reasoning {
        out.push(("reasoning_content".into(), r));
    }
    Ok(J::Obj(out))
}

fn tool(t: &J, i: usize) -> Result<J, ApiError> {
    let at = format!("tools[{i}]");
    let o = obj(t, &at)?;
    for (k, v) in o {
        let ka = format!("{at}.{k}");
        match k.as_str() {
            "type" => {
                if v.as_str() != Some("function") {
                    return Err(ApiError::bad(&ka, format!("{ka} must be \"function\"")));
                }
            }
            "function" => {
                for (fk, fv) in obj(v, &ka)? {
                    let fka = format!("{ka}.{fk}");
                    match fk.as_str() {
                        "name" => {
                            string(fv, &fka)?;
                        }
                        "description" if !fv.is_null() => {
                            string(fv, &fka)?;
                        }
                        "parameters" if !fv.is_null() => {
                            obj(fv, &fka)?;
                        }
                        // Accepted and NOT enforced (M5): there is no constrained decoding, so the
                        // call is the model's own text, parsed as always. Inspect's OpenAI-compatible
                        // provider (the eval runner's) sends strict: true on every tool by default;
                        // the template renders only description, name, parameters and type.
                        "strict" => {
                            boolean(fv, &fka)?;
                        }
                        "description" | "parameters" => {}
                        _ => return Err(ApiError::bad(&fka, format!("{fka} is not supported"))),
                    }
                }
                if v.get("name").is_none() {
                    return Err(ApiError::bad(format!("{ka}.name"), format!("{ka}.name is required")));
                }
            }
            _ => return Err(ApiError::bad(&ka, format!("{ka} is not supported"))),
        }
    }
    if t.get("function").is_none() {
        return Err(ApiError::bad(format!("{at}.function"), format!("{at}.function is required")));
    }
    Ok(t.clone())
}

/// `reasoning_effort`, top-level or in `chat_template_kwargs` (param `k`): a level or a number. Sent
/// both ways, the two must be equal.
fn set_effort(r: &mut ChatRequest, v: &J, k: &str) -> Result<(), ApiError> {
    match v {
        J::Str(_) => {}
        J::Int(_) | J::Float(_) => {
            let x = v.as_f64().unwrap();
            // Python prints a float under 1e-4 in exponent form, Rust's minijinja does not.
            if x > 0.0 && x < 1e-4 {
                return Err(ApiError::bad(k, format!("{k}: a number must be 0 or at least 0.0001")));
            }
        }
        _ => return Err(ApiError::bad(k, format!("{k} must be a level (none, minimal, low, medium, high, xhigh, max) or a number in [0, 0.99]"))),
    }
    if let Some(prev) = &r.reasoning_effort {
        let same = match (prev.as_f64(), v.as_f64()) {
            (Some(a), Some(b)) => a == b,
            _ => prev.as_str().is_some() && prev.as_str() == v.as_str(),
        };
        if !same {
            return Err(ApiError::bad(k, "reasoning_effort and chat_template_kwargs.reasoning_effort differ"));
        }
        return Ok(());
    }
    r.reasoning_effort = Some(v.clone());
    Ok(())
}

/// What a request that names no `reasoning_effort` is rendered at (`inkpot serve --default-effort`, E1).
#[derive(Debug, Clone, PartialEq)]
pub enum DefaultEffort {
    /// Pass nothing: the template's own default applies (0.9, what `high` prints).
    Template,
    /// A level or a number, as a request would send it.
    Value(J),
}

impl DefaultEffort {
    /// `template`, a number (an integer stays an integer, as in JSON) or a level. The template judges a
    /// level (the server renders a probe prompt at startup); the number's range is the request rule's.
    pub fn parse(s: &str) -> Result<DefaultEffort, String> {
        if s == "template" {
            return Ok(DefaultEffort::Template);
        }
        let n = match s.parse::<i128>() {
            Ok(i) => Some(J::Int(i)),
            Err(_) => s.parse::<f64>().ok().map(J::Float),
        };
        match n {
            Some(n) => {
                let x = n.as_f64().unwrap();
                if !x.is_finite() || (x > 0.0 && x < 1e-4) {
                    return Err(format!("--default-effort: a number must be 0 or at least 0.0001, not {s}"));
                }
                Ok(DefaultEffort::Value(n))
            }
            None => Ok(DefaultEffort::Value(J::Str(s.to_string()))),
        }
    }

    /// The effort to render with, and where it came from (`request` or `default`).
    pub fn resolve<'a>(&'a self, requested: Option<&'a J>) -> (Option<&'a J>, &'static str) {
        match (requested, self) {
            (Some(r), _) => (Some(r), "request"),
            (None, DefaultEffort::Template) => (None, "default"),
            (None, DefaultEffort::Value(v)) => (Some(v), "default"),
        }
    }

    /// The value as given, or `"template"`: `/health`'s `default_effort`.
    pub fn name(&self) -> J {
        match self {
            DefaultEffort::Template => J::Str("template".into()),
            DefaultEffort::Value(v) => v.clone(),
        }
    }
}

/// An effort for the log and the record: the level or number sent, or `template` when none was passed.
pub fn effort_label(e: Option<&J>) -> String {
    match e {
        None => "template".into(),
        Some(J::Str(s)) => s.clone(),
        Some(j) => j.to_compact(),
    }
}

pub fn parse_request(body: &[u8]) -> Result<ChatRequest, ApiError> {
    let text = std::str::from_utf8(body).map_err(|_| ApiError::new(400, "invalid_request_error", "the body is not UTF-8"))?;
    let j = J::parse(text).map_err(|e| ApiError::new(400, "invalid_request_error", format!("the body is not JSON: {e}")))?;
    let o = j.as_obj().ok_or_else(|| ApiError::new(400, "invalid_request_error", "the body must be a JSON object"))?;
    let mut r = ChatRequest {
        model: None,
        messages: vec![],
        tools: None,
        tool_choice: ToolChoice::Auto,
        parallel_tool_calls: true,
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        seed: None,
        max_tokens: None,
        stop: vec![],
        stream: false,
        include_usage: false,
        reasoning_effort: None,
        knobs: BTreeMap::new(),
        ignore_character_system: false,
    };
    let mut have_messages = false;
    let mut have_knobs = false;
    let mut stream_options = None;
    for (k, v) in o {
        if v.is_null() {
            continue;
        }
        let k = k.as_str();
        match k {
            "model" => r.model = Some(string(v, k)?),
            "messages" => {
                let a = v.as_arr().ok_or_else(|| ApiError::bad(k, "messages must be a list"))?;
                if a.is_empty() {
                    return Err(ApiError::bad(k, "messages must not be empty"));
                }
                r.messages = a.iter().enumerate().map(|(i, m)| message(m, i)).collect::<Result<_, _>>()?;
                have_messages = true;
            }
            "tools" => {
                let a = v.as_arr().ok_or_else(|| ApiError::bad(k, "tools must be a list"))?;
                let t: Vec<J> = a.iter().enumerate().map(|(i, t)| tool(t, i)).collect::<Result<_, _>>()?;
                r.tools = (!t.is_empty()).then_some(t);
            }
            "tool_choice" => {
                r.tool_choice = match v.as_str() {
                    Some("auto") => ToolChoice::Auto,
                    Some("none") => ToolChoice::None,
                    Some("required") => return Err(ApiError::bad(k, "tool_choice \"required\" is not supported (no constrained decoding); use \"auto\" or \"none\"")),
                    _ if v.as_obj().is_some() => return Err(ApiError::bad(k, "choosing a named function is not supported (no constrained decoding); use \"auto\" or \"none\"")),
                    _ => return Err(ApiError::bad(k, "tool_choice must be \"auto\" or \"none\"")),
                }
            }
            "parallel_tool_calls" => r.parallel_tool_calls = boolean(v, k)?,
            "temperature" => {
                r.temperature = number(v, k)?;
                if !(0.0..=2.0).contains(&r.temperature) {
                    return Err(ApiError::bad(k, "temperature must be in [0, 2]"));
                }
            }
            "top_p" => {
                r.top_p = number(v, k)?;
                if !(r.top_p > 0.0 && r.top_p <= 1.0) {
                    return Err(ApiError::bad(k, "top_p must be in (0, 1]"));
                }
            }
            "top_k" => {
                let x = integer(v, k)?;
                if x < 0 {
                    return Err(ApiError::bad(k, "top_k must be 0 (off) or more"));
                }
                r.top_k = x as usize;
            }
            "seed" => r.seed = Some(integer(v, k)? as u64),
            "max_tokens" | "max_completion_tokens" => {
                let x = integer(v, k)?;
                if x < 1 {
                    return Err(ApiError::bad(k, format!("{k} must be at least 1")));
                }
                if r.max_tokens.is_some_and(|m| m != x as usize) {
                    return Err(ApiError::bad(k, "max_tokens and max_completion_tokens differ"));
                }
                r.max_tokens = Some(x as usize);
            }
            "stop" => {
                r.stop = match v {
                    J::Str(s) => vec![s.clone()],
                    J::Arr(a) => a.iter().enumerate().map(|(i, s)| string(s, &format!("stop[{i}]"))).collect::<Result<_, _>>()?,
                    _ => return Err(ApiError::bad(k, "stop must be a string or a list of strings")),
                };
                if r.stop.iter().any(String::is_empty) || r.stop.len() > 16 {
                    return Err(ApiError::bad(k, "stop: at most 16 non-empty strings"));
                }
            }
            "stream" => r.stream = boolean(v, k)?,
            "stream_options" => {
                for (sk, sv) in obj(v, k)? {
                    match sk.as_str() {
                        "include_usage" => stream_options = Some(boolean(sv, "stream_options.include_usage")?),
                        _ => return Err(ApiError::bad(format!("stream_options.{sk}"), format!("stream_options.{sk} is not supported"))),
                    }
                }
            }
            "reasoning_effort" => set_effort(&mut r, v, k)?,
            // The template-variable pass-through of vLLM, SGLang and llama.cpp; the eval runner sends
            // the effort both ways (M5). Only the template's one variable.
            "chat_template_kwargs" => {
                for (tk, tv) in obj(v, k)? {
                    match tk.as_str() {
                        _ if tv.is_null() => {}
                        "reasoning_effort" => set_effort(&mut r, tv, "chat_template_kwargs.reasoning_effort")?,
                        _ => {
                            let at = format!("{k}.{tk}");
                            return Err(ApiError::bad(&at, format!("{at} is not supported (the template's only variable is reasoning_effort)")));
                        }
                    }
                }
            }
            "n" => {
                if integer(v, k)? != 1 {
                    return Err(ApiError::bad(k, "n: only 1 is supported"));
                }
            }
            "user" => {
                string(v, k)?;
            }
            "presence_penalty" | "frequency_penalty" => {
                if number(v, k)? != 0.0 {
                    return Err(ApiError::bad(k, format!("{k} is not supported (only 0)")));
                }
            }
            "logprobs" => {
                if boolean(v, k)? {
                    return Err(ApiError::bad(k, "logprobs are not supported"));
                }
            }
            "response_format" => {
                if v.get("type").and_then(J::as_str) != Some("text") || obj(v, k)?.len() != 1 {
                    return Err(ApiError::bad(k, "response_format: only {\"type\": \"text\"} is supported (no constrained decoding)"));
                }
            }
            "knobs" | "inkpot_knobs" => {
                if have_knobs {
                    return Err(ApiError::bad(k, "give knobs or inkpot_knobs, not both"));
                }
                let entries = obj(v, k)?;
                for (kn, kv) in entries {
                    let at = format!("{k}.{kn}");
                    let val = number(kv, &at)? as f32;
                    if !val.is_finite() || val.abs() > crate::cartridge::MAX_KNOB_MAGNITUDE {
                        return Err(ApiError::bad(
                            at,
                            format!(
                                "{k}.{kn} must be a finite number in [-{}, {}]",
                                crate::cartridge::MAX_KNOB_MAGNITUDE,
                                crate::cartridge::MAX_KNOB_MAGNITUDE
                            ),
                        ));
                    }
                    r.knobs.insert(kn.clone(), val);
                }
                have_knobs = true;
            }
            "ignore_character_system" => r.ignore_character_system = boolean(v, k)?,
            _ => return Err(ApiError::bad(k, format!("{k} is not supported"))),
        }
    }
    if !have_messages {
        return Err(ApiError::bad("messages", "messages is required"));
    }
    if let Some(u) = stream_options {
        if !r.stream {
            return Err(ApiError::bad("stream_options", "stream_options needs stream: true"));
        }
        r.include_usage = u;
    }
    Ok(r)
}

#[derive(Clone, Debug)]
pub struct Usage {
    pub prompt: usize,
    pub completion: usize,
    pub reasoning: usize,
    pub reused: usize,
}

impl Usage {
    pub fn json(&self) -> Value {
        json!({
            "prompt_tokens": self.prompt,
            "completion_tokens": self.completion,
            "total_tokens": self.prompt + self.completion,
            "prompt_tokens_details": {"cached_tokens": self.reused},
            "completion_tokens_details": {"reasoning_tokens": self.reasoning},
        })
    }
}

pub fn tool_call_json(id: &str, c: &ToolCall) -> Value {
    json!({"id": id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}})
}

/// The non-streaming response's `message`.
pub fn message_json(m: &Message, ids: &[String]) -> Value {
    let mut v = json!({"role": "assistant"});
    v["content"] = if m.content.is_empty() && !m.tool_calls.is_empty() { Value::Null } else { json!(m.content) };
    if !m.reasoning.is_empty() {
        v["reasoning_content"] = json!(m.reasoning);
    }
    if !m.tool_calls.is_empty() {
        v["tool_calls"] = Value::Array(m.tool_calls.iter().zip(ids).map(|(c, id)| tool_call_json(id, c)).collect());
    }
    v
}

pub fn completion_json(id: &str, created: u64, model: &str, m: &Message, ids: &[String], finish: &str, usage: &Usage, timings: Value) -> Value {
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "message": message_json(m, ids), "finish_reason": finish, "logprobs": null}],
        "usage": usage.json(),
        "timings": timings,
    })
}

pub fn chunk_json(id: &str, created: u64, model: &str, delta: Value, finish: Option<&str>) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": null}],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::template::ChatTemplate;

    fn req(s: &str) -> Result<ChatRequest, ApiError> {
        parse_request(s.as_bytes())
    }

    #[test]
    fn a_full_request() {
        let r = req(r#"{"model": "x", "messages": [
            {"role": "developer", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": null, "refusal": null, "reasoning": "think",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"b\": 1, \"a\": {\"y\": 2, \"x\": 3}}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"}],
            "tools": [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}, "strict": false}}],
            "tool_choice": "none", "temperature": 0, "top_p": 0.5, "top_k": 40, "seed": 7, "max_completion_tokens": 9,
            "stop": ["a", "b"], "stream": true, "stream_options": {"include_usage": true}, "reasoning_effort": "low",
            "n": 1, "presence_penalty": 0, "logprobs": false, "user": "u", "parallel_tool_calls": false}"#)
        .unwrap();
        assert_eq!(r.messages[0].get("role").unwrap().as_str(), Some("system"));
        let a = &r.messages[2];
        assert_eq!(a.get("reasoning_content").unwrap().as_str(), Some("think"));
        assert!(a.get("refusal").is_none());
        let args = a.get("tool_calls").unwrap().as_arr().unwrap()[0].get("function").unwrap().get("arguments").unwrap();
        assert_eq!(args.to_compact(), r#"{"b":1,"a":{"y":2,"x":3}}"#);
        assert_eq!((r.tool_choice, r.temperature, r.top_k, r.seed, r.max_tokens), (ToolChoice::None, 0.0, 40, Some(7), Some(9)));
        assert!(r.stream && r.include_usage && !r.parallel_tool_calls);
    }

    #[test]
    fn unknown_and_unsupported_fields_are_400s() {
        for (body, param) in [
            (r#"{"messages": [{"role": "user", "content": "x"}], "frobnicate": 1}"#, "frobnicate"),
            (r#"{"messages": [{"role": "user", "content": "x", "foo": 1}]}"#, "messages[0].foo"),
            (r#"{"messages": [{"role": "user", "content": "x"}], "tool_choice": "required"}"#, "tool_choice"),
            (r#"{"messages": [{"role": "user", "content": "x"}], "n": 2}"#, "n"),
            (r#"{"messages": [{"role": "user", "content": "x"}], "temperature": 3}"#, "temperature"),
            (r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]}"#, "messages[0].content[0].type"),
            (r#"{"messages": [{"role": "user", "content": "x"}], "stream_options": {"include_usage": true}}"#, "stream_options"),
            (r#"{"messages": [{"role": "assistant", "content": "x", "tool_calls": [{"function": {"name": "f", "arguments": "[1]"}}]}]}"#, "messages[0].tool_calls[0].function.arguments"),
            (r#"{"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function", "function": {"name": "f", "strict": "yes"}}]}"#, "tools[0].function.strict"),
            (r#"{"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "high"}}"#, "chat_template_kwargs.reasoning_effort"),
            (r#"{"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"reasoning_effort": 0.2}, "reasoning_effort": "low"}"#, "reasoning_effort"),
            (r#"{"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"enable_thinking": false}}"#, "chat_template_kwargs.enable_thinking"),
            (r#"{"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"reasoning_effort": [1]}}"#, "chat_template_kwargs.reasoning_effort"),
            (r#"{"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": "low"}"#, "chat_template_kwargs"),
            (r#"{"messages": [{"role": "user", "content": "x"}], "presence_penalty": 0.5}"#, "presence_penalty"),
            (r#"{"messages": [{"role": "user", "content": null}]}"#, "messages[0].content"),
            (r#"{"messages": [{"role": "robot", "content": "x"}]}"#, "messages[0].role"),
            (r#"{"messages": []}"#, "messages"),
            (r#"{"model": "m"}"#, "messages"),
        ] {
            let e = req(body).unwrap_err();
            assert_eq!((e.status, e.param.as_deref()), (400, Some(param)), "{body}: {}", e.message);
        }
        assert_eq!(req("{").unwrap_err().status, 400);
        assert_eq!(req("[]").unwrap_err().status, 400);
    }

    #[test]
    fn the_effort_both_ways() {
        let effort = |b: &str| req(b).unwrap().reasoning_effort.map(|j| j.to_compact());
        let m = r#""messages": [{"role": "user", "content": "x"}]"#;
        assert_eq!(effort(&format!(r#"{{{m}, "reasoning_effort": "low", "chat_template_kwargs": {{"reasoning_effort": "low"}}}}"#)).as_deref(), Some(r#""low""#));
        assert_eq!(effort(&format!(r#"{{{m}, "chat_template_kwargs": {{"reasoning_effort": 0.35}}}}"#)).as_deref(), Some("0.35"));
        assert_eq!(effort(&format!(r#"{{{m}, "chat_template_kwargs": {{"reasoning_effort": 0}}, "reasoning_effort": 0.0}}"#)).as_deref(), Some("0"));
        assert_eq!(effort(&format!(r#"{{{m}, "chat_template_kwargs": {{}}}}"#)), None);
        assert_eq!(effort(&format!(r#"{{{m}, "chat_template_kwargs": {{"reasoning_effort": null}}, "reasoning_effort": "max"}}"#)).as_deref(), Some(r#""max""#));
    }

    /// The four tasks' bodies as the eval runner sends them (`fixtures/serve/eval-bodies.json`, from its
    /// Inspect logs by `scripts/serve/eval_bodies.py`): accepted, the effort from both routes, BFCL's
    /// `strict: true` tools kept for the template.
    #[test]
    fn the_eval_runners_requests_are_accepted() {
        let f: Value = serde_json::from_str(include_str!("../../fixtures/serve/eval-bodies.json")).unwrap();
        let tasks = f["tasks"].as_object().unwrap();
        assert_eq!(tasks.len(), 4);
        for (task, t) in tasks {
            let r = parse_request(serde_json::to_string(&t["body"]).unwrap().as_bytes()).unwrap_or_else(|e| panic!("{task}: {e:?}"));
            assert_eq!(r.reasoning_effort.map(|j| j.to_compact()).as_deref(), Some(r#""low""#), "{task}");
            assert_eq!((r.temperature, r.max_tokens, r.stream), (0.0, Some(4096), false), "{task}");
            assert_eq!(r.tools.is_some(), task == "bfcl", "{task}");
        }
    }

    #[test]
    fn nulls_are_absent() {
        let r = req(r#"{"messages": [{"role": "user", "content": "x", "name": null}], "temperature": null, "tools": null, "stop": null}"#).unwrap();
        assert_eq!((r.temperature, r.tools.is_none(), r.stop.len()), (1.0, true, 0));
    }

    // E1: the default effort. The 14 prompt cases are the template tests' shapes (tools, a tool result,
    // two calls, multi-turn, reasoning sent back, parts, unicode, system only), each with the reference's text
    // from the venv's transformers; the template is the checkpoint's own (fixtures/serve/chat_template.jinja).
    // The tokenizer is a pure function of the text, so equal texts are equal ids (the device proofs compare ids).

    fn cases() -> Vec<(String, ChatRequest, String)> {
        let f: Value = serde_json::from_str(include_str!("../../fixtures/serve/prompt-cases.json")).unwrap();
        f["cases"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c["id"].as_str().unwrap().to_string(), req(&c["request"].to_string()).unwrap(), c["text"].as_str().unwrap().to_string()))
            .collect()
    }

    fn render(t: &ChatTemplate, d: &DefaultEffort, r: &ChatRequest) -> String {
        t.render(&r.messages, r.tools.as_deref(), d.resolve(r.reasoning_effort.as_ref()).0).unwrap()
    }

    fn template() -> ChatTemplate {
        ChatTemplate::from_source(include_str!("../../fixtures/serve/chat_template.jinja")).unwrap()
    }

    #[test]
    fn default_effort_spellings() {
        let d = |s: &str| DefaultEffort::parse(s);
        assert_eq!(d("template"), Ok(DefaultEffort::Template));
        assert_eq!(d("max"), Ok(DefaultEffort::Value(J::Str("max".into()))));
        assert_eq!(d("0"), Ok(DefaultEffort::Value(J::Int(0))));
        assert_eq!(d("0.35"), Ok(DefaultEffort::Value(J::Float(0.35))));
        assert!(d("0.00001").is_err() && d("nan").is_err() && d("inf").is_err());
        assert_eq!(d("template").unwrap().name().to_compact(), r#""template""#);
        assert_eq!(d("0.35").unwrap().name().to_compact(), "0.35");
        let low = J::Str("low".into());
        assert_eq!(d("max").unwrap().resolve(Some(&low)), (Some(&low), "request"));
        assert_eq!(d("max").unwrap().resolve(None).1, "default");
        assert_eq!(d("template").unwrap().resolve(None), (None, "default"));
    }

    /// The template refuses a level it does not know, which is what stops the server at startup.
    #[test]
    fn the_template_judges_the_default() {
        let t = template();
        let msgs = [J::parse(r#"{"role": "user", "content": "x"}"#).unwrap()];
        for ok in ["none", "minimal", "low", "medium", "high", "xhigh", "max", "0.5", "0", "0.99"] {
            assert!(t.render(&msgs, None, DefaultEffort::parse(ok).unwrap().resolve(None).0).is_ok(), "{ok}");
        }
        for bad in ["maxx", "1.5", "0.995"] {
            let e = t.render(&msgs, None, DefaultEffort::parse(bad).unwrap().resolve(None).0).unwrap_err();
            assert!(e.contains("reasoning_effort") || e.contains("Unknown"), "{bad}: {e}");
        }
    }

    /// (a) default max, a request naming none, renders what the same request naming "max" renders.
    #[test]
    fn identity_a_default_max_is_naming_max() {
        let (t, max) = (template(), DefaultEffort::parse("max").unwrap());
        let mut n = 0;
        for (id, r, _) in cases() {
            if r.reasoning_effort.is_some() {
                continue;
            }
            let mut named = r.clone();
            named.reasoning_effort = Some(J::Str("max".into()));
            assert_eq!(render(&t, &max, &r), render(&t, &DefaultEffort::Template, &named), "{id}");
            assert!(render(&t, &max, &r).contains("Thinking effort level: 0.99"), "{id}");
            assert!(render(&t, &DefaultEffort::Template, &r).contains("Thinking effort level: 0.9<"), "{id}");
            n += 1;
        }
        assert!(n >= 9, "{n} cases name no effort");
    }

    /// (b) `template` is the server before E1: the reference's text, byte for byte, for every case.
    #[test]
    fn identity_b_template_is_before() {
        let t = template();
        for (id, r, text) in cases() {
            assert_eq!(t.render(&r.messages, r.tools.as_deref(), r.reasoning_effort.as_ref()).unwrap(), text, "{id}: before");
            assert_eq!(render(&t, &DefaultEffort::Template, &r), text, "{id}: --default-effort template");
        }
    }

    /// (c) `--default-effort high` renders the same prompts as `template`: the template falls back to 0.9,
    /// `high` maps to 0.9, and both print "0.9".
    #[test]
    fn identity_c_high_is_template() {
        let (t, high) = (template(), DefaultEffort::parse("high").unwrap());
        for (id, r, _) in cases() {
            assert_eq!(render(&t, &high, &r), render(&t, &DefaultEffort::Template, &r), "{id}");
        }
    }

    /// (d) a request that names an effort is rendered the same under any default.
    #[test]
    fn identity_d_a_named_effort_ignores_the_default() {
        let t = template();
        for (id, mut r, _) in cases() {
            for e in ["low", "none", "max"] {
                r.reasoning_effort = Some(J::Str(e.into()));
                let by_template = render(&t, &DefaultEffort::Template, &r);
                for d in ["max", "high", "low", "0.5"] {
                    assert_eq!(render(&t, &DefaultEffort::parse(d).unwrap(), &r), by_template, "{id} {e} under {d}");
                }
            }
        }
    }

    #[test]
    fn knobs_validate_f32_finiteness_and_range() {
        let ok = parse_request(br#"{"messages":[{"role":"user","content":"hi"}],"knobs":{"a":100.0,"b":-100.0,"c":0.5}}"#).unwrap();
        assert_eq!(ok.knobs["a"], 100.0);
        assert_eq!(ok.knobs["b"], -100.0);
        assert_eq!(ok.knobs["c"], 0.5);

        // Overflow f64 -> f32 inf (1e39) must return 400
        let err_ovf = parse_request(br#"{"messages":[{"role":"user","content":"hi"}],"knobs":{"a":1e39}}"#).unwrap_err();
        assert_eq!(err_ovf.status, 400);
        assert_eq!(err_ovf.param.as_deref(), Some("knobs.a"));

        // Magnitude > 100 must return 400
        let err_hi = parse_request(br#"{"messages":[{"role":"user","content":"hi"}],"knobs":{"a":100.5}}"#).unwrap_err();
        assert_eq!(err_hi.status, 400);
        let err_lo = parse_request(br#"{"messages":[{"role":"user","content":"hi"}],"inkpot_knobs":{"b":-100.1}}"#).unwrap_err();
        assert_eq!(err_lo.status, 400);
        assert_eq!(err_lo.param.as_deref(), Some("inkpot_knobs.b"));
    }
}
