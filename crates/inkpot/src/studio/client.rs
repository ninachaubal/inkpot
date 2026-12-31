//! Minimal stdlib-only HTTP/1.1 + SSE client over loopback `TcpStream` for `inkpot studio`.
//!
//! Zero external HTTP client dependencies. Supports:
//! - `GET /health`
//! - `GET /v1/models`
//! - `POST /v1/characters/reload`
//! - `POST /v1/chat/completions` (streaming SSE, cancellable via `AtomicBool`, runnable concurrently
//!   for A/B Audition Split!)

use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

#[derive(Clone, Debug)]
pub struct Client {
    pub host: String,
    pub port: u16,
}

#[derive(Clone, Debug, Default)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub default_knobs: BTreeMap<String, f32>,
    pub available_knobs: Vec<String>,
    pub has_tier_b: bool,
    pub param_bytes: u64,
    pub is_base: bool,
}

#[derive(Clone, Debug, Default)]
pub struct HealthInfo {
    pub status: String,
    pub backend: String,
    pub trunk: String,
    pub model: String,
    pub characters: Vec<String>,
    pub max_ctx: usize,
    pub spec_enabled: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCallRecord {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug)]
pub struct ChatMsg {
    pub role: String,
    pub content: String,
    pub tool_calls: Vec<ToolCallRecord>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

impl ChatMsg {
    pub fn simple(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StreamChatReq {
    pub model: String,
    pub messages: Vec<ChatMsg>,
    pub knobs: BTreeMap<String, f32>,
    pub ignore_character_system: bool,
    pub temperature: f64,
    pub max_tokens: Option<usize>,
    pub seed: Option<u64>,
    pub tools: Vec<Value>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamLane {
    Single,
    SplitA,
    SplitB,
    CharAgent,
}

#[derive(Clone, Debug)]
pub enum StreamEvent {
    Reasoning(StreamLane, String),
    Content(StreamLane, String),
    Done {
        lane: StreamLane,
        tok_per_sec: Option<f64>,
        spec_tpc: Option<f64>,
        prompt_tokens: usize,
        completion_tokens: usize,
        reasoning_tokens: usize,
        cached_tokens: usize,
        tool_calls: Vec<ToolCallRecord>,
    },
    Error(StreamLane, String),
}

impl Client {
    pub fn from_url(url: &str) -> Result<Client, String> {
        Self::from_url_for("--server", url)
    }

    pub fn from_url_for(flag_name: &str, url: &str) -> Result<Client, String> {
        let trimmed = url.trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("https://") {
            return Err(format!(
                "{flag_name} does not support HTTPS/TLS (use a local http://host:port OpenAI-compatible server, e.g. inkpot serve, llama-server, or vLLM)"
            ));
        }
        let without_scheme = if lower.starts_with("http://") {
            &trimmed[7..]
        } else if trimmed.contains("://") {
            return Err(format!(
                "{flag_name} {url:?}: unsupported URL scheme (use http://host:port or http://host:port/v1)"
            ));
        } else {
            trimmed
        };
        let mut authority = without_scheme.trim_end_matches('/');
        if let Some(base) = authority.strip_suffix("/v1") {
            authority = base.trim_end_matches('/');
        }
        if authority.contains('/') {
            return Err(format!(
                "{flag_name} {url:?}: unsupported path prefix (expected http://host:port or http://host:port/v1)"
            ));
        }
        let (host, port_s) = authority
            .rsplit_once(':')
            .ok_or_else(|| format!("{flag_name} {url:?}: expected http://host:port"))?;
        let port: u16 = port_s
            .parse()
            .map_err(|_| format!("{flag_name} {url:?}: invalid port {port_s:?}"))?;
        if host.is_empty() {
            return Err(format!("{flag_name} {url:?}: empty host"));
        }
        Ok(Client {
            host: host.to_string(),
            port,
        })
    }

    pub fn from_addr(addr: std::net::SocketAddr) -> Client {
        Client {
            host: addr.ip().to_string(),
            port: addr.port(),
        }
    }

    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }

    fn connect(&self, timeout: Duration) -> Result<TcpStream, String> {
        let addr = format!("{}:{}", self.host, self.port);
        let stream = TcpStream::connect(&addr)
            .map_err(|e| format!("connect {addr}: {e}"))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
        Ok(stream)
    }

    fn request_json(&self, method: &str, path: &str, body: Option<&[u8]>) -> Result<(u16, Value), String> {
        let mut s = self.connect(Duration::from_secs(30))?;
        let payload = body.unwrap_or(&[]);
        let head = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host,
            self.port,
            payload.len()
        );
        s.write_all(head.as_bytes()).map_err(|e| format!("write head: {e}"))?;
        if !payload.is_empty() {
            s.write_all(payload).map_err(|e| format!("write body: {e}"))?;
        }
        s.flush().map_err(|e| format!("flush: {e}"))?;

        let mut raw = Vec::new();
        s.read_to_end(&mut raw).map_err(|e| format!("read response: {e}"))?;
        let sep = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| "malformed HTTP response (missing header terminator)".to_string())?;
        let head_str = std::str::from_utf8(&raw[..sep]).map_err(|e| format!("bad response header: {e}"))?;
        let status = parse_status(head_str)?;
        let chunked = head_str.to_ascii_lowercase().contains("transfer-encoding: chunked");
        let body_bytes = if chunked {
            decode_chunked(&raw[sep + 4..])?
        } else {
            raw[sep + 4..].to_vec()
        };
        let v: Value = serde_json::from_slice(&body_bytes)
            .map_err(|e| format!("invalid JSON from {path} (HTTP {status}): {e}"))?;
        Ok((status, v))
    }

    pub fn health(&self) -> Result<HealthInfo, String> {
        let (code, v) = self.request_json("GET", "/health", None)?;
        if code != 200 {
            return Err(format!("/health returned HTTP {code}: {v}"));
        }
        let chars = v["characters"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default();
        let spec_enabled = v
            .get("spec")
            .and_then(|s| s.get("enabled"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Ok(HealthInfo {
            status: v["status"].as_str().unwrap_or("unknown").to_string(),
            backend: v["backend"].as_str().unwrap_or("metal").to_string(),
            trunk: v["trunk"].as_str().unwrap_or("instruct").to_string(),
            model: v["model"].as_str().unwrap_or("inkling-2-mini").to_string(),
            characters: chars,
            max_ctx: v["max_ctx"].as_u64().unwrap_or(8192) as usize,
            spec_enabled,
        })
    }

    pub fn list_models(&self) -> Result<Vec<ModelInfo>, String> {
        let (code, v) = self.request_json("GET", "/v1/models", None)?;
        if code != 200 {
            return Err(format!("/v1/models returned HTTP {code}: {v}"));
        }
        let mut out = Vec::new();
        if let Some(arr) = v["data"].as_array() {
            for (idx, item) in arr.iter().enumerate() {
                let id = item["id"].as_str().unwrap_or("").to_string();
                if id.is_empty() {
                    continue;
                }
                let name = item["name"].as_str().unwrap_or(&id).to_string();
                let description = item["description"].as_str().unwrap_or("").to_string();
                let mut default_knobs = BTreeMap::new();
                if let Some(obj) = item["default_knobs"].as_object() {
                    for (k, kv) in obj {
                        if let Some(f) = kv.as_f64() {
                            default_knobs.insert(k.clone(), f as f32);
                        }
                    }
                }
                let available_knobs = item["available_knobs"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                    .unwrap_or_default();
                out.push(ModelInfo {
                    id,
                    name,
                    description,
                    default_knobs,
                    available_knobs,
                    has_tier_b: item["has_tier_b"].as_bool().unwrap_or(false),
                    param_bytes: item["param_bytes"].as_u64().unwrap_or(0),
                    is_base: idx == 0,
                });
            }
        }
        Ok(out)
    }

    pub fn reload_characters(&self) -> Result<Vec<String>, String> {
        let (code, v) = self.request_json("POST", "/v1/characters/reload", Some(b"{}"))?;
        if code != 200 {
            let msg = v["error"]["message"]
                .as_str()
                .map(String::from)
                .unwrap_or_else(|| v.to_string());
            return Err(format!("reload failed (HTTP {code}): {msg}"));
        }
        let chars = v["characters"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default();
        Ok(chars)
    }

    /// Stream a chat completion over SSE into `tx`. Intended to be invoked on a background thread.
    pub fn stream_chat(
        &self,
        lane: StreamLane,
        req: StreamChatReq,
        tx: Sender<StreamEvent>,
        cancel: Arc<AtomicBool>,
    ) {
        if let Err(e) = self.stream_chat_inner(lane, req, &tx, &cancel) {
            if !cancel.load(Ordering::Relaxed) {
                let _ = tx.send(StreamEvent::Error(lane, e));
            }
        }
    }

    fn stream_chat_inner(
        &self,
        lane: StreamLane,
        req: StreamChatReq,
        tx: &Sender<StreamEvent>,
        cancel: &AtomicBool,
    ) -> Result<(), String> {
        let mut s = self.connect(Duration::from_millis(150))?;
        let msgs: Vec<Value> = req
            .messages
            .iter()
            .map(|m| {
                if m.role == "assistant" && !m.tool_calls.is_empty() {
                    let calls: Vec<Value> = m
                        .tool_calls
                        .iter()
                        .map(|tc| {
                            let args = if tc.arguments.trim().is_empty() {
                                "{}"
                            } else {
                                tc.arguments.as_str()
                            };
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": args,
                                }
                            })
                        })
                        .collect();
                    let content_val = if m.content.is_empty() {
                        Value::Null
                    } else {
                        json!(m.content)
                    };
                    json!({
                        "role": "assistant",
                        "content": content_val,
                        "tool_calls": calls,
                    })
                } else if m.role == "tool" {
                    let mut obj = json!({
                        "role": "tool",
                        "content": m.content,
                    });
                    if let Some(id) = &m.tool_call_id {
                        obj["tool_call_id"] = json!(id);
                    }
                    if let Some(name) = &m.name {
                        obj["name"] = json!(name);
                    }
                    obj
                } else {
                    json!({"role": m.role, "content": m.content})
                }
            })
            .collect();
        let mut body = json!({
            "model": req.model,
            "messages": msgs,
            "temperature": req.temperature,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        if !req.knobs.is_empty() {
            body["knobs"] = json!(req.knobs);
        }
        if req.ignore_character_system {
            body["ignore_character_system"] = json!(true);
        }
        if let Some(mt) = req.max_tokens {
            body["max_tokens"] = json!(mt);
        }
        if let Some(seed) = req.seed {
            body["seed"] = json!(seed);
        }
        if !req.tools.is_empty() {
            body["tools"] = Value::Array(req.tools.clone());
        }
        let payload = serde_json::to_vec(&body).map_err(|e| e.to_string())?;
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host,
            self.port,
            payload.len()
        );
        s.write_all(head.as_bytes()).map_err(|e| format!("write head: {e}"))?;
        s.write_all(&payload).map_err(|e| format!("write body: {e}"))?;
        s.flush().map_err(|e| format!("flush: {e}"))?;

        let mut reader = BufReader::new(s);
        let mut header_lines = String::new();
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Ok(());
            }
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => return Err("server closed connection before response headers".into()),
                Ok(_) => {
                    if line == "\r\n" || line == "\n" {
                        break;
                    }
                    header_lines.push_str(&line);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut => {
                    continue;
                }
                Err(e) => return Err(format!("read response head: {e}")),
            }
        }
        let status = parse_status(&header_lines)?;
        if status != 200 {
            let mut err_body = String::new();
            let _ = reader.get_ref().set_read_timeout(Some(Duration::from_secs(5)));
            let _ = reader.read_to_string(&mut err_body);
            let msg = serde_json::from_str::<Value>(&err_body)
                .ok()
                .and_then(|v| v["error"]["message"].as_str().map(String::from))
                .unwrap_or_else(|| err_body.trim().to_string());
            return Err(format!("HTTP {status}: {msg}"));
        }

        let t0 = Instant::now();
        let mut tok_per_sec: Option<f64> = None;
        let mut spec_tpc: Option<f64> = None;
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut reasoning_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut chunks_seen = 0usize;
        let mut pending_tools: BTreeMap<usize, ToolCallRecord> = BTreeMap::new();

        loop {
            if cancel.load(Ordering::Relaxed) {
                return Ok(());
            }
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
                    let Some(data) = trimmed.strip_prefix("data: ") else {
                        continue;
                    };
                    if data == "[DONE]" {
                        break;
                    }
                    let Ok(v) = serde_json::from_str::<Value>(data) else {
                        continue;
                    };
                    if let Some(err) = v.get("error") {
                        let msg = err["message"].as_str().unwrap_or("stream error").to_string();
                        return Err(msg);
                    }
                    if let Some(t) = v.get("timings") {
                        if let Some(rps) = t["predicted_per_second"].as_f64() {
                            tok_per_sec = Some(rps);
                        }
                        if let Some(tpc) = t.get("spec").and_then(|s| s.get("tokens_per_cycle")).and_then(Value::as_f64) {
                            spec_tpc = Some(tpc);
                        }
                    }
                    if let Some(u) = v.get("usage") {
                        prompt_tokens = u["prompt_tokens"].as_u64().unwrap_or(prompt_tokens as u64) as usize;
                        completion_tokens = u["completion_tokens"].as_u64().unwrap_or(completion_tokens as u64) as usize;
                        reasoning_tokens = u["completion_tokens_details"]["reasoning_tokens"]
                            .as_u64()
                            .unwrap_or(reasoning_tokens as u64) as usize;
                        cached_tokens = u["prompt_tokens_details"]["cached_tokens"]
                            .as_u64()
                            .unwrap_or(cached_tokens as u64) as usize;
                    }
                    if let Some(delta) = v.get("choices").and_then(|c| c.get(0)).and_then(|c| c.get("delta")) {
                        if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                            if !r.is_empty() {
                                chunks_seen += 1;
                                let _ = tx.send(StreamEvent::Reasoning(lane, r.to_string()));
                            }
                        }
                        if let Some(c) = delta.get("content").and_then(Value::as_str) {
                            if !c.is_empty() {
                                chunks_seen += 1;
                                let _ = tx.send(StreamEvent::Content(lane, c.to_string()));
                            }
                        }
                        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                            for tc in tcs {
                                let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                                let rec = pending_tools.entry(idx).or_insert_with(|| ToolCallRecord {
                                    id: format!("call_{idx}"),
                                    name: String::new(),
                                    arguments: String::new(),
                                });
                                if let Some(id) = tc.get("id").and_then(Value::as_str) {
                                    if !id.is_empty() {
                                        rec.id = id.to_string();
                                    }
                                }
                                if let Some(func) = tc.get("function") {
                                    if let Some(name) = func.get("name").and_then(Value::as_str) {
                                        if !name.is_empty() {
                                            rec.name.push_str(name);
                                        }
                                    }
                                    if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                                        if !args.is_empty() {
                                            rec.arguments.push_str(args);
                                        }
                                    }
                                }
                                chunks_seen += 1;
                            }
                        }
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut => {
                    continue;
                }
                Err(e) => return Err(format!("read SSE: {e}")),
            }
        }

        if tok_per_sec.is_none() && chunks_seen > 0 {
            let secs = t0.elapsed().as_secs_f64().max(0.001);
            tok_per_sec = Some((completion_tokens.max(chunks_seen) as f64 / secs * 10.0).round() / 10.0);
        }
        let tool_calls: Vec<ToolCallRecord> = pending_tools
            .into_values()
            .filter(|tc| !tc.name.is_empty())
            .collect();
        let _ = tx.send(StreamEvent::Done {
            lane,
            tok_per_sec,
            spec_tpc,
            prompt_tokens,
            completion_tokens,
            reasoning_tokens,
            cached_tokens,
            tool_calls,
        });
        Ok(())
    }
}

fn parse_status(head: &str) -> Result<u16, String> {
    let first = head.lines().next().unwrap_or("");
    let code_s = first
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| format!("bad HTTP status line {first:?}"))?;
    code_s
        .parse::<u16>()
        .map_err(|_| format!("bad HTTP status code {code_s:?}"))
}

fn decode_chunked(mut rest: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let Some(pos) = rest.windows(2).position(|w| w == b"\r\n") else {
            return Err("truncated chunked body".into());
        };
        let sz_s = std::str::from_utf8(&rest[..pos])
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let sz = usize::from_str_radix(sz_s, 16)
            .map_err(|_| format!("bad chunk size {sz_s:?}"))?;
        rest = &rest[pos + 2..];
        if sz == 0 {
            break;
        }
        if rest.len() < sz + 2 {
            return Err("truncated chunk payload".into());
        }
        out.extend_from_slice(&rest[..sz]);
        rest = &rest[sz + 2..];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_url_for_handles_v1_ipv6_https_and_flag_name() {
        let c1 = Client::from_url_for("--agent-server", "http://127.0.0.1:18432/v1").unwrap();
        assert_eq!(c1.host, "127.0.0.1");
        assert_eq!(c1.port, 18432);

        let c2 = Client::from_url_for("--agent-server", "http://[::1]:18432/v1/").unwrap();
        assert_eq!(c2.host, "[::1]");
        assert_eq!(c2.port, 18432);

        let c3 = Client::from_url_for("--server", "127.0.0.1:18431/").unwrap();
        assert_eq!(c3.host, "127.0.0.1");
        assert_eq!(c3.port, 18431);

        let err_tls =
            Client::from_url_for("--agent-server", "https://api.openai.com/v1").unwrap_err();
        assert!(err_tls.contains("--agent-server"), "{err_tls}");
        assert!(err_tls.contains("does not support HTTPS/TLS"), "{err_tls}");

        let err_port =
            Client::from_url_for("--agent-server", "http://127.0.0.1:notaport").unwrap_err();
        assert!(err_port.contains("--agent-server"), "{err_port}");
        assert!(!err_port.contains("--server "), "{err_port}");

        let err_path =
            Client::from_url_for("--agent-server", "http://127.0.0.1:18432/custom/path")
                .unwrap_err();
        assert!(err_path.contains("--agent-server"), "{err_path}");
    }
}
