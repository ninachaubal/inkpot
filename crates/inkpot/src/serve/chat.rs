//! The model's own output format, parsed into OpenAI's message parts.
//!
//! From the chat template (how an assistant turn is rendered) and `response_template` in
//! tokenizer_config.json (how the vendor parses one), confirmed against llama.cpp's
//! `common/parsers/inkling.cpp` (MIT; read for the format only): an assistant turn is a list of
//! blocks, each closed by `<|end_message|>`, and the turn ends with `<|content_model_end_sampling|>`
//! (the EOS id, 200006):
//!
//! ```text
//! <|message_model|><|content_thinking|>…<|end_message|>        → reasoning_content
//! <|message_model|><|content_text|>…<|end_message|>            → content
//! <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{…}}<|end_message|>  → a tool call
//! <|content_model_end_sampling|>
//! ```
//!
//! Repeated blocks of one kind are joined with "" (response_template: `"join": ""`).
//! `<|content_tool_error|>` and `<|content_invoke_tool_text|>` blocks are content
//! (response_template's `content` field opens on any of the three).
//!
//! The parser works on token ids: every marker is one special token, so no text matching is needed,
//! and a marker can never be split across tokens. Text inside a block is decoded incrementally
//! (`Utf8Stream`). A tool-call block is held until its `<|end_message|>`, then validated: a JSON
//! object with a string `name` and an object `args`. Anything else is not a call: the block's raw
//! text (markers included) is returned as content. A call is therefore never half-sent, and
//! streaming and non-streaming agree on what is a call.

use super::json::J;
use super::tokenizer::{Tokenizer, Utf8Stream};

/// The special tokens of the format.
#[derive(Clone, Copy, Debug)]
pub struct Marks {
    pub header: u32,
    pub think: u32,
    pub text: u32,
    pub tool_json: u32,
    pub tool_text: u32,
    pub tool_error: u32,
    pub end: u32,
    pub eos: u32,
}

impl Marks {
    pub fn of(t: &Tokenizer) -> Result<Marks, String> {
        let g = |s: &str| t.added_id(s).ok_or(format!("the tokenizer has no {s}"));
        Ok(Marks {
            header: g("<|message_model|>")?,
            think: g("<|content_thinking|>")?,
            text: g("<|content_text|>")?,
            tool_json: g("<|content_invoke_tool_json|>")?,
            tool_text: g("<|content_invoke_tool_text|>")?,
            tool_error: g("<|content_tool_error|>")?,
            end: g("<|end_message|>")?,
            eos: g("<|content_model_end_sampling|>")?,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    /// The `args` object, as the model wrote it.
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Reasoning(String),
    Content(String),
    Tool(ToolCall),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    /// Between blocks: expecting `<|message_model|>` (or the end).
    Between,
    /// After `<|message_model|>`: the optional name, up to the block's content mark.
    Header,
    Reasoning,
    Content,
    Tool,
}

pub struct Parser {
    m: Marks,
    allow_tools: bool,
    state: State,
    utf8: Utf8Stream,
    /// The current header's or tool block's raw ids (for a malformed call's text, and the name).
    raw: Vec<u32>,
    name: Vec<u8>,
    body: Vec<u8>,
}

/// The end (exclusive) of the JSON value that starts at byte i of s, which is valid JSON there.
fn value_end(s: &[u8], mut i: usize) -> Option<usize> {
    match *s.get(i)? {
        b'"' => {
            i += 1;
            loop {
                match *s.get(i)? {
                    b'\\' => i += 2,
                    b'"' => return Some(i + 1),
                    _ => i += 1,
                }
            }
        }
        b'{' | b'[' => {
            let mut depth = 0usize;
            loop {
                match *s.get(i)? {
                    b'"' => {
                        i = value_end(s, i)?;
                        continue;
                    }
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(i + 1);
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
        }
        _ => {
            while i < s.len() && !matches!(s[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r') {
                i += 1;
            }
            Some(i)
        }
    }
}

/// The raw text of member `key` of the JSON object `body` (valid JSON); the last one if repeated,
/// as a parse keeps it.
fn member_text<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let s = body.as_bytes();
    let ws = |mut i: usize| {
        while i < s.len() && s[i].is_ascii_whitespace() {
            i += 1;
        }
        i
    };
    let mut i = ws(0);
    if s.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    let mut found = None;
    loop {
        i = ws(i);
        if s.get(i) == Some(&b'}') {
            return found;
        }
        let ke = value_end(s, i)?;
        let k: String = serde_json::from_str(&body[i..ke]).ok()?;
        i = ws(ke);
        if s.get(i) != Some(&b':') {
            return None;
        }
        i = ws(i + 1);
        let ve = value_end(s, i)?;
        if k == key {
            found = Some(&body[i..ve]);
        }
        i = ws(ve);
        if s.get(i) == Some(&b',') {
            i += 1;
        }
    }
}

/// A tool block's body → a call, or None if it is not one: a JSON object of exactly a non-empty
/// string `name` and an object `args`. The arguments are the model's own text of `args` (as
/// llama.cpp returns them: `{"arg1": 1}` keeps its space).
pub fn parse_call(body: &str) -> Option<ToolCall> {
    let j = J::parse(body.trim()).ok()?;
    let obj = j.as_obj()?;
    if obj.len() != 2 {
        return None;
    }
    let name = j.get("name")?.as_str()?;
    if name.is_empty() || j.get("args")?.as_obj().is_none() {
        return None;
    }
    let arguments = member_text(body.trim(), "args")?.to_string();
    Some(ToolCall { name: name.to_string(), arguments })
}

impl Parser {
    pub fn new(m: Marks) -> Parser {
        Parser::with_allow_tools(m, true)
    }

    /// Construct a parser that optionally suppresses `<|content_invoke_tool_json|>` blocks.
    ///
    /// When `allow_tools` is `false` (no tools were declared on the request), any tool-invocation
    /// block—whether valid JSON, malformed JSON, or truncated—is dropped cleanly instead of being
    /// emitted into `tool_calls` or leaked raw into `content`.
    pub fn with_allow_tools(m: Marks, allow_tools: bool) -> Parser {
        Parser {
            m,
            allow_tools,
            state: State::Between,
            utf8: Utf8Stream::default(),
            raw: vec![],
            name: vec![],
            body: vec![],
        }
    }

    fn text_event(&self, s: String) -> Option<Event> {
        if s.is_empty() {
            return None;
        }
        Some(match self.state {
            State::Reasoning => Event::Reasoning(s),
            _ => Event::Content(s),
        })
    }

    /// Close the current block (at `<|end_message|>`, or implicitly at a new header or the end).
    fn close(&mut self, t: &Tokenizer, out: &mut Vec<Event>, end_seen: bool) {
        match self.state {
            State::Reasoning | State::Content => {
                let s = self.utf8.finish();
                out.extend(self.text_event(s));
            }
            State::Tool => {
                if self.allow_tools {
                    let body = String::from_utf8_lossy(&self.body).into_owned();
                    match (end_seen, parse_call(&body)) {
                        (true, Some(c)) => out.push(Event::Tool(c)),
                        _ => {
                            let mut raw = self.raw.clone();
                            if end_seen {
                                raw.push(self.m.end);
                            }
                            out.push(Event::Content(t.decode(&raw)));
                        }
                    }
                }
            }
            State::Header => {
                // A header with no content mark: keep what was written when tools are allowed;
                // when `allow_tools` is false, drop truncated phantom tool headers cleanly.
                if self.allow_tools {
                    let mut raw = self.raw.clone();
                    if end_seen {
                        raw.push(self.m.end);
                    }
                    out.push(Event::Content(t.decode(&raw)));
                }
            }
            State::Between => {}
        }
        self.state = State::Between;
        self.raw.clear();
        self.name.clear();
        self.body.clear();
    }

    /// One generated id (not EOS: the caller stops there and calls `finish`). A header always
    /// closes the open block; an unclosed tool block is then not a call.
    pub fn push(&mut self, id: u32, t: &Tokenizer) -> Vec<Event> {
        let m = self.m;
        let mut out = Vec::new();
        if id == m.header {
            self.close(t, &mut out, false);
            self.state = State::Header;
            self.raw.push(id);
            return out;
        }
        match self.state {
            State::Between => {
                // Outside a block: a content mark opens a block without a header; anything else is
                // stray text, kept as content.
                if id == m.think {
                    self.state = State::Reasoning;
                } else if id == m.text || id == m.tool_text || id == m.tool_error {
                    self.state = State::Content;
                } else if id == m.tool_json {
                    self.state = State::Tool;
                    self.raw.push(id);
                } else if id != m.end {
                    // Stray text opens an implicit content block (closed by a mark, like any other).
                    self.state = State::Content;
                    let s = self.utf8.push(t.token_bytes(id));
                    out.extend(self.text_event(s));
                }
            }
            State::Header => {
                self.raw.push(id);
                if id == m.think {
                    self.state = State::Reasoning;
                } else if id == m.text || id == m.tool_text || id == m.tool_error {
                    self.state = State::Content;
                } else if id == m.tool_json {
                    self.state = State::Tool;
                } else if id == m.end {
                    self.raw.pop();
                    self.close(t, &mut out, true);
                } else {
                    self.name.extend_from_slice(t.token_bytes(id));
                }
                if matches!(self.state, State::Reasoning | State::Content) {
                    self.raw.clear();
                    self.name.clear();
                }
            }
            State::Reasoning | State::Content => {
                if id == m.end {
                    self.close(t, &mut out, true);
                } else {
                    let s = self.utf8.push(t.token_bytes(id));
                    out.extend(self.text_event(s));
                }
            }
            State::Tool => {
                if id == m.end {
                    self.close(t, &mut out, true);
                } else if !self.allow_tools && (id == m.text || id == m.think) {
                    // Recover from a malformed suppressed tool block missing `<|end_message|>`
                    // when a real content/thinking block mark arrives.
                    self.close(t, &mut out, false);
                    self.state = if id == m.think { State::Reasoning } else { State::Content };
                } else {
                    self.raw.push(id);
                    self.body.extend_from_slice(t.token_bytes(id));
                }
            }
        }
        out
    }

    /// The end of generation (EOS, a stop, or the token limit): flush what is open. An unclosed
    /// tool block is not a call.
    pub fn finish(&mut self, t: &Tokenizer) -> Vec<Event> {
        let mut out = Vec::new();
        self.close(t, &mut out, false);
        out
    }

    /// True right after a block header, before anything else of the block: where a tool call's
    /// name would start.
    pub fn after_header(&self) -> bool {
        self.state == State::Header && self.raw.len() == 1
    }

    /// True inside a reasoning block (what the generated tokens are counted as).
    pub fn in_reasoning(&self) -> bool {
        self.state == State::Reasoning
    }
}

/// A whole assistant turn, as the non-streaming response carries it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Message {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

impl Message {
    pub fn add(&mut self, e: &Event) {
        match e {
            Event::Reasoning(s) => self.reasoning.push_str(s),
            Event::Content(s) => self.content.push_str(s),
            Event::Tool(c) => self.tool_calls.push(c.clone()),
        }
    }
}

/// Parse a whole recorded output (the ids after the prompt), up to EOS.
pub fn parse_all(ids: &[u32], t: &Tokenizer, m: Marks) -> Message {
    parse_all_with_tools(ids, t, m, true)
}

/// Parse a whole recorded output up to EOS, suppressing unrequested tool-call blocks when
/// `allow_tools` is `false`.
pub fn parse_all_with_tools(ids: &[u32], t: &Tokenizer, m: Marks, allow_tools: bool) -> Message {
    let mut p = Parser::with_allow_tools(m, allow_tools);
    let mut msg = Message::default();
    for &id in ids {
        if id == m.eos {
            break;
        }
        for e in p.push(id, t) {
            msg.add(&e);
        }
    }
    for e in p.finish(t) {
        msg.add(&e);
    }
    msg
}

/// Unified token-output decoder for both `Trunk::Instruct` (structured blocks) and `Trunk::Base`
/// (plain dialogue text).
pub enum OutputDecoder {
    Instruct(Parser),
    Base { utf8: Utf8Stream },
}

impl OutputDecoder {
    pub fn instruct(m: Marks, allow_tools: bool) -> OutputDecoder {
        OutputDecoder::Instruct(Parser::with_allow_tools(m, allow_tools))
    }

    pub fn base() -> OutputDecoder {
        OutputDecoder::Base { utf8: Utf8Stream::default() }
    }

    pub fn push(&mut self, id: u32, t: &Tokenizer) -> Vec<Event> {
        match self {
            OutputDecoder::Instruct(p) => p.push(id, t),
            OutputDecoder::Base { utf8 } => {
                let s = utf8.push(t.token_bytes(id));
                if s.is_empty() { vec![] } else { vec![Event::Content(s)] }
            }
        }
    }

    pub fn finish(&mut self, t: &Tokenizer) -> Vec<Event> {
        match self {
            OutputDecoder::Instruct(p) => p.finish(t),
            OutputDecoder::Base { utf8 } => {
                let s = utf8.finish();
                if s.is_empty() { vec![] } else { vec![Event::Content(s)] }
            }
        }
    }

    pub fn after_header(&self) -> bool {
        match self {
            OutputDecoder::Instruct(p) => p.after_header(),
            OutputDecoder::Base { .. } => false,
        }
    }

    pub fn in_reasoning(&self) -> bool {
        match self {
            OutputDecoder::Instruct(p) => p.in_reasoning(),
            OutputDecoder::Base { .. } => false,
        }
    }
}

/// Default stop sequences for `Trunk::Base` plain-dialogue generation.
pub const BASE_DEFAULT_STOPS: [&str; 13] = [
    "\nUser:",
    "\n\nUser:",
    "\r\nUser:",
    "\nuser:",
    "\n\nuser:",
    "\r\nuser:",
    "\nHuman:",
    "\n\nHuman:",
    "\r\nHuman:",
    "\nhuman:",
    "\n\nhuman:",
    "\r\nhuman:",
    "<|endoftext|>",
];

/// Combine `Trunk::Base` default stop sequences, self-cue stops for `speaker`, and any
/// client-supplied stops (deduplicated).
pub fn base_stops(speaker: &str, client_stops: &[String]) -> Vec<String> {
    let mut stops: Vec<String> = BASE_DEFAULT_STOPS.iter().map(|s| s.to_string()).collect();
    let clean_speaker = super::sanitize_base_speaker(speaker);
    for self_stop in [
        format!("\n{clean_speaker}:"),
        format!("\n\n{clean_speaker}:"),
        format!("\r\n{clean_speaker}:"),
    ] {
        if !stops.iter().any(|existing| existing == &self_stop) {
            stops.push(self_stop);
        }
    }
    for s in client_stops {
        if !s.is_empty() && !stops.iter().any(|existing| existing == s) {
            stops.push(s.clone());
        }
    }
    stops
}

/// Stop strings over the content stream: text is released only when it cannot be the start of a
/// stop string; a match truncates the content there.
pub struct StopMatcher {
    stops: Vec<String>,
    held: String,
    trim_leading_space: bool,
    trim_trailing_ws_on_finish: bool,
    hit: bool,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> StopMatcher {
        StopMatcher {
            stops,
            held: String::new(),
            trim_leading_space: false,
            trim_trailing_ws_on_finish: false,
            hit: false,
        }
    }

    /// Construct a `StopMatcher` for `Trunk::Base`: trims a single leading ASCII space after stop
    /// matching (so client stops with leading spaces still match at reply start) and trims trailing
    /// whitespace from any flushed EOS tail (so no stray trailing `\n` leaks at EOS).
    pub fn for_base(stops: Vec<String>) -> StopMatcher {
        StopMatcher {
            stops,
            held: String::new(),
            trim_leading_space: true,
            trim_trailing_ws_on_finish: true,
            hit: false,
        }
    }

    /// Construct a `StopMatcher` that optionally strips a single leading ASCII space `' '`
    /// from the first emitted text chunk (after stop matching).
    pub fn with_trim_leading_space(stops: Vec<String>, trim_leading_space: bool) -> StopMatcher {
        StopMatcher {
            stops,
            held: String::new(),
            trim_leading_space,
            trim_trailing_ws_on_finish: trim_leading_space,
            hit: false,
        }
    }

    fn apply_leading_trim(&mut self, mut out: String) -> String {
        if self.trim_leading_space && !out.is_empty() {
            self.trim_leading_space = false;
            if let Some(rest) = out.strip_prefix(' ') {
                out = rest.to_string();
            }
        }
        out
    }

    /// New content text → (text to release now, whether a stop string matched).
    /// Leading-space trimming runs AFTER stop matching so explicit stops like `" STOP"` still match
    /// at reply start. Once a stop string has matched, all subsequent pushes are ignored.
    pub fn push(&mut self, s: &str) -> (String, bool) {
        if self.hit {
            return (String::new(), true);
        }
        if s.is_empty() {
            return (String::new(), false);
        }
        if self.stops.is_empty() {
            return (self.apply_leading_trim(s.to_string()), false);
        }
        self.held.push_str(s);
        let first = self.stops.iter().filter_map(|st| self.held.find(st.as_str())).min();
        if let Some(i) = first {
            let raw = self.held[..i].to_string();
            self.held.clear();
            self.hit = true;
            return (self.apply_leading_trim(raw), true);
        }
        // Hold back the longest suffix that is a proper prefix of some stop string.
        let mut keep = 0;
        for st in &self.stops {
            for (k, _) in st.char_indices().skip(1) {
                if self.held.ends_with(&st[..k]) {
                    keep = keep.max(k);
                }
            }
        }
        let cut = self.held.len() - keep;
        let raw = self.held[..cut].to_string();
        self.held.drain(..cut);
        (self.apply_leading_trim(raw), false)
    }

    /// The end: release what was held (or empty if a stop string already matched).
    pub fn finish(&mut self) -> String {
        if self.hit {
            self.held.clear();
            return String::new();
        }
        let taken = std::mem::take(&mut self.held);
        let mut out = self.apply_leading_trim(taken);
        if self.trim_trailing_ws_on_finish {
            let trimmed_len = out.trim_end().len();
            out.truncate(trimmed_len);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_are_validated() {
        assert_eq!(
            parse_call(r#"{"name":"f","args":{"b":1,"a":{"z":[1,2]}}}"#),
            Some(ToolCall { name: "f".into(), arguments: r#"{"b":1,"a":{"z":[1,2]}}"#.into() })
        );
        assert_eq!(parse_call(r#" {"args": {}, "name": "g"} "#), Some(ToolCall { name: "g".into(), arguments: "{}".into() }));
        // llama.cpp's "a tool that is not in the list, with spaces in the JSON": the text is kept.
        assert_eq!(
            parse_call(r#"{"name": "unknown_tool", "args": {"arg1": 1}}"#),
            Some(ToolCall { name: "unknown_tool".into(), arguments: r#"{"arg1": 1}"#.into() })
        );
        assert_eq!(
            parse_call(r#"{"name":"py","args":{"code":"def f():\n    return \"}\"","x":[{"a":"]"}]}}"#).unwrap().arguments,
            r#"{"code":"def f():\n    return \"}\"","x":[{"a":"]"}]}"#
        );
        assert_eq!(parse_call(r#"{"name":"f","args":{"b":1}"#), None);
        assert_eq!(parse_call(r#"{"name":"f","args":"x"}"#), None);
        assert_eq!(parse_call(r#"{"name":"f","args":{},"extra":1}"#), None);
        assert_eq!(parse_call(r#"{"name":"","args":{}}"#), None);
        assert_eq!(parse_call("not json"), None);
    }

    fn fixture() -> (J, Tokenizer) {
        let f = J::parse(include_str!("../../fixtures/serve/outputs.json")).unwrap();
        let pieces: Vec<(u32, Vec<u8>, bool)> = f
            .get("pieces")
            .unwrap()
            .as_arr()
            .unwrap()
            .iter()
            .map(|p| {
                let p = p.as_arr().unwrap();
                let b = p[1].as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u8).collect();
                (p[0].as_i64().unwrap() as u32, b, p[2].as_bool().unwrap())
            })
            .collect();
        (f, Tokenizer::from_pieces(&pieces))
    }

    fn call(n: &str, a: &str) -> ToolCall {
        ToolCall { name: n.into(), arguments: a.into() }
    }

    /// Real outputs of the model (`serve --record`, greedy), and two malformed ones made from the
    /// nested call. The expected calls are written out here from the raw text (docs/SERVE.md shows
    /// it), not taken from the recording's response.
    #[test]
    fn recorded_model_outputs() {
        let (f, t) = fixture();
        let m = Marks::of(&t).unwrap();
        let want: Vec<(&str, Vec<ToolCall>)> = vec![
            ("single", vec![call("get_weather", r#"{"city":"Paris","unit":"celsius"}"#)]),
            ("two", vec![call("get_weather", r#"{"city":"Oslo","unit":"celsius"}"#), call("get_weather", r#"{"city":"Lima","unit":"celsius"}"#)]),
            (
                "nested",
                vec![call(
                    "create_event",
                    r#"{"attendees":[{"email":"ana@example.com","name":"Ana"},{"email":"bo@example.com","name":"Bo"}],"title":"Design review","when":{"date":"2026-12-03","time":"14:30"}}"#,
                )],
            ),
            ("text-before-call", vec![call("get_weather", r#"{"city":"Lima","unit":"celsius"}"#)]),
            ("malformed-json", vec![]),
            ("cut-inside-call", vec![]),
        ];
        let cases = f.get("cases").unwrap().as_arr().unwrap();
        assert_eq!(cases.len(), want.len());
        for (c, (id, calls)) in cases.iter().zip(want) {
            assert_eq!(c.get("id").unwrap().as_str(), Some(id));
            let ids: Vec<u32> = c.get("ids").unwrap().as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
            let msg = parse_all(&ids, &t, m);
            assert_eq!(msg.tool_calls, calls, "{id}");
            assert_eq!(msg.reasoning, c.get("reasoning").unwrap().as_str().unwrap(), "{id}");
            assert_eq!(msg.content, c.get("content").unwrap().as_str().unwrap(), "{id}");
            assert!(!msg.reasoning.is_empty(), "{id}: every recording thinks first");
            match id {
                "text-before-call" => assert_eq!(msg.content, "I’ll check the current weather in Lima."),
                "malformed-json" => assert!(msg.content.starts_with("<|message_model|>create_event<|content_invoke_tool_json|>{\"name\"") && msg.content.ends_with("}}<|end_message|>")),
                "cut-inside-call" => assert!(msg.content.ends_with(r#"{"name":"#)),
                _ => assert_eq!(msg.content, ""),
            }
            // Streaming: the events in order rebuild the same message; a call comes out whole, once,
            // after its block's end, and after the text before it.
            let mut p = Parser::new(m);
            let mut events = Vec::new();
            for &i in &ids {
                if i == m.eos {
                    break;
                }
                events.extend(p.push(i, &t));
            }
            events.extend(p.finish(&t));
            let mut again = Message::default();
            for e in &events {
                again.add(e);
            }
            assert_eq!(again, msg, "{id}");
            let first_tool = events.iter().position(|e| matches!(e, Event::Tool(_)));
            let last_text = events.iter().rposition(|e| matches!(e, Event::Content(_) | Event::Reasoning(_)));
            if let (Some(ft), Some(lt)) = (first_tool, last_text) {
                assert!(lt < ft, "{id}: text after a call");
            }
        }
    }

    /// llama.cpp's Inkling 2 parser cases (tests/test-chat.cpp, MIT), byte by byte with the real
    /// special ids.
    #[test]
    fn llama_cpp_inkling_cases() {
        let (f, real) = fixture();
        let mut pieces: Vec<(u32, Vec<u8>, bool)> = (0..256u32).map(|b| (b, vec![b as u8], false)).collect();
        for p in f.get("pieces").unwrap().as_arr().unwrap() {
            let p = p.as_arr().unwrap();
            if p[2].as_bool() == Some(true) {
                let id = p[0].as_i64().unwrap() as u32;
                pieces.push((id, real.token_bytes(id).to_vec(), true));
            }
        }
        let t = Tokenizer::from_pieces(&pieces);
        let m = Marks::of(&t).unwrap();
        let (h, e) = ("<|message_model|>", "<|end_message|>");
        let callt = format!(r#"special_function<|content_invoke_tool_json|>{{"name":"special_function","args":{{"arg1":1}}}}{e}"#);
        let sf = || call("special_function", r#"{"arg1":1}"#);
        let msg = |r: &str, c: &str, calls: Vec<ToolCall>| Message { reasoning: r.into(), content: c.into(), tool_calls: calls };
        let cases: Vec<(String, Message)> = vec![
            (format!("{h}<|content_text|>Hello, world!\nWhat's up?{e}"), msg("", "Hello, world!\nWhat's up?", vec![])),
            (format!("{h}<|content_thinking|>I'm thinking{e}{h}<|content_text|>Hello, world!\nWhat's up?{e}"), msg("I'm thinking", "Hello, world!\nWhat's up?", vec![])),
            (format!("{h}<|content_thinking|>I was still thinking"), msg("I was still thinking", "", vec![])),
            (format!("{h}<|content_thinking|>I'm thinking{e}{h}<|content_text|>Hello, wor"), msg("I'm thinking", "Hello, wor", vec![])),
            (format!("{h}{callt}"), msg("", "", vec![sf()])),
            (format!("{h}<|content_thinking|>I should call it{e}{h}<|content_text|>On it.{e}{h}{callt}"), msg("I should call it", "On it.", vec![sf()])),
            (
                format!(r#"{h}{callt}{h}special_function_with_opt<|content_invoke_tool_json|>{{"name":"special_function_with_opt","args":{{"arg1":1,"arg2":2}}}}{e}"#),
                msg("", "", vec![sf(), call("special_function_with_opt", r#"{"arg1":1,"arg2":2}"#)]),
            ),
            (format!(r#"{h}<|content_invoke_tool_json|>{{"name":"special_function","args":{{"arg1":1}}}}{e}"#), msg("", "", vec![sf()])),
            (
                format!(r#"{h}unknown_tool<|content_invoke_tool_json|>{{"name": "unknown_tool", "args": {{"arg1": 1}}}}{e}"#),
                msg("", "", vec![call("unknown_tool", r#"{"arg1": 1}"#)]),
            ),
            (format!(r#"{h}special<|content_invoke_tool_json|>{{"name":"special_function","args":{{"arg1":1}}}}{e}"#), msg("", "", vec![sf()])),
        ];
        for (text, want) in cases {
            let ids = t.encode(&text);
            assert_eq!(parse_all(&ids, &t, m), want, "{text}");
        }
        // Where tool_choice "none" constrains the next token.
        let mut p = Parser::new(m);
        assert!(!p.after_header());
        p.push(m.header, &t);
        assert!(p.after_header());
        p.push(m.think, &t);
        assert!(!p.after_header());
    }

    #[test]
    fn stop_strings_hold_back_a_partial_match() {
        let mut s = StopMatcher::new(vec!["END".into(), "xy".into()]);
        assert_eq!(s.push("abc E"), ("abc ".into(), false));
        assert_eq!(s.push("N"), ("".into(), false));
        assert_eq!(s.push("D more"), ("".into(), true));
        let mut s = StopMatcher::new(vec!["END".into()]);
        assert_eq!(s.push("ab EN"), ("ab ".into(), false));
        assert_eq!(s.push("d"), ("ENd".into(), false));
        assert_eq!(s.finish(), "");
        let mut s = StopMatcher::new(vec![]);
        assert_eq!(s.push("x"), ("x".into(), false));
    }

    #[test]
    fn stop_matcher_exact_boundary_holdback_flush_and_leading_space_trim() {
        // 1. Exact match in a single chunk with leading space stripped
        let mut sm = StopMatcher::with_trim_leading_space(base_stops("Speaker", &[]), true);
        assert_eq!(sm.push(" Hello world.\nUser: hi"), ("Hello world.".into(), true));

        // 2. Multi-token boundary match across 4 chunks (`\n`, `Us`, `er`, `: next`)
        let mut sm = StopMatcher::with_trim_leading_space(base_stops("Speaker", &["STOP!".into()]), true);
        assert_eq!(sm.push(" "), ("".into(), false));
        assert_eq!(sm.push(" Second space kept."), (" Second space kept.".into(), false));
        assert_eq!(sm.push("\n"), ("".into(), false));
        assert_eq!(sm.push("Us"), ("".into(), false));
        assert_eq!(sm.push("er"), ("".into(), false));
        assert_eq!(sm.push(": trailing"), ("".into(), true));

        // 3. Partial prefix holdback flushed cleanly on finish() when no match occurs
        let mut sm = StopMatcher::with_trim_leading_space(base_stops("Speaker", &[]), true);
        assert_eq!(sm.push(" Done\nUse"), ("Done".into(), false));
        assert_eq!(sm.finish(), "\nUse");

        // 4. Deduplication of client stops against BASE_DEFAULT_STOPS + speaker stops
        let stops = base_stops("Speaker", &["\nUser:".into(), "END".into(), "END".into(), "".into()]);
        assert_eq!(stops.len(), BASE_DEFAULT_STOPS.len() + 3 + 1);
        assert!(stops.contains(&"END".to_string()));
        assert!(stops.contains(&"\nSpeaker:".to_string()));
    }

    #[test]
    fn stop_matcher_post_stop_ignores_trailing_and_base_stops_edges() {
        // L1: After a stop-string hit, subsequent pushes (e.g. U+FFFD from parser.finish()) are ignored.
        let mut sm = StopMatcher::new(vec!["END".into()]);
        assert_eq!(sm.push("fooEND"), ("foo".into(), true));
        assert_eq!(sm.push("\u{FFFD}"), ("".into(), true));
        assert_eq!(sm.finish(), "");

        // L2: Self-cueing ("\nMarlowe Vance:"), lowercase "\nuser:", "\r\nUser:" (no trailing \r),
        // trailing "\n" at EOS, and leading-space client stop " STOP".
        let stops = base_stops("Marlowe Vance", &[" STOP".into()]);

        let mut s_self = StopMatcher::for_base(stops.clone());
        assert_eq!(s_self.push(" Rain on the glass.\nMarlowe Vance: More."), ("Rain on the glass.".into(), true));

        let mut s_lower = StopMatcher::for_base(stops.clone());
        assert_eq!(s_lower.push(" Sure.\nuser: hello"), ("Sure.".into(), true));

        let mut s_crlf = StopMatcher::for_base(stops.clone());
        assert_eq!(s_crlf.push(" Done.\r\nUser: next"), ("Done.".into(), true));

        let mut s_eos_nl = StopMatcher::for_base(stops.clone());
        assert_eq!(s_eos_nl.push(" I'll find him."), ("I'll find him.".into(), false));
        assert_eq!(s_eos_nl.push("\n"), ("".into(), false));
        assert_eq!(s_eos_nl.finish(), "");

        // Leading-space client stop matches at reply start before leading-space trim runs!
        let mut s_lead_stop = StopMatcher::for_base(stops.clone());
        assert_eq!(s_lead_stop.push(" STOP now"), ("".into(), true));

        // Split leading-space client stop across chunks
        let mut s_lead_split = StopMatcher::for_base(stops);
        assert_eq!(s_lead_split.push(" "), ("".into(), false));
        assert_eq!(s_lead_split.push("STOP now"), ("".into(), true));
    }

    #[test]
    fn suppresses_unrequested_tool_blocks_when_allow_tools_is_false() {
        let (f, real) = fixture();
        let mut pieces: Vec<(u32, Vec<u8>, bool)> = (0..256u32).map(|b| (b, vec![b as u8], false)).collect();
        for p in f.get("pieces").unwrap().as_arr().unwrap() {
            let p = p.as_arr().unwrap();
            if p[2].as_bool() == Some(true) {
                let id = p[0].as_i64().unwrap() as u32;
                pieces.push((id, real.token_bytes(id).to_vec(), true));
            }
        }
        let t = Tokenizer::from_pieces(&pieces);
        let m = Marks::of(&t).unwrap();
        let (h, e) = ("<|message_model|>", "<|end_message|>");

        // 1. Valid tool call + malformed JSON tool call sandwiched between thinking and text blocks.
        let text = format!(
            "{h}<|content_thinking|>Let me check.{e}\
             {h}<|content_text|>Before. {e}\
             {h}Bash<|content_invoke_tool_json|>{{\"name\":\"Bash\",\"args\":{{\"cmd\":\"ls\"}}}}{e}\
             {h}Bash<|content_invoke_tool_json|>{{{{\"name\":\"Bash\",\"args\":broken}}}}{e}\
             {h}<|content_text|>After.{e}"
        );
        let ids = t.encode(&text);

        // allow_tools = false: both valid and malformed tool blocks are suppressed; reasoning & text stay intact.
        let suppressed = parse_all_with_tools(&ids, &t, m, false);
        assert_eq!(suppressed.reasoning, "Let me check.");
        assert_eq!(suppressed.content, "Before. After.");
        assert!(suppressed.tool_calls.is_empty());

        // Streaming with allow_tools = false matches non-streaming exactly.
        let mut p = Parser::with_allow_tools(m, false);
        let mut streamed = Message::default();
        for &id in &ids {
            for ev in p.push(id, &t) {
                streamed.add(&ev);
            }
        }
        for ev in p.finish(&t) {
            streamed.add(&ev);
        }
        assert_eq!(streamed, suppressed);

        // allow_tools = true: existing llama.cpp behavior is unchanged (valid call parsed, malformed falls back to content).
        let allowed = parse_all_with_tools(&ids, &t, m, true);
        assert_eq!(allowed.reasoning, "Let me check.");
        assert_eq!(allowed.tool_calls, vec![call("Bash", r#"{"cmd":"ls"}"#)]);
        assert!(allowed.content.starts_with("Before. <|message_model|>Bash<|content_invoke_tool_json|>"));
        assert!(allowed.content.ends_with("After."));

        // 2. Truncated / unclosed phantom tool block at EOS/max_tokens is also suppressed cleanly.
        let truncated = format!(
            "{h}<|content_text|>Clean reply.{e}\
             {h}Bash<|content_invoke_tool_json|>{{\"name\":\"Bash\""
        );
        let trunc_ids = t.encode(&truncated);
        let trunc_msg = parse_all_with_tools(&trunc_ids, &t, m, false);
        assert_eq!(trunc_msg.content, "Clean reply.");
        assert!(trunc_msg.tool_calls.is_empty());

        // 3. Edge case (c): truncated header before content mark (`<|message_model|>bash` at max_tokens)
        // is dropped cleanly when allow_tools == false instead of leaking raw header text.
        let trunc_hdr = format!("{h}<|content_text|>Hello.{e}{h}bash");
        let trunc_hdr_msg = parse_all_with_tools(&t.encode(&trunc_hdr), &t, m, false);
        assert_eq!(trunc_hdr_msg.content, "Hello.");
        assert!(trunc_hdr_msg.tool_calls.is_empty());

        // 4. Edge case (a): malformed tool block missing `<|end_message|>` followed by
        // `<|content_text|>Real answer.<|end_message|>` recovers into Content when allow_tools == false.
        let malformed_no_end = format!(
            "{h}bash<|content_invoke_tool_json|>{{\"name\":\"bash\",\"args\":{{}}}}\
             <|content_text|>Real answer.{e}"
        );
        let recovered = parse_all_with_tools(&t.encode(&malformed_no_end), &t, m, false);
        assert_eq!(recovered.content, "Real answer.");
        assert!(recovered.tool_calls.is_empty());
    }
}
