//! Pure-Rust `klpeng/uce-gemma` (319M BF16, Apache-2.0) voice & concept compiler.
//!
//! Loads local `klpeng/uce-gemma` weights (`gemma_embedder/model.safetensors`,
//! `gemma_embedder/tokenizer.json`, `gemma_embedder/config.json`, `encoder.safetensors`,
//! `labels.csv`, `config.json`) with zero extra Cargo dependencies using `inkpot`'s
//! `SafeTensors` mmapper and `rayon` BF16/F32 matmuls (with AVX-512 fast paths on x86_64).
//!
//! Extracts `language_structure` (3,964 pure discourse/register/rhetorical concepts — zero topic
//! bleed) and gated `lexical` (20,884) concept lifts of `[+ GOLD]` samples minus `[- ANTI-SLOP]`
//! samples (and canonical AI-slop baseline).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::hash::BuildHasherDefault;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde_json::Value;

use crate::formats::{bf16_to_f32, round_bf16};
use crate::safetensors::{Dtype, SafeTensors};
use crate::serve::tokenizer::Fx;

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

/// Contiguous concept category intervals from `categories.json`.
pub const SEMANTIC_START: usize = 0;
pub const SEMANTIC_END: usize = 37_463;
pub const LEXICAL_START: usize = 37_463;
pub const LEXICAL_END: usize = 58_347;
pub const LANG_STRUCT_START: usize = 58_347;
pub const LANG_STRUCT_END: usize = 62_311;

pub const DEFAULT_SLOP_BASELINE: [&str; 8] = [
    "Certainly! As an AI assistant, I would be happy to help you with that today! Here is a helpful breakdown of everything you need to know.",
    "Great question! Let's dive in and explore this fascinating topic together. It is important to note that there are several perspectives to consider.",
    "I'd be delighted to assist you! While I am an AI language model and don't have personal feelings, I can certainly provide a balanced overview.",
    "Absolutely! That is an insightful point. Let me break this down into clear, actionable steps so you can make the best decision for your needs.",
    "Thank you for sharing that! As a helpful AI, I want to make sure you have accurate and safe information. Please feel free to ask if you have any other questions!",
    "That's a really interesting thought! On one hand, there are benefits to this approach; on the other hand, it's worth keeping a few caveats in mind.",
    "Of course! I can definitely help explain that concept. In summary, combining best practices with careful planning will set you up for success.",
    "I appreciate your curiosity! Remember that I'm always here to help whenever you need further clarification or additional suggestions.",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConceptCategory {
    Semantic,
    Lexical,
    LanguageStructure,
}

impl ConceptCategory {
    pub fn from_id(cid: usize) -> ConceptCategory {
        if cid < SEMANTIC_END {
            ConceptCategory::Semantic
        } else if cid < LEXICAL_END {
            ConceptCategory::Lexical
        } else {
            ConceptCategory::LanguageStructure
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ConceptCategory::Semantic => "semantic",
            ConceptCategory::Lexical => "lexical",
            ConceptCategory::LanguageStructure => "language_structure",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ConceptActivation {
    pub concept_id: usize,
    pub label: String,
    pub category: ConceptCategory,
    pub score: f32,
    pub lift: f32,
}

#[derive(Clone, Debug)]
pub struct TextEncoding {
    pub embedding: Vec<f32>,
    pub top_ids: Vec<usize>,
    pub top_probs: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct VoiceLift {
    pub embedding: Vec<f32>,
    /// Sparse `(concept_id, positive_lift)` filtered to `language_structure` + gated `lexical`.
    pub sparse_concepts: Vec<(usize, f32)>,
    /// Human-readable tags (e.g. `"[58704] Formal prose from older books and reference works"`).
    pub uce_tags: Vec<String>,
    pub top_activations: Vec<ConceptActivation>,
}

// ---------------------------------------------------------------------------
// Gemma SentencePiece-style BPE Tokenizer (loads `gemma_embedder/tokenizer.json`)
// ---------------------------------------------------------------------------

pub struct GemmaTokenizer {
    vocab: FxMap<String, u32>,
    merges: FxMap<(u32, u32), (u32, u32)>,
    added: Vec<(String, u32)>,
    byte_tokens: [u32; 256],
    bos_id: u32,
    eos_id: u32,
    pad_id: u32,
}

impl GemmaTokenizer {
    pub fn load(path: &Path) -> Result<GemmaTokenizer, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json(&root)
    }

    pub fn from_json(root: &Value) -> Result<GemmaTokenizer, String> {
        let model = root.get("model").ok_or("gemma tokenizer: missing model")?;
        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or("gemma tokenizer: missing model.vocab")?;
        let mut vocab = FxMap::with_capacity_and_hasher(vocab_obj.len(), Default::default());
        for (tok, id) in vocab_obj {
            let id = id.as_u64().ok_or("gemma tokenizer: non-integer vocab id")? as u32;
            vocab.insert(tok.clone(), id);
        }

        let bos_id = *vocab.get("<bos>").unwrap_or(&2);
        let eos_id = *vocab.get("<eos>").unwrap_or(&1);
        let unk_id = *vocab.get("<unk>").unwrap_or(&3);
        let pad_id = *vocab.get("<pad>").unwrap_or(&0);

        let mut byte_tokens = [unk_id; 256];
        for b in 0..256usize {
            let key = format!("<0x{b:02X}>");
            if let Some(&id) = vocab.get(&key) {
                byte_tokens[b] = id;
            }
        }

        let merges_arr = model
            .get("merges")
            .and_then(Value::as_array)
            .ok_or("gemma tokenizer: missing model.merges")?;
        let mut merges = FxMap::with_capacity_and_hasher(merges_arr.len(), Default::default());
        let mut cat = String::with_capacity(64);
        for (rank, m) in merges_arr.iter().enumerate() {
            let (a, b) = match m {
                Value::Array(pair) if pair.len() == 2 => (
                    pair[0].as_str().ok_or("gemma tokenizer: merge[0] not str")?,
                    pair[1].as_str().ok_or("gemma tokenizer: merge[1] not str")?,
                ),
                Value::String(s) => s
                    .split_once(' ')
                    .ok_or_else(|| format!("gemma tokenizer: bad merge {s:?}"))?,
                _ => return Err("gemma tokenizer: invalid merge entry".into()),
            };
            let (Some(&ia), Some(&ib)) = (vocab.get(a), vocab.get(b)) else {
                continue;
            };
            cat.clear();
            cat.push_str(a);
            cat.push_str(b);
            if let Some(&im) = vocab.get(&cat) {
                merges.entry((ia, ib)).or_insert((rank as u32, im));
            }
        }

        let mut added = Vec::new();
        if let Some(arr) = root.get("added_tokens").and_then(Value::as_array) {
            for a in arr {
                let id = a["id"].as_u64().ok_or("gemma tokenizer: added token id")? as u32;
                let content = a["content"]
                    .as_str()
                    .ok_or("gemma tokenizer: added token content")?
                    .to_string();
                added.push((content, id));
            }
        }
        // Longest first so leftmost-longest wins.
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        Ok(GemmaTokenizer {
            vocab,
            merges,
            added,
            byte_tokens,
            bos_id,
            eos_id,
            pad_id,
        })
    }

    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    /// Encode text with `<bos>` and `<eos>`, matching `AutoTokenizer.encode(..., add_special_tokens=True)`.
    pub fn encode(&self, text: &str, max_len: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        out.push(self.bos_id);
        let mut at = 0usize;
        let mut next: Vec<Option<Option<usize>>> = vec![None; self.added.len()];
        while at < text.len() {
            let mut best: Option<(usize, usize, u32)> = None;
            for (k, (tok, id)) in self.added.iter().enumerate() {
                if next[k].is_none_or(|p| p.is_some_and(|p| p < at)) {
                    next[k] = Some(text[at..].find(tok.as_str()).map(|i| at + i));
                }
                if let Some(Some(s)) = next[k] {
                    if best.is_none_or(|b| s < b.0) {
                        best = Some((s, s + tok.len(), *id));
                    }
                }
            }
            match best {
                Some((s, e, id)) => {
                    if s > at {
                        self.encode_segment(&text[at..s], &mut out);
                    }
                    out.push(id);
                    at = e;
                }
                None => {
                    self.encode_segment(&text[at..], &mut out);
                    break;
                }
            }
        }
        if max_len >= 2 && out.len() + 1 > max_len {
            out.truncate(max_len - 1);
        }
        out.push(self.eos_id);
        out
    }

    fn encode_segment(&self, seg: &str, out: &mut Vec<u32>) {
        if seg.is_empty() {
            return;
        }
        // Normalizer: replace ASCII ' ' with U+2581 ('▁').
        let mut sym: Vec<u32> = Vec::with_capacity(seg.len());
        let mut char_buf = [0u8; 4];
        for c in seg.chars() {
            let mapped = if c == ' ' { '\u{2581}' } else { c };
            let s = mapped.encode_utf8(&mut char_buf);
            if let Some(&id) = self.vocab.get(s) {
                sym.push(id);
            } else {
                // Byte fallback for characters absent from vocab.
                for &b in s.as_bytes() {
                    sym.push(self.byte_tokens[b as usize]);
                }
            }
        }
        if sym.len() <= 1 {
            out.extend_from_slice(&sym);
            return;
        }
        if sym.len() <= 64 {
            self.merge_scan(sym, out);
        } else {
            self.merge_heap(sym, out);
        }
    }

    fn merge_scan(&self, mut sym: Vec<u32>, out: &mut Vec<u32>) {
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..sym.len().saturating_sub(1) {
                if let Some(&(rank, id)) = self.merges.get(&(sym[i], sym[i + 1])) {
                    if best.is_none_or(|b| rank < b.0) {
                        best = Some((rank, i, id));
                    }
                }
            }
            match best {
                Some((_, i, id)) => {
                    sym[i] = id;
                    sym.remove(i + 1);
                }
                None => break,
            }
        }
        out.extend_from_slice(&sym);
    }

    fn merge_heap(&self, mut sym: Vec<u32>, out: &mut Vec<u32>) {
        use std::cmp::Reverse;
        const NONE: u32 = u32::MAX;
        let n = sym.len();
        let mut next: Vec<u32> = (1..=n as u32).collect();
        let mut prev: Vec<u32> = (0..n as u32).map(|i| i.wrapping_sub(1)).collect();
        let mut heap: BinaryHeap<Reverse<(u32, u32, u32, u32, u32, u32)>> = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, sym: &[u32], i: u32, j: u32| {
            let (l, r) = (sym[i as usize], sym[j as usize]);
            if let Some(&(rank, id)) = self.merges.get(&(l, r)) {
                heap.push(Reverse((rank, i, j, l, r, id)));
            }
        };
        for i in 0..n as u32 - 1 {
            push(&mut heap, &sym, i, i + 1);
        }
        while let Some(Reverse((_, i, j, l, r, id))) = heap.pop() {
            if next[i as usize] != j || sym[i as usize] != l || sym[j as usize] != r {
                continue;
            }
            sym[i as usize] = id;
            let after = next[j as usize];
            next[i as usize] = after;
            if (after as usize) < n {
                prev[after as usize] = i;
            }
            next[j as usize] = NONE;
            if prev[i as usize] != NONE {
                push(&mut heap, &sym, prev[i as usize], i);
            }
            if (after as usize) < n {
                push(&mut heap, &sym, i, after);
            }
        }
        let mut i = 0;
        while (i as usize) < n {
            out.push(sym[i as usize]);
            i = next[i as usize];
        }
    }
}

// ---------------------------------------------------------------------------
// EmbeddingGemma2TextModel + 62,311-Concept Linear Encoder
// ---------------------------------------------------------------------------

struct Bf16Slice {
    begin: usize,
    rows: usize,
    cols: usize,
}

struct LayerSpec {
    is_full: bool,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    input_ln: Vec<f32>,
    post_attn_ln: Vec<f32>,
    pre_ffn_ln: Vec<f32>,
    post_ffn_ln: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ple_post_ln: Vec<f32>,
    layer_scalar: f32,
    q_proj: Bf16Slice,
    k_proj: Bf16Slice,
    v_proj: Bf16Slice,
    o_proj: Bf16Slice,
    gate_proj: Bf16Slice,
    up_proj: Bf16Slice,
    down_proj: Bf16Slice,
    ple_gate: Bf16Slice,
    ple_proj: Bf16Slice,
}

pub struct UceGemma {
    pub model_dir: PathBuf,
    prompt: String,
    placeholder_ids: Vec<u32>,
    max_seq_length: usize,
    hidden_size: usize,
    embedding_dim: usize,
    num_layers: usize,
    sliding_window: usize,
    rms_norm_eps: f32,
    rope_theta_sliding: f64,
    rope_theta_full: f64,
    num_features: usize,
    top_k: usize,
    tokenizer: GemmaTokenizer,
    embedder_st: SafeTensors,
    encoder_st: SafeTensors,
    embed_tokens: Bf16Slice,
    ple_proj: Bf16Slice,
    ple_proj_norm: Vec<f32>,
    final_norm: Vec<f32>,
    embedding_projection: Bf16Slice,
    layers: Vec<LayerSpec>,
    enc_weight_begin: usize,
    enc_bias: Vec<f32>,
    labels: Vec<String>,
}

fn read_bf16_slice(st: &SafeTensors, name: &str, rows: usize, cols: usize) -> Result<Bf16Slice, String> {
    let info = st
        .header
        .get(name)
        .ok_or_else(|| format!("uce-gemma: missing tensor {name:?}"))?;
    if info.dtype != Dtype::BF16 {
        return Err(format!("uce-gemma: {name:?} expected BF16, got {}", info.dtype));
    }
    if info.shape.len() != 2 || info.shape[0] as usize != rows || info.shape[1] as usize != cols {
        return Err(format!(
            "uce-gemma: {name:?} expected [{rows}, {cols}], got {:?}",
            info.shape
        ));
    }
    Ok(Bf16Slice {
        begin: (st.header.data_start + info.begin) as usize,
        rows,
        cols,
    })
}

fn read_bf16_vec(st: &SafeTensors, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let info = st
        .header
        .get(name)
        .ok_or_else(|| format!("uce-gemma: missing tensor {name:?}"))?;
    if info.dtype != Dtype::BF16 {
        return Err(format!("uce-gemma: {name:?} expected BF16, got {}", info.dtype));
    }
    if info.numel() as usize != len {
        return Err(format!(
            "uce-gemma: {name:?} expected {len} elems, got {:?}",
            info.shape
        ));
    }
    let bytes = st.bytes(info);
    Ok(bytes
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect())
}

fn load_labels_csv(path: &Path, num_features: usize) -> Result<Vec<String>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut labels = vec![String::new(); num_features];
    let n = bytes.len();
    let mut i = 0usize;
    // Skip header line.
    while i < n && bytes[i] != b'\n' {
        i += 1;
    }
    if i < n {
        i += 1;
    }
    while i < n {
        // Parse field 0: concept_id (unquoted integer)
        let id_start = i;
        while i < n && bytes[i] != b',' && bytes[i] != b'\n' && bytes[i] != b'\r' {
            i += 1;
        }
        if i == id_start {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            if i < n {
                i += 1;
            }
            continue;
        }
        let cid: usize = std::str::from_utf8(&bytes[id_start..i])
            .ok()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| format!("{}: malformed concept_id", path.display()))?;
        if i < n && bytes[i] == b',' {
            i += 1;
        }
        // Parse field 1: label (possibly quoted RFC-4180)
        let label = if i < n && bytes[i] == b'"' {
            i += 1;
            let mut buf = Vec::with_capacity(64);
            while i < n {
                if bytes[i] == b'"' {
                    if i + 1 < n && bytes[i + 1] == b'"' {
                        buf.push(b'"');
                        i += 2;
                    } else {
                        i += 1;
                        break;
                    }
                } else {
                    buf.push(bytes[i]);
                    i += 1;
                }
            }
            String::from_utf8_lossy(&buf).into_owned()
        } else {
            let ls = i;
            while i < n && bytes[i] != b',' && bytes[i] != b'\n' && bytes[i] != b'\r' {
                i += 1;
            }
            String::from_utf8_lossy(&bytes[ls..i]).into_owned()
        };
        if cid < num_features {
            labels[cid] = label;
        }
        // Skip remainder of CSV record (handling quoted newlines in discussion column).
        let mut in_quotes = false;
        while i < n {
            let b = bytes[i];
            if b == b'"' {
                if in_quotes && i + 1 < n && bytes[i + 1] == b'"' {
                    i += 2;
                    continue;
                }
                in_quotes = !in_quotes;
            } else if b == b'\n' && !in_quotes {
                i += 1;
                break;
            }
            i += 1;
        }
    }
    Ok(labels)
}

/// Resolve `labels.csv` from `$INKPOT_UCE_DIR/labels.csv` or `$HOME/.inkpot/uce-gemma/labels.csv`.
pub fn resolve_labels_csv() -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("INKPOT_UCE_DIR") {
        let p = PathBuf::from(env_p).join("labels.csv");
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home)
            .join(".inkpot")
            .join("uce-gemma")
            .join("labels.csv");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Load the 3,964 `language_structure` concepts (`[58347..62311)`) from a `labels.csv` path.
pub fn load_language_structure_labels_from(path: &Path) -> Result<Vec<(usize, String)>, String> {
    let all = load_labels_csv(path, LANG_STRUCT_END)?;
    let mut out = Vec::with_capacity(LANG_STRUCT_END - LANG_STRUCT_START);
    for cid in LANG_STRUCT_START..LANG_STRUCT_END {
        if let Some(lbl) = all.get(cid) {
            let trimmed = lbl.trim();
            if !trimmed.is_empty() {
                out.push((cid, trimmed.to_string()));
            }
        }
    }
    Ok(out)
}

/// Load `language_structure` concepts from default UCE directories, returning an empty Vec if absent.
pub fn load_language_structure_labels() -> Vec<(usize, String)> {
    resolve_labels_csv()
        .and_then(|p| load_language_structure_labels_from(&p).ok())
        .unwrap_or_default()
}

/// Fast, zero-dependency fuzzy matcher returning a higher score for stronger matches.
/// Supports case-insensitive substring, multi-token (split on whitespace / `-` / `_`), and
/// ordered subsequence matches with word-boundary & consecutive-character bonuses.
pub fn fuzzy_match_score(query: &str, candidate: &str) -> Option<i32> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return Some(0);
    }
    let c = candidate.to_ascii_lowercase();
    if let Some(pos) = c.find(&q) {
        let bonus = if pos == 0 { 400 } else { 250 - (pos.min(200) as i32) };
        return Some(1000 + bonus);
    }
    // Multi-token check: all tokens separated by space / '-' / '_' appear as substrings.
    let tokens: Vec<&str> = q
        .split(|ch: char| ch.is_whitespace() || ch == '-' || ch == '_')
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.len() > 1 && tokens.iter().all(|t| c.contains(t)) {
        return Some(700 + (tokens.len() as i32 * 20));
    }
    // Ordered subsequence match across non-whitespace query characters.
    let q_chars: Vec<char> = q.chars().filter(|ch| !ch.is_whitespace()).collect();
    if q_chars.is_empty() {
        return Some(0);
    }
    let c_chars: Vec<char> = c.chars().collect();
    let mut qi = 0usize;
    let mut score = 100i32;
    let mut last_match: Option<usize> = None;
    for (ci, &ch) in c_chars.iter().enumerate() {
        if ch == q_chars[qi] {
            if let Some(prev) = last_match {
                if ci == prev + 1 {
                    score += 18;
                } else {
                    score -= ((ci - prev).min(12)) as i32;
                }
            }
            if ci == 0 || !c_chars[ci - 1].is_ascii_alphanumeric() {
                score += 14;
            }
            last_match = Some(ci);
            qi += 1;
            if qi == q_chars.len() {
                return Some(score.max(1));
            }
        }
    }
    None
}

/// Fuzzy-filter `language_structure` concepts (`[id] description`), sorted by descending match score.
pub fn filter_language_structure(
    items: &[(usize, String)],
    query: &str,
    limit: usize,
) -> Vec<(usize, String)> {
    let q = query.trim();
    if q.is_empty() {
        return items.iter().take(limit).cloned().collect();
    }
    let mut scored: Vec<(i32, usize, &str)> = Vec::new();
    for (cid, desc) in items {
        let formatted = format!("[{cid}] {desc}");
        if let Some(sc) = fuzzy_match_score(q, &formatted) {
            scored.push((sc, *cid, desc.as_str()));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    scored
        .into_iter()
        .take(limit)
        .map(|(_, cid, d)| (cid, d.to_string()))
        .collect()
}

#[inline(always)]
fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable")))]
    unsafe {
        return dot_f32_avx512(a, b);
    }
    #[allow(unreachable_code)]
    {
        let n = a.len() / 8 * 8;
        let mut acc = [0f32; 8];
        for (ca, cb) in a[..n].chunks_exact(8).zip(b[..n].chunks_exact(8)) {
            for l in 0..8 {
                acc[l] = ca[l].mul_add(cb[l], acc[l]);
            }
        }
        let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
        for (&x, &y) in a[n..].iter().zip(&b[n..]) {
            s = x.mul_add(y, s);
        }
        s
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable")))]
#[inline(always)]
unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let len = a.len();
        let n16 = len / 16;
        let mut acc = _mm512_setzero_ps();
        for c in 0..n16 {
            let va = _mm512_loadu_ps(a.as_ptr().add(c * 16));
            let vb = _mm512_loadu_ps(b.as_ptr().add(c * 16));
            acc = _mm512_fmadd_ps(va, vb, acc);
        }
        let mut s = _mm512_reduce_add_ps(acc);
        for e in n16 * 16..len {
            s = a[e].mul_add(b[e], s);
        }
        s
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable")))]
#[inline(always)]
unsafe fn dot_bf16_row_f32_avx512(w_u16: *const u16, x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let len = x.len();
        let n16 = len / 16;
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut c = 0usize;
        while c + 1 < n16 {
            let w0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(w_u16.add(c * 16) as *const __m256i),
            )));
            let x0 = _mm512_loadu_ps(x.as_ptr().add(c * 16));
            acc0 = _mm512_fmadd_ps(w0, x0, acc0);

            let w1 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(w_u16.add((c + 1) * 16) as *const __m256i),
            )));
            let x1 = _mm512_loadu_ps(x.as_ptr().add((c + 1) * 16));
            acc1 = _mm512_fmadd_ps(w1, x1, acc1);
            c += 2;
        }
        if c < n16 {
            let w0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(w_u16.add(c * 16) as *const __m256i),
            )));
            let x0 = _mm512_loadu_ps(x.as_ptr().add(c * 16));
            acc0 = _mm512_fmadd_ps(w0, x0, acc0);
        }
        let mut s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        for e in n16 * 16..len {
            s = bf16_to_f32(*w_u16.add(e)).mul_add(x[e], s);
        }
        s
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable")))]
#[inline(always)]
unsafe fn dot_f32_row_4tok_avx512(w: &[f32], x: &[f32], k0: usize, cols: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    unsafe {
        let n16 = cols / 16;
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let p0 = x.as_ptr().add(k0 * cols);
        let p1 = x.as_ptr().add((k0 + 1) * cols);
        let p2 = x.as_ptr().add((k0 + 2) * cols);
        let p3 = x.as_ptr().add((k0 + 3) * cols);
        for c in 0..n16 {
            let off = c * 16;
            let vw = _mm512_loadu_ps(w.as_ptr().add(off));
            a0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(p0.add(off)), a0);
            a1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(p1.add(off)), a1);
            a2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(p2.add(off)), a2);
            a3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(p3.add(off)), a3);
        }
        let mut out = [
            _mm512_reduce_add_ps(a0),
            _mm512_reduce_add_ps(a1),
            _mm512_reduce_add_ps(a2),
            _mm512_reduce_add_ps(a3),
        ];
        for e in n16 * 16..cols {
            let we = w[e];
            out[0] = we.mul_add(*p0.add(e), out[0]);
            out[1] = we.mul_add(*p1.add(e), out[1]);
            out[2] = we.mul_add(*p2.add(e), out[2]);
            out[3] = we.mul_add(*p3.add(e), out[3]);
        }
        out
    }
}

/// Batched BF16 linear: `x` is `[T, cols]`, `w` is `[rows, cols]` BF16 in `map`.
/// Returns `[T, rows]` in f32 (rounded to bf16 to match PyTorch BF16 linear output).
fn bf16_linear(map: &[u8], w: &Bf16Slice, x: &[f32], t: usize, round_out: bool) -> Vec<f32> {
    let rows = w.rows;
    let cols = w.cols;
    debug_assert_eq!(x.len(), t * cols);
    let raw = &map[w.begin..w.begin + rows * cols * 2];

    // Transpose output buffer [rows, t] computed in parallel over rows, then transpose to [t, rows].
    // For each row of W, we decode/stream it once across all `t` tokens (huge bandwidth win!).
    let chunk_rows = (rows / (rayon::current_num_threads().max(1) * 4)).clamp(16, 128);
    let mut yt = vec![0f32; rows * t];

    yt.par_chunks_mut(chunk_rows * t).enumerate().for_each(|(ci, out_chunk)| {
        let r0 = ci * chunk_rows;
        let nr = out_chunk.len() / t;
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable")))]
        {
            if t >= 4 {
                // Decode one BF16 row to f32 using AVX-512 and dot with 4 tokens at a time.
                let mut row_f32 = vec![0f32; cols];
                let n16 = cols / 16;
                for j in 0..nr {
                    let r = r0 + j;
                    unsafe {
                        use std::arch::x86_64::*;
                        let src_u16 = raw.as_ptr().add(r * cols * 2) as *const u16;
                        let dst_f32 = row_f32.as_mut_ptr();
                        for c in 0..n16 {
                            let v = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(
                                _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                    src_u16.add(c * 16) as *const __m256i,
                                )),
                            ));
                            _mm512_storeu_ps(dst_f32.add(c * 16), v);
                        }
                        for e in n16 * 16..cols {
                            *dst_f32.add(e) = bf16_to_f32(*src_u16.add(e));
                        }
                    }
                    let o = &mut out_chunk[j * t..(j + 1) * t];
                    let mut k = 0usize;
                    while k + 4 <= t {
                        let vs = unsafe { dot_f32_row_4tok_avx512(&row_f32, x, k, cols) };
                        for m in 0..4 {
                            o[k + m] = if round_out { round_bf16(vs[m]) } else { vs[m] };
                        }
                        k += 4;
                    }
                    while k < t {
                        let v = dot_f32(&row_f32, &x[k * cols..(k + 1) * cols]);
                        o[k] = if round_out { round_bf16(v) } else { v };
                        k += 1;
                    }
                }
                return;
            }
            // Small T: direct BF16 AVX-512 dot without intermediate row buffer.
            for j in 0..nr {
                let r = r0 + j;
                let w_ptr = unsafe { raw.as_ptr().add(r * cols * 2) as *const u16 };
                let o = &mut out_chunk[j * t..(j + 1) * t];
                for k in 0..t {
                    let v = unsafe { dot_bf16_row_f32_avx512(w_ptr, &x[k * cols..(k + 1) * cols]) };
                    o[k] = if round_out { round_bf16(v) } else { v };
                }
            }
            return;
        }
        #[allow(unreachable_code)]
        {
            let mut row_f32 = vec![0f32; cols];
            for j in 0..nr {
                let r = r0 + j;
                let rbytes = &raw[r * cols * 2..(r + 1) * cols * 2];
                for (dst, c) in row_f32.iter_mut().zip(rbytes.chunks_exact(2)) {
                    *dst = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
                let o = &mut out_chunk[j * t..(j + 1) * t];
                for k in 0..t {
                    let v = dot_f32(&row_f32, &x[k * cols..(k + 1) * cols]);
                    o[k] = if round_out { round_bf16(v) } else { v };
                }
            }
        }
    });

    if t == 1 {
        return yt;
    }
    let mut y = vec![0f32; t * rows];
    for r in 0..rows {
        let row_src = &yt[r * t..(r + 1) * t];
        for k in 0..t {
            y[k * rows + r] = row_src[k];
        }
    }
    y
}

fn rms_norm_rows(x: &[f32], d: usize, weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    for (src, dst) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        let ms = dot_f32(src, src) / (d as f32) + eps;
        let inv = ms.powf(-0.5);
        match weight {
            Some(w) => {
                for ((d_el, &s_el), &g) in dst.iter_mut().zip(src).zip(w) {
                    *d_el = round_bf16(s_el * inv * g);
                }
            }
            None => {
                for (d_el, &s_el) in dst.iter_mut().zip(src) {
                    *d_el = round_bf16(s_el * inv);
                }
            }
        }
    }
    y
}

fn build_rope(seq_len: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / (head_dim as f64)))
        .collect();
    let mut cos = vec![0f32; seq_len * head_dim];
    let mut sin = vec![0f32; seq_len * head_dim];
    for p in 0..seq_len {
        let pf = p as f64;
        for i in 0..half {
            let ang = pf * inv_freq[i];
            let c = round_bf16(ang.cos() as f32);
            let s = round_bf16(ang.sin() as f32);
            cos[p * head_dim + i] = c;
            cos[p * head_dim + half + i] = c;
            sin[p * head_dim + i] = s;
            sin[p * head_dim + half + i] = s;
        }
    }
    (cos, sin)
}

fn apply_rope(
    x: &mut [f32],
    t: usize,
    num_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = head_dim / 2;
    for pos in 0..t {
        let c = &cos[pos * head_dim..(pos + 1) * head_dim];
        let s = &sin[pos * head_dim..(pos + 1) * head_dim];
        for h in 0..num_heads {
            let base = (pos * num_heads + h) * head_dim;
            for i in 0..half {
                let x1 = x[base + i];
                let x2 = x[base + half + i];
                x[base + i] = round_bf16(round_bf16(x1 * c[i]) + round_bf16((-x2) * s[i]));
                x[base + half + i] =
                    round_bf16(round_bf16(x2 * c[half + i]) + round_bf16(x1 * s[half + i]));
            }
        }
    }
}

impl UceGemma {
    /// Load `klpeng/uce-gemma` from a local directory (`config.json`, `encoder.safetensors`,
    /// `labels.csv`, `gemma_embedder/{config.json,model.safetensors,tokenizer.json}`).
    pub fn load(model_dir: &Path) -> Result<UceGemma, String> {
        let cfg_text = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("{}/config.json: {e}", model_dir.display()))?;
        let cfg: Value = serde_json::from_str(&cfg_text)
            .map_err(|e| format!("{}/config.json: {e}", model_dir.display()))?;

        let num_features = cfg["num_features"].as_u64().unwrap_or(62311) as usize;
        let input_dim = cfg["input_dim"].as_u64().unwrap_or(768) as usize;
        let top_k = cfg["top_k"].as_u64().unwrap_or(128) as usize;
        let text_cfg = &cfg["text_pipeline"];
        let prompt = text_cfg["prompt"]
            .as_str()
            .unwrap_or("title: none | text: ")
            .to_string();
        let max_seq_length = text_cfg["max_seq_length"].as_u64().unwrap_or(8192) as usize;
        let placeholder_ids: Vec<u32> = text_cfg["placeholder_token_ids"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect())
            .unwrap_or_else(|| vec![258880, 258884, 258881]);

        let embedder_rel = cfg["embedder_directory"].as_str().unwrap_or("gemma_embedder");
        let embedder_dir = model_dir.join(embedder_rel);
        let emb_cfg_text = std::fs::read_to_string(embedder_dir.join("config.json"))
            .map_err(|e| format!("{}/config.json: {e}", embedder_dir.display()))?;
        let emb_cfg: Value = serde_json::from_str(&emb_cfg_text)
            .map_err(|e| format!("{}/config.json: {e}", embedder_dir.display()))?;

        let hidden_size = emb_cfg["hidden_size"].as_u64().unwrap_or(512) as usize;
        let intermediate_size = emb_cfg["intermediate_size"].as_u64().unwrap_or(2048) as usize;
        let embedding_dim = emb_cfg["embedding_dim"].as_u64().unwrap_or(input_dim as u64) as usize;
        let num_layers = emb_cfg["num_hidden_layers"].as_u64().unwrap_or(24) as usize;
        let num_heads = emb_cfg["num_attention_heads"].as_u64().unwrap_or(4) as usize;
        let default_kv_heads = emb_cfg["num_key_value_heads"].as_u64().unwrap_or(2) as usize;
        let default_head_dim = emb_cfg["head_dim"].as_u64().unwrap_or(256) as usize;
        let vocab_size = emb_cfg["vocab_size"].as_u64().unwrap_or(262144) as usize;
        let sliding_window = emb_cfg["sliding_window"].as_u64().unwrap_or(512) as usize;
        let rms_norm_eps = emb_cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
        let rope_theta_sliding = emb_cfg["rope_parameters"]["sliding_attention"]["rope_theta"]
            .as_f64()
            .unwrap_or(10000.0);
        let rope_theta_full = emb_cfg["rope_parameters"]["full_attention"]["rope_theta"]
            .as_f64()
            .unwrap_or(1000000.0);

        let layer_types: Vec<String> = emb_cfg["layer_types"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_else(|| (0..num_layers).map(|i| if i % 6 == 5 { "full_attention".into() } else { "sliding_attention".into() }).collect());

        let tokenizer = GemmaTokenizer::load(&embedder_dir.join("tokenizer.json"))?;
        let embedder_st = SafeTensors::open(&embedder_dir.join("model.safetensors"))
            .map_err(|e| format!("{}/model.safetensors: {e}", embedder_dir.display()))?;
        let encoder_file = cfg["encoder_file"].as_str().unwrap_or("encoder.safetensors");
        let encoder_st = SafeTensors::open(&model_dir.join(encoder_file))
            .map_err(|e| format!("{}/{encoder_file}: {e}", model_dir.display()))?;

        let embed_tokens = read_bf16_slice(&embedder_st, "embed_tokens.weight", vocab_size, hidden_size)?;
        let ple_proj = read_bf16_slice(
            &embedder_st,
            "ple.per_layer_model_projection.weight",
            num_layers * hidden_size,
            hidden_size,
        )?;
        let ple_proj_norm = read_bf16_vec(&embedder_st, "ple.per_layer_projection_norm.weight", hidden_size)?;
        let final_norm = read_bf16_vec(&embedder_st, "norm.weight", hidden_size)?;
        let embedding_projection =
            read_bf16_slice(&embedder_st, "embedding_projection.weight", embedding_dim, hidden_size)?;

        let per_layer_cfg = emb_cfg.get("per_layer_config").and_then(Value::as_object);
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let is_full = layer_types.get(l).map(String::as_str) == Some("full_attention");
            let key2 = format!("{l:02}");
            let lc = per_layer_cfg.and_then(|m| m.get(&key2).or_else(|| m.get(&l.to_string())));
            let head_dim = lc
                .and_then(|v| v.get("head_dim").and_then(Value::as_u64))
                .map(|x| x as usize)
                .unwrap_or(default_head_dim);
            let num_kv_heads = lc
                .and_then(|v| v.get("num_key_value_heads").and_then(Value::as_u64))
                .map(|x| x as usize)
                .unwrap_or(default_kv_heads);

            let p = format!("layers.{l}");
            let ls = read_bf16_vec(&embedder_st, &format!("{p}.layer_scalar"), 1)?[0];
            layers.push(LayerSpec {
                is_full,
                num_heads,
                num_kv_heads,
                head_dim,
                input_ln: read_bf16_vec(&embedder_st, &format!("{p}.input_layernorm.weight"), hidden_size)?,
                post_attn_ln: read_bf16_vec(&embedder_st, &format!("{p}.post_attention_layernorm.weight"), hidden_size)?,
                pre_ffn_ln: read_bf16_vec(&embedder_st, &format!("{p}.pre_feedforward_layernorm.weight"), hidden_size)?,
                post_ffn_ln: read_bf16_vec(&embedder_st, &format!("{p}.post_feedforward_layernorm.weight"), hidden_size)?,
                q_norm: read_bf16_vec(&embedder_st, &format!("{p}.self_attn.q_norm.weight"), head_dim)?,
                k_norm: read_bf16_vec(&embedder_st, &format!("{p}.self_attn.k_norm.weight"), head_dim)?,
                ple_post_ln: read_bf16_vec(
                    &embedder_st,
                    &format!("{p}.ple_block.post_per_layer_input_norm.weight"),
                    hidden_size,
                )?,
                layer_scalar: ls,
                q_proj: read_bf16_slice(
                    &embedder_st,
                    &format!("{p}.self_attn.q_proj.weight"),
                    num_heads * head_dim,
                    hidden_size,
                )?,
                k_proj: read_bf16_slice(
                    &embedder_st,
                    &format!("{p}.self_attn.k_proj.weight"),
                    num_kv_heads * head_dim,
                    hidden_size,
                )?,
                v_proj: read_bf16_slice(
                    &embedder_st,
                    &format!("{p}.self_attn.v_proj.weight"),
                    num_kv_heads * head_dim,
                    hidden_size,
                )?,
                o_proj: read_bf16_slice(
                    &embedder_st,
                    &format!("{p}.self_attn.o_proj.weight"),
                    hidden_size,
                    num_heads * head_dim,
                )?,
                gate_proj: read_bf16_slice(
                    &embedder_st,
                    &format!("{p}.mlp.gate_proj.weight"),
                    intermediate_size,
                    hidden_size,
                )?,
                up_proj: read_bf16_slice(
                    &embedder_st,
                    &format!("{p}.mlp.up_proj.weight"),
                    intermediate_size,
                    hidden_size,
                )?,
                down_proj: read_bf16_slice(
                    &embedder_st,
                    &format!("{p}.mlp.down_proj.weight"),
                    hidden_size,
                    intermediate_size,
                )?,
                ple_gate: read_bf16_slice(
                    &embedder_st,
                    &format!("{p}.ple_block.per_layer_input_gate.weight"),
                    hidden_size,
                    hidden_size,
                )?,
                ple_proj: read_bf16_slice(
                    &embedder_st,
                    &format!("{p}.ple_block.per_layer_projection.weight"),
                    hidden_size,
                    hidden_size,
                )?,
            });
        }

        let w_info = encoder_st
            .header
            .get("weight")
            .ok_or("uce-gemma: encoder.safetensors missing weight")?;
        if w_info.dtype != Dtype::F32
            || w_info.shape != vec![num_features as u64, embedding_dim as u64]
        {
            return Err(format!(
                "uce-gemma: encoder weight expected F32 [{num_features}, {embedding_dim}], got {} {:?}",
                w_info.dtype, w_info.shape
            ));
        }
        let enc_weight_begin = (encoder_st.header.data_start + w_info.begin) as usize;

        let b_info = encoder_st
            .header
            .get("bias")
            .ok_or("uce-gemma: encoder.safetensors missing bias")?;
        if b_info.dtype != Dtype::F32 || b_info.shape != vec![num_features as u64] {
            return Err(format!(
                "uce-gemma: encoder bias expected F32 [{num_features}], got {} {:?}",
                b_info.dtype, b_info.shape
            ));
        }
        let enc_bias: Vec<f32> = encoder_st
            .bytes(b_info)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let labels = load_labels_csv(&model_dir.join("labels.csv"), num_features)?;

        Ok(UceGemma {
            model_dir: model_dir.to_path_buf(),
            prompt,
            placeholder_ids,
            max_seq_length,
            hidden_size,
            embedding_dim,
            num_layers,
            sliding_window,
            rms_norm_eps,
            rope_theta_sliding,
            rope_theta_full,
            num_features,
            top_k,
            tokenizer,
            embedder_st,
            encoder_st,
            embed_tokens,
            ple_proj,
            ple_proj_norm,
            final_norm,
            embedding_projection,
            layers,
            enc_weight_begin,
            enc_bias,
            labels,
        })
    }

    pub fn num_features(&self) -> usize {
        self.num_features
    }

    pub fn label(&self, cid: usize) -> &str {
        self.labels.get(cid).map(String::as_str).unwrap_or("")
    }

    pub fn tokenize_with_prompt(&self, text: &str) -> Vec<u32> {
        let mut full = String::with_capacity(self.prompt.len() + text.len());
        full.push_str(&self.prompt);
        full.push_str(text);
        self.tokenizer.encode(&full, self.max_seq_length)
    }

    /// Embed one or more texts in a single pass (packed sequence with per-item attention boundaries,
    /// reading each BF16 transformer weight matrix ONCE for the whole batch).
    pub fn embed_batch(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        if texts.is_empty() {
            return Vec::new();
        }
        let seqs: Vec<Vec<u32>> = texts.iter().map(|t| self.tokenize_with_prompt(t)).collect();
        let total_t: usize = seqs.iter().map(Vec::len).sum();
        let max_len: usize = seqs.iter().map(Vec::len).max().unwrap_or(0);
        let d = self.hidden_size;
        let map = &self.embedder_st.map[..];

        // 1. Word embeddings with BF16 sqrt(hidden_size) scale + placeholder token masking.
        let embed_scale = round_bf16((d as f32).sqrt());
        let pad_id = self.tokenizer.pad_id();
        let mut inputs_embeds = vec![0f32; total_t * d];
        let mut off = 0usize;
        for seq in &seqs {
            for &raw_id in seq {
                let tid = if self.placeholder_ids.contains(&raw_id) {
                    pad_id
                } else {
                    raw_id
                } as usize;
                let row_off = self.embed_tokens.begin + tid * d * 2;
                let row_bytes = &map[row_off..row_off + d * 2];
                let dst = &mut inputs_embeds[off * d..(off + 1) * d];
                for (dst_el, c) in dst.iter_mut().zip(row_bytes.chunks_exact(2)) {
                    *dst_el = round_bf16(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) * embed_scale);
                }
                off += 1;
            }
        }

        // 2. Projection-only PLE: [total_t, num_layers * d], scaled by d^-0.5, then RMSNorm per [d].
        let ple_scale = (d as f32).powf(-0.5);
        let mut ple_raw = bf16_linear(map, &self.ple_proj, &inputs_embeds, total_t, true);
        for v in &mut ple_raw {
            *v = round_bf16(*v * ple_scale);
        }
        let ple_all = rms_norm_rows(&ple_raw, d, Some(&self.ple_proj_norm), self.rms_norm_eps);

        // 3. Precompute RoPE tables for both layer types up to max_len.
        let (cos_sl, sin_sl) = build_rope(max_len, 256, self.rope_theta_sliding);
        let (cos_fl, sin_fl) = build_rope(max_len, 512, self.rope_theta_full);

        // Sequence spans [start, len] in packed buffer.
        let mut spans = Vec::with_capacity(seqs.len());
        let mut cur = 0usize;
        for seq in &seqs {
            spans.push((cur, seq.len()));
            cur += seq.len();
        }

        // 4. 24 Encoder layers.
        let mut h = inputs_embeds;
        let eps = self.rms_norm_eps;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            // --- Attention sub-block ---
            let normed = rms_norm_rows(&h, d, Some(&layer.input_ln), eps);
            let mut q = bf16_linear(map, &layer.q_proj, &normed, total_t, true);
            let mut k = bf16_linear(map, &layer.k_proj, &normed, total_t, true);
            let mut v = bf16_linear(map, &layer.v_proj, &normed, total_t, true);

            q = rms_norm_rows(&q, layer.head_dim, Some(&layer.q_norm), eps);
            k = rms_norm_rows(&k, layer.head_dim, Some(&layer.k_norm), eps);
            v = rms_norm_rows(&v, layer.head_dim, None, eps);

            let (cos, sin) = if layer.is_full {
                (&cos_fl[..], &sin_fl[..])
            } else {
                (&cos_sl[..], &sin_sl[..])
            };

            let nh = layer.num_heads;
            let nkv = layer.num_kv_heads;
            let hd = layer.head_dim;
            let kv_groups = nh / nkv;
            let q_stride = nh * hd;
            let kv_stride = nkv * hd;
            let sw = self.sliding_window;
            let is_full = layer.is_full;

            let mut ctx = vec![0f32; total_t * q_stride];
            for &(s0, slen) in &spans {
                // Apply RoPE with per-sequence position_ids 0..slen.
                apply_rope(&mut q[s0 * q_stride..(s0 + slen) * q_stride], slen, nh, hd, cos, sin);
                apply_rope(&mut k[s0 * kv_stride..(s0 + slen) * kv_stride], slen, nkv, hd, cos, sin);

                let q_seq = &q[s0 * q_stride..(s0 + slen) * q_stride];
                let k_seq = &k[s0 * kv_stride..(s0 + slen) * kv_stride];
                let v_seq = &v[s0 * kv_stride..(s0 + slen) * kv_stride];
                let out_seq = &mut ctx[s0 * q_stride..(s0 + slen) * q_stride];

                // Bidirectional attention (scaling = 1.0!).
                out_seq.par_chunks_exact_mut(q_stride).enumerate().for_each(|(qi, out_q)| {
                    let k_lo = if is_full { 0 } else { qi.saturating_sub(sw) };
                    let k_hi = if is_full { slen } else { (qi + sw + 1).min(slen) };
                    let wlen = k_hi - k_lo;
                    let mut scores = vec![0f32; wlen];
                    for head in 0..nh {
                        let kv_h = head / kv_groups;
                        let qv = &q_seq[(qi * nh + head) * hd..(qi * nh + head + 1) * hd];
                        let mut mx = f32::NEG_INFINITY;
                        for (idx, ki) in (k_lo..k_hi).enumerate() {
                            let kv = &k_seq[(ki * nkv + kv_h) * hd..(ki * nkv + kv_h + 1) * hd];
                            let sc = round_bf16(dot_f32(qv, kv));
                            scores[idx] = sc;
                            if sc > mx {
                                mx = sc;
                            }
                        }
                        let mut z = 0f32;
                        for sc in &mut scores {
                            *sc = (*sc - mx).exp();
                            z += *sc;
                        }
                        let inv_z = 1.0 / z;
                        for sc in &mut scores {
                            *sc = round_bf16(*sc * inv_z);
                        }
                        let o_head = &mut out_q[head * hd..(head + 1) * hd];
                        o_head.fill(0.0);
                        for (idx, ki) in (k_lo..k_hi).enumerate() {
                            let w = scores[idx];
                            let vv = &v_seq[(ki * nkv + kv_h) * hd..(ki * nkv + kv_h + 1) * hd];
                            for (o_el, &v_el) in o_head.iter_mut().zip(vv) {
                                *o_el = w.mul_add(v_el, *o_el);
                            }
                        }
                        for o_el in o_head.iter_mut() {
                            *o_el = round_bf16(*o_el);
                        }
                    }
                });
            }

            let attn_out = bf16_linear(map, &layer.o_proj, &ctx, total_t, true);
            let attn_out = rms_norm_rows(&attn_out, d, Some(&layer.post_attn_ln), eps);
            for (hi, &ao) in h.iter_mut().zip(&attn_out) {
                *hi = round_bf16(*hi + ao);
            }

            // --- MLP sub-block ---
            let normed_ffn = rms_norm_rows(&h, d, Some(&layer.pre_ffn_ln), eps);
            let mut gate = bf16_linear(map, &layer.gate_proj, &normed_ffn, total_t, true);
            let up = bf16_linear(map, &layer.up_proj, &normed_ffn, total_t, true);
            for (g, &u) in gate.iter_mut().zip(&up) {
                *g = round_bf16(round_bf16(gelu_pytorch_tanh(*g)) * u);
            }
            let mlp_out = bf16_linear(map, &layer.down_proj, &gate, total_t, true);
            let mlp_out = rms_norm_rows(&mlp_out, d, Some(&layer.post_ffn_ln), eps);
            for (hi, &mo) in h.iter_mut().zip(&mlp_out) {
                *hi = round_bf16(*hi + mo);
            }

            // --- PLE sub-block ---
            let mut ple_g = bf16_linear(map, &layer.ple_gate, &h, total_t, true);
            for tok in 0..total_t {
                let ple_slice = &ple_all[(tok * self.num_layers + l_idx) * d
                    ..(tok * self.num_layers + l_idx + 1) * d];
                let g_slice = &mut ple_g[tok * d..(tok + 1) * d];
                for (ge, &pe) in g_slice.iter_mut().zip(ple_slice) {
                    *ge = round_bf16(round_bf16(gelu_pytorch_tanh(*ge)) * pe);
                }
            }
            let ple_out = bf16_linear(map, &layer.ple_proj, &ple_g, total_t, true);
            let ple_out = rms_norm_rows(&ple_out, d, Some(&layer.ple_post_ln), eps);
            let sc = layer.layer_scalar;
            for (hi, &po) in h.iter_mut().zip(&ple_out) {
                *hi = round_bf16(round_bf16(*hi + po) * sc);
            }
        }

        // 5. Final norm + embedding_projection [total_t, 768].
        let h = rms_norm_rows(&h, d, Some(&self.final_norm), eps);
        let projected = bf16_linear(map, &self.embedding_projection, &h, total_t, true);

        // 6. Mean pooling per sequence + two BF16 L2 normalizations + F32 L2 normalization.
        let ed = self.embedding_dim;
        let mut out_embs = Vec::with_capacity(spans.len());
        for &(s0, slen) in &spans {
            let mut pooled = vec![0f32; ed];
            for tok in s0..s0 + slen {
                let row = &projected[tok * ed..(tok + 1) * ed];
                for (p, &v) in pooled.iter_mut().zip(row) {
                    *p = round_bf16(*p + v);
                }
            }
            let denom = round_bf16(slen as f32);
            for p in &mut pooled {
                *p = round_bf16(*p / denom);
            }
            // Two BF16 L2 normalizations
            for _ in 0..2 {
                let n2 = dot_f32(&pooled, &pooled);
                let norm = round_bf16(n2.sqrt().max(1e-12));
                for p in &mut pooled {
                    *p = round_bf16(*p / norm);
                }
            }
            // Final F32 L2 normalization
            let norm = dot_f32(&pooled, &pooled).sqrt().max(1e-12);
            for p in &mut pooled {
                *p /= norm;
            }
            out_embs.push(pooled);
        }
        out_embs
    }

    /// Encode a batch of `[768]` embeddings through the `[62311, 768]` F32 concept encoder,
    /// returning top-K `(ids, sigmoid_probs)` per embedding.
    pub fn encode_embeddings(&self, embeddings: &[Vec<f32>]) -> Vec<(Vec<usize>, Vec<f32>)> {
        if embeddings.is_empty() {
            return Vec::new();
        }
        let n_emb = embeddings.len();
        let nf = self.num_features;
        let ed = self.embedding_dim;
        let k = self.top_k;
        let raw = &self.encoder_st.map[self.enc_weight_begin..self.enc_weight_begin + nf * ed * 4];
        // SAFETY: encoder.safetensors stores contiguous little-endian F32; we decode safely
        // via aligned check or per-chunk little-endian reads.
        let aligned = (raw.as_ptr() as usize) % 4 == 0 && cfg!(target_endian = "little");

        let chunk_rows = (nf / (rayon::current_num_threads().max(1) * 4)).clamp(128, 1024);
        let num_chunks = nf.div_ceil(chunk_rows);

        // Each parallel chunk keeps a local top-K per embedding to avoid allocating [n_emb, 62311]!
        let partials: Vec<Vec<Vec<(f32, usize)>>> = (0..num_chunks)
            .into_par_iter()
            .map(|ci| {
                let r0 = ci * chunk_rows;
                let r1 = (r0 + chunk_rows).min(nf);
                let mut heaps: Vec<Vec<(f32, usize)>> = (0..n_emb)
                    .map(|_| Vec::with_capacity(k + 1))
                    .collect();
                let mut row_buf = if aligned { Vec::new() } else { vec![0f32; ed] };
                for r in r0..r1 {
                    let w_row: &[f32] = if aligned {
                        unsafe {
                            std::slice::from_raw_parts(
                                raw.as_ptr().add(r * ed * 4) as *const f32,
                                ed,
                            )
                        }
                    } else {
                        let rb = &raw[r * ed * 4..(r + 1) * ed * 4];
                        for (dst, c) in row_buf.iter_mut().zip(rb.chunks_exact(4)) {
                            *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        }
                        &row_buf
                    };
                    let bias = self.enc_bias[r];
                    for (ei, emb) in embeddings.iter().enumerate() {
                        let logit = dot_f32(w_row, emb) + bias;
                        let h = &mut heaps[ei];
                        if h.len() < k {
                            h.push((logit, r));
                            if h.len() == k {
                                h.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
                            }
                        } else if logit > h[0].0 {
                            h[0] = (logit, r);
                            // Maintain min at index 0 via insertion bubble-up (very infrequent!)
                            let mut pos = 0;
                            while pos + 1 < k && h[pos].0 > h[pos + 1].0 {
                                h.swap(pos, pos + 1);
                                pos += 1;
                            }
                        }
                    }
                }
                heaps
            })
            .collect();

        let mut results = Vec::with_capacity(n_emb);
        for ei in 0..n_emb {
            let mut merged: Vec<(f32, usize)> = Vec::with_capacity(num_chunks * k);
            for p in &partials {
                merged.extend_from_slice(&p[ei]);
            }
            merged.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            });
            merged.truncate(k);
            let ids: Vec<usize> = merged.iter().map(|&(_, id)| id).collect();
            let probs: Vec<f32> = merged
                .iter()
                .map(|&(logit, _)| 1.0 / (1.0 + (-logit).exp()))
                .collect();
            results.push((ids, probs));
        }
        results
    }

    pub fn encode_texts(&self, texts: &[&str]) -> Vec<TextEncoding> {
        let embs = self.embed_batch(texts);
        let tops = self.encode_embeddings(&embs);
        embs.into_iter()
            .zip(tops)
            .map(|(embedding, (top_ids, top_probs))| TextEncoding {
                embedding,
                top_ids,
                top_probs,
            })
            .collect()
    }

    /// Extract contrastive `language_structure` (zero topic bleed!) + gated `lexical` concept lift
    /// for `[+ GOLD]` samples minus `[- ANTI-SLOP]` samples and default AI-slop baseline.
    /// When `precomputed_slop` is supplied (e.g. cached in `basis.safetensors`), skips encoding
    /// the 8 default slop sentences for faster `< 250 ms` synthesis.
    pub fn extract_voice_lift(
        &self,
        gold_texts: &[&str],
        anti_texts: &[&str],
        top_tags: usize,
    ) -> VoiceLift {
        self.extract_voice_lift_with_baseline(gold_texts, anti_texts, None, top_tags)
    }

    pub fn extract_voice_lift_with_baseline(
        &self,
        gold_texts: &[&str],
        anti_texts: &[&str],
        precomputed_slop: Option<&[(usize, f32)]>,
        top_tags: usize,
    ) -> VoiceLift {
        let n_gold = gold_texts.len();
        let n_anti = anti_texts.len();
        let mut all_texts: Vec<&str> = Vec::with_capacity(
            n_gold + n_anti + if precomputed_slop.is_some() { 0 } else { DEFAULT_SLOP_BASELINE.len() },
        );
        all_texts.extend_from_slice(gold_texts);
        all_texts.extend_from_slice(anti_texts);
        if precomputed_slop.is_none() {
            all_texts.extend_from_slice(&DEFAULT_SLOP_BASELINE);
        }

        let embs = self.embed_batch(&all_texts);
        let tops = self.encode_embeddings(&embs);
        self.voice_lift_from_encoded(&embs, &tops, n_gold, n_anti, precomputed_slop, top_tags)
    }

    pub fn voice_lift_from_encoded(
        &self,
        embs: &[Vec<f32>],
        tops: &[(Vec<usize>, Vec<f32>)],
        n_gold: usize,
        n_anti: usize,
        precomputed_slop: Option<&[(usize, f32)]>,
        top_tags: usize,
    ) -> VoiceLift {
        let gold_embs = &embs[..n_gold];
        let gold_tops = &tops[..n_gold];
        let anti_tops = &tops[n_gold..n_gold + n_anti];

        // Mean unit embedding of gold samples
        let mut emb = vec![0f32; self.embedding_dim];
        if n_gold > 0 {
            for e in gold_embs {
                for (dst, &v) in emb.iter_mut().zip(e) {
                    *dst += v;
                }
            }
            let norm = dot_f32(&emb, &emb).sqrt().max(1e-12);
            for v in &mut emb {
                *v /= norm;
            }
        }

        let accumulate = |slice: &[(Vec<usize>, Vec<f32>)]| -> FxMap<usize, f32> {
            let mut acc = FxMap::default();
            if slice.is_empty() {
                return acc;
            }
            let inv = 1.0 / (slice.len() as f32);
            for (ids, probs) in slice {
                for (&cid, &prob) in ids.iter().zip(probs) {
                    *acc.entry(cid).or_insert(0.0) += prob * inv;
                }
            }
            acc
        };

        let gold_map = accumulate(gold_tops);
        let slop_map: FxMap<usize, f32> = match precomputed_slop {
            Some(pairs) => pairs.iter().copied().collect(),
            None => {
                if tops.len() > n_gold + n_anti {
                    accumulate(&tops[n_gold + n_anti..])
                } else {
                    let s_enc = self.encode_texts(&DEFAULT_SLOP_BASELINE);
                    let s_tops: Vec<(Vec<usize>, Vec<f32>)> =
                        s_enc.into_iter().map(|e| (e.top_ids, e.top_probs)).collect();
                    accumulate(&s_tops)
                }
            }
        };
        let anti_map = accumulate(anti_tops);

        // Baseline: 50% slop + 50% user anti-samples if provided, else 100% slop.
        let baseline_at = |cid: usize| -> f32 {
            let s = slop_map.get(&cid).copied().unwrap_or(0.0);
            if n_anti > 0 {
                let a = anti_map.get(&cid).copied().unwrap_or(0.0);
                0.5 * s + 0.5 * a
            } else {
                s
            }
        };

        // Keep `language_structure` (weight 1.0, zero topic bleed) + gated `lexical` (weight 0.45,
        // only when lift >= 0.12 so incidental content words don't bleed in).
        let mut acts: Vec<ConceptActivation> = Vec::new();
        for (&cid, &score) in &gold_map {
            let cat = ConceptCategory::from_id(cid);
            let lift = score - baseline_at(cid);
            if lift <= 0.01 {
                continue;
            }
            match cat {
                ConceptCategory::LanguageStructure => {
                    acts.push(ConceptActivation {
                        concept_id: cid,
                        label: self.label(cid).to_string(),
                        category: cat,
                        score,
                        lift,
                    });
                }
                ConceptCategory::Lexical if lift >= 0.12 => {
                    acts.push(ConceptActivation {
                        concept_id: cid,
                        label: self.label(cid).to_string(),
                        category: cat,
                        score,
                        lift: lift * 0.45,
                    });
                }
                _ => {}
            }
        }
        acts.sort_by(|a, b| {
            b.lift
                .partial_cmp(&a.lift)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.concept_id.cmp(&b.concept_id))
        });

        let sparse_concepts: Vec<(usize, f32)> = acts.iter().map(|a| (a.concept_id, a.lift)).collect();
        let uce_tags: Vec<String> = acts
            .iter()
            .take(top_tags)
            .map(|a| format!("[{}] {}", a.concept_id, a.label))
            .collect();

        VoiceLift {
            embedding: emb,
            sparse_concepts,
            uce_tags,
            top_activations: acts.into_iter().take(top_tags).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn resolve_test_uce_dir() -> Option<PathBuf> {
        if let Ok(env_p) = std::env::var("INKPOT_UCE_DIR") {
            let p = PathBuf::from(env_p);
            if p.join("encoder.safetensors").is_file() {
                return Some(p);
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let p = PathBuf::from(home).join(".inkpot").join("uce-gemma");
            if p.join("encoder.safetensors").is_file() {
                return Some(p);
            }
        }
        None
    }

    #[test]
    fn uce_gemma_matches_python_reference_and_runs_under_500ms() {
        let Some(model_dir) = resolve_test_uce_dir() else {
            eprintln!("skipping uce_gemma reference check (set INKPOT_UCE_DIR or install ~/.inkpot/uce-gemma)");
            return;
        };
        let ref_path = Path::new("/tmp/uce_py_ref.json");
        if !ref_path.is_file() {
            eprintln!("skipping uce_gemma reference check (/tmp/uce_py_ref.json absent)");
            return;
        }
        let uce = UceGemma::load(&model_dir).expect("load UceGemma");
        let ref_txt = std::fs::read_to_string(ref_path).unwrap();
        let cases: Vec<Value> = serde_json::from_str(&ref_txt).unwrap();
        assert_eq!(cases.len(), 5);

        // Verify tokenizer 100% verbatim on all 5 test strings
        for (i, c) in cases.iter().enumerate() {
            let text = c["text"].as_str().unwrap();
            let want_ids: Vec<u32> = c["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let got_ids = uce.tokenize_with_prompt(text);
            assert_eq!(got_ids, want_ids, "tokenizer mismatch on case {i}: {text:?}");
        }

        let texts: Vec<&str> = cases.iter().map(|c| c["text"].as_str().unwrap()).collect();
        // Warm up once, then time both batched and single-string latency
        let _ = uce.encode_texts(&[texts[0]]);

        let t0 = Instant::now();
        let encoded = uce.encode_texts(&texts);
        let batch_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("Pure-Rust UceGemma encode_texts(5) elapsed = {batch_ms:.1} ms");

        for (i, (c, enc)) in cases.iter().zip(&encoded).enumerate() {
            let want_emb: Vec<f32> = c["emb"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let cos = dot_f32(&enc.embedding, &want_emb)
                / (dot_f32(&enc.embedding, &enc.embedding).sqrt()
                    * dot_f32(&want_emb, &want_emb).sqrt());

            let want_top32: Vec<usize> = c["top32_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let got_top32 = &enc.top_ids[..32];
            let overlap = got_top32.iter().filter(|id| want_top32.contains(id)).count();
            let overlap_pct = 100.0 * (overlap as f64) / 32.0;
            eprintln!(
                "  case {i}: cos={cos:.7} top32_overlap={overlap}/32 ({overlap_pct:.1}%)"
            );
            assert!(
                cos >= 0.9999,
                "case {i}: embedding cosine {cos:.7} < 0.9999"
            );
            assert!(
                overlap_pct >= 95.0,
                "case {i}: top-32 overlap {overlap_pct:.1}% < 95%"
            );
        }
        assert!(
            batch_ms < 500.0,
            "Pure-Rust UceGemma 5-string batch took {batch_ms:.1} ms >= 500 ms"
        );

        // Verify voice lift extraction: strictly language_structure + gated lexical (zero semantic bleed).
        let lift = uce.extract_voice_lift(
            &[
                "Measure thrice the dried borage, child. The guild fines sloppy hands.",
                "Put down the parchment; steep the rue in vinegar before the bell tolls vespers.",
            ],
            &["Certainly! How can I assist you today?"],
            10,
        );
        assert!(!lift.uce_tags.is_empty(), "expected non-empty uce_tags");
        for act in &lift.top_activations {
            assert_ne!(
                act.category,
                ConceptCategory::Semantic,
                "voice lift must never bleed semantic topic concepts: {:?}",
                act
            );
        }
        eprintln!("Voice lift top tags: {:?}", &lift.uce_tags[..lift.uce_tags.len().min(6)]);
    }
}
