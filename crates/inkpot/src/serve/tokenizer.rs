//! The model's tokenizer, from the checkpoint's own `tokenizer.json` (a Hugging Face "tokenizers"
//! file: byte-level BPE, 199,998 merged tokens and 60 added special tokens; the same vocabulary as
//! the `tiktoken/tokenizer.model` beside it). Encoding is what `PreTrainedTokenizerFast.encode(text,
//! add_special_tokens=False)` does with this file:
//! 1. the text is split around the added tokens (leftmost, longest first); each one is its own id;
//! 2. the rest is split by the pre-tokenizer's pattern (`Split`, behaviour `Isolated`: every match
//!    and every gap between matches is a piece);
//! 3. each piece, as bytes, is one id if it is in the vocabulary (`ignore_merges: true`), else BPE:
//!    start from single bytes and repeatedly merge the adjacent pair with the lowest merge rank,
//!    leftmost first.
//!
//! There is no normalizer, and neither the post-processor (ByteLevel, offsets only) nor the decoder
//! (ByteLevel) adds anything. Decoding maps each id back to its bytes; an added token decodes to its
//! text.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;

use serde_json::Value;

/// A multiply-rotate hasher (Fx) for the vocabulary's maps: their keys are the model's own tokens and id pairs, never
/// a client's text, so SipHash's flood resistance buys nothing and costs a third of the load and of every
/// merge lookup.
#[derive(Default, Clone, Copy)]
pub struct Fx(u64);

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

impl Fx {
    #[inline]
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(FX_K);
    }
}

impl Hasher for Fx {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut c = bytes.chunks_exact(8);
        for w in &mut c {
            self.add(u64::from_le_bytes(w.try_into().unwrap()));
        }
        let r = c.remainder();
        if !r.is_empty() {
            let mut b = [0u8; 8];
            b[..r.len()].copy_from_slice(r);
            self.add(u64::from_le_bytes(b) ^ (r.len() as u64) << 56);
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        // The multiply leaves the entropy in the high bits; the table takes the low ones.
        self.0 ^ (self.0 >> 32)
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

pub struct Tokenizer {
    /// id → bytes (an added token: its text).
    bytes: Vec<Vec<u8>>,
    /// bytes of a merged-vocabulary token → id.
    ids: FxMap<Vec<u8>, u32>,
    /// (left id, right id) → (rank, merged id).
    merges: FxMap<(u32, u32), (u32, u32)>,
    /// Added tokens, longest first: (text, id, special).
    added: Vec<(String, u32, bool)>,
    /// id of each single byte.
    byte_id: [u32; 256],
    pattern: fancy_regex::Regex,
}

/// GPT-2's byte ↔ printable-character table that byte-level vocabularies are written in.
fn byte_level_chars() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        table[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    table
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Tokenizer, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json(&v)
    }

    pub fn from_json(v: &Value) -> Result<Tokenizer, String> {
        let model = &v["model"];
        if model["type"] != "BPE" {
            return Err(format!("tokenizer model {:?}, expected BPE", model["type"]));
        }
        if model["ignore_merges"] != true || model["byte_fallback"] == true || !model["dropout"].is_null() {
            return Err("this BPE expects ignore_merges, no byte fallback, no dropout".into());
        }
        if !v["normalizer"].is_null() {
            return Err("a normalizer is not supported".into());
        }
        let pre = &v["pre_tokenizer"];
        let parts = pre["pretokenizers"].as_array().ok_or("pre_tokenizer is not a Sequence")?;
        let (split, bl) = match parts.as_slice() {
            [s, b] if s["type"] == "Split" && b["type"] == "ByteLevel" => (s, b),
            _ => return Err("pre_tokenizer: expected Sequence[Split, ByteLevel]".into()),
        };
        if split["behavior"] != "Isolated" || split["invert"] != false || bl["add_prefix_space"] != false || bl["use_regex"] != false {
            return Err("pre_tokenizer: unexpected Split or ByteLevel options".into());
        }
        let pat = split["pattern"]["Regex"].as_str().ok_or("pre_tokenizer: no Regex pattern")?;
        let pattern = fancy_regex::Regex::new(pat).map_err(|e| format!("pre_tokenizer pattern: {e}"))?;

        let table = byte_level_chars();
        // char -> byte for the 256 characters of the byte-level alphabet (all below U+0144).
        let mut unchar = vec![u16::MAX; 0x144];
        for (b, c) in table.iter().enumerate() {
            unchar[*c as usize] = b as u16;
        }
        let to_bytes = |s: &str| -> Result<Vec<u8>, String> {
            s.chars().map(|c| unchar.get(c as usize).filter(|&&b| b != u16::MAX).map(|&b| b as u8).ok_or_else(|| format!("{s:?} is not byte-level text"))).collect()
        };

        let vocab = model["vocab"].as_object().ok_or("model.vocab is not an object")?;
        let added_json = v["added_tokens"].as_array().ok_or("added_tokens is not an array")?;
        let n = vocab
            .values()
            .filter_map(Value::as_u64)
            .chain(added_json.iter().filter_map(|a| a["id"].as_u64()))
            .max()
            .ok_or("empty vocabulary")? as usize
            + 1;
        let mut bytes = vec![Vec::new(); n];
        let mut ids = FxMap::with_capacity_and_hasher(vocab.len(), Default::default());
        for (s, id) in vocab {
            let id = id.as_u64().ok_or("vocab id is not a number")? as u32;
            let b = to_bytes(s)?;
            bytes[id as usize] = b.clone();
            ids.insert(b, id);
        }
        let mut byte_id = [0u32; 256];
        for b in 0..256 {
            byte_id[b] = *ids.get(&vec![b as u8]).ok_or_else(|| format!("byte {b} has no token"))?;
        }
        let mut merges = FxMap::with_capacity_and_hasher(model["merges"].as_array().map_or(0, Vec::len), Default::default());
        let ml = model["merges"].as_array().ok_or("model.merges is not an array")?;
        for (rank, m) in ml.iter().enumerate() {
            let (a, b) = match m {
                Value::String(s) => s.split_once(' ').ok_or_else(|| format!("merge {s:?}"))?,
                Value::Array(p) if p.len() == 2 => (p[0].as_str().ok_or("merge part")?, p[1].as_str().ok_or("merge part")?),
                _ => return Err(format!("merge {m}")),
            };
            let (ab, bb) = (to_bytes(a)?, to_bytes(b)?);
            let ia = *ids.get(&ab).ok_or_else(|| format!("merge part {a:?} not in vocab"))?;
            let ib = *ids.get(&bb).ok_or_else(|| format!("merge part {b:?} not in vocab"))?;
            let mut cat = ab;
            cat.extend_from_slice(&bb);
            let im = *ids.get(&cat).ok_or_else(|| format!("merge result {a:?}+{b:?} not in vocab"))?;
            merges.entry((ia, ib)).or_insert((rank as u32, im));
        }
        let mut added = Vec::new();
        for a in added_json {
            let id = a["id"].as_u64().ok_or("added token id")? as u32;
            let content = a["content"].as_str().ok_or("added token content")?.to_string();
            if a["lstrip"] == true || a["rstrip"] == true || a["single_word"] == true || a["normalized"] == true {
                return Err(format!("added token {content:?}: lstrip, rstrip, single_word and normalized are not supported"));
            }
            bytes[id as usize] = content.as_bytes().to_vec();
            added.push((content, id, a["special"] == true));
        }
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        Ok(Tokenizer { bytes, ids, merges, added, byte_id, pattern })
    }

    /// A tokenizer from (id, bytes, added) pieces, for tests: what `serve --record` writes beside a
    /// model output, so tests on recorded outputs need no 26 MB tokenizer.json. It decodes; it
    /// encodes byte by byte (no merges) when every byte has a single-byte piece.
    pub fn from_pieces(pieces: &[(u32, Vec<u8>, bool)]) -> Tokenizer {
        let n = pieces.iter().map(|p| p.0 as usize + 1).max().unwrap_or(0);
        let mut bytes = vec![Vec::new(); n];
        let mut added = Vec::new();
        let mut byte_id = [0u32; 256];
        for (id, b, is_added) in pieces {
            bytes[*id as usize] = b.clone();
            if *is_added {
                added.push((String::from_utf8_lossy(b).into_owned(), *id, true));
            } else if b.len() == 1 {
                // Single-byte pieces make `encode` work byte by byte (no merges).
                byte_id[b[0] as usize] = *id;
            }
        }
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        let pattern = fancy_regex::Regex::new("(?s).").expect("a constant pattern");
        Tokenizer { bytes, ids: FxMap::default(), merges: FxMap::default(), added, byte_id, pattern }
    }

    /// Ids in the vocabulary (merged and added).
    pub fn vocab_size(&self) -> usize {
        self.bytes.len()
    }

    /// The id of an added token by its text, e.g. `<|end_message|>`.
    pub fn added_id(&self, text: &str) -> Option<u32> {
        self.added.iter().find(|a| a.0 == text).map(|a| a.1)
    }

    pub fn is_added(&self, id: u32) -> bool {
        self.added.iter().any(|a| a.1 == id)
    }

    /// The bytes of one id (an added token: its text).
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map_or(&[], |b| b.as_slice())
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut b = Vec::new();
        for &i in ids {
            b.extend_from_slice(self.token_bytes(i));
        }
        String::from_utf8_lossy(&b).into_owned()
    }

    /// The first added token in `text` at or after byte `from`: (start, end, id). `next[i]` caches
    /// where added token i next occurs (None: not yet searched; Some(None): nowhere after), so the
    /// text is searched once per token in all.
    fn next_added(&self, text: &str, from: usize, next: &mut [Option<Option<usize>>]) -> Option<(usize, usize, u32)> {
        let mut best: Option<(usize, usize, u32)> = None;
        for (k, (t, id, _)) in self.added.iter().enumerate() {
            if next[k].is_none_or(|p| p.is_some_and(|p| p < from)) {
                next[k] = Some(text[from..].find(t.as_str()).map(|i| from + i));
            }
            if let Some(Some(s)) = next[k] {
                // Leftmost wins; at the same start the longest (they are sorted longest first).
                if best.is_none_or(|b| s < b.0) {
                    best = Some((s, s + t.len(), *id));
                }
            }
        }
        best
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut at = 0;
        let mut next = vec![None; self.added.len()];
        while at < text.len() {
            match self.next_added(text, at, &mut next) {
                Some((s, e, id)) => {
                    self.encode_plain(&text[at..s], &mut out);
                    out.push(id);
                    at = e;
                }
                None => {
                    self.encode_plain(&text[at..], &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let mut last = 0;
        for m in self.pattern.find_iter(text) {
            // The pattern has no back-references, so matching cannot fail at run time.
            let m = m.expect("pre-tokenizer pattern");
            if m.start() > last {
                self.bpe(text[last..m.start()].as_bytes(), out);
            }
            self.bpe(m.as_str().as_bytes(), out);
            last = m.end();
        }
        if last < text.len() {
            self.bpe(text[last..].as_bytes(), out);
        }
    }

    fn bpe(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&id) = self.ids.get(piece) {
            out.push(id);
            return;
        }
        if piece.len() > HEAP_FROM {
            self.merge_heap(piece, out);
        } else {
            self.merge_scan(piece, out);
        }
    }

    /// The merge loop in its plain form: scan every adjacent pair, merge the lowest-ranked (leftmost
    /// first), repeat. Quadratic in the piece, and the faster of the two while a piece is short.
    fn merge_scan(&self, piece: &[u8], out: &mut Vec<u32>) {
        let mut sym: Vec<u32> = piece.iter().map(|&b| self.byte_id[b as usize]).collect();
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

    /// The same merges in the same order for a long piece (a run of spaces, `=` or letters that no
    /// pre-tokenizer break cuts): the symbols in a linked list, the adjacent pairs in a min-heap keyed
    /// (rank, left position). The heap's top is the lowest rank, leftmost first among equals, which is
    /// what the scan picks. An entry is stale once either side has been merged into something else
    /// (a symbol only ever grows, so it cannot come back to the pair an entry names). O(L log L).
    /// Idea and first version: the 2026-11-27 host audit's `heaptok.rs`.
    fn merge_heap(&self, piece: &[u8], out: &mut Vec<u32>) {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        const NONE: u32 = u32::MAX;
        let n = piece.len();
        assert!(n < NONE as usize, "a piece of 4 GB");
        let mut sym: Vec<u32> = piece.iter().map(|&b| self.byte_id[b as usize]).collect();
        let mut next: Vec<u32> = (1..=n as u32).collect(); // n: the end
        let mut prev: Vec<u32> = (0..n as u32).map(|i| i.wrapping_sub(1)).collect(); // NONE: the start
        // (rank, left, right, left symbol, right symbol, merged id)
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
            // `next[i] == j` fails when j was merged into i (or i into its left); the symbol checks
            // fail when either side has been merged with another neighbour since.
            if next[i as usize] != j || sym[i as usize] != l || sym[j as usize] != r {
                continue;
            }
            sym[i as usize] = id;
            let after = next[j as usize];
            next[i as usize] = after;
            if (after as usize) < n {
                prev[after as usize] = i;
            }
            // j is gone: nothing points at it any more, and an entry that names it fails `next[i] == j`
            // (its left neighbour now points past it) unless that left neighbour is i, whose symbol
            // changed.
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

/// Pieces longer than this many bytes use the heap-ordered merge (the plain scan is quicker below it).
const HEAP_FROM: usize = 64;

impl Tokenizer {
    /// `bpe` with the scan always (the reference the heap merge is checked against).
    #[cfg(test)]
    fn piece_by_scan(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        match self.ids.get(piece) {
            Some(&id) => out.push(id),
            None => self.merge_scan(piece, out),
        }
    }
}

/// Incremental detokenization: bytes in, text out, never half a UTF-8 character. A character split
/// across tokens is held until its last byte arrives; `finish` flushes what is left (an incomplete
/// sequence at the very end becomes U+FFFD, as a lossy decode of the whole would).
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..good]).unwrap());
                    match e.error_len() {
                        // Invalid bytes (not just incomplete): replace them, as a lossy decode does.
                        Some(n) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..good + n);
                        }
                        // An incomplete character at the end: wait for more.
                        None => {
                            self.pending.drain(..good);
                            return out;
                        }
                    }
                }
            }
        }
    }

    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A tiny byte-level BPE in the real file's shape: the bytes, "ab", "abc", "ca" (merge rank order
    /// matters: "b c" is ranked before "a b").
    fn tiny() -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        let table = byte_level_chars();
        for b in 0..256usize {
            vocab.insert(table[b].to_string(), json!(b));
        }
        for (i, s) in ["bc", "ab", "abc", "Ġa"].iter().enumerate() {
            vocab.insert(s.to_string(), json!(256 + i));
        }
        let v = json!({
            "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": " ?[a-z]+|\\s+(?!\\S)|\\s+|[^a-z\\s]+"}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]},
            "model": {"type": "BPE", "dropout": null, "byte_fallback": false, "ignore_merges": true,
                      "vocab": vocab, "merges": [["b", "c"], ["a", "b"], ["a", "bc"], ["Ġ", "a"]]},
            "added_tokens": [
                {"id": 260, "content": "<|x|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false},
                {"id": 261, "content": "<|xy|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false}]
        });
        Tokenizer::from_json(&v).unwrap()
    }

    #[test]
    fn bpe_takes_the_lowest_rank_first() {
        let t = tiny();
        // "abc": "b c" (rank 0) before "a b" (rank 1), then "a bc" (rank 2) → abc.
        assert_eq!(t.encode("abc"), [258]);
        // "abab": ab ab.
        assert_eq!(t.encode("abab"), [257, 257]);
        // " a" is in the vocabulary as one piece.
        assert_eq!(t.encode("x a"), [b'x' as u32, 259]);
    }

    #[test]
    fn added_tokens_split_first_longest_wins() {
        let t = tiny();
        assert_eq!(t.encode("ab<|xy|>ab<|x|>"), [257, 261, 257, 260]);
        assert_eq!(t.decode(&[257, 261, 258]), "ab<|xy|>abc");
    }

    #[test]
    fn utf8_stream_never_splits_a_character() {
        let s = "aé😀b";
        let mut u = Utf8Stream::default();
        let mut got = String::new();
        for b in s.as_bytes() {
            let piece = u.push(std::slice::from_ref(b));
            got.push_str(&piece);
            assert!(s.starts_with(&got));
        }
        got.push_str(&u.finish());
        assert_eq!(got, s);
        // An invalid byte in the middle is replaced, the rest kept.
        let mut u = Utf8Stream::default();
        assert_eq!(u.push(&[b'a', 0xff, b'b']), "a\u{FFFD}b");
        // An incomplete sequence at the end is flushed by finish.
        assert_eq!(u.push(&[0xf0, 0x9f]), "");
        assert_eq!(u.finish(), "\u{FFFD}");
    }

    /// A byte-level BPE trained on a small corpus (the most frequent adjacent pair first, ties to the
    /// lowest ids), so merges nest deeply and ranks tie across a piece, as in a real vocabulary.
    fn trained(corpus: &[u8], merges: usize) -> Tokenizer {
        let table = byte_level_chars();
        let mut vocab_bytes: Vec<Vec<u8>> = (0..256u32).map(|b| vec![b as u8]).collect();
        let mut seq: Vec<u32> = corpus.iter().map(|&b| b as u32).collect();
        let mut ml: Vec<(u32, u32)> = vec![];
        for _ in 0..merges {
            let mut count: std::collections::BTreeMap<(u32, u32), usize> = Default::default();
            for w in seq.windows(2) {
                *count.entry((w[0], w[1])).or_default() += 1;
            }
            let Some((&pair, _)) = count.iter().max_by_key(|(k, c)| (**c, std::cmp::Reverse(**k))) else { break };
            let id = vocab_bytes.len() as u32;
            let mut cat = vocab_bytes[pair.0 as usize].clone();
            cat.extend_from_slice(&vocab_bytes[pair.1 as usize]);
            vocab_bytes.push(cat);
            ml.push(pair);
            let mut out = vec![];
            let mut i = 0;
            while i < seq.len() {
                if i + 1 < seq.len() && (seq[i], seq[i + 1]) == pair {
                    out.push(id);
                    i += 2;
                } else {
                    out.push(seq[i]);
                    i += 1;
                }
            }
            seq = out;
        }
        let name = |id: u32| -> String { vocab_bytes[id as usize].iter().map(|&b| table[b as usize]).collect() };
        let mut vocab = serde_json::Map::new();
        for id in 0..vocab_bytes.len() as u32 {
            vocab.insert(name(id), json!(id));
        }
        let merges: Vec<Value> = ml.iter().map(|&(a, b)| json!([name(a), name(b)])).collect();
        let v = json!({
            "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": " ?[A-Za-z]+|\\s+(?!\\S)|\\s+|[^A-Za-z\\s]+"}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]},
            "model": {"type": "BPE", "dropout": null, "byte_fallback": false, "ignore_merges": true, "vocab": vocab, "merges": merges},
            "added_tokens": []
        });
        Tokenizer::from_json(&v).unwrap()
    }

    /// The two merge loops are the same function: ids identical on random and pathological pieces.
    #[test]
    fn heap_merge_equals_the_scan() {
        let mut x = 0x2545F4914F6CDD1Du64;
        let mut rnd = move |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        // A corpus with runs, repeats and a few alphabets, so merges of every depth exist.
        let alpha: Vec<&[u8]> = vec![b"ab", b"abc =", b"acgt", b"abcdefghijklmnopqrstuvwxyz", "é€😀 \n=#-".as_bytes()];
        let mut corpus = vec![];
        for _ in 0..4000 {
            let a = alpha[rnd(alpha.len())];
            corpus.push(a[rnd(a.len())]);
            if rnd(7) == 0 {
                let c = *corpus.last().unwrap();
                corpus.extend(std::iter::repeat(c).take(rnd(40)));
            }
        }
        let t = trained(&corpus, 600);
        let check = |piece: &[u8]| {
            let (mut a, mut b) = (vec![], vec![]);
            t.merge_scan(piece, &mut a);
            t.merge_heap(piece, &mut b);
            assert_eq!(a, b, "piece {:?}", String::from_utf8_lossy(&piece[..piece.len().min(80)]));
        };
        let mut pieces: Vec<Vec<u8>> = vec![];
        for n in [1usize, 2, 3, 63, 64, 65, 200, 1000, 4096] {
            for b in [b'=', b' ', b'a', 0xc3u8] {
                pieces.push(vec![b; n]);
            }
            pieces.push((0..n).map(|i| b"abc"[i % 3]).collect());
            pieces.push((0..n).map(|i| b"acgt"[(i * 7 + i / 3) % 4]).collect());
            pieces.push((0..n).map(|i| b'a' + ((i * 7 + i / 3) % 26) as u8).collect());
            pieces.push(format!("{}x", " ".repeat(n)).into_bytes());
        }
        for _ in 0..3000 {
            let a = alpha[rnd(alpha.len())];
            let cap = if rnd(10) == 0 { 700 } else { 90 };
            let n = 1 + rnd(cap);
            pieces.push((0..n).map(|_| if rnd(5) == 0 { 0u8.wrapping_add(rnd(256) as u8) } else { a[rnd(a.len())] }).collect());
        }
        for p in &pieces {
            check(p);
        }
        // And through `encode`, where the threshold chooses: whole texts equal the scan's ids.
        let text: String = (0..300).map(|i| ["a=", "====", "ab c", " ", "é", "😀", "\n"][(i * 7) % 7]).collect::<String>() + &"=".repeat(500) + &" ".repeat(300) + "x";
        let mut want = vec![];
        let mut last = 0;
        for m in t.pattern.find_iter(&text) {
            let m = m.unwrap();
            if m.start() > last {
                t.piece_by_scan(text[last..m.start()].as_bytes(), &mut want);
            }
            t.piece_by_scan(m.as_str().as_bytes(), &mut want);
            last = m.end();
        }
        if last < text.len() {
            t.piece_by_scan(text[last..].as_bytes(), &mut want);
        }
        assert_eq!(t.encode(&text), want);
    }
}
