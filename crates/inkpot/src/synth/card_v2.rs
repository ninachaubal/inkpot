//! Pure-Rust SillyTavern Character Card V2 (`.json` and `.png` `tEXt` `chara`) reader & writer,
//! RFC 4648 base64 codec, IEEE 802.3 CRC-32, and `V2Extra` metadata preservation.
//!
//! Zero external Cargo dependencies.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const PNG_SIGNATURE: [u8; 8] = *b"\x89PNG\r\n\x1a\n";

/// Extra SillyTavern Character Card V2 fields preserved across import, editing, `spec.json`,
/// and `v2-json` export (with `#[serde(default)]` for full backward compatibility).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct V2Extra {
    pub personality: String,
    pub scenario: String,
    pub creator_notes: String,
    pub post_history_instructions: String,
    pub alternate_greetings: Vec<String>,
    pub creator: String,
    pub character_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub character_book: Option<Value>,
}

impl V2Extra {
    pub fn from_card_obj(obj: &serde_json::Map<String, Value>) -> Self {
        let get_str = |k: &str| -> String {
            obj.get(k)
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("")
                .to_string()
        };
        let alternate_greetings = obj
            .get("alternate_greetings")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let character_book = obj
            .get("character_book")
            .filter(|v| !v.is_null())
            .cloned();
        Self {
            personality: get_str("personality"),
            scenario: get_str("scenario"),
            creator_notes: get_str("creator_notes"),
            post_history_instructions: get_str("post_history_instructions"),
            alternate_greetings,
            creator: get_str("creator"),
            character_version: get_str("character_version"),
            character_book,
        }
    }

    pub fn from_json(v: Option<&Value>) -> Self {
        v.and_then(|val| serde_json::from_value::<V2Extra>(val.clone()).ok())
            .unwrap_or_default()
    }

    pub fn to_json_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or_else(|_| json!({}))
    }

    /// Number of lorebook entries inside `character_book.entries` (supports both array and map forms).
    pub fn lorebook_entry_count(&self) -> usize {
        let Some(book) = &self.character_book else {
            return 0;
        };
        match book.get("entries") {
            Some(Value::Array(a)) => a.len(),
            Some(Value::Object(m)) => m.len(),
            _ => 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.personality.is_empty()
            && self.scenario.is_empty()
            && self.creator_notes.is_empty()
            && self.post_history_instructions.is_empty()
            && self.alternate_greetings.is_empty()
            && self.creator.is_empty()
            && self.character_version.is_empty()
            && self.character_book.is_none()
    }
}

/// Exact IEEE 802.3 / PNG CRC-32 (`0xedb8_8320` reflected polynomial).
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

const B64_ENC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard RFC 4648 base64 encoder with `=` padding.
pub fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 6) & 63) as usize] as char);
        out.push(B64_ENC[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

/// Standard RFC 4648 base64 decoder (ignores ASCII whitespace and tolerates missing trailing `=`).
pub fn base64_decode(input: &[u8]) -> Result<Vec<u8>, String> {
    let mut cleaned = Vec::with_capacity(input.len());
    for &b in input {
        if !b.is_ascii_whitespace() {
            cleaned.push(b);
        }
    }
    // Strip trailing '=' padding so we handle padded and unpadded uniformly.
    while cleaned.last() == Some(&b'=') {
        cleaned.pop();
    }
    let mut out = Vec::with_capacity((cleaned.len() * 3) / 4);
    let mut idx = 0usize;
    while idx + 4 <= cleaned.len() {
        let a = b64_val(cleaned[idx]).ok_or("invalid base64 byte")? as u32;
        let b = b64_val(cleaned[idx + 1]).ok_or("invalid base64 byte")? as u32;
        let c = b64_val(cleaned[idx + 2]).ok_or("invalid base64 byte")? as u32;
        let d = b64_val(cleaned[idx + 3]).ok_or("invalid base64 byte")? as u32;
        let n = (a << 18) | (b << 12) | (c << 6) | d;
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
        out.push((n & 0xff) as u8);
        idx += 4;
    }
    match cleaned.len() - idx {
        0 => {}
        1 => return Err("truncated base64 tail (1 character)".into()),
        2 => {
            let a = b64_val(cleaned[idx]).ok_or("invalid base64 byte")? as u32;
            let b = b64_val(cleaned[idx + 1]).ok_or("invalid base64 byte")? as u32;
            let n = (a << 18) | (b << 12);
            out.push(((n >> 16) & 0xff) as u8);
        }
        3 => {
            let a = b64_val(cleaned[idx]).ok_or("invalid base64 byte")? as u32;
            let b = b64_val(cleaned[idx + 1]).ok_or("invalid base64 byte")? as u32;
            let c = b64_val(cleaned[idx + 2]).ok_or("invalid base64 byte")? as u32;
            let n = (a << 18) | (b << 12) | (c << 6);
            out.push(((n >> 16) & 0xff) as u8);
            out.push(((n >> 8) & 0xff) as u8);
        }
        _ => unreachable!(),
    }
    Ok(out)
}

/// Read the UTF-8 JSON payload from a PNG's `tEXt` chunk with keyword `chara` (per `chara_card_v2`).
pub fn read_png_chara_json(png: &[u8]) -> Result<String, String> {
    if png.len() < 8 || png[..8] != PNG_SIGNATURE {
        return Err("not a valid PNG file (missing signature)".into());
    }
    let mut off = 8usize;
    let mut found_ccv3: Option<String> = None;
    while off + 12 <= png.len() {
        let len = u32::from_be_bytes([png[off], png[off + 1], png[off + 2], png[off + 3]]) as usize;
        let kind = &png[off + 4..off + 8];
        let data_start = off + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or("PNG chunk length overflow")?;
        let crc_end = data_end.checked_add(4).ok_or("PNG chunk CRC overflow")?;
        if crc_end > png.len() {
            return Err("truncated PNG chunk".into());
        }
        let chunk_data = &png[data_start..data_end];
        let stored_crc = u32::from_be_bytes([
            png[data_end],
            png[data_end + 1],
            png[data_end + 2],
            png[data_end + 3],
        ]);
        if kind == b"tEXt" {
            let computed = crc32(&png[off + 4..data_end]);
            if computed != stored_crc {
                return Err(format!(
                    "PNG tEXt chunk CRC mismatch (stored 0x{stored_crc:08x}, computed 0x{computed:08x})"
                ));
            }
            if let Some(nul) = chunk_data.iter().position(|&b| b == 0) {
                let kw = &chunk_data[..nul];
                let val = &chunk_data[nul + 1..];
                if kw.eq_ignore_ascii_case(b"chara") {
                    let decoded = base64_decode(val)
                        .map_err(|e| format!("PNG chara base64 decode: {e}"))?;
                    return String::from_utf8(decoded)
                        .map_err(|e| format!("PNG chara UTF-8 decode: {e}"));
                } else if kw.eq_ignore_ascii_case(b"ccv3") && found_ccv3.is_none() {
                    if let Ok(decoded) = base64_decode(val) {
                        if let Ok(s) = String::from_utf8(decoded) {
                            found_ccv3 = Some(s);
                        }
                    }
                }
            }
        }
        off = crc_end;
        if kind == b"IEND" {
            break;
        }
    }
    if let Some(s) = found_ccv3 {
        return Ok(s);
    }
    Err("PNG does not contain a `tEXt` `chara` chunk".into())
}

fn push_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Write/replace a `tEXt` `chara` chunk (base64 UTF-8 JSON with exact CRC-32) into a PNG byte buffer.
pub fn write_png_chara_json(png: &[u8], json_text: &str) -> Result<Vec<u8>, String> {
    if png.len() < 8 || png[..8] != PNG_SIGNATURE {
        return Err("not a valid PNG file (missing signature)".into());
    }
    let b64 = base64_encode(json_text.as_bytes());
    let mut text_payload = Vec::with_capacity(6 + b64.len());
    text_payload.extend_from_slice(b"chara\0");
    text_payload.extend_from_slice(b64.as_bytes());

    let mut out = Vec::with_capacity(png.len() + text_payload.len() + 16);
    out.extend_from_slice(&PNG_SIGNATURE);

    let mut off = 8usize;
    let mut inserted = false;
    while off + 12 <= png.len() {
        let len = u32::from_be_bytes([png[off], png[off + 1], png[off + 2], png[off + 3]]) as usize;
        let kind = &png[off + 4..off + 8];
        let data_start = off + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or("PNG chunk length overflow")?;
        let crc_end = data_end.checked_add(4).ok_or("PNG chunk CRC overflow")?;
        if crc_end > png.len() {
            return Err("truncated PNG chunk".into());
        }
        let chunk_data = &png[data_start..data_end];

        // Drop any pre-existing `chara` tEXt chunk so we don't duplicate.
        let is_old_chara = kind == b"tEXt"
            && chunk_data
                .iter()
                .position(|&b| b == 0)
                .is_some_and(|nul| chunk_data[..nul].eq_ignore_ascii_case(b"chara"));
        if is_old_chara {
            off = crc_end;
            continue;
        }

        if kind == b"IEND" && !inserted {
            push_png_chunk(&mut out, b"tEXt", &text_payload);
            inserted = true;
        }
        out.extend_from_slice(&png[off..crc_end]);
        off = crc_end;
        if kind == b"IEND" {
            break;
        }
    }
    if !inserted {
        push_png_chunk(&mut out, b"tEXt", &text_payload);
        push_png_chunk(&mut out, b"IEND", &[]);
    }
    Ok(out)
}

/// Load Character Card V2 JSON from either a `.json` file or a `.png` file with a `tEXt` `chara` chunk.
pub fn load_v2_card_json_from_path(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let looks_png = bytes.len() >= 8 && bytes[..8] == PNG_SIGNATURE;
    let is_png_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png"));
    if looks_png || is_png_ext {
        read_png_chara_json(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    } else {
        String::from_utf8(bytes).map_err(|e| format!("{}: invalid UTF-8 JSON: {e}", path.display()))
    }
}

/// Build a tiny valid 1×1 RGB PNG (handy for tests and standalone card PNG generation).
pub fn minimal_png_1x1() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&PNG_SIGNATURE);
    // IHDR: 1x1, 8-bit RGB
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&1u32.to_be_bytes());
    ihdr.extend_from_slice(&1u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    // IDAT: zlib stored block for 4 bytes `[0, 14, 17, 22]` (filter 0 + Deep Midnight Slate pixel)
    let raw = [0u8, 14, 17, 22];
    let mut z = vec![0x78u8, 0x01, 0x01, 0x04, 0x00, 0xfb, 0xff];
    z.extend_from_slice(&raw);
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    push_png_chunk(&mut out, b"IDAT", &z);
    push_png_chunk(&mut out, b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_ieee_standard_check_vector() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0x0000_0000);
    }

    #[test]
    fn base64_rfc4648_roundtrip_all_remainders() {
        for (raw, expected) in [
            (&b""[..], ""),
            (&b"f"[..], "Zg=="),
            (&b"fo"[..], "Zm8="),
            (&b"foo"[..], "Zm9v"),
            (&b"foob"[..], "Zm9vYg=="),
            (&b"fooba"[..], "Zm9vYmE="),
            (&b"foobar"[..], "Zm9vYmFy"),
        ] {
            let enc = base64_encode(raw);
            assert_eq!(enc, expected);
            assert_eq!(base64_decode(enc.as_bytes()).unwrap(), raw);
        }
        // Tolerates whitespace and missing padding
        assert_eq!(base64_decode(b"Zm9v\nYmE").unwrap(), b"fooba");
    }

    #[test]
    fn png_chara_text_chunk_roundtrip_replace_and_crc_validation() {
        let base_png = minimal_png_1x1();
        assert!(read_png_chara_json(&base_png).is_err());

        let card_json = r#"{"spec":"chara_card_v2","spec_version":"2.0","data":{"name":"Maestro Lorenzo — 1492","description":"Apothecary"}}"#;
        let with_card = write_png_chara_json(&base_png, card_json).unwrap();
        let extracted = read_png_chara_json(&with_card).unwrap();
        assert_eq!(extracted, card_json);

        // Replacing existing `chara` chunk updates cleanly without duplicating
        let card_json2 = r#"{"spec":"chara_card_v2","data":{"name":"Updated Name"}}"#;
        let replaced = write_png_chara_json(&with_card, card_json2).unwrap();
        assert_eq!(read_png_chara_json(&replaced).unwrap(), card_json2);

        // Corrupting a byte inside the tEXt chunk fails CRC verification
        let mut corrupted = with_card.clone();
        let pos = corrupted.windows(5).position(|w| w == b"chara").unwrap();
        corrupted[pos + 8] ^= 0x01;
        let err = read_png_chara_json(&corrupted).unwrap_err();
        assert!(err.contains("CRC mismatch"), "unexpected err: {err}");
    }
}
