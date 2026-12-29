//! Our own safetensors reader: mmap the file, parse the header, build the tensor table.
//!
//! Format (from the safetensors spec): an 8-byte little-endian header length `n`, then `n` bytes of
//! JSON, then the data region. The JSON maps each tensor name to `{dtype, shape, data_offsets}`,
//! where `data_offsets = [begin, end)` is relative to the start of the data region, plus an optional
//! `__metadata__` map of strings. We check everything we can: sizes against shapes, ranges inside the
//! data region, no overlaps, no holes.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde_json::Value;

/// A header larger than this is refused outright (the model's is 148 KB).
const MAX_HEADER: u64 = 100 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Dtype {
    Bool,
    U8,
    I8,
    F8E4M3,
    F8E5M2,
    F8E8M0,
    U16,
    I16,
    F16,
    BF16,
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
}

impl Dtype {
    pub fn parse(s: &str) -> Option<Dtype> {
        Some(match s {
            "BOOL" => Dtype::Bool,
            "U8" => Dtype::U8,
            "I8" => Dtype::I8,
            "F8_E4M3" => Dtype::F8E4M3,
            "F8_E5M2" => Dtype::F8E5M2,
            "F8_E8M0" => Dtype::F8E8M0,
            "U16" => Dtype::U16,
            "I16" => Dtype::I16,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "U32" => Dtype::U32,
            "I32" => Dtype::I32,
            "F32" => Dtype::F32,
            "U64" => Dtype::U64,
            "I64" => Dtype::I64,
            "F64" => Dtype::F64,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Dtype::Bool => "BOOL",
            Dtype::U8 => "U8",
            Dtype::I8 => "I8",
            Dtype::F8E4M3 => "F8_E4M3",
            Dtype::F8E5M2 => "F8_E5M2",
            Dtype::F8E8M0 => "F8_E8M0",
            Dtype::U16 => "U16",
            Dtype::I16 => "I16",
            Dtype::F16 => "F16",
            Dtype::BF16 => "BF16",
            Dtype::U32 => "U32",
            Dtype::I32 => "I32",
            Dtype::F32 => "F32",
            Dtype::U64 => "U64",
            Dtype::I64 => "I64",
            Dtype::F64 => "F64",
        }
    }

    pub fn size(self) -> u64 {
        match self {
            Dtype::Bool | Dtype::U8 | Dtype::I8 | Dtype::F8E4M3 | Dtype::F8E5M2 | Dtype::F8E8M0 => 1,
            Dtype::U16 | Dtype::I16 | Dtype::F16 | Dtype::BF16 => 2,
            Dtype::U32 | Dtype::I32 | Dtype::F32 => 4,
            Dtype::U64 | Dtype::I64 | Dtype::F64 => 8,
        }
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One row of the tensor table. `begin..end` is relative to the data region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub begin: u64,
    pub end: u64,
}

impl TensorInfo {
    pub fn nbytes(&self) -> u64 {
        self.end - self.begin
    }
    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// The parsed header: tensors sorted by `begin`, i.e. in file order.
#[derive(Debug)]
pub struct Header {
    /// The JSON length from the first 8 bytes.
    pub json_len: u64,
    /// Absolute file offset of the data region (8 + json_len).
    pub data_start: u64,
    /// Length of the data region.
    pub data_len: u64,
    pub metadata: Vec<(String, String)>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
}

impl Header {
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    TooShort { len: u64 },
    HeaderTooLarge { json_len: u64 },
    HeaderPastEnd { json_len: u64, file_len: u64 },
    NotUtf8,
    Json(String),
    NotAnObject,
    BadMetadata(String),
    BadEntry { name: String, why: String },
    UnknownDtype { name: String, dtype: String },
    SizeMismatch { name: String, expected: u64, actual: u64 },
    OutOfBounds { name: String, end: u64, data_len: u64 },
    Overlap { first: String, second: String },
    Hole { after: String, at: u64, next_begin: u64 },
    TrailingBytes { covered: u64, data_len: u64 },
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::TooShort { len } => write!(f, "file is {len} bytes, shorter than the 8-byte length field"),
            Error::HeaderTooLarge { json_len } => write!(f, "header length {json_len} exceeds the {MAX_HEADER}-byte limit"),
            Error::HeaderPastEnd { json_len, file_len } => {
                write!(f, "header length {json_len} runs past the end of a {file_len}-byte file")
            }
            Error::NotUtf8 => write!(f, "header is not UTF-8"),
            Error::Json(e) => write!(f, "header is not valid JSON: {e}"),
            Error::NotAnObject => write!(f, "header JSON is not an object"),
            Error::BadMetadata(why) => write!(f, "__metadata__: {why}"),
            Error::BadEntry { name, why } => write!(f, "tensor {name:?}: {why}"),
            Error::UnknownDtype { name, dtype } => write!(f, "tensor {name:?}: unknown dtype {dtype:?}"),
            Error::SizeMismatch { name, expected, actual } => {
                write!(f, "tensor {name:?}: shape × dtype gives {expected} bytes, offsets span {actual}")
            }
            Error::OutOfBounds { name, end, data_len } => {
                write!(f, "tensor {name:?}: ends at {end}, past the {data_len}-byte data region")
            }
            Error::Overlap { first, second } => write!(f, "tensors {first:?} and {second:?} overlap"),
            Error::Hole { after, at, next_begin } => {
                write!(f, "hole in the data region after {after:?}: bytes {at}..{next_begin} belong to no tensor")
            }
            Error::TrailingBytes { covered, data_len } => {
                write!(f, "tensors cover {covered} bytes of a {data_len}-byte data region")
            }
            Error::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

fn bad(name: &str, why: impl Into<String>) -> Error {
    Error::BadEntry { name: name.to_string(), why: why.into() }
}

fn as_u64(v: &Value, name: &str, what: &str) -> Result<u64, Error> {
    v.as_u64().ok_or_else(|| bad(name, format!("{what} is not a non-negative integer: {v}")))
}

/// Parse a header given at least its first `8 + json_len` bytes and the full file length.
pub fn parse_header(bytes: &[u8], file_len: u64) -> Result<Header, Error> {
    if file_len < 8 || bytes.len() < 8 {
        return Err(Error::TooShort { len: file_len.min(bytes.len() as u64) });
    }
    let json_len = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    if json_len > MAX_HEADER {
        return Err(Error::HeaderTooLarge { json_len });
    }
    if 8 + json_len > file_len || 8 + json_len > bytes.len() as u64 {
        return Err(Error::HeaderPastEnd { json_len, file_len });
    }
    let data_start = 8 + json_len;
    let data_len = file_len - data_start;
    let text = std::str::from_utf8(&bytes[8..data_start as usize]).map_err(|_| Error::NotUtf8)?;
    let root: Value = serde_json::from_str(text).map_err(|e| Error::Json(e.to_string()))?;
    let obj = root.as_object().ok_or(Error::NotAnObject)?;

    let mut metadata = Vec::new();
    let mut tensors = Vec::with_capacity(obj.len());
    for (name, entry) in obj {
        if name == "__metadata__" {
            let m = entry.as_object().ok_or_else(|| Error::BadMetadata("not an object".into()))?;
            for (k, v) in m {
                let s = v.as_str().ok_or_else(|| Error::BadMetadata(format!("value of {k:?} is not a string")))?;
                metadata.push((k.clone(), s.to_string()));
            }
            continue;
        }
        let e = entry.as_object().ok_or_else(|| bad(name, "entry is not an object"))?;
        let dt = e.get("dtype").and_then(Value::as_str).ok_or_else(|| bad(name, "missing dtype"))?;
        let dtype = Dtype::parse(dt).ok_or_else(|| Error::UnknownDtype { name: name.clone(), dtype: dt.into() })?;
        let shape = e
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| bad(name, "missing shape"))?
            .iter()
            .map(|d| as_u64(d, name, "a shape dimension"))
            .collect::<Result<Vec<_>, _>>()?;
        let offs = e.get("data_offsets").and_then(Value::as_array).ok_or_else(|| bad(name, "missing data_offsets"))?;
        if offs.len() != 2 {
            return Err(bad(name, "data_offsets must have two entries"));
        }
        let begin = as_u64(&offs[0], name, "data_offsets[0]")?;
        let end = as_u64(&offs[1], name, "data_offsets[1]")?;
        if end < begin {
            return Err(bad(name, format!("data_offsets end {end} before begin {begin}")));
        }
        let expected = shape
            .iter()
            .try_fold(dtype.size(), |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| bad(name, "shape × dtype overflows u64"))?;
        if expected != end - begin {
            return Err(Error::SizeMismatch { name: name.clone(), expected, actual: end - begin });
        }
        if end > data_len {
            return Err(Error::OutOfBounds { name: name.clone(), end, data_len });
        }
        tensors.push(TensorInfo { name: name.clone(), dtype, shape, begin, end });
    }

    // File order; a zero-length tensor sorts before a non-empty one at the same offset.
    tensors.sort_by(|a, b| (a.begin, a.end, &a.name).cmp(&(b.begin, b.end, &b.name)));
    let mut covered = 0u64;
    let mut last: Option<&TensorInfo> = None;
    for t in &tensors {
        if t.begin < covered {
            return Err(Error::Overlap { first: last.unwrap().name.clone(), second: t.name.clone() });
        }
        if t.begin > covered {
            let after = last.map_or("<start>".to_string(), |l| l.name.clone());
            return Err(Error::Hole { after, at: covered, next_begin: t.begin });
        }
        covered = t.end;
        last = Some(t);
    }
    if covered != data_len {
        return Err(Error::TrailingBytes { covered, data_len });
    }
    let index = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
    Ok(Header { json_len, data_start, data_len, metadata, tensors, index })
}

/// A safetensors file, mmapped read-only, with its parsed header.
pub struct SafeTensors {
    pub map: Mmap,
    pub header: Header,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<SafeTensors, Error> {
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
        let file = File::open(path).map_err(io)?;
        // SAFETY: the file is opened read-only and treated as immutable for the map's lifetime;
        // a writer truncating it underneath us would be a bug outside this process.
        let map = unsafe { Mmap::map(&file) }.map_err(io)?;
        let header = parse_header(&map, map.len() as u64)?;
        Ok(SafeTensors { map, header })
    }

    pub fn file_len(&self) -> u64 {
        self.map.len() as u64
    }

    /// The tensor's bytes, as stored.
    pub fn bytes(&self, t: &TensorInfo) -> &[u8] {
        let start = (self.header.data_start + t.begin) as usize;
        &self.map[start..start + t.nbytes() as usize]
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Build a safetensors image from (name, dtype, shape, bytes), packed in the order given,
    /// with the header padded to 8 bytes the way the reference writer does.
    pub(crate) fn build(entries: &[(&str, &str, &[u64], Vec<u8>)], metadata: Option<&str>) -> Vec<u8> {
        let mut json = String::from("{");
        if let Some(m) = metadata {
            json.push_str(&format!("\"__metadata__\":{m},"));
        }
        let mut off = 0usize;
        let mut data = Vec::new();
        for (i, (name, dtype, shape, bytes)) in entries.iter().enumerate() {
            let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            if i > 0 {
                json.push(',');
            }
            json.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{off},{}]}}",
                dims.join(","),
                off + bytes.len()
            ));
            off += bytes.len();
            data.extend_from_slice(bytes);
        }
        json.push('}');
        while json.len() % 8 != 0 {
            json.push(' ');
        }
        let mut out = (json.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(json.as_bytes());
        out.extend_from_slice(&data);
        out
    }

    /// As `build`, with every tensor starting `align` bytes into the file (as the real model's do,
    /// 16): U8 padding tensors `__pad.<i>` fill the gaps (the data region has no holes) and the
    /// header is padded so the data region starts aligned.
    pub(crate) fn build_aligned(entries: &[(&str, &str, &[u64], Vec<u8>)], align: usize) -> Vec<u8> {
        let mut padded: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut off = 0usize;
        for (i, (name, dtype, shape, bytes)) in entries.iter().enumerate() {
            let gap = (align - off % align) % align;
            if gap > 0 {
                padded.push((format!("__pad.{i}"), "U8", vec![gap as u64], vec![0u8; gap]));
                off += gap;
            }
            padded.push((name.to_string(), dtype, shape.to_vec(), bytes.clone()));
            off += bytes.len();
        }
        let refs: Vec<(&str, &str, &[u64], Vec<u8>)> = padded.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.clone())).collect();
        let img = build(&refs, None);
        // Re-pad the header so 8 + its length is a multiple of `align`.
        let json_len = u64::from_le_bytes(img[..8].try_into().unwrap()) as usize;
        let mut json = img[8..8 + json_len].to_vec();
        while (8 + json.len()) % align != 0 {
            json.push(b' ');
        }
        let mut out = (json.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&json);
        out.extend_from_slice(&img[8 + json_len..]);
        out
    }

    /// Same as `build` but with a hand-written header JSON and a data region of `data_len` zeros.
    fn raw(json: &str, data_len: usize) -> Vec<u8> {
        let mut out = (json.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(json.as_bytes());
        out.extend(std::iter::repeat_n(0u8, data_len));
        out
    }

    fn parse(img: &[u8]) -> Result<Header, Error> {
        parse_header(img, img.len() as u64)
    }

    fn tiny() -> Vec<u8> {
        build(
            &[
                ("a.weight", "BF16", &[2, 3], (0u8..12).collect()),
                ("b.codes", "U8", &[4], vec![0xAB; 4]),
                ("c.scale", "F32", &[1], 1.5f32.to_le_bytes().to_vec()),
                ("d.e4m3", "F8_E4M3", &[2, 2], vec![1, 2, 3, 4]),
            ],
            Some("{\"format\":\"pt\"}"),
        )
    }

    #[test]
    fn parses_a_tiny_file() {
        let img = tiny();
        let h = parse(&img).unwrap();
        assert_eq!(h.json_len % 8, 0);
        assert_eq!(h.data_start, 8 + h.json_len);
        assert_eq!(h.data_len, 12 + 4 + 4 + 4);
        assert_eq!(h.metadata, vec![("format".to_string(), "pt".to_string())]);
        let names: Vec<&str> = h.tensors.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["a.weight", "b.codes", "c.scale", "d.e4m3"]);
        let a = h.get("a.weight").unwrap();
        assert_eq!((a.dtype, a.shape.clone(), a.begin, a.end, a.numel()), (Dtype::BF16, vec![2, 3], 0, 12, 6));
        let c = h.get("c.scale").unwrap();
        assert_eq!((c.dtype, c.begin, c.end), (Dtype::F32, 16, 20));
        assert_eq!(h.get("d.e4m3").unwrap().dtype, Dtype::F8E4M3);
        assert!(h.get("missing").is_none());
    }

    #[test]
    fn table_is_in_file_order_not_json_order() {
        // JSON lists z first but its bytes come second.
        let json = r#"{"z":{"dtype":"U8","shape":[2],"data_offsets":[2,4]},"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#;
        let h = parse(&raw(json, 4)).unwrap();
        assert_eq!(h.tensors[0].name, "a");
        assert_eq!(h.tensors[1].name, "z");
    }

    #[test]
    fn scalars_and_empty_tensors() {
        let json = r#"{"s":{"dtype":"F32","shape":[],"data_offsets":[0,4]},"e":{"dtype":"BF16","shape":[0,7],"data_offsets":[4,4]}}"#;
        let h = parse(&raw(json, 4)).unwrap();
        assert_eq!(h.get("s").unwrap().numel(), 1);
        assert_eq!(h.get("e").unwrap().nbytes(), 0);
    }

    #[test]
    fn opens_and_maps_a_real_file() {
        let path = std::env::temp_dir().join(format!("inkpot-test-{}.safetensors", std::process::id()));
        std::fs::write(&path, tiny()).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        let t = st.header.get("c.scale").unwrap().clone();
        assert_eq!(f32::from_le_bytes(st.bytes(&t).try_into().unwrap()), 1.5);
        assert_eq!(st.bytes(st.header.get("b.codes").unwrap()), &[0xAB; 4]);
        assert_eq!(st.file_len(), 8 + st.header.json_len + st.header.data_len);
        drop(st);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn rejects_short_and_oversized_headers() {
        assert_eq!(parse(&[1, 2, 3]).unwrap_err(), Error::TooShort { len: 3 });
        let mut img = tiny();
        let len = img.len() as u64;
        img[..8].copy_from_slice(&len.to_le_bytes());
        assert!(matches!(parse(&img).unwrap_err(), Error::HeaderPastEnd { .. }));
        img[..8].copy_from_slice(&(MAX_HEADER + 1).to_le_bytes());
        assert!(matches!(parse(&img).unwrap_err(), Error::HeaderTooLarge { .. }));
    }

    #[test]
    fn rejects_bad_json() {
        assert!(matches!(parse(&raw("{\"a\":", 0)).unwrap_err(), Error::Json(_)));
        assert_eq!(parse(&raw("[1,2]", 0)).unwrap_err(), Error::NotAnObject);
        let mut img = raw("{\"a\":1}", 0);
        img[9] = 0xFF; // break UTF-8 inside the JSON
        assert_eq!(parse(&img).unwrap_err(), Error::NotUtf8);
    }

    #[test]
    fn rejects_bad_entries() {
        let cases = [
            (r#"{"a":{"shape":[1],"data_offsets":[0,1]}}"#, "missing dtype"),
            (r#"{"a":{"dtype":"U8","data_offsets":[0,1]}}"#, "missing shape"),
            (r#"{"a":{"dtype":"U8","shape":[1]}}"#, "missing data_offsets"),
            (r#"{"a":{"dtype":"U8","shape":[-1],"data_offsets":[0,1]}}"#, "shape dimension"),
            (r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0]}}"#, "two entries"),
            (r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[1,0]}}"#, "before begin"),
            (r#"{"a":3}"#, "not an object"),
        ];
        for (json, why) in cases {
            match parse(&raw(json, 1)).unwrap_err() {
                Error::BadEntry { why: w, .. } => assert!(w.contains(why), "{json}: {w}"),
                e => panic!("{json}: {e}"),
            }
        }
        let e = parse(&raw(r#"{"a":{"dtype":"F4","shape":[1],"data_offsets":[0,1]}}"#, 1)).unwrap_err();
        assert!(matches!(e, Error::UnknownDtype { .. }));
        let e = parse(&raw(r#"{"__metadata__":{"k":1}}"#, 0)).unwrap_err();
        assert!(matches!(e, Error::BadMetadata(_)));
    }

    #[test]
    fn rejects_size_mismatch_and_out_of_bounds() {
        let e = parse(&raw(r#"{"a":{"dtype":"BF16","shape":[3],"data_offsets":[0,4]}}"#, 4)).unwrap_err();
        assert_eq!(e, Error::SizeMismatch { name: "a".into(), expected: 6, actual: 4 });
        let e = parse(&raw(r#"{"a":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}"#, 4)).unwrap_err();
        assert_eq!(e, Error::OutOfBounds { name: "a".into(), end: 8, data_len: 4 });
        let e = parse(&raw(r#"{"a":{"dtype":"U8","shape":[4294967296,4294967296,2],"data_offsets":[0,1]}}"#, 1));
        assert!(matches!(e.unwrap_err(), Error::BadEntry { .. }));
    }

    #[test]
    fn rejects_overlaps_holes_and_trailing_bytes() {
        let overlap = r#"{"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"b":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}"#;
        assert!(matches!(parse(&raw(overlap, 4)).unwrap_err(), Error::Overlap { .. }));
        let hole = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}"#;
        assert_eq!(parse(&raw(hole, 4)).unwrap_err(), Error::Hole { after: "a".into(), at: 1, next_begin: 2 });
        let late = r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}"#;
        assert!(matches!(parse(&raw(late, 4)).unwrap_err(), Error::Hole { .. }));
        let trailing = r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#;
        assert_eq!(parse(&raw(trailing, 4)).unwrap_err(), Error::TrailingBytes { covered: 2, data_len: 4 });
    }
}
