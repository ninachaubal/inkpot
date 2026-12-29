//! M3: the lossless pack. `inkpot pack <model>` writes `<model stem>.inkpack` beside the model,
//! holding EVERY BF16 tensor of the text model, so a run with `--pack` never reads the model file's
//! BF16 region: the large matrices coded with drinkme's BF16 codec (`codec`, sip: tier widths 3, 8;
//! 1,024-weight blocks) and the small vectors copied raw. Its claim is exactness and nothing else:
//! every coded tensor is decoded as it is written and compared with the original bytes, and the
//! sha256 of each original tensor is recorded; `inkpot pack --verify` repeats the decode against the
//! model. The kernels that read it are `shaders/pack.metal`.
//!
//! The file:
//! ```text
//! [0, 8)       "INKPACK1"
//! [8, 16)      u64 LE: the header's offset          [16, 24) u64 LE: its length
//! [16384, …)   the data region: one region per tensor at a 256-byte aligned offset (`offset` in
//!              the header counts from 16384), wrapped by Metal as one no-copy buffer
//! [header, …)  the JSON header (after the data, so the regions stream out as they are made)
//! ```
//! A coded tensor's region, in u32 words: [0, 2) the tier-0 palette (sip's 7 exponents, then 0),
//! [2] the word where the streams start, [3] blocks per row, [4, 4 + blocks + 1) the directory
//! (word offsets into the streams), the streams from the start word, then `PAD_WORDS` zero words so
//! that a kernel's reads past a block (at most `block_word_bounds(1024).1` words) stay inside. A raw
//! tensor's region is its bytes as stored.

pub mod codec;
pub mod sha256;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use memmap2::Mmap;
use serde_json::{Value, json};

use crate::safetensors::{Dtype, SafeTensors, TensorInfo};
use codec::{Coded, Layout};

pub const MAGIC: &[u8; 8] = b"INKPACK1";
pub const VERSION: u64 = 1;
/// The VM page size on arm64 macOS (16 KiB); the data region starts on one and is a whole number of them.
pub const PAGE: usize = 16384;
/// Where the data region starts.
pub const DATA_START: usize = PAGE;
/// Region alignment inside the data region.
pub const ALIGN: usize = 256;
/// Zero words after a coded tensor's streams (≥ sip's widest block, 608 words).
pub const PAD_WORDS: usize = 640;
/// Words before a coded tensor's directory.
pub const HEAD_WORDS: usize = 4;

/// A tensor of the text model in BF16 (not the vision tower).
pub fn is_text_bf16(t: &TensorInfo) -> bool {
    t.dtype == Dtype::BF16 && !t.name.starts_with("model.visual.")
}

/// How a BF16 tensor is stored: coded in segments of `seg` columns, or raw (and why).
pub fn plan_for(t: &TensorInfo) -> Result<usize, &'static str> {
    let n = t.name.as_str();
    if t.shape.len() != 2 {
        return Err("not a matrix");
    }
    let cols = t.shape[1] as usize;
    let matrix = n.ends_with(".embed.weight")
        || n.ends_with(".unembed.weight")
        || [".attn.wq_du.weight", ".attn.wk_dv.weight", ".attn.wv_dv.weight", ".attn.wr_du.weight", ".attn.gate_attn.weight", ".attn.attn_sink_proj.weight", ".attn.wo_ud.weight"]
            .iter()
            .any(|s| n.ends_with(s))
        || (n.contains(".attn.") && n.ends_with("_sconv.weight_proj"))
        || n.ends_with(".mlp.gate.weight")
        || (n.contains(".controllers.") && (n.ends_with(".down_weight") || n.ends_with(".forget_weight") || n.ends_with(".gain_weight")));
    if !matrix {
        return Err("no packed kernel reads it (a small vector or table)");
    }
    // The controllers' down projection is read a quarter of a row per simdgroup (`ctl_down`).
    let seg = if n.ends_with(".down_weight") { cols / 4 } else { cols };
    if cols % 8 != 0 || seg % 8 != 0 || seg * (cols / seg.max(1)) != cols {
        return Err("columns not in whole 8-weight chunks");
    }
    let tail = seg % codec::BLOCK;
    if tail > 256 {
        return Err("a segment's last block longer than 256 weights (the kernels' short-block path)");
    }
    Ok(seg)
}

/// The tensor group a report counts it in.
pub fn group_of(name: &str) -> &'static str {
    if name.ends_with(".unembed.weight") {
        "head"
    } else if name.ends_with(".embed.weight") {
        "embedding"
    } else if name.contains(".controllers.") {
        "controllers"
    } else if name.contains(".mlp.gate.") {
        "router"
    } else if name.contains(".attn.") && name.ends_with(".weight") && !name.contains("_sconv.weight") || name.ends_with("weight_proj") {
        "attention"
    } else {
        "small vectors and tables"
    }
}

fn bf16_bits(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn align(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

/// The model's identity as the pack records it: its size and the sha256 of its header (length field
/// and JSON: every name, dtype, shape and byte range).
pub fn model_identity(st: &SafeTensors) -> Value {
    let hl = 8 + st.header.json_len as usize;
    json!({"bytes": st.file_len(), "header_sha256": sha256::digest(&st.map[..hl])})
}

/// A coded tensor's region (words) from its `Coded`.
pub fn region_words(c: &Coded) -> Vec<u32> {
    let nb = c.offsets.len();
    let start = align(HEAD_WORDS + nb, 4);
    let mut w = vec![0u32; start + c.data.len() + PAD_WORDS];
    let mut pal = [0u8; 8];
    for (i, &e) in c.palette.iter().take(8).enumerate() {
        pal[i] = e;
    }
    w[0] = u32::from_le_bytes([pal[0], pal[1], pal[2], pal[3]]);
    w[1] = u32::from_le_bytes([pal[4], pal[5], pal[6], pal[7]]);
    w[2] = start as u32;
    w[3] = c.layout.blocks_per_row() as u32;
    w[HEAD_WORDS..HEAD_WORDS + nb].copy_from_slice(&c.offsets);
    w[start..start + c.data.len()].copy_from_slice(&c.data);
    w
}

// ---------------------------------------------------------------------------------------------
// Reading a pack.

/// One tensor's entry in the pack.
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub shape: Vec<u64>,
    pub coded: bool,
    /// Byte offset of the region in the data region, and its length.
    pub offset: usize,
    pub bytes: usize,
    /// Coded: rows, columns, segment, blocks per row, the streams' first word and length (words).
    pub layout: Option<Layout>,
    pub data_word: usize,
    pub data_words: usize,
    pub palette: Vec<u8>,
    /// The payload (palette, directory, streams) in bytes, drinkme's `nbytes`.
    pub payload: usize,
    pub sha256: String,
    pub why_raw: Option<String>,
}

pub struct Pack {
    pub path: PathBuf,
    pub map: Mmap,
    pub header: Value,
    pub widths: Vec<u8>,
    pub entries: Vec<Entry>,
    index: BTreeMap<String, usize>,
    /// The data region: [DATA_START, DATA_START + data_len) of the file, page-rounded.
    pub data_len: usize,
}

impl Pack {
    pub fn open(path: &Path) -> Result<Pack, String> {
        let io = |e: std::io::Error| format!("{}: {e}", path.display());
        let file = File::open(path).map_err(io)?;
        // SAFETY: read-only; the pack is not rewritten while in use (the builder writes a new file
        // and renames it into place).
        let map = unsafe { Mmap::map(&file) }.map_err(io)?;
        if map.len() < DATA_START || &map[..8] != MAGIC {
            return Err(format!("{}: not an inkpot pack", path.display()));
        }
        let u = |o: usize| u64::from_le_bytes(map[o..o + 8].try_into().unwrap()) as usize;
        let (ho, hl) = (u(8), u(16));
        if ho < DATA_START || ho.checked_add(hl).is_none_or(|e| e > map.len()) {
            return Err(format!("{}: header outside the file", path.display()));
        }
        let header: Value = serde_json::from_slice(&map[ho..ho + hl]).map_err(|e| format!("{}: header: {e}", path.display()))?;
        if header["format"] != "inkpot-pack" || header["version"].as_u64() != Some(VERSION) {
            return Err(format!("{}: pack format {} version {} (this inkpot reads inkpot-pack {VERSION})", path.display(), header["format"], header["version"]));
        }
        let widths: Vec<u8> = header["codec"]["widths"].as_array().ok_or("pack header: no codec widths")?.iter().map(|w| w.as_u64().unwrap_or(0) as u8).collect();
        codec::check_widths(&widths)?;
        let data_len = header["data_bytes"].as_u64().ok_or("pack header: no data_bytes")? as usize;
        if DATA_START + data_len > ho {
            return Err(format!("{}: the data region runs into the header", path.display()));
        }
        let mut entries = Vec::new();
        let mut index = BTreeMap::new();
        for t in header["tensors"].as_array().ok_or("pack header: no tensors")? {
            let s = |k: &str| t[k].as_str().map(str::to_string).ok_or(format!("pack tensor entry without {k}: {t}"));
            let n = |k: &str| t[k].as_u64().map(|x| x as usize).ok_or(format!("pack tensor entry without {k}: {t}"));
            let name = s("name")?;
            let coded = s("codec")? == "radix";
            let shape: Vec<u64> = t["shape"].as_array().ok_or("shape")?.iter().map(|x| x.as_u64().unwrap_or(0)).collect();
            let (offset, bytes) = (n("offset")?, n("bytes")?);
            if offset % ALIGN != 0 || offset + bytes > data_len {
                return Err(format!("{name}: region {offset}+{bytes} outside the data region ({data_len})"));
            }
            let (layout, data_word, data_words, palette, payload) = if coded {
                let l = Layout::new(n("rows")?, n("cols")?, n("seg")?)?;
                let pal: Vec<u8> = t["palette"].as_array().ok_or("palette")?.iter().map(|x| x.as_u64().unwrap_or(0) as u8).collect();
                (Some(l), n("data_word")?, n("data_words")?, pal, n("payload")?)
            } else {
                (None, 0, 0, Vec::new(), bytes)
            };
            index.insert(name.clone(), entries.len());
            entries.push(Entry { name, shape, coded, offset, bytes, layout, data_word, data_words, palette, payload, sha256: s("sha256")?, why_raw: t["why_raw"].as_str().map(str::to_string) });
        }
        let p = Pack { path: path.to_path_buf(), map, header, widths, entries, index, data_len };
        for e in p.entries.iter().filter(|e| e.coded) {
            p.check_region(e)?;
        }
        Ok(p)
    }

    pub fn get(&self, name: &str) -> Option<&Entry> {
        self.index.get(name).map(|&i| &self.entries[i])
    }

    /// The region's bytes.
    pub fn region(&self, e: &Entry) -> &[u8] {
        &self.map[DATA_START + e.offset..DATA_START + e.offset + e.bytes]
    }

    fn words(&self, e: &Entry) -> &[u32] {
        let b = self.region(e);
        // SAFETY: the region is 256-byte aligned in a page-aligned mapping, u32 has no invalid
        // patterns, and the length is a whole number of words for a coded region (checked).
        unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<u32>(), b.len() / 4) }
    }

    /// A coded region's header words and directory against its entry, and the directory's bounds
    /// (`codec::validate`), before any kernel reads it.
    fn check_region(&self, e: &Entry) -> Result<(), String> {
        let l = e.layout.unwrap();
        let w = self.words(e);
        let nb = l.blocks();
        if e.bytes % 4 != 0 || w.len() < HEAD_WORDS + nb + 1 || w[2] as usize != e.data_word || w[3] as usize != l.blocks_per_row() {
            return Err(format!("{}: the region's head words disagree with the header", e.name));
        }
        if e.data_word + e.data_words + PAD_WORDS > w.len() {
            return Err(format!("{}: streams and pad overrun the region", e.name));
        }
        // The directory in place: no copy of the streams (they are the GPU's to read).
        codec::validate_parts(l, &self.widths, &e.palette, &w[HEAD_WORDS..HEAD_WORDS + nb + 1], e.data_words).map_err(|x| format!("{}: {x}", e.name))
    }

    /// The coded tensor as `codec::Coded` (copies the directory and streams).
    pub fn coded_view(&self, e: &Entry) -> Coded {
        let l = e.layout.unwrap();
        let w = self.words(e);
        let nb = l.blocks();
        Coded {
            layout: l,
            widths: self.widths.clone(),
            palette: e.palette.clone(),
            offsets: w[HEAD_WORDS..HEAD_WORDS + nb + 1].to_vec(),
            data: w[e.data_word..e.data_word + e.data_words].to_vec(),
            terminal: 0,
        }
    }

    /// The tensor's BF16 bytes, decoded (coded) or as stored (raw).
    pub fn decoded_bytes(&self, e: &Entry) -> Result<Vec<u8>, String> {
        if !e.coded {
            return Ok(self.region(e).to_vec());
        }
        let bits = codec::decode(&self.coded_view(e))?;
        Ok(bits.iter().flat_map(|x| x.to_le_bytes()).collect())
    }

    /// The model this pack was made from must be `st`: same size, same header bytes, and every BF16
    /// text tensor of it in the pack with its shape.
    pub fn check_model(&self, st: &SafeTensors) -> Result<(), String> {
        let id = model_identity(st);
        if self.header["model"]["bytes"] != id["bytes"] || self.header["model"]["header_sha256"] != id["header_sha256"] {
            return Err(format!("{} was made from another model file (size {}, header sha256 {}); this one is {} / {}", self.path.display(), self.header["model"]["bytes"], self.header["model"]["header_sha256"], id["bytes"], id["header_sha256"]));
        }
        for t in st.header.tensors.iter().filter(|t| is_text_bf16(t)) {
            let e = self.get(&t.name).ok_or(format!("{}: {} is not in the pack", self.path.display(), t.name))?;
            if e.shape != t.shape {
                return Err(format!("{}: {} has shape {:?} in the pack, {:?} in the model", self.path.display(), t.name, e.shape, t.shape));
            }
        }
        Ok(())
    }

    /// Bytes of the coded tensors' payloads, and of everything in the data region.
    pub fn coded_payload(&self) -> usize {
        self.entries.iter().filter(|e| e.coded).map(|e| e.payload).sum()
    }
}

/// The pages of the model file that hold only BF16 text bytes: [first, end) absolute offsets, the
/// first BF16 tensor's start rounded up to a page and the last one's end rounded down (on the real
/// file the BF16 text tensors are one contiguous block between the F32 vectors and the vision tower).
pub fn bf16_region(st: &SafeTensors) -> Option<(usize, usize)> {
    let ds = st.header.data_start as usize;
    let t: Vec<&TensorInfo> = st.header.tensors.iter().filter(|t| is_text_bf16(t)).collect();
    let b = t.iter().map(|t| ds + t.begin as usize).min()?;
    let e = t.iter().map(|t| ds + t.end as usize).max()?;
    let (b, e) = (b.div_ceil(PAGE) * PAGE, e / PAGE * PAGE);
    (e > b).then_some((b, e))
}

/// Ask the kernel to drop its cached copies of [ptr, ptr + len) of a shared, read-only file mapping
/// (`msync(MS_INVALIDATE)`, what vmtouch's evict does on macOS): clean pages that no one has wired
/// leave memory, so a later residency of 0 means the run did not read them.
pub fn evict(ptr: *const u8, len: usize) -> Result<(), String> {
    // SAFETY: `ptr` is page-aligned inside a live mapping of at least `len` bytes; MS_INVALIDATE
    // changes no byte of a read-only file mapping.
    let rc = unsafe { libc::msync(ptr as *mut libc::c_void, len, libc::MS_INVALIDATE) };
    if rc != 0 {
        return Err(format!("msync(MS_INVALIDATE): {}", std::io::Error::last_os_error()));
    }
    Ok(())
}

/// The small BF16 vectors the reference copies at load, from the pack instead of the model file
/// (so a `--pack` run touches no page of the model's BF16 region).
impl crate::reference::weights::Bf16Source for Pack {
    fn bf16_bytes(&self, name: &str) -> Option<&[u8]> {
        self.get(name).filter(|e| !e.coded).map(|e| self.region(e))
    }
}

// ---------------------------------------------------------------------------------------------
// Building and verifying.

pub struct Args {
    pub model: PathBuf,
    pub out: Option<PathBuf>,
    pub profile: String,
    pub verify: Option<PathBuf>,
    pub measure: bool,
    pub json: Option<PathBuf>,
    pub only: Option<String>,
}

pub fn default_path(model: &Path) -> PathBuf {
    let stem = model.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "model".into());
    model.with_file_name(format!("{stem}.inkpack"))
}

#[derive(Default, Clone)]
struct GroupStat {
    tensors: usize,
    coded: usize,
    weights: u64,
    raw_bytes: u64,
    payload: u64,
}

fn group_table(stats: &BTreeMap<&'static str, GroupStat>) -> (String, Value) {
    let mut o = String::from("| group | tensors (coded) | weights | BF16 bytes | stored bytes | bits per weight |\n|---|---:|---:|---:|---:|---:|\n");
    let mut j = serde_json::Map::new();
    let mut tot = GroupStat::default();
    for (g, s) in stats {
        let bpw = 8.0 * s.payload as f64 / s.weights.max(1) as f64;
        o += &format!("| {g} | {} ({}) | {} | {} | {} | {:.3} |\n", s.tensors, s.coded, crate::inkling::commas(s.weights as u128), crate::inkling::commas(s.raw_bytes as u128), crate::inkling::commas(s.payload as u128), bpw);
        j.insert(g.to_string(), json!({"tensors": s.tensors, "coded": s.coded, "weights": s.weights, "bf16_bytes": s.raw_bytes, "stored_bytes": s.payload, "bpw": bpw}));
        tot.tensors += s.tensors;
        tot.coded += s.coded;
        tot.weights += s.weights;
        tot.raw_bytes += s.raw_bytes;
        tot.payload += s.payload;
    }
    let bpw = 8.0 * tot.payload as f64 / tot.weights.max(1) as f64;
    o += &format!("| **all** | {} ({}) | {} | {} | {} | **{:.3}** |\n", tot.tensors, tot.coded, crate::inkling::commas(tot.weights as u128), crate::inkling::commas(tot.raw_bytes as u128), crate::inkling::commas(tot.payload as u128), bpw);
    j.insert("all".into(), json!({"tensors": tot.tensors, "coded": tot.coded, "weights": tot.weights, "bf16_bytes": tot.raw_bytes, "stored_bytes": tot.payload, "bpw": bpw}));
    (o, Value::Object(j))
}

pub fn run(a: &Args) -> Result<bool, String> {
    if let Some(p) = &a.verify {
        return verify(p, &a.model, a.json.as_deref());
    }
    let st = SafeTensors::open(&a.model).map_err(|e| e.to_string())?;
    if a.measure {
        return measure(&st, a);
    }
    let widths = codec::profile(&a.profile).ok_or(format!("--profile takes sip or gulp, not {:?}", a.profile))?;
    if widths != codec::SIP {
        return Err("the packed kernels decode sip only; gulp is measured with --measure but not written".into());
    }
    build(&st, &a.model, &a.out.clone().unwrap_or_else(|| default_path(&a.model)), widths, a.json.as_deref())
}

/// Encode, decode back, compare and hash one tensor. Returns the coded form when it is smaller
/// than raw (and exact), else None with the reason.
fn code_one(t: &TensorInfo, bytes: &[u8], widths: &[u8]) -> Result<(Result<Coded, String>, String), String> {
    match plan_for(t) {
        Err(why) => Ok((Err(why.to_string()), sha256::digest(bytes))),
        Ok(seg) => {
            let l = Layout::new(t.shape[0] as usize, t.shape[1] as usize, seg)?;
            let bits = bf16_bits(bytes);
            let (c, d) = rayon::join(|| {
                let c = codec::encode(&bits, l, widths)?;
                codec::validate(&c)?;
                let back = codec::decode(&c)?;
                if back != bits {
                    let i = back.iter().zip(&bits).position(|(x, y)| x != y).unwrap_or(0);
                    return Err(format!("decodes to {:#06x} at element {i}, stored {:#06x}", back.get(i).copied().unwrap_or(0), bits[i]));
                }
                Ok(c)
            }, || sha256::digest(bytes));
            let c = match c {
                // drinkme's rule (radix.pack_array): raw when the stored or the device form (the
                // palette padded to words) would be no smaller. The region's head and pad words
                // (2.6 KB a tensor) are resident overhead, not payload.
                Ok(c) if c.nbytes().max(4 * (c.data.len() + c.offsets.len() + 2)) >= bytes.len() => Err("coded is no smaller than raw".to_string()),
                x => x,
            };
            Ok((c, d))
        }
    }
}

fn build(st: &SafeTensors, model: &Path, out: &Path, widths: &[u8], json_out: Option<&Path>) -> Result<bool, String> {
    let t0 = Instant::now();
    let tmp = out.with_extension("inkpack.partial");
    let io = |e: std::io::Error| format!("{}: {e}", tmp.display());
    let file = File::create(&tmp).map_err(io)?;
    let mut w = BufWriter::with_capacity(8 << 20, file);
    w.write_all(&[0u8; DATA_START]).map_err(io)?;
    let mut at = 0usize;
    let mut entries = Vec::new();
    let mut stats: BTreeMap<&'static str, GroupStat> = BTreeMap::new();
    let mut raw_list = Vec::new();
    let tensors: Vec<&TensorInfo> = st.header.tensors.iter().filter(|t| is_text_bf16(t)).collect();
    let mut failed = Vec::new();
    for (i, t) in tensors.iter().enumerate() {
        let bytes = st.bytes(t);
        let (c, digest) = code_one(t, bytes, widths)?;
        let g = stats.entry(group_of(&t.name)).or_default();
        g.tensors += 1;
        g.weights += t.numel();
        g.raw_bytes += bytes.len() as u64;
        let pad = align(at, ALIGN) - at;
        w.write_all(&vec![0u8; pad]).map_err(io)?;
        at += pad;
        let entry = match c {
            Ok(c) => {
                let words = region_words(&c);
                let mut buf = Vec::with_capacity(words.len() * 4);
                for x in &words {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                w.write_all(&buf).map_err(io)?;
                g.coded += 1;
                g.payload += c.nbytes() as u64;
                let l = c.layout;
                let e = json!({"name": t.name, "shape": t.shape, "codec": "radix", "offset": at, "bytes": buf.len(), "rows": l.rows, "cols": l.cols, "seg": l.seg,
                    "blocks_per_row": l.blocks_per_row(), "data_word": words[2], "data_words": c.data.len(), "palette": c.palette, "terminal": c.terminal,
                    "payload": c.nbytes(), "bpw": c.bpw(), "sha256": digest});
                at += buf.len();
                e
            }
            Err(why) => {
                if why.starts_with("decodes to") {
                    failed.push(format!("{}: {why}", t.name));
                }
                w.write_all(bytes).map_err(io)?;
                g.payload += bytes.len() as u64;
                if plan_for(t).is_ok() {
                    raw_list.push(format!("{} ({why})", t.name));
                }
                let e = json!({"name": t.name, "shape": t.shape, "codec": "raw", "offset": at, "bytes": bytes.len(), "sha256": digest, "why_raw": why});
                at += bytes.len();
                e
            }
        };
        entries.push(entry);
        if i % 50 == 0 || i + 1 == tensors.len() {
            eprintln!("pack: {}/{} tensors, {:.1} s", i + 1, tensors.len(), t0.elapsed().as_secs_f64());
        }
    }
    let data_bytes = align(at, PAGE);
    w.write_all(&vec![0u8; data_bytes - at]).map_err(io)?;
    let (table, gj) = group_table(&stats);
    let coded_payload: u64 = entries.iter().filter(|e| e["codec"] == "radix").map(|e| e["payload"].as_u64().unwrap()).sum();
    let coded_weights: u64 = entries.iter().filter(|e| e["codec"] == "radix").map(|e| e["rows"].as_u64().unwrap() * e["cols"].as_u64().unwrap()).sum();
    let header = json!({
        "format": "inkpot-pack", "version": VERSION,
        "codec": {"name": "radix", "widths": widths, "profile": if widths == codec::SIP { "sip" } else { "gulp" }, "block": codec::BLOCK,
                  "order": "lane-major within a block (codec::stream_pos)", "from": "drinkme pack format 1, src/drinkme/codec/radix.py"},
        "model": {"file": model.file_name().map(|s| s.to_string_lossy().to_string()), "bytes": st.file_len(), "header_sha256": model_identity(st)["header_sha256"]},
        "data_bytes": data_bytes,
        "tensors": entries,
        "summary": {"groups": gj, "coded_bpw": 8.0 * coded_payload as f64 / coded_weights.max(1) as f64, "raw_fallbacks": raw_list, "seconds": t0.elapsed().as_secs_f64()},
    });
    let hb = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    let ho = DATA_START + data_bytes;
    w.write_all(&hb).map_err(io)?;
    let mut f = w.into_inner().map_err(|e| format!("{}: {e}", tmp.display()))?;
    f.seek(SeekFrom::Start(0)).map_err(io)?;
    let mut pre = Vec::with_capacity(24);
    pre.extend_from_slice(MAGIC);
    pre.extend_from_slice(&(ho as u64).to_le_bytes());
    pre.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    f.write_all(&pre).map_err(io)?;
    f.sync_all().map_err(io)?;
    drop(f);
    if !failed.is_empty() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{} tensor(s) did not decode to their bits; nothing written: {}", failed.len(), failed.join("; ")));
    }
    std::fs::rename(&tmp, out).map_err(|e| format!("{} → {}: {e}", tmp.display(), out.display()))?;
    let secs = t0.elapsed().as_secs_f64();
    println!("wrote {} ({} B; data region {} B) in {secs:.1} s", out.display(), crate::inkling::commas((ho + hb.len()) as u128), crate::inkling::commas(data_bytes as u128));
    println!("every coded tensor decoded back to its bits as it was written (sip {:?}, blocks of {})\n", widths, codec::BLOCK);
    print!("{table}");
    println!("coded tensors: {:.3} bits per weight", 8.0 * coded_payload as f64 / coded_weights.max(1) as f64);
    if raw_list.is_empty() {
        println!("raw fallbacks: none");
    } else {
        println!("raw fallbacks: {}", raw_list.join(", "));
    }
    if let Some(p) = json_out {
        let doc = json!({"pack": out.display().to_string(), "file_bytes": ho + hb.len(), "data_bytes": data_bytes, "seconds": secs, "groups": gj,
            "coded_bpw": 8.0 * coded_payload as f64 / coded_weights.max(1) as f64, "raw_fallbacks": raw_list, "verified_at_write": true});
        std::fs::write(p, serde_json::to_string_pretty(&doc).unwrap() + "\n").map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(true)
}

/// Re-check an existing pack against the model, tensor by tensor: decode, compare with the model's
/// bytes, and the sha256 of what was decoded against the one recorded at write.
pub fn verify(pack: &Path, model: &Path, json_out: Option<&Path>) -> Result<bool, String> {
    let t0 = Instant::now();
    let st = SafeTensors::open(model).map_err(|e| e.to_string())?;
    let p = Pack::open(pack)?;
    p.check_model(&st)?;
    let mut bad = Vec::new();
    let (mut coded, mut raw, mut bytes) = (0usize, 0usize, 0u64);
    for t in st.header.tensors.iter().filter(|t| is_text_bf16(t)) {
        let e = p.get(&t.name).unwrap();
        let orig = st.bytes(t);
        let (dec, want) = rayon::join(|| p.decoded_bytes(e), || sha256::digest(orig));
        let ok = match dec {
            Ok(d) => {
                let same = d == orig;
                let dsha = sha256::digest(&d);
                if !same {
                    bad.push(format!("{}: decoded bytes differ from the model's", t.name));
                }
                if dsha != e.sha256 || want != e.sha256 {
                    bad.push(format!("{}: sha256 decoded {dsha}, model {want}, recorded {}", t.name, e.sha256));
                }
                same && dsha == e.sha256
            }
            Err(x) => {
                bad.push(format!("{}: {x}", t.name));
                false
            }
        };
        if ok {
            bytes += orig.len() as u64;
            if e.coded {
                coded += 1;
            } else {
                raw += 1;
            }
        }
    }
    let n = p.entries.len();
    let secs = t0.elapsed().as_secs_f64();
    println!("verify {} against {}: {} of {n} tensors exact ({coded} coded, {raw} raw; {} B of BF16), {} failed, {secs:.1} s",
        pack.display(), model.display(), coded + raw, crate::inkling::commas(bytes as u128), bad.len());
    for b in &bad {
        println!("  FAILED {b}");
    }
    if let Some(j) = json_out {
        let doc = json!({"pack": pack.display().to_string(), "model": model.display().to_string(), "tensors": n, "exact": coded + raw, "coded": coded, "raw": raw, "bf16_bytes": bytes, "failed": bad, "seconds": secs});
        std::fs::write(j, serde_json::to_string_pretty(&doc).unwrap() + "\n").map_err(|e| format!("{}: {e}", j.display()))?;
    }
    Ok(bad.is_empty())
}

/// Bits per weight of both drinkme profiles on this model's tensors, per group, written nowhere.
fn measure(st: &SafeTensors, a: &Args) -> Result<bool, String> {
    let t0 = Instant::now();
    let mut doc = serde_json::Map::new();
    for prof in ["sip", "gulp"] {
        let widths = codec::profile(prof).unwrap();
        let mut stats: BTreeMap<&'static str, GroupStat> = BTreeMap::new();
        let mut per_tensor = Vec::new();
        for t in st.header.tensors.iter().filter(|t| is_text_bf16(t)) {
            if let Some(o) = &a.only {
                if !t.name.contains(o.as_str()) {
                    continue;
                }
            }
            let bytes = st.bytes(t);
            let g = stats.entry(group_of(&t.name)).or_default();
            g.tensors += 1;
            g.weights += t.numel();
            g.raw_bytes += bytes.len() as u64;
            match plan_for(t) {
                Ok(seg) => {
                    let l = Layout::new(t.shape[0] as usize, t.shape[1] as usize, seg)?;
                    let c = codec::encode(&bf16_bits(bytes), l, widths)?;
                    g.coded += 1;
                    g.payload += c.nbytes() as u64;
                    per_tensor.push(json!({"name": t.name, "bpw": c.bpw(), "terminal": c.terminal, "palette": c.palette}));
                }
                Err(_) => g.payload += bytes.len() as u64,
            }
        }
        let (table, gj) = group_table(&stats);
        println!("profile {prof} {widths:?}, blocks of {} ({:.1} s):\n{table}", codec::BLOCK, t0.elapsed().as_secs_f64());
        doc.insert(prof.into(), json!({"widths": widths, "groups": gj, "tensors": per_tensor}));
    }
    if let Some(p) = &a.json {
        std::fs::write(p, serde_json::to_string_pretty(&Value::Object(doc)).unwrap() + "\n").map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(true)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::reference::forward::tests::tiny_model;

    /// Write the tiny model and its pack to a temp dir; `f` gets both paths.
    pub(crate) fn with_tiny_pack<R>(f: impl FnOnce(&Path, &Path) -> R) -> R {
        with_model_pack(&tiny_model(), f)
    }

    /// The same for any synthetic model image.
    pub(crate) fn with_model_pack<R>(image: &[u8], f: impl FnOnce(&Path, &Path) -> R) -> R {
        let dir = std::env::temp_dir().join(format!("inkpot-pack-{}-{:?}", std::process::id(), std::thread::current().id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("tiny.safetensors");
        std::fs::write(&model, image).unwrap();
        let pack = default_path(&model);
        let st = SafeTensors::open(&model).unwrap();
        assert!(build(&st, &model, &pack, codec::SIP, None).unwrap());
        drop(st);
        let out = f(&model, &pack);
        std::fs::remove_dir_all(&dir).unwrap();
        out
    }

    #[test]
    fn the_tiny_model_packs_exactly_and_verifies() {
        with_tiny_pack(|model, pack| {
            assert!(verify(pack, model, None).unwrap());
            let st = SafeTensors::open(model).unwrap();
            let p = Pack::open(pack).unwrap();
            p.check_model(&st).unwrap();
            let bf: Vec<&TensorInfo> = st.header.tensors.iter().filter(|t| is_text_bf16(t)).collect();
            assert_eq!(p.entries.len(), bf.len());
            for t in bf {
                let e = p.get(&t.name).unwrap();
                assert_eq!(p.decoded_bytes(e).unwrap(), st.bytes(t), "{}", t.name);
                assert_eq!(e.sha256, sha256::digest(st.bytes(t)));
                // Coded where a kernel reads it coded, unless coding it saves nothing (the tiny
                // model's forget and gain rows of 8).
                assert!(!e.coded || plan_for(t).is_ok(), "{}", t.name);
                assert!(e.coded || plan_for(t).is_err() || t.name.contains("forget_weight") || t.name.contains("gain_weight"), "{}", t.name);
            }
            // Segments: the controllers' down projection in quarters.
            let d = p.get("model.llm.layers.2.controllers.attn.down_weight").unwrap();
            assert_eq!(d.layout.unwrap().seg, d.layout.unwrap().cols / 4);
        });
    }

    #[test]
    fn the_mid_model_codes_every_matrix_at_the_real_widths() {
        let image = crate::reference::forward::tests::tiny_model_of(&crate::reference::forward::tests::mid_config());
        with_model_pack(&image, |model, pack| {
            assert!(verify(pack, model, None).unwrap());
            let st = SafeTensors::open(model).unwrap();
            let p = Pack::open(pack).unwrap();
            for t in st.header.tensors.iter().filter(|t| is_text_bf16(t)) {
                assert_eq!(p.get(&t.name).unwrap().coded, plan_for(t).is_ok(), "{}", t.name);
            }
            let d = p.get("model.llm.layers.2.controllers.attn.down_weight").unwrap().layout.unwrap();
            assert_eq!((d.rows, d.cols, d.seg, d.blocks_per_row()), (64, 4608, 1152, 8));
            let g = p.get("model.llm.layers.2.controllers.attn.gain_weight").unwrap().layout.unwrap();
            assert_eq!((g.rows, g.cols, g.blocks_per_row()), (2304, 64, 1));
        });
    }

    #[test]
    fn a_changed_byte_fails_the_verify() {
        with_tiny_pack(|model, pack| {
            let p = Pack::open(pack).unwrap();
            let e = p.get("model.llm.layers.0.attn.wq_du.weight").unwrap().clone();
            drop(p);
            let mut bytes = std::fs::read(pack).unwrap();
            // One literal byte of the first block (a weight's mantissa) flipped.
            let at = DATA_START + e.offset + 4 * e.data_word + 5;
            bytes[at] ^= 0x01;
            std::fs::write(pack, &bytes).unwrap();
            assert!(!verify(pack, model, None).unwrap());
        });
    }

    #[test]
    fn groups_and_plans() {
        let t = |name: &str, shape: &[u64]| TensorInfo { name: name.into(), dtype: Dtype::BF16, shape: shape.to_vec(), begin: 0, end: 0 };
        assert_eq!(plan_for(&t("model.llm.layers.3.attn.wq_du.weight", &[3072, 2304])), Ok(2304));
        assert_eq!(plan_for(&t("model.llm.layers.7.controllers.k.down_weight", &[64, 4608])), Ok(1152));
        assert_eq!(plan_for(&t("model.llm.layers.7.controllers.k.gain_weight", &[2304, 64])), Ok(64));
        assert!(plan_for(&t("model.llm.layers.3.attn.rel_logits_proj.proj", &[16, 1024])).is_err());
        assert!(plan_for(&t("model.llm.layers.3.mlp_norm.weight", &[2304])).is_err());
        assert!(plan_for(&t("model.llm.layers.3.attn.wq_du.weight", &[3072, 1536])).is_err()); // tail of 512
        assert_eq!(group_of("model.llm.layers.3.attn.k_sconv.weight_proj"), "attention");
        assert_eq!(group_of("model.llm.layers.3.attn.k_sconv.weight"), "small vectors and tables");
        assert_eq!(group_of("model.llm.layers.3.attn.q_l2_clip.scale"), "small vectors and tables");
        assert_eq!(group_of("model.llm.layers.3.attn.wo_ud.weight"), "attention");
        assert_eq!(group_of("model.llm.unembed.weight"), "head");
    }
}
