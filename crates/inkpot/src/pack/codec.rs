//! drinkme's BF16 codec, exponent radix, in Rust: ported from drinkme `src/drinkme/codec/radix.py`
//! (`pack_array`, `_put`, `_get`, `decode`, `block_word_bounds`; pack format 1,
//! `docs/pack-format.md`). A BF16 weight keeps its sign and 7 mantissa bits verbatim as one literal
//! byte; its 8-bit exponent is coded through a per-tensor palette ordered by frequency, in tiers: a
//! tier of width w holds 2^w − 1 palette codes and one escape to the next tier, and the last tier
//! stores the exponent itself. Every one of the 65,536 BF16 bit patterns round-trips (signed zeros,
//! subnormals, infinities, every NaN payload). Blocks of up to 1,024 weights of one row decode
//! independently through a word directory.
//!
//! The streams of a block are drinkme's, field for field: the literal plane (8 bits a weight), the
//! tier-0 codes, each later tier's codes for the weights that escaped to it in order, the terminal
//! exponents; every stream starts on a u32 word and packs its fields little-endian, a field may
//! cross a word. Two things are inkpot's own, both so that the kernels that read the pack can keep
//! their BF16 twins' arithmetic order:
//! - **The order of the weights inside a block is lane-major.** The BF16 GEMVs give lane l of a
//!   simdgroup the 8-weight chunks l, l + 32, l + 64, … of a row; here lane l's chunks of a block are
//!   consecutive in the streams (lane 0's, then lane 1's, …), so a lane decodes its own weights from
//!   words that no other lane needs (for a full block: 8 literal words at 8l and 3 tier-0 words at
//!   3l, as in drinkme's Metal GEMV, whose thread t holds stream weights 32t..32t + 31). In a block
//!   of at most 32 chunks every lane holds one chunk at most and the order is the columns' own.
//!   The order changes no stream's length, so a block costs exactly drinkme's bytes.
//! - **Segments.** A row may be cut into equal segments (a block never spans one), for a kernel
//!   that splits a row across simdgroups (the controllers' down projection: four of 1,152).

/// Weights a block holds at most (drinkme's `DEFAULT_BLOCK`).
pub const BLOCK: usize = 1024;
/// drinkme's profiles (`radix.PROFILES`, bf16): tier widths, the last the 8-bit exponent.
pub const SIP: &[u8] = &[3, 8];
pub const GULP: &[u8] = &[2, 2, 4, 8];

pub fn profile(name: &str) -> Option<&'static [u8]> {
    match name {
        "sip" => Some(SIP),
        "gulp" => Some(GULP),
        _ => None,
    }
}

/// How a tensor's rows are cut: `rows` × `cols`, rows in segments of `seg` columns (a divisor of
/// `cols`, a multiple of 8), each segment in blocks of `BLOCK` and a shorter last one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub rows: usize,
    pub cols: usize,
    pub seg: usize,
}

impl Layout {
    pub fn new(rows: usize, cols: usize, seg: usize) -> Result<Layout, String> {
        if rows == 0 || cols == 0 || seg == 0 || cols % seg != 0 || seg % 8 != 0 {
            return Err(format!("layout {rows} × {cols} in segments of {seg}: the segment must divide the row and be a multiple of 8"));
        }
        Ok(Layout { rows, cols, seg })
    }

    pub fn blocks_per_seg(&self) -> usize {
        self.seg.div_ceil(BLOCK)
    }

    pub fn blocks_per_row(&self) -> usize {
        self.cols / self.seg * self.blocks_per_seg()
    }

    pub fn blocks(&self) -> usize {
        self.rows * self.blocks_per_row()
    }

    /// Block `b` of a row (0..blocks_per_row): its first column and its length.
    pub fn block_cols(&self, b: usize) -> (usize, usize) {
        let bps = self.blocks_per_seg();
        let (s, i) = (b / bps, b % bps);
        let c0 = i * BLOCK;
        (s * self.seg + c0, BLOCK.min(self.seg - c0))
    }
}

/// Where column `j` of a block of `n` weights (n a multiple of 8) sits in the block's streams: lane
/// l = (j / 8) mod 32 owns chunk j / 8, as the BF16 GEMVs' lane does, and the lanes' chunks come in
/// lane order. Lane l holds ⌊m / 32⌋ chunks, one more when l < m mod 32 (m = n / 8 chunks).
pub fn stream_pos(n: usize, j: usize) -> usize {
    let m = n / 8;
    let (cb, e) = (j / 8, j % 8);
    let (l, q) = (cb % 32, cb / 32);
    let (a, b) = (m / 32, m % 32);
    8 * (l * a + l.min(b)) + 8 * q + e
}

/// The columns of a block of `n` weights in stream order (the inverse of `stream_pos`).
pub fn stream_cols(n: usize) -> Vec<usize> {
    let mut cols = vec![0usize; n];
    for j in 0..n {
        cols[stream_pos(n, j)] = j;
    }
    cols
}

/// A coded (or raw) tensor: the palette (exponents in code order), the word directory (one entry
/// per block, plus the end) and the concatenated block streams.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coded {
    pub layout: Layout,
    pub widths: Vec<u8>,
    pub palette: Vec<u8>,
    pub offsets: Vec<u32>,
    pub data: Vec<u32>,
    /// Weights escaped to the terminal tier (the exponent stored verbatim).
    pub terminal: u64,
}

impl Coded {
    /// The payload's bytes (drinkme's `RadixPack.nbytes`: palette, directory and streams).
    pub fn nbytes(&self) -> usize {
        self.palette.len() + 4 * self.offsets.len() + 4 * self.data.len()
    }

    pub fn bpw(&self) -> f64 {
        8.0 * self.nbytes() as f64 / (self.layout.rows * self.layout.cols) as f64
    }
}

/// Tier widths drinkme accepts (`_check_widths`): 2..8 widths in 1..8, the last 8; the codes they
/// cover (Σ 2^w − 1 over the nonterminal tiers) must fit the 256 exponents.
pub fn check_widths(widths: &[u8]) -> Result<usize, String> {
    if widths.len() < 2 || widths.len() > 8 || *widths.last().unwrap() != 8 || widths.iter().any(|&w| !(1..=8).contains(&w)) {
        return Err(format!("radix widths {widths:?}: 2..8 widths in 1..8, ending with the exponent's 8"));
    }
    let covered: usize = widths[..widths.len() - 1].iter().map(|&w| (1usize << w) - 1).sum();
    if covered > 256 {
        return Err(format!("radix widths {widths:?} cover more than the 256 exponents"));
    }
    Ok(covered)
}

/// Little-endian fields of `width` bits from bit 0 of a fresh word-aligned stream (drinkme `_put`).
struct Put<'a> {
    out: &'a mut Vec<u32>,
    start: usize,
    bit: usize,
}

impl<'a> Put<'a> {
    fn new(out: &'a mut Vec<u32>) -> Put<'a> {
        let start = out.len();
        Put { out, start, bit: 0 }
    }

    fn put(&mut self, v: u32, width: usize) {
        let (w, s) = (self.start + self.bit / 32, self.bit % 32);
        while self.out.len() < self.start + (self.bit + width).div_ceil(32) {
            self.out.push(0);
        }
        self.out[w] |= v << s;
        if s + width > 32 {
            self.out[w + 1] |= v >> (32 - s);
        }
        self.bit += width;
    }
}

/// The field of `width` bits at bit `bit` of the stream starting at word `start`.
fn get(data: &[u32], start: usize, bit: usize, width: usize) -> Result<u32, String> {
    let (w, s) = (start + bit / 32, bit % 32);
    let lo = *data.get(w).ok_or("truncated radix stream")?;
    let mut v = lo >> s;
    if s + width > 32 {
        v |= data.get(w + 1).ok_or("truncated radix stream")? << (32 - s);
    }
    Ok(v & ((1u32 << width) - 1))
}

fn exponent(b: u16) -> u8 {
    ((b >> 7) & 0xFF) as u8
}

/// The literal byte: the 7 mantissa bits and the sign at bit 7 (drinkme's `literals`).
fn literal(b: u16) -> u32 {
    (b as u32 & 0x7F) | ((b as u32 >> 15) << 7)
}

/// The palette for these bit patterns: exponents by descending count, ties to the lower exponent
/// (numpy's stable argsort of −histogram), the first `covered`.
pub fn palette(bits: &[u16], covered: usize) -> Vec<u8> {
    let mut hist = [0u64; 256];
    for &b in bits {
        hist[exponent(b) as usize] += 1;
    }
    let mut order: Vec<usize> = (0..256).collect();
    order.sort_by(|&x, &y| hist[y].cmp(&hist[x]).then(x.cmp(&y)));
    order[..covered].iter().map(|&e| e as u8).collect()
}

/// Encode one block (its weights in column order) onto `out` (drinkme `pack_array`'s inner loop,
/// over the stream order). Returns the weights that reached the terminal tier.
fn encode_block(vals: &[u16], cols: &[usize], inverse: &[u16; 256], widths: &[u8], out: &mut Vec<u32>) -> u64 {
    let n = vals.len();
    let mut p = Put::new(out);
    for &j in cols {
        p.put(literal(vals[j]), 8);
    }
    // Each tier's weights, in stream order: (rank, exponent).
    let mut active: Vec<(u16, u8)> = cols.iter().map(|&j| (inverse[exponent(vals[j]) as usize], exponent(vals[j]))).collect();
    let mut base = 0u16;
    for &w in &widths[..widths.len() - 1] {
        let esc = (1u16 << w) - 1;
        let mut p = Put::new(out);
        let mut next = Vec::new();
        for &(r, e) in &active {
            let code = (r - base).min(esc);
            p.put(code as u32, w as usize);
            if code == esc {
                next.push((r, e));
            }
        }
        active = next;
        base += esc;
    }
    let mut p = Put::new(out);
    for &(_, e) in &active {
        p.put(e as u32, 8);
    }
    debug_assert!(active.len() <= n);
    active.len() as u64
}

/// Decode one block of `n` weights at `data[start..end]` into `out` (column order).
fn decode_block(data: &[u32], start: usize, end: usize, n: usize, cols: &[usize], palette: &[u8], widths: &[u8], out: &mut [u16]) -> Result<(), String> {
    if end > data.len() || end < start {
        return Err("radix block outside the payload".into());
    }
    let blk = &data[start..end];
    let lit_words = n.div_ceil(4);
    let mut exps = vec![0u8; n];
    let mut active: Vec<usize> = (0..n).collect();
    let mut pos = lit_words;
    let mut base = 0usize;
    for &w in &widths[..widths.len() - 1] {
        let w = w as usize;
        let esc = (1u32 << w) - 1;
        let mut next = Vec::new();
        for (i, &a) in active.iter().enumerate() {
            let code = get(blk, pos, i * w, w)?;
            if code == esc {
                next.push(a);
            } else {
                exps[a] = *palette.get(base + code as usize).ok_or("invalid radix palette index")?;
            }
        }
        pos += (active.len() * w).div_ceil(32);
        active = next;
        base += esc as usize;
    }
    for (i, &a) in active.iter().enumerate() {
        exps[a] = get(blk, pos, i * 8, 8)? as u8;
    }
    pos += (active.len() * 8).div_ceil(32);
    if pos != blk.len() {
        return Err(format!("radix block of {} words, its streams take {pos}", blk.len()));
    }
    for (s, &j) in cols.iter().enumerate() {
        let lit = get(blk, 0, 8 * s, 8)? as u16;
        out[j] = (lit & 0x7F) | ((lit >> 7) << 15) | ((exps[s] as u16) << 7);
    }
    Ok(())
}

/// Encode `bits` (row-major BF16 patterns, `layout.rows × layout.cols`) with `widths`. Never stores
/// raw: the caller compares sizes (`nbytes` against 2 bytes a weight) and keeps the smaller.
pub fn encode(bits: &[u16], layout: Layout, widths: &[u8]) -> Result<Coded, String> {
    let covered = check_widths(widths)?;
    if bits.len() != layout.rows * layout.cols {
        return Err(format!("{} values for a {} × {} tensor", bits.len(), layout.rows, layout.cols));
    }
    let pal = palette(bits, covered);
    let mut inverse = [covered as u16; 256];
    for (r, &e) in pal.iter().enumerate() {
        inverse[e as usize] = r as u16;
    }
    let bpr = layout.blocks_per_row();
    let lens: Vec<usize> = (0..bpr).map(|b| layout.block_cols(b).1).collect();
    let orders: std::collections::BTreeMap<usize, Vec<usize>> = lens.iter().map(|&n| (n, stream_cols(n))).collect();
    // Rows in parallel, each into its own words; then concatenated with the directory.
    use rayon::prelude::*;
    let per_row: Vec<(Vec<u32>, Vec<u32>, u64)> = (0..layout.rows)
        .into_par_iter()
        .map(|r| {
            let row = &bits[r * layout.cols..(r + 1) * layout.cols];
            let (mut words, mut ends, mut term) = (Vec::new(), Vec::with_capacity(bpr), 0u64);
            for b in 0..bpr {
                let (c0, n) = layout.block_cols(b);
                term += encode_block(&row[c0..c0 + n], &orders[&n], &inverse, widths, &mut words);
                ends.push(words.len() as u32);
            }
            (words, ends, term)
        })
        .collect();
    let total: usize = per_row.iter().map(|x| x.0.len()).sum();
    if total > u32::MAX as usize {
        return Err("radix payload exceeds the u32 word directory".into());
    }
    let mut data = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(layout.blocks() + 1);
    offsets.push(0u32);
    let mut terminal = 0;
    for (words, ends, term) in per_row {
        let base = data.len() as u32;
        offsets.extend(ends.iter().map(|&e| base + e));
        data.extend(words);
        terminal += term;
    }
    Ok(Coded { layout, widths: widths.to_vec(), palette: pal, offsets, data, terminal })
}

/// The fewest and the most words a block of `n` weights can take (drinkme `block_word_bounds`).
pub fn block_word_bounds(n: usize, widths: &[u8]) -> (usize, usize) {
    let fixed = (n * 8).div_ceil(32) + (n * widths[0] as usize).div_ceil(32);
    let most = fixed + widths[1..].iter().map(|&w| (n * w as usize).div_ceil(32)).sum::<usize>();
    (fixed, most)
}

/// Check the directory against the layout before any read (drinkme `radix.validate`): one entry
/// per block, from 0 to the payload's end, every block within its fewest and most words.
pub fn validate(c: &Coded) -> Result<(), String> {
    validate_parts(c.layout, &c.widths, &c.palette, &c.offsets, c.data.len())
}

/// `validate` on the parts, the streams by their length only (a pack's regions, in place).
pub fn validate_parts(layout: Layout, widths: &[u8], palette: &[u8], offsets: &[u32], data_len: usize) -> Result<(), String> {
    let covered = check_widths(widths)?;
    if palette.len() != covered {
        return Err(format!("a palette of {} entries for widths {widths:?} ({covered})", palette.len()));
    }
    let mut seen = [false; 256];
    for &e in palette {
        if std::mem::replace(&mut seen[e as usize], true) {
            return Err(format!("exponent {e} twice in the palette"));
        }
    }
    let nb = layout.blocks();
    if offsets.len() != nb + 1 || offsets[0] != 0 || *offsets.last().unwrap() as usize != data_len {
        return Err(format!("a directory of {} entries for {nb} blocks over {data_len} words", offsets.len()));
    }
    let bpr = layout.blocks_per_row();
    for i in 0..nb {
        let n = layout.block_cols(i % bpr).1;
        let (lo, hi) = block_word_bounds(n, widths);
        let len = offsets[i + 1].checked_sub(offsets[i]).ok_or(format!("block {i}: the directory goes back"))? as usize;
        if len < lo || len > hi {
            return Err(format!("block {i} of {n} weights holds {len} words (bounds {lo}..={hi})"));
        }
    }
    Ok(())
}

/// Decode rows `rows` back to BF16 patterns (row-major), checking every stream's length.
pub fn decode_rows(c: &Coded, rows: std::ops::Range<usize>, out: &mut [u16]) -> Result<(), String> {
    let l = c.layout;
    assert_eq!(out.len(), rows.len() * l.cols);
    let bpr = l.blocks_per_row();
    let mut orders: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for (i, r) in rows.enumerate() {
        for b in 0..bpr {
            let (c0, n) = l.block_cols(b);
            let cols = orders.entry(n).or_insert_with(|| stream_cols(n));
            let g = r * bpr + b;
            let dst = &mut out[i * l.cols + c0..i * l.cols + c0 + n];
            decode_block(&c.data, c.offsets[g] as usize, c.offsets[g + 1] as usize, n, cols, &c.palette, &c.widths, dst)
                .map_err(|e| format!("row {r} block {b}: {e}"))?;
        }
    }
    Ok(())
}

/// The whole tensor back (rows in parallel).
pub fn decode(c: &Coded) -> Result<Vec<u16>, String> {
    validate(c)?;
    let l = c.layout;
    let mut out = vec![0u16; l.rows * l.cols];
    use rayon::prelude::*;
    let per = 64usize;
    out.par_chunks_mut(per * l.cols).enumerate().try_for_each(|(i, chunk)| {
        let r0 = i * per;
        decode_rows(c, r0..r0 + chunk.len() / l.cols, chunk)
    })?;
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        /// Roughly normal, σ = s (sum of four uniforms).
        pub fn normal(&mut self, s: f32) -> f32 {
            let u: f32 = (0..4).map(|_| self.next() as f32 / (1u64 << 31) as f32 - 1.0).sum();
            u * s * 0.866
        }
    }

    /// BF16 patterns shaped like a trained matrix: normal values, a few outliers.
    pub(crate) fn trained(n: usize, seed: u64) -> Vec<u16> {
        let mut r = Rng(seed);
        (0..n)
            .map(|i| {
                let x = if i % 997 == 13 { r.normal(1.0) * 40.0 } else { r.normal(0.02) };
                crate::formats::f32_to_bf16(x)
            })
            .collect()
    }

    fn round_trip(bits: &[u16], l: Layout, widths: &[u8]) -> Coded {
        let c = encode(bits, l, widths).unwrap();
        validate(&c).unwrap();
        assert_eq!(decode(&c).unwrap(), bits, "{l:?} {widths:?}");
        c
    }

    #[test]
    fn stream_order_is_lane_major_and_a_permutation() {
        for n in [8usize, 64, 128, 256, 320, 1024] {
            let cols = stream_cols(n);
            let mut s = cols.clone();
            s.sort();
            assert_eq!(s, (0..n).collect::<Vec<_>>(), "{n}");
        }
        // A full block: lane l's 32 stream weights are its four chunks l, l + 32, l + 64, l + 96.
        for l in 0..32 {
            for q in 0..4 {
                for e in 0..8 {
                    assert_eq!(stream_pos(1024, 8 * (l + 32 * q) + e), 32 * l + 8 * q + e);
                }
            }
        }
        // At most 32 chunks: the columns' own order.
        for n in [8usize, 16, 64, 128, 256] {
            assert!((0..n).all(|j| stream_pos(n, j) == j), "{n}");
        }
    }

    #[test]
    fn every_bf16_pattern_round_trips_in_both_profiles() {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        for widths in [SIP, GULP] {
            // 64 rows of 1024 (full blocks), and 32 rows of 2048 in segments of 256 (short blocks).
            round_trip(&all, Layout::new(64, 1024, 1024).unwrap(), widths);
            round_trip(&all, Layout::new(32, 2048, 256).unwrap(), widths);
            // Shuffled: escapes spread over every lane.
            let mut r = Rng(3);
            let mut sh = all.clone();
            for i in (1..sh.len()).rev() {
                sh.swap(i, r.next() as usize % (i + 1));
            }
            round_trip(&sh, Layout::new(16, 4096, 4096).unwrap(), widths);
        }
    }

    #[test]
    fn hard_cases_round_trip() {
        let l = Layout::new(9, 2304, 2304).unwrap();
        let n = l.rows * l.cols;
        let cases: Vec<(&str, Vec<u16>)> = vec![
            ("zeros", vec![0u16; n]),
            ("negative zeros", vec![0x8000u16; n]),
            ("signed zeros", (0..n).map(|i| if i % 3 == 0 { 0x8000 } else { 0 }).collect()),
            ("subnormals", (0..n).map(|i| ((i % 127) as u16 + 1) | if i % 2 == 0 { 0x8000 } else { 0 }).collect()),
            ("infinities", (0..n).map(|i| if i % 2 == 0 { 0x7F80 } else { 0xFF80 }).collect()),
            ("NaN payloads", (0..n).map(|i| 0x7F80 | ((i % 127) as u16 + 1) | if i % 5 == 0 { 0x8000 } else { 0 }).collect()),
            ("one repeated value", vec![0x3C9Au16; n]),
            ("outliers", {
                let mut v = trained(n, 5);
                for i in (0..n).step_by(331) {
                    v[i] = [0x7F7F, 0xFF7F, 0x0001, 0x8001, 0x4F00][i % 5];
                }
                v
            }),
            ("trained", trained(n, 9)),
        ];
        for (what, bits) in &cases {
            for widths in [SIP, GULP] {
                let c = round_trip(bits, l, widths);
                assert!(c.bpw() > 0.0, "{what}");
            }
        }
        // One exponent: no escapes, so sip's blocks are literals and tier-0 codes only.
        let c = encode(&cases[6].1, l, SIP).unwrap();
        assert_eq!(c.terminal, 0);
        // 2304 = 1024 + 1024 + 256: (256 + 96) words a full block, (64 + 24) the short one.
        assert_eq!(c.data.len(), 9 * (2 * 352 + 88));
    }

    #[test]
    fn shapes_and_segments_round_trip() {
        for (rows, cols, seg) in [(1usize, 8usize, 8usize), (3, 64, 64), (37, 2304, 2304), (5, 1024, 1024), (2, 3072, 3072), (9, 4608, 1152), (7, 128, 32), (11, 40, 40), (4, 1280, 1280)] {
            let bits = trained(rows * cols, (rows * cols) as u64);
            for widths in [SIP, GULP] {
                let c = round_trip(&bits, Layout::new(rows, cols, seg).unwrap(), widths);
                assert_eq!(c.offsets.len(), rows * (cols / seg) * seg.div_ceil(BLOCK) + 1);
            }
        }
        assert!(Layout::new(3, 100, 100).is_err());
        assert!(Layout::new(3, 64, 48).is_err());
    }

    #[test]
    fn sip_on_trained_values_is_about_eleven_bits() {
        let l = Layout::new(64, 2304, 2304).unwrap();
        let c = encode(&trained(l.rows * l.cols, 1), l, SIP).unwrap();
        assert!(c.bpw() > 10.5 && c.bpw() < 12.5, "{}", c.bpw());
        let g = encode(&trained(l.rows * l.cols, 1), l, GULP).unwrap();
        assert!(g.bpw() < c.bpw(), "{} {}", g.bpw(), c.bpw());
    }

    #[test]
    fn a_corrupt_directory_or_stream_is_refused() {
        let l = Layout::new(4, 1024, 1024).unwrap();
        let mut c = encode(&trained(4096, 2), l, SIP).unwrap();
        let good = c.clone();
        c.offsets[2] += 1;
        assert!(validate(&c).is_err() || decode(&c).is_err());
        let mut c = good.clone();
        c.data[300] ^= 0x7; // three tier-0 codes of block 0 changed: the decode differs or fails
        assert!(decode(&c).map_or(true, |d| d != decode(&good).unwrap()));
        let mut c = good.clone();
        c.palette.swap(0, 1);
        assert_ne!(decode(&c).unwrap(), decode(&good).unwrap());
    }
}
