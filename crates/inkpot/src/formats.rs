//! The number formats of the released file, decoded to f32 exactly.
//!
//! Definitions, as the reference (mlx-lm `models/inkling2/checkpoint.py` and MLX's `mx.dequantize`,
//! MIT) uses them, cross-read with ggml's `ggml-impl.h` / `ggml-quants.c` (MIT). No code is copied;
//! the arithmetic order of the NVFP4 scale is the one `fixtures/decoders.json` pins (see the tests).
//! - BF16: the top 16 bits of an f32.
//! - E4M3 (the "fn" variant): sign, 4 exponent bits (bias 7), 3 mantissa bits; exponent 0 is
//!   subnormal (m · 2⁻⁹); S.1111.111 is NaN; there is no infinity. Max 448.
//! - E8M0: an exponent only, 2^(e − 127); 0xFF is NaN.
//! - E2M1: sign, 2 exponent bits, 1 mantissa bit: ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}.
//! - NVFP4 (experts of layers 0–19): two E2M1 codes a byte, element 2i in the LOW nibble; one E4M3
//!   scale per 16 elements; one f32 tensor scale per expert, g = amax · ((6 · 448) / denominator)
//!   (both stored as f32 tensors `*_amax` [experts] and `*_outer_scale_denominator` [1]). An element
//!   is e2m1 · (e4m3 · (g / 2688)), each product rounded to f32 in that order.
//! - MXFP8 (experts of layers 20–23): E4M3 values; one E8M0 scale per 32: e4m3 · 2^(e − 127).

/// The f32 that a BF16 bit pattern stands for (exact).
#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// f32 → BF16 bits, round to nearest, ties to even (NaN stays NaN).
#[inline(always)]
pub fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return ((u >> 16) as u16) | 0x40;
    }
    let lsb = (u >> 16) & 1;
    ((u + 0x7FFF + lsb) >> 16) as u16
}

/// Round an f32 to the nearest BF16 value, kept as f32.
#[inline(always)]
pub fn round_bf16(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

pub fn round_bf16_slice(xs: &mut [f32]) {
    for x in xs {
        *x = round_bf16(*x);
    }
}

/// E4M3 (fn) → f32, exact.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 0x7) as i32;
    if e == 0xF && m == 0x7 {
        return f32::NAN;
    }
    let mag = if e == 0 {
        m as f32 * (1.0 / 512.0) // m/8 · 2^-6
    } else {
        f32::from_bits((((e - 7 + 127) as u32) << 23) | ((m as u32) << 20))
    };
    sign * mag
}

/// E8M0 → f32, exact: 2^(e − 127). e = 0 is 2^-127, a subnormal f32.
pub fn e8m0_to_f32(b: u8) -> f32 {
    match b {
        0xFF => f32::NAN,
        0 => f32::from_bits(0x0040_0000),
        e => f32::from_bits((e as u32) << 23),
    }
}

/// E2M1 code (the low four bits) → f32. Code 8 is −0.
pub const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// The 256 E4M3 values, for decoding a byte with one lookup.
pub fn e4m3_table() -> [f32; 256] {
    let mut t = [0f32; 256];
    for (i, v) in t.iter_mut().enumerate() {
        *v = e4m3_to_f32(i as u8);
    }
    t
}

/// NVFP4's tensor scale as the reference forms it: amax · ((6 · 448) / denominator), in f32.
pub fn nvfp4_global_scale(amax: f32, denominator: f32) -> f32 {
    amax * (2688.0f32 / denominator)
}

/// Decode one NVFP4 row: `codes` (n/2 bytes) and `scales` (n/16 E4M3 bytes) → `out` (n values).
/// `g` is the expert's tensor scale from `nvfp4_global_scale`.
pub fn decode_nvfp4_row(codes: &[u8], scales: &[u8], g: f32, out: &mut [f32]) {
    let n = out.len();
    debug_assert_eq!(codes.len() * 2, n);
    debug_assert_eq!(scales.len() * 16, n);
    let gs = g / 2688.0f32;
    for (b, (&s, o)) in scales.iter().zip(out.chunks_exact_mut(16)).enumerate() {
        let scale = e4m3_to_f32(s) * gs;
        for (j, &c) in codes[b * 8..b * 8 + 8].iter().enumerate() {
            o[2 * j] = E2M1[(c & 0xF) as usize] * scale;
            o[2 * j + 1] = E2M1[(c >> 4) as usize] * scale;
        }
    }
}

/// Decode one MXFP8 row: `values` (n E4M3 bytes) and `scales` (n/32 E8M0 bytes) → `out`.
pub fn decode_mxfp8_row(values: &[u8], scales: &[u8], e4m3: &[f32; 256], out: &mut [f32]) {
    let n = out.len();
    debug_assert_eq!(values.len(), n);
    debug_assert_eq!(scales.len() * 32, n);
    for ((&s, v), o) in scales.iter().zip(values.chunks_exact(32)).zip(out.chunks_exact_mut(32)) {
        let scale = e8m0_to_f32(s);
        for (x, &b) in o.iter_mut().zip(v) {
            *x = e4m3[b as usize] * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    fn bits(v: &Value) -> Vec<u32> {
        v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
    }

    fn fixtures() -> Value {
        serde_json::from_str(include_str!("../fixtures/decoders.json")).unwrap()
    }

    #[test]
    fn bf16_round_trip_and_ties_to_even() {
        for b in [0u16, 0x3F80, 0xBF80, 0x7F7F, 0x0001, 0x8000, 0x4049] {
            assert_eq!(f32_to_bf16(bf16_to_f32(b)), b);
        }
        // 1 + 2^-8 is halfway between 1 and 1 + 2^-7: ties to even (1.0).
        assert_eq!(round_bf16(1.0 + 1.0 / 256.0), 1.0);
        // 1 + 3·2^-8 is halfway between 1 + 2^-7 and 1 + 2^-6: ties to even (1 + 2^-6).
        assert_eq!(round_bf16(1.0 + 3.0 / 256.0), 1.0 + 1.0 / 64.0);
        assert_eq!(round_bf16(1.0 + 1.0 / 256.0 + 1e-6), 1.0 + 1.0 / 128.0);
        assert!(round_bf16(f32::NAN).is_nan());
        assert_eq!(round_bf16(f32::INFINITY), f32::INFINITY);
    }

    #[test]
    fn e4m3_values() {
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert_eq!(e4m3_to_f32(0xFE), -448.0);
        assert_eq!(e4m3_to_f32(0x08), 1.0 / 64.0); // smallest normal
        assert_eq!(e4m3_to_f32(0x01), 1.0 / 512.0); // smallest subnormal
        assert_eq!(e4m3_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        assert!(e4m3_to_f32(0x7F).is_nan() && e4m3_to_f32(0xFF).is_nan());
        // Every finite value is the sign · (1 + m/8) · 2^(e-7) of its fields.
        for b in 0..=255u8 {
            let v = e4m3_to_f32(b);
            if v.is_nan() {
                continue;
            }
            let (e, m) = (((b >> 3) & 15) as i32, (b & 7) as f64);
            let want = if e == 0 { m / 8.0 * 2f64.powi(-6) } else { (1.0 + m / 8.0) * 2f64.powi(e - 7) };
            assert_eq!(v.abs() as f64, want, "{b:#x}");
        }
    }

    #[test]
    fn e8m0_values() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(120), 1.0 / 128.0);
        assert_eq!(e8m0_to_f32(0) as f64, 2f64.powi(-127));
        assert!(e8m0_to_f32(255).is_nan());
    }

    /// The reference's own decoded values (mx.dequantize, float32), bit for bit.
    #[test]
    fn nvfp4_matches_the_reference_bit_for_bit() {
        let fx = fixtures();
        let cases = fx["nvfp4"].as_array().unwrap();
        assert!(cases.len() >= 60);
        let mut checked = 0;
        for c in cases {
            let amax = f32::from_bits(c["amax_bits"].as_u64().unwrap() as u32);
            let den = f32::from_bits(c["denominator_bits"].as_u64().unwrap() as u32);
            let g = nvfp4_global_scale(amax, den);
            assert_eq!(g.to_bits() as u64, c["global_scale_bits"].as_u64().unwrap(), "global scale {c}");
            for b in c["blocks"].as_array().unwrap() {
                let mut out = [0f32; 16];
                decode_nvfp4_row(&hex(b["codes"].as_str().unwrap()), &hex(b["scale"].as_str().unwrap()), g, &mut out);
                let got: Vec<u32> = out.iter().map(|x| x.to_bits()).collect();
                assert_eq!(got, bits(&b["expected_bits"]), "layer {} {} expert {} row {} block {}", c["layer"], c["tensor"], c["expert"], c["row"], b["block"]);
                checked += 16;
            }
            if let Some(full) = c.get("full_row") {
                let n = c["in_dims"].as_u64().unwrap() as usize;
                let mut out = vec![0f32; n];
                decode_nvfp4_row(&hex(full["codes"].as_str().unwrap()), &hex(full["scales"].as_str().unwrap()), g, &mut out);
                let got: Vec<u32> = out.iter().map(|x| x.to_bits()).collect();
                assert_eq!(got, bits(&full["expected_bits"]));
                checked += n;
            }
        }
        assert!(checked > 5000, "{checked}");
    }

    #[test]
    fn mxfp8_matches_the_reference_bit_for_bit() {
        let fx = fixtures();
        let t = e4m3_table();
        let cases = fx["mxfp8"].as_array().unwrap();
        assert!(cases.len() >= 24);
        for c in cases {
            for b in c["blocks"].as_array().unwrap() {
                let mut out = [0f32; 32];
                decode_mxfp8_row(&hex(b["values"].as_str().unwrap()), &hex(b["scale"].as_str().unwrap()), &t, &mut out);
                let got: Vec<u32> = out.iter().map(|x| x.to_bits()).collect();
                assert_eq!(got, bits(&b["expected_bits"]), "layer {} {} expert {} row {}", c["layer"], c["tensor"], c["expert"], c["row"]);
            }
            if let Some(full) = c.get("full_row") {
                let n = c["in_dims"].as_u64().unwrap() as usize;
                let mut out = vec![0f32; n];
                decode_mxfp8_row(&hex(full["values"].as_str().unwrap()), &hex(full["scales"].as_str().unwrap()), &t, &mut out);
                let got: Vec<u32> = out.iter().map(|x| x.to_bits()).collect();
                assert_eq!(got, bits(&full["expected_bits"]));
            }
        }
    }

    /// The order of the NVFP4 scale arithmetic matters: g · (1/2688) is a different f32 for many
    /// experts, and the fixtures include rows of such experts.
    #[test]
    fn the_fixtures_pin_the_scale_order() {
        let fx = fixtures();
        let split = fx["global_scale_order_split_experts"].as_array().unwrap();
        assert!(!split.is_empty());
        let differs = fx["nvfp4"].as_array().unwrap().iter().any(|c| {
            let g = f32::from_bits(c["global_scale_bits"].as_u64().unwrap() as u32);
            g / 2688.0 != g * (1.0 / 2688.0)
        });
        assert!(differs);
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h >> 15) as u32) << 31;
        let exp = ((h >> 10) & 0x1F) as i32;
        let man = (h & 0x03FF) as u32;
        if exp == 0 {
            if man == 0 {
                f32::from_bits(sign)
            } else {
                let s = if sign != 0 { -1.0f32 } else { 1.0f32 };
                s * (man as f32) * 2f32.powi(-24)
            }
        } else if exp == 31 {
            if man == 0 {
                f32::from_bits(sign | 0x7F80_0000)
            } else {
                f32::from_bits(sign | 0x7FC0_0000 | (man << 13))
            }
        } else {
            f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (man << 13))
        }
    }

    #[test]
    fn shader_e4m3_swar2_and_px_bf_formulas_match_bit_for_bit() {
        for s2 in 0u32..=0xFFFF {
            let p = (s2 & 0x00FF) | ((s2 & 0xFF00) << 8);
            let mag = p & 0x007F_007F;
            let nan = (mag + 0x0001_0001) & 0x0080_0080;
            let h2 = ((mag | nan) << 7) | ((p & 0x0080_0080) << 8);
            let got0 = f16_bits_to_f32(h2 as u16) * 256.0f32;
            let got1 = f16_bits_to_f32((h2 >> 16) as u16) * 256.0f32;
            let want0 = e4m3_to_f32((s2 & 0xFF) as u8);
            let want1 = e4m3_to_f32((s2 >> 8) as u8);
            if want0.is_nan() {
                assert!(got0.is_nan(), "expected NaN for low byte of {s2:#06x}, got {got0}");
            } else {
                assert_eq!(got0.to_bits(), want0.to_bits(), "low mismatch at {s2:#06x}");
            }
            if want1.is_nan() {
                assert!(got1.is_nan(), "expected NaN for high byte of {s2:#06x}, got {got1}");
            } else {
                assert_eq!(got1.to_bits(), want1.to_bits(), "high mismatch at {s2:#06x}");
            }
        }
        // Exhaustively verify `px_f32` and `px_bf_pair` bit formulas over all 65,536 BF16 bit patterns.
        for bf in 0u32..=0xFFFF {
            let lit = (bf & 0x7F) | ((bf >> 8) & 0x80);
            let exp = (bf >> 7) & 0xFF;
            let f_bits = ((lit & 0x7F) << 16) | ((lit & 0x80) << 24) | (exp << 23);
            assert_eq!(f_bits, bf << 16, "px_f32 mismatch for bf={bf:#06x}");
            let b0 = (lit & 0x7F) | ((lit & 0x80) << 8) | (exp << 7);
            assert_eq!(b0, bf, "px_bf_pair mismatch for bf={bf:#06x}");
        }
        // Verify specialized expert loop carried (row, c) and uniform-pass routing over all 32 lanes.
        for lane in 0u32..32 {
            // w13_nvfp4: cols = 2304, n32 = 72, 4 rows -> 9 passes (288 chunks)
            let (mut row, mut c) = (0u32, lane);
            for k in 0u32..9 {
                let f = 32 * k + lane;
                assert_eq!((row, c), (f / 72, f % 72));
                let routed = if k < 2 { 0 } else if k == 2 { if row == 0 { 0 } else { 1 } } else if k == 3 { 1 }
                    else if k == 4 { if row == 1 { 1 } else { 2 } } else if k == 5 { 2 }
                    else if k == 6 { if row == 2 { 2 } else { 3 } } else { 3 };
                assert_eq!(routed, f / 72);
                c += 32;
                if c >= 72 { c -= 72; row += 1; }
            }
            // w13_mxfp8: cols = 2304, n16 = 144, 2 rows -> 9 passes (288 chunks)
            let (mut row, mut c) = (0u32, lane);
            for k in 0u32..9 {
                let f = 32 * k + lane;
                assert_eq!((row, c), (f / 144, f % 144));
                let routed = if k < 4 { 0 } else if k == 4 { if row == 0 { 0 } else { 1 } } else { 1 };
                assert_eq!(routed, f / 144);
                c += 32;
                if c >= 144 { c -= 144; row += 1; }
            }
            // w2_nvfp4: cols = 1152, n32 = 36, 8 rows -> 9 passes (288 chunks)
            let (mut row, mut c) = (0u32, lane);
            for k in 0u32..9 {
                let f = 32 * k + lane;
                assert_eq!((row, c), (f / 36, f % 36));
                if k == 0 { assert_eq!(row, 0); }
                if k == 8 { assert_eq!(row, 7); }
                c += 32;
                if c >= 36 { c -= 36; row += 1; }
            }
            // w2_mxfp8: cols = 1152, n16 = 72, 8 rows -> 18 passes (576 chunks)
            let (mut row, mut c) = (0u32, lane);
            for k in 0u32..18 {
                let f = 32 * k + lane;
                assert_eq!((row, c), (f / 72, f % 72));
                if k < 2 { assert_eq!(row, 0); }
                if k >= 16 { assert_eq!(row, 7); }
                c += 32;
                if c >= 72 { c -= 72; row += 1; }
            }
        }
    }
}
