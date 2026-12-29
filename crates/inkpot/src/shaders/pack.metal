// ---------------------------------------------------------------------------------------------
// Lossless `.inkpack` BF16 matrices decoded inside the kernels that read them.
// Appended to inkpot.metal, prefill.metal and fused.metal (their helpers and structs are in scope).
//
// The codec is drinkme's BF16 exponent radix, profile sip (tier widths 3, 8), 1,024-weight blocks
// (crates/inkpot/src/pack/codec.rs). The decode is ported from drinkme's Metal GEMV,
// src/drinkme/metal/gemv_radix.py: rx_decode_chunk's sip path (the literal and tier-0 words of a
// lane read at once, the escape flags of 32 lanes by SWAR on the 96 code bits, the escape's rank by
// simd_prefix_exclusive_sum, the terminal exponents through rx_term_window's two-word window). What
// differs is the order of a block's weights (codec.rs, `stream_pos`): lane l's 32 stream weights
// are its chunks l, l + 32, l + 64, l + 96 of the block, the 8-weight chunks the BF16 kernels give
// lane l. So each packed kernel below multiplies the same weights in the same lanes in the same
// order as its BF16 twin and sums them the same way: its output is the twin's, bit for bit. A short
// block (a row's or segment's last, ≤ 256 weights here) gives lane l < m chunk l (m = its chunks).
//
// A coded matrix is bound as one buffer at its region in the pack: P[0..2) the tier-0 palette (7
// exponents and a zero byte), P[2] the word where the block streams start, P[3] blocks per row,
// P[4..] the word directory (a block's first word, from the streams' start). PAD words of zeros
// follow the streams, so the reads past a block (the terminal window, a short block's second code
// word) stay inside the region.

// The exponent of tier-0 code v (0..6; the escape, 7, reads the zero byte and is overwritten).
static inline uint px_exp(uint2 pal, uint v) {
    return extract_bits((v & 4u) ? pal.y : pal.x, 8u * (v & 3u), 8u);
}

// Whether lane i escaped: bit 3i of e2:e1:e0 (i is a constant once unrolled).
static inline uint px_esc(uint i, uint e0, uint e1, uint e2) {
    const uint bit = 3u * i;
    return ((bit < 32u ? e0 : (bit < 64u ? e1 : e2)) >> (bit & 31u)) & 1u;
}

// The terminal exponents of this lane's escaped weights (drinkme rx_term_window<SIP3>): they hold
// ranks r0, r0 + 1, …, consecutive bytes of the terminal stream at `spos`; two words read once when
// they hold them all, else a load per escaped weight. Same bytes either way.
template <uint NW>
static inline void px_term(device const uint *data, uint spos, uint r0, uint c, uint e0, uint e1, uint e2, thread uint (&ex)[NW]) {
    uint k = r0 & 3u;
    if (k + c <= 8u) {
        uint w0 = 0u, w1 = 0u;
        if (c != 0u) { w0 = data[spos + (r0 >> 2)]; w1 = data[spos + (r0 >> 2) + 1u]; }
        #pragma unroll
        for (uint i = 0u; i < NW; ++i) {
            if (px_esc(i, e0, e1, e2)) {
                ex[i] = (k < 4u ? (w0 >> (8u * k)) : (w1 >> (8u * (k - 4u)))) & 0xFFu;
                ++k;
            }
        }
    } else {
        uint r = r0;
        #pragma unroll
        for (uint i = 0u; i < NW; ++i) {
            if (px_esc(i, e0, e1, e2)) {
                ex[i] = (data[spos + (r >> 2)] >> (8u * (r & 3u))) & 0xFFu;
                ++r;
            }
        }
    }
}

// The 24 code bits of 8 lanes (bits 3i..3i + 2): escape flags at bit 3i (code 7: all three set).
static inline uint px_esc24(uint v) { return v & (v >> 1) & (v >> 2) & 0x249249u; }

// Lane `lane`'s 32 weights of the full block at stream word `pos` (every lane of the simdgroup
// calls it with the same block): lw the 8 literal words, ex the 32 exponents.
static inline void px_full(device const uint *data, uint pos, uint lane, uint2 pal, thread uint (&lw)[8], thread uint (&ex)[32]) {
    const device packed_uint4 *L = (const device packed_uint4 *)(data + pos + 8u * lane);
    const uint4 la = uint4(L[0]), lb = uint4(L[1]);
    lw[0] = la.x; lw[1] = la.y; lw[2] = la.z; lw[3] = la.w;
    lw[4] = lb.x; lw[5] = lb.y; lw[6] = lb.z; lw[7] = lb.w;
    const uint cpos = pos + 256u;
    const uint3 c3 = uint3(*((const device packed_uint3 *)(data + cpos + 3u * lane)));
    const uint cw[3] = {c3.x, c3.y, c3.z};
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        const uint bit = 3u * i, sh = bit & 31u;
        uint v;
        if (sh + 3u > 32u) {
            v = ((cw[bit >> 5] >> sh) | (cw[(bit >> 5) + 1u] << (32u - sh))) & 7u;
        } else {
            v = extract_bits(cw[bit >> 5], sh, 3u);
        }
        ex[i] = px_exp(pal, v);
    }
    const uint c0 = cw[0], c1 = cw[1], c2 = cw[2];
    const uint e0 = c0 & ((c0 >> 1) | (c1 << 31)) & ((c0 >> 2) | (c1 << 30)) & 0x49249249u;
    const uint e1 = c1 & ((c1 >> 1) | (c2 << 31)) & ((c1 >> 2) | (c2 << 30)) & 0x92492492u;
    const uint e2 = c2 & (c2 >> 1) & (c2 >> 2) & 0x24924924u;
    const uint c = popcount(e0) + popcount(e1) + popcount(e2);
    const uint r0 = simd_prefix_exclusive_sum(c);
    px_term<32>(data, cpos + 96u, r0, c, e0, e1, e2, ex);
}

// Lane `sub`'s chunk of the short block of n weights (n ≤ 256, m = n / 8 chunks) at `pos`; `on`:
// it has one (sub < m). The escape ranks are scanned over groups of G lanes (G a power of two ≤ 32:
// one block per group; G = 32 for a row's tail). Every lane of the simdgroup calls it.
static inline void px_short(device const uint *data, uint pos, uint n, uint sub, uint lane, uint G, uint2 pal,
                            thread uint (&lw)[2], thread uint (&ex)[8], thread bool &on) {
    const uint m = n >> 3;
    on = sub < m;
    uint v = 0u;
    lw[0] = 0u;
    lw[1] = 0u;
    if (on) {
        lw[0] = data[pos + 2u * sub];
        lw[1] = data[pos + 2u * sub + 1u];
        const uint b = 24u * sub, w = pos + (n >> 2) + (b >> 5), s = b & 31u;
        const uint lo = data[w];
        v = s > 8u ? ((lo >> s) | (data[w + 1u] << (32u - s))) : (lo >> s);
        v &= 0xFFFFFFu;
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) ex[i] = px_exp(pal, (v >> (3u * i)) & 7u);
    const uint e = px_esc24(v);
    const uint c = popcount(e);
    uint pre = simd_prefix_exclusive_sum(c);
    pre -= simd_shuffle(pre, (ushort)(lane & ~(G - 1u)));
    px_term<8>(data, pos + (n >> 2) + ((3u * n + 31u) >> 5), pre, c, e, 0u, 0u, ex);
}

// Weight i of a lane: the literal byte (sign at bit 7, 7 mantissa bits) and the exponent (`0..255`),
// as the f32 the BF16 pattern widens to. `px_w4` unpacks all four literal bytes of `lw[i >> 2]` at
// once via sub-register `uchar4` instead of repeating shift/mask pairs per weight.
#define PX_LIT(lw, i) (((lw)[(i) >> 2] >> (8u * ((i) & 3u))) & 0xFFu)
static inline float px_f32(uint lit, uint exp) {
    return as_type<float>(((lit & 0x7Fu) << 16) | ((lit & 0x80u) << 24) | (exp << 23));
}
static inline float4 px_w4(uint w, uint e0, uint e1, uint e2, uint e3) {
    const uchar4 b = as_type<uchar4>(w);
    return float4(px_f32(uint(b.x), e0), px_f32(uint(b.y), e1), px_f32(uint(b.z), e2), px_f32(uint(b.w), e3));
}
#define PX_F32(lw, ex, i) px_f32(PX_LIT(lw, i), (ex)[i])
#define PX_W4(lw, ex, i) px_w4((lw)[(i) >> 2], (ex)[i], (ex)[(i) + 1u], (ex)[(i) + 2u], (ex)[(i) + 3u])

// The x side of a row's dot for chunk c (its two float4s), as each BF16 kernel forms it.
struct XPlain {
    device const float4 *x;
    float4 a(uint c) const { return x[2 * c]; }
    float4 b(uint c) const { return x[2 * c + 1]; }
};
// w · (s · n): the weighted norm taken on the fly (gemv_multi, norm_gemv).
struct XNormW {
    device const float4 *s4;
    device const uint2 *wn4;
    float n;
    float4 a(uint c) const { return bf16x4(wn4[2 * c]) * (s4[2 * c] * n); }
    float4 b(uint c) const { return bf16x4(wn4[2 * c + 1]) * (s4[2 * c + 1] * n); }
};
// [rms(x), rms(m)] (ctl_down): the first h8 chunks from x, the rest from m.
struct XCtl {
    device const float4 *x4;
    device const float4 *m4;
    uint h8;
    float nx, nm;
    float4 a(uint c) const {
        const bool second = c >= h8;
        const uint cc = second ? c - h8 : c;
        const float n = second ? nm : nx;
        return (second ? m4[2 * cc] : x4[2 * cc]) * n;
    }
    float4 b(uint c) const {
        const bool second = c >= h8;
        const uint cc = second ? c - h8 : c;
        const float n = second ? nm : nx;
        return (second ? m4[2 * cc + 1] : x4[2 * cc + 1]) * n;
    }
};

// A lane's share of one row segment's dot (the segment's blocks from directory entry gb0, `len`
// weights, its first chunk c0): the BF16 kernels' `for (c = c0 + lane; …; c += 32) acc += …`, the
// chunks in the same order, each the same expression.
template <typename X>
static inline float px_dot(device const uint *P, uint gb0, uint len, uint c0, uint lane, X xs) {
    device const uint *data = P + P[2];
    device const uint *dir = P + 4;
    const uint2 pal = uint2(P[0], P[1]);
    float acc = 0.0f;
    const uint nfull = len >> 10, tail = len & 1023u;
    uint lw[8];
    uint ex[32];
    for (uint b = 0; b < nfull; ++b) {
        px_full(data, dir[gb0 + b], lane, pal, lw, ex);
        #pragma unroll
        for (uint q = 0; q < 4u; ++q) {
            const uint c = c0 + 128u * b + lane + 32u * q;
            acc += dot(PX_W4(lw, ex, 8u * q), xs.a(c)) + dot(PX_W4(lw, ex, 8u * q + 4u), xs.b(c));
        }
    }
    if (tail != 0u) {
        uint sl[2];
        uint se[8];
        bool on;
        px_short(data, dir[gb0 + nfull], tail, lane, lane, 32u, pal, sl, se, on);
        if (on) {
            const uint c = c0 + 128u * nfull + lane;
            acc += dot(PX_W4(sl, se, 0u), xs.a(c)) + dot(PX_W4(sl, se, 4u), xs.b(c));
        }
    }
    return acc;
}

// ---------------------------------------------------------------------------------------------
// Decode kernels, each its BF16 twin with the weights decoded.

// gemv_bf16 (the head, with its cap).
kernel void gemv_px(constant GemvP &p [[buffer(0)]], device float *A [[buffer(1)]],
                    device const uint *P [[buffer(2)]], TG_IDS) {
    const uint r = tg * nsg + sgi;
    if (r >= p.rows) return;
    XPlain xs = {(device const float4 *)(A + p.x)};
    float acc = px_dot(P, r * P[3], p.cols, 0u, lane, xs);
    acc = simd_sum(acc);
    if (lane == 0) A[p.y + r] = p.cap > 0.0f ? safe_tanh_div(acc, p.cap) * p.cap : acc;
}

// gemv_multi with job j's matrix coded when bit j of `packed` is set.
struct GemvMPx { uint cols, n; uint start[9]; uint rows[8]; uint src[8]; uint x[8]; uint y[8]; uint wsel[8]; float eps; uint packed; };

kernel void gemv_multi_px(constant GemvMPx &p [[buffer(0)]], device float *A [[buffer(1)]],
                          device const ushort *W0 [[buffer(2)]], device const ushort *W1 [[buffer(3)]],
                          device const ushort *W2 [[buffer(4)]], device const ushort *W3 [[buffer(5)]],
                          device const ushort *W4 [[buffer(6)]], device const ushort *W5 [[buffer(7)]],
                          device const ushort *W6 [[buffer(8)]], device const ushort *W7 [[buffer(9)]],
                          device const ushort *N0 [[buffer(10)]], device const ushort *N1 [[buffer(11)]],
                          device const ushort *N2 [[buffer(12)]], TG_IDS) {
    threadgroup float sh[33];
    const uint r0 = tg * nsg;
    if (r0 >= p.start[p.n]) return;
    uint j = 0;
    while (j + 1 < p.n && r0 >= p.start[j + 1]) ++j;
    device const ushort *wn = p.wsel[j] == 0 ? N0 : (p.wsel[j] == 1 ? N1 : N2);
    device const float *s = A + p.src[j];
    float ss = 0.0f;
    for (uint c = tid; c < p.cols; c += ntg) ss += s[c] * s[c];
    const float n = 1.0f / sqrt(tg_sum(ss, sh, sgi, nsg, lane) / float(p.cols) + p.eps);
    if (r0 == p.start[j]) {
        for (uint c = tid; c < p.cols; c += ntg) A[p.x[j] + c] = bf(wn[c]) * (s[c] * n);
    }
    const uint rr = r0 + sgi - p.start[j];
    if (rr >= p.rows[j]) return;
    device const ushort *W = j == 0 ? W0 : j == 1 ? W1 : j == 2 ? W2 : j == 3 ? W3 : j == 4 ? W4 : j == 5 ? W5 : j == 6 ? W6 : W7;
    device const float4 *s4 = (device const float4 *)s;
    device const uint2 *wn4 = (device const uint2 *)wn;
    float acc = 0.0f;
    if ((p.packed >> j) & 1u) {
        device const uint *P = (device const uint *)W;
        XNormW xs = {s4, wn4, n};
        acc = px_dot(P, rr * P[3], p.cols, 0u, lane, xs);
    } else {
        device const uint4 *w = (device const uint4 *)(W + ulong(rr) * p.cols);
        const uint n8 = p.cols / 8;
        for (uint c = lane; c < n8; c += 32) {
            const uint4 v = w[c];
            const float4 a = bf16x4(wn4[2 * c]) * (s4[2 * c] * n), b = bf16x4(wn4[2 * c + 1]) * (s4[2 * c + 1] * n);
            acc += dot(bf16x4(v.xy), a) + dot(bf16x4(v.zw), b);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) A[p.y[j] + rr] = acc;
}

// ctl_down with controller j's down projection coded when bit j of `packed` is set: segments of a
// quarter of the row (2d / 4 columns), one per simdgroup of the four a row takes.
struct CtlDownPx { uint d, rank, jobs; uint x[3], m[3], cat[3], s[3]; float eps; uint packed; };

kernel void ctl_down_px(constant CtlDownPx &p [[buffer(0)]], device float *A [[buffer(1)]],
                        device const ushort *W0 [[buffer(2)]], device const ushort *W1 [[buffer(3)]],
                        device const ushort *W2 [[buffer(4)]], TG_IDS) {
    threadgroup float sh[33];
    threadgroup float part[8];
    const uint per_job = p.rank / 2, job = tg / per_job, jt = tg % per_job;
    if (job >= p.jobs) return;
    device const ushort *W = job == 0 ? W0 : (job == 1 ? W1 : W2);
    device const float *x = A + p.x[job];
    device const float *m = A + p.m[job];
    float sx = 0.0f, sm = 0.0f;
    for (uint c = tid; c < p.d; c += ntg) sx += x[c] * x[c];
    const float nx = 1.0f / sqrt(tg_sum(sx, sh, sgi, nsg, lane) / float(p.d) + p.eps);
    for (uint c = tid; c < p.d; c += ntg) sm += m[c] * m[c];
    const float nm = 1.0f / sqrt(tg_sum(sm, sh, sgi, nsg, lane) / float(p.d) + p.eps);
    if (jt == 0) {
        for (uint c = tid; c < p.d; c += ntg) {
            A[p.cat[job] + c] = x[c] * nx;
            A[p.cat[job] + p.d + c] = m[c] * nm;
        }
    }
    const uint r = 2 * jt + sgi / 4, qtr = sgi % 4;
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *m4 = (device const float4 *)m;
    const uint h8 = p.d / 8, per = 2 * h8 / 4;
    float acc = 0.0f;
    if (r < p.rank) {
        if ((p.packed >> job) & 1u) {
            device const uint *P = (device const uint *)W;
            const uint bps = (8u * per + 1023u) >> 10;
            XCtl xs = {x4, m4, h8, nx, nm};
            acc = px_dot(P, r * P[3] + qtr * bps, 8u * per, qtr * per, lane, xs);
        } else {
            device const uint4 *w = (device const uint4 *)(W + ulong(r) * 2 * p.d);
            for (uint c = qtr * per + lane; c < (qtr + 1) * per; c += 32) {
                const uint4 v = w[c];
                const bool second = c >= h8;
                const uint cc = second ? c - h8 : c;
                const float n = second ? nm : nx;
                const float4 a = (second ? m4[2 * cc] : x4[2 * cc]) * n, b = (second ? m4[2 * cc + 1] : x4[2 * cc + 1]) * n;
                acc += dot(bf16x4(v.xy), a) + dot(bf16x4(v.zw), b);
            }
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) part[sgi] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qtr == 0 && lane == 0 && r < p.rank) A[p.s[job] + r] = ((part[sgi] + part[sgi + 1]) + part[sgi + 2]) + part[sgi + 3];
}

// ctl_out with controller j's forget (bit 2j of `packed`) and gain (bit 2j + 1) coded: a row of
// `rank` columns is one short block, its rank / 8 chunks on the L lanes the channel takes.
struct CtlOutPx { uint d, rank, jobs, tgs; uint s[3], f[3], g[3], x[3], m[3], out[3]; uint packed; };

static inline float ctl_proj(device const ushort *W, bool coded, uint c, uint ok, uint rank, uint part, uint lane, uint L,
                             device const float4 *s4) {
    if (coded) {
        device const uint *P = (device const uint *)W;
        uint lw[2];
        uint ex[8];
        bool on;
        px_short(P + P[2], P[4 + (ok ? c : 0u)], ok ? rank : 0u, part, lane, L, uint2(P[0], P[1]), lw, ex, on);
        return on ? dot(PX_W4(lw, ex, 0u), s4[2 * part]) + dot(PX_W4(lw, ex, 4u), s4[2 * part + 1]) : 0.0f;
    }
    if (!ok) return 0.0f;
    const uint4 v = ((device const uint4 *)(W + ulong(c) * rank))[part];
    return dot(bf16x4(v.xy), s4[2 * part]) + dot(bf16x4(v.zw), s4[2 * part + 1]);
}

kernel void ctl_out_px(constant CtlOutPx &p [[buffer(0)]], device float *A [[buffer(1)]],
                       device const ushort *F0 [[buffer(2)]], device const ushort *G0 [[buffer(3)]],
                       device const ushort *F1 [[buffer(4)]], device const ushort *G1 [[buffer(5)]],
                       device const ushort *F2 [[buffer(6)]], device const ushort *G2 [[buffer(7)]], TG_IDS) {
    const uint job = tg / p.tgs;
    if (job >= p.jobs) return;
    device const ushort *F = job == 0 ? F0 : (job == 1 ? F1 : F2);
    device const ushort *G = job == 0 ? G0 : (job == 1 ? G1 : G2);
    const uint L = p.rank / 8;
    const uint per = 32 / L;
    const uint c = ((tg % p.tgs) * nsg + sgi) * per + lane / L, part = lane % L;
    device const float4 *s4 = (device const float4 *)(A + p.s[job]);
    const uint ok = c < p.d;
    float f = ctl_proj(F, (p.packed >> (2 * job)) & 1u, c, ok, p.rank, part, lane, L, s4);
    float g = ctl_proj(G, (p.packed >> (2 * job + 1)) & 1u, c, ok, p.rank, part, lane, L, s4);
    for (uint off = 1; off < L; off <<= 1) {
        f += simd_shuffle_xor(f, off);
        g += simd_shuffle_xor(g, off);
    }
    if (c < p.d && part == 0) {
        A[p.f[job] + c] = f;
        A[p.g[job] + c] = g;
        A[p.out[job] + c] = (1.0f - safe_tanh(f)) * A[p.x[job] + c] + safe_tanh(g) * A[p.m[job] + c];
    }
}

// gemv_conv (o, the post-attention convolution, the residual).
kernel void gemv_conv_px(constant GemvConvP &p [[buffer(0)]], device float *A [[buffer(1)]],
                         device const uint *P [[buffer(2)]], device const ushort *taps [[buffer(3)]],
                         device float *S [[buffer(9)]], TG_IDS) {
    const uint r = tg * nsg + sgi;
    if (r >= p.rows) return;
    XPlain xs = {(device const float4 *)(A + p.x)};
    float acc = px_dot(P, r * P[3], p.cols, 0u, lane, xs);
    acc = simd_sum(acc);
    if (lane != 0) return;
    A[p.y + r] = acc;
    const uint c = p.rows;
    const float x0 = S[p.s_in + r], x1 = S[p.s_in + c + r], x2 = S[p.s_in + 2 * c + r];
    device const ushort *t = taps + r * 4;
    float s = 0.0f;
    s = fma(bf(t[0]), x0, s);
    s = fma(bf(t[1]), x1, s);
    s = fma(bf(t[2]), x2, s);
    s = fma(bf(t[3]), acc, s);
    const float y = (s + acc) / p.div;
    A[p.yc + r] = y;
    if (p.has_resid) A[p.sum + r] = A[p.resid + r] + y;
    S[p.s_out + r] = x1;
    S[p.s_out + c + r] = x2;
    S[p.s_out + 2 * c + r] = acc;
}

// norm_gemv (the MLP norm and the router).
kernel void norm_gemv_px(constant NormGemvP &p [[buffer(0)]], device float *A [[buffer(1)]],
                         device const uint *P [[buffer(2)]], device const ushort *wn [[buffer(3)]], TG_IDS) {
    threadgroup float sh[33];
    device const float *x = A + p.src;
    float ss = 0.0f;
    for (uint c = tid; c < p.d; c += ntg) ss += x[c] * x[c];
    const float n = 1.0f / sqrt(tg_sum(ss, sh, sgi, nsg, lane) / float(p.d) + p.eps);
    if (tg == 0) {
        for (uint c = tid; c < p.d; c += ntg) A[p.x + c] = bf(wn[c]) * (x[c] * n);
    }
    const uint r = tg * nsg + sgi;
    if (r >= p.rows) return;
    XNormW xs = {(device const float4 *)x, (device const uint2 *)wn, n};
    float acc = px_dot(P, r * P[3], p.d, 0u, lane, xs);
    acc = simd_sum(acc);
    if (lane == 0) A[p.y + r] = acc;
}

// One row of a coded matrix (whole-row segments) into threadgroup memory as f32, simdgroup s
// taking blocks s, s + nsg, …: what the embedding kernels read instead of the BF16 row.
static inline void px_row_tg(device const uint *P, uint row, uint cols, uint sgi, uint nsg, uint lane, threadgroup float *out) {
    device const uint *data = P + P[2];
    const uint NB = P[3];
    const uint2 pal = uint2(P[0], P[1]);
    for (uint b = sgi; b < NB; b += nsg) {
        const uint pos = P[4 + row * NB + b], c0 = b * 1024u, n = min(1024u, cols - c0);
        if (n == 1024u) {
            uint lw[8];
            uint ex[32];
            px_full(data, pos, lane, pal, lw, ex);
            #pragma unroll
            for (uint q = 0; q < 4u; ++q)
                #pragma unroll
                for (uint e = 0; e < 8u; ++e) out[c0 + 8u * (lane + 32u * q) + e] = PX_F32(lw, ex, 8u * q + e);
        } else {
            uint lw[2];
            uint ex[8];
            bool on;
            px_short(data, pos, n, lane, lane, 32u, pal, lw, ex, on);
            if (on) {
                #pragma unroll
                for (uint e = 0; e < 8u; ++e) out[c0 + 8u * lane + e] = PX_F32(lw, ex, e);
            }
        }
    }
}

#define PX_EMB_MAX 4096

// embed: the token's row decoded into threadgroup memory, then the same norm.
kernel void embed_px(constant EmbedP &p [[buffer(0)]], device float *A [[buffer(1)]],
                     device const uint *P [[buffer(2)]], device const ushort *w [[buffer(3)]],
                     device const uint *I [[buffer(8)]], TG_IDS) {
    threadgroup float s[33];
    threadgroup float row[PX_EMB_MAX];
    px_row_tg(P, I[p.tok], p.d, sgi, nsg, lane, row);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0.0f;
    for (uint c = tid; c < p.d; c += ntg) { const float x = row[c]; ss += x * x; }
    const float n = 1.0f / sqrt(tg_sum(ss, s, sgi, nsg, lane) / float(p.d) + p.eps);
    for (uint c = tid; c < p.d; c += ntg) A[p.out + c] = bf(w[c]) * (row[c] * n);
}

// pf_embed: as embed_px, one threadgroup per row of the chunk.
kernel void pf_embed_px(constant EmbedP &p [[buffer(0)]], device float *A [[buffer(1)]],
                        device const uint *P [[buffer(2)]], device const ushort *w [[buffer(3)]],
                        device const uint *I [[buffer(8)]], TG_IDS) {
    threadgroup float s[33];
    threadgroup float row[PX_EMB_MAX];
    px_row_tg(P, I[p.tok + tg], p.d, sgi, nsg, lane, row);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *out = A + p.out + tg * p.d;
    float ss = 0.0f;
    for (uint c = tid; c < p.d; c += ntg) { const float x = row[c]; ss += x * x; }
    const float n = 1.0f / sqrt(tg_sum(ss, s, sgi, nsg, lane) / float(p.d) + p.eps);
    for (uint c = tid; c < p.d; c += ntg) out[c] = bf(w[c]) * (row[c] * n);
}

// ---------------------------------------------------------------------------------------------
// The prefill GEMM over a coded matrix: pf_gemm_bf16 (gemm_tile<64, 64, 32, 2, 2, 2>) with the W
// tile decoded from the pack instead of widened from BF16. The tile's values are the same f32s in
// the same places, and the products and their order are the twin's code, so Y is the same bits.
//
// A K step of 32 columns lies in one block of every row (`seg` a multiple of 32, or K ≤ 32), at
// the block's chunks cb0..cb0 + 3: in a full block lanes cb % 32 at their chunk cb / 32, in a short
// one lanes cb. A weight that escaped to the terminal tier needs its rank in the block: `rk` holds,
// per tile row, the escapes before each lane's chunks (a simdgroup scan per row, made when a step
// starts a block), and the lane's earlier chunks' escapes are counted from its own code words.
struct PfGemmPx { uint M, N, K, x, ldx, y, ldy; float cap; uint seg; };

// The raw words of one chunk (prefetched a step ahead): two literal words, the lane's three code
// words (a full block) or the two holding the chunk's 24 bits (a short one), the block's first word.
struct PxRaw { uint l0, l1, c0, c1, c2, pos; };

static inline PxRaw px_gload(device const uint *data, device const uint *dir, uint gb, bool full, uint cb, uint blen) {
    PxRaw w;
    w.pos = dir[gb];
    if (full) {
        const uint L = cb & 31u, q = cb >> 5;
        w.l0 = data[w.pos + 8u * L + 2u * q];
        w.l1 = data[w.pos + 8u * L + 2u * q + 1u];
        const uint cp = w.pos + 256u + 3u * L;
        w.c0 = data[cp];
        w.c1 = data[cp + 1u];
        w.c2 = data[cp + 2u];
    } else {
        w.l0 = data[w.pos + 2u * cb];
        w.l1 = data[w.pos + 2u * cb + 1u];
        const uint b = 24u * cb, cp = w.pos + (blen >> 2) + (b >> 5);
        w.c0 = data[cp];
        w.c1 = data[cp + 1u];
        w.c2 = 0u;
    }
    return w;
}

// The chunk's 8 weights as f32 (the escapes' exponents read from the terminal stream).
static inline void px_gdecode(device const uint *data, PxRaw w, bool full, uint cb, uint blen, uint2 pal, uint rank_lane,
                              thread float (&out)[8]) {
    uint v, before = 0u;
    if (full) {
        const uint q = cb >> 5;
        const uint v0 = w.c0 & 0xFFFFFFu, v1 = ((w.c0 >> 24) | (w.c1 << 8)) & 0xFFFFFFu;
        const uint v2 = ((w.c1 >> 16) | (w.c2 << 16)) & 0xFFFFFFu, v3 = w.c2 >> 8;
        v = q == 0u ? v0 : (q == 1u ? v1 : (q == 2u ? v2 : v3));
        before = (q > 0u ? popcount(px_esc24(v0)) : 0u) + (q > 1u ? popcount(px_esc24(v1)) : 0u) + (q > 2u ? popcount(px_esc24(v2)) : 0u);
    } else {
        const uint s = (24u * cb) & 31u;
        v = (s > 8u ? ((w.c0 >> s) | (w.c1 << (32u - s))) : (w.c0 >> s)) & 0xFFFFFFu;
    }
    const uint spos = w.pos + (blen >> 2) + ((3u * blen + 31u) >> 5);
    uint r = rank_lane + before;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint code = (v >> (3u * i)) & 7u;
        uint e;
        if (code == 7u) {
            e = (data[spos + (r >> 2)] >> (8u * (r & 3u))) & 0xFFu;
            ++r;
        } else {
            e = px_exp(pal, code);
        }
        const uint lit = ((i < 4u ? w.l0 : w.l1) >> (8u * (i & 3u))) & 0xFFu;
        out[i] = as_type<float>(((lit & 0x7Fu) << 16) | ((lit & 0x80u) << 24) | (e << 23));
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void pf_gemm_px(constant PfGemmPx &p [[buffer(0)]], device float *A [[buffer(1)]],
                 device const uint *P [[buffer(2)]], uint2 tgp [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BM = 64, BN = 64, BK = 32, WN = 2, NT = 128, BKP = BK + 4, BNP = BN + 4;
    constexpr uint TM = 32, TN = 32, FM = TM / 8, FN = TN / 8;
    constexpr uint XN = BM * BK / 4, WN8 = BN * BK / 8;
    constexpr uint XV = (XN + NT - 1) / NT, WV = (WN8 + NT - 1) / NT;
    threadgroup float xs[BM * BKP];
    threadgroup float ws[BNP * BKP];
    threadgroup ushort rk[BN * 32];
    device const uint *data = P + P[2];
    device const uint *dir = P + 4;
    const uint NB = P[3];
    const uint2 pal = uint2(P[0], P[1]);
    const uint bps = (p.seg + 1023u) >> 10;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint sm = (sgi / WN) * TM, sn = (sgi % WN) * TN;
    float2 acc[FM][FN];
    #pragma unroll
    for (uint i = 0; i < FM; ++i)
        #pragma unroll
        for (uint j = 0; j < FN; ++j) acc[i][j] = float2(0.0f);
    float4 xr[XV];
    PxRaw wr[WV];
    #pragma unroll
    for (uint u = 0; u < XV; ++u) {
        const uint i = tid + u * NT, r = i / (BK / 4), c = (i % (BK / 4)) * 4;
        const uint m = m0 + r, k = c;
        xr[u] = (i < XN && m < p.M && k < p.K) ? *(device const float4 *)(A + p.x + ulong(m) * p.ldx + k) : float4(0.0f);
    }
    // This step's block in every row: (segment, block in it), its length, the step's first chunk.
    uint gbr = 0, blen = 0, cb0 = 0;
    bool full = false;
    #define PX_STEP_GEOM(k0)                                                                                  \
    {                                                                                                         \
        const uint s_ = (k0) / p.seg, ks_ = (k0) % p.seg, bi_ = ks_ >> 10;                                    \
        gbr = s_ * bps + bi_;                                                                                 \
        blen = min(1024u, p.seg - (bi_ << 10));                                                               \
        cb0 = (ks_ & 1023u) >> 3;                                                                             \
        full = blen == 1024u;                                                                                 \
    }
    PX_STEP_GEOM(0u)
    #pragma unroll
    for (uint u = 0; u < WV; ++u) {
        const uint i = tid + u * NT, r = i / (BK / 8), c = (i % (BK / 8)) * 8;
        const uint n = n0 + r, k = c;
        if (i < WN8 && n < p.N && k < p.K) wr[u] = px_gload(data, dir, n * NB + gbr, full, cb0 + c / 8, blen);
    }
    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        if (((k0 % p.seg) & 1023u) == 0u) {
            // A new block in every row: the escapes before each lane's chunks.
            for (uint i = 0; i < BN / 4; ++i) {
                const uint r = (BN / 4) * sgi + i, n = n0 + r;
                uint cnt = 0u;
                if (n < p.N) {
                    const uint pos = dir[n * NB + gbr];
                    if (full) {
                        const uint cp = pos + 256u + 3u * lane;
                        const uint c0 = data[cp], c1 = data[cp + 1u], c2 = data[cp + 2u];
                        const uint e0 = c0 & ((c0 >> 1) | (c1 << 31)) & ((c0 >> 2) | (c1 << 30)) & 0x49249249u;
                        const uint e1 = c1 & ((c1 >> 1) | (c2 << 31)) & ((c1 >> 2) | (c2 << 30)) & 0x92492492u;
                        const uint e2 = c2 & (c2 >> 1) & (c2 >> 2) & 0x24924924u;
                        cnt = popcount(e0) + popcount(e1) + popcount(e2);
                    } else if (lane < (blen >> 3)) {
                        const uint b = 24u * lane, w = pos + (blen >> 2) + (b >> 5), s = b & 31u;
                        const uint lo = data[w];
                        const uint v = (s > 8u ? ((lo >> s) | (data[w + 1u] << (32u - s))) : (lo >> s)) & 0xFFFFFFu;
                        cnt = popcount(px_esc24(v));
                    }
                }
                rk[r * 32 + lane] = ushort(simd_prefix_exclusive_sum(cnt));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint u = 0; u < XV ; ++u) {
            const uint i = tid + u * NT, r = i / (BK / 4), c = (i % (BK / 4)) * 4;
            if (i < XN) *(threadgroup float4 *)(xs + r * BKP + c) = xr[u];
        }
        #pragma unroll
        for (uint u = 0; u < WV ; ++u) {
            const uint i = tid + u * NT, r = i / (BK / 8), c = (i % (BK / 8)) * 8;
            if (i < WN8) {
                const uint n = n0 + r, k = k0 + c;
                float wv[8];
                if (n < p.N && k < p.K) {
                    const uint cb = cb0 + c / 8;
                    px_gdecode(data, wr[u], full, cb, blen, pal, rk[r * 32 + (full ? (cb & 31u) : cb)], wv);
                } else {
                    #pragma unroll
                    for (uint e = 0; e < 8u; ++e) wv[e] = 0.0f;
                }
                #pragma unroll
                for (uint e = 0; e < 8u; ++e) ws[(c + e) * BNP + r] = wv[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k1 = k0 + BK;
        if (k1 < p.K ) {
            #pragma unroll
            for (uint u = 0; u < XV; ++u) {
                const uint i = tid + u * NT, r = i / (BK / 4), c = (i % (BK / 4)) * 4;
                const uint m = m0 + r, k = k1 + c;
                xr[u] = (i < XN && m < p.M && k < p.K) ? *(device const float4 *)(A + p.x + ulong(m) * p.ldx + k) : float4(0.0f);
            }
            PX_STEP_GEOM(k1)
            #pragma unroll
            for (uint u = 0; u < WV; ++u) {
                const uint i = tid + u * NT, r = i / (BK / 8), c = (i % (BK / 8)) * 8;
                const uint n = n0 + r, k = k1 + c;
                if (i < WN8 && n < p.N && k < p.K) wr[u] = px_gload(data, dir, n * NB + gbr, full, cb0 + c / 8, blen);
            }
        }
#pragma unroll
        for (uint kk = 0; kk < BK; kk += 8) {
            float2 a[FM], b[FN];
#pragma unroll
            for (uint i = 0; i < FM; ++i) a[i] = fload(xs + (sm + 8 * i) * BKP + kk, BKP, false);
#pragma unroll
            for (uint j = 0; j < FN; ++j) b[j] = fload(ws + kk * BNP + sn + 8 * j, BNP, false);
#pragma unroll
            for (uint i = 0; i < FM; ++i)
#pragma unroll
                for (uint j = 0; j < FN; ++j) fmma(acc[i][j], a[i], b[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef PX_STEP_GEOM
    const uint er = mrow(lane), ec = mcol(lane);
    #pragma unroll
    for (uint i = 0; i < FM; ++i) {
        const uint m = m0 + sm + 8 * i + er;
        if (m >= p.M) continue;
        device float *y = A + p.y + ulong(m) * p.ldy;
        #pragma unroll
        for (uint j = 0; j < FN; ++j) {
            const uint n = n0 + sn + 8 * j + ec;
            const float2 v = acc[i][j];
            #pragma unroll
            for (uint e = 0; e < 2; ++e) {
                if (n + e < p.N) y[n + e] = p.cap > 0.0f ? safe_tanh_div(v[e], p.cap) * p.cap : v[e];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Tests only: every block of a coded matrix decoded back to BF16 patterns (row-major), a
// threadgroup of one simdgroup per block.
struct PxDecP { uint rows, cols, seg; };

kernel void px_decode_rows(constant PxDecP &p [[buffer(0)]], device ushort *out [[buffer(1)]],
                           device const uint *P [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    device const uint *data = P + P[2];
    const uint NB = P[3], bps = (p.seg + 1023u) >> 10;
    const uint row = tg / NB, b = tg % NB;
    if (row >= p.rows) return;
    const uint c0 = (b / bps) * p.seg + (b % bps) * 1024u, n = min(1024u, p.seg - (b % bps) * 1024u);
    const uint2 pal = uint2(P[0], P[1]);
    device ushort *o = out + ulong(row) * p.cols;
    const uint pos = P[4 + tg];
    if (n == 1024u) {
        uint lw[8];
        uint ex[32];
        px_full(data, pos, lane, pal, lw, ex);
        for (uint q = 0; q < 4u; ++q)
            for (uint e = 0; e < 8u; ++e) o[c0 + 8u * (lane + 32u * q) + e] = ushort(as_type<uint>(PX_F32(lw, ex, 8u * q + e)) >> 16);
    } else {
        uint lw[2];
        uint ex[8];
        bool on;
        px_short(data, pos, n, lane, lane, 32u, pal, lw, ex, on);
        if (on) {
            for (uint e = 0; e < 8u; ++e) o[c0 + 8u * lane + e] = ushort(as_type<uint>(PX_F32(lw, ex, e)) >> 16);
        }
    }
}
