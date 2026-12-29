// inkpot M1b: the forward pass of Inkling 2 Mini on the GPU, one token at a time, f32 activations.
//
// Written for inkpot from docs/MODEL.md (the definition in prose) and M0's probe
// (shaders/bandwidth.metal: a simdgroup per row, 16-byte loads, simd_sum). No other engine's kernel
// source was opened. Each kernel is one op of the reference (crates/inkpot/src/reference), in the
// same arithmetic order where the reference fixes one (fma chains, the NVFP4 scale order); sums over
// many terms are reduced in a different order, which is the only expected difference.
//
// The host compiles this at load with MTLMathModeSafe: IEEE f32, no reassociation, precise exp/tanh,
// so the NVFP4 decode `e2m1 · (e4m3 · gs)` is the reference's bit for bit (tested on its fixtures).
//
// Bindings, for every kernel:
//   buffer(0)  the kernel's parameters (setBytes)
//   buffer(1)  the arena: f32 activations, addressed by float offsets in the parameters
//   buffer(2)… weights, read in place from the no-copy buffers over the model file
//   buffer(8)  integers: token ids, routes (chosen and forced experts), argmax partials
//   buffer(9)  short-convolution states (two parities per visit: read one, write the other)
//   buffer(10) KV caches (kv_t: f32, or half with `--kv half`; a ring of `window` positions on
//              sliding visits)

#include <metal_stdlib>
using namespace metal;

// The KV cache's element (M5): the host compiles the library with INKPOT_KV_HALF defined for
// `--kv half`. Keys and values are made in f32, rounded to half (round_kv mode 1) when stored half,
// and read back widened exactly.
#if INKPOT_KV_HALF
typedef half kv_t;
typedef half4 kv4_t;
#else
typedef float kv_t;
typedef float4 kv4_t;
#endif

// ---------------------------------------------------------------------------------------------
// Number formats (docs/MODEL.md §2; crates/inkpot/src/formats.rs is the CPU side).

static inline float bf(ushort b) { return as_type<float>(uint(b) << 16); }

// Four BF16 (two per uint) widened exactly.
static inline float4 bf16x4(uint2 w) {
    return float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xffff0000u),
                  as_type<float>(w.y << 16), as_type<float>(w.y & 0xffff0000u));
}

// E4M3 "fn": bias 7, exponent 0 subnormal (m · 2^-9), S.1111.111 NaN, no infinity. Placed at IEEE
// half bits (mag << 7) | (sign << 8), both normal (e in 1..15 < 31) and subnormal (e = 0) map to
// e4m3 · 2^-8 in half, so widening to f32 and multiplying by 256.0f is exact; (mag + 1) & 0x80 sets
// bit 14 on mag == 0x7F (0x7F/0xFF -> half 0x7F80/0xFF80 quiet NaN), SWAR-exact across two lanes.
static inline float2 e4m3_swar2(uint p) {
    const uint mag = p & 0x007F007Fu;
    const uint nan = (mag + 0x00010001u) & 0x00800080u;
    const uint h2 = ((mag | nan) << 7) | ((p & 0x00800080u) << 8);
    return float2(as_type<half2>(h2)) * 256.0f;
}

static inline float2 e4m3_pair(uint s2) {
    return e4m3_swar2((s2 & 0x00FFu) | ((s2 & 0xFF00u) << 8));
}

static inline float e4m3(uint b) {
    const uint mag = b & 0x7Fu;
    const uint nan = (mag + 1u) & 0x80u;
    const ushort h = ushort(((mag | nan) << 7) | ((b & 0x80u) << 8));
    return float(as_type<half>(h)) * 256.0f;
}

// E8M0: 2^(s − 127); 0 is 2^-127 (an f32 subnormal), 255 NaN.
static inline float e8m0(uint s) {
    return s == 0u ? as_type<float>(0x00400000u) : (s == 255u ? NAN : as_type<float>(s << 23));
}

constant float E2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                           -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// Eight NVFP4 elements from one uint (four bytes; element 2i is the LOW nibble of byte i, so nibble
// n of the little-endian uint is element n), each e2m1 · s where s = e4m3(scale) · gs is the block's
// scale already formed (the reference's order: the two products rounded in that order).
static inline void nv_dec8(uint w, float s, thread float4 &a, thread float4 &b) {
    a = float4(E2M1[w & 15u], E2M1[(w >> 4) & 15u], E2M1[(w >> 8) & 15u], E2M1[(w >> 12) & 15u]) * s;
    b = float4(E2M1[(w >> 16) & 15u], E2M1[(w >> 20) & 15u], E2M1[(w >> 24) & 15u], E2M1[w >> 28]) * s;
}

// G2 (audit F1(b)): nv_dec8 without the table, the same bits. A code's three magnitude bits at half
// bits 9..11 and its sign at bit 15 make the half e2m1 · 2^-14 exactly (exponent 0 lands on the half
// subnormals), and s · 16384 is exact, so each product is the one f32 rounding of e2m1 · s. Elements
// come in pairs (0, 4), (2, 6), (1, 5), (3, 7) and are put back in order. INKPOT_NV_TABLE: the table.
static inline void nv_dec8_hf(uint w, float s, thread float4 &a, thread float4 &b) {
#ifdef INKPOT_NV_TABLE
    nv_dec8(w, s, a, b);
#else
    const uint ev = w & 0x0F0F0F0Fu, od = (w >> 4) & 0x0F0F0F0Fu;
    const uint t04 = ev & 0x00FF00FFu, t26 = (ev >> 8) & 0x00FF00FFu, t15 = od & 0x00FF00FFu, t37 = (od >> 8) & 0x00FF00FFu;
    const float2 p04 = float2(as_type<half2>(((t04 & 0x00070007u) << 9) | ((t04 & 0x00080008u) << 12)));
    const float2 p26 = float2(as_type<half2>(((t26 & 0x00070007u) << 9) | ((t26 & 0x00080008u) << 12)));
    const float2 p15 = float2(as_type<half2>(((t15 & 0x00070007u) << 9) | ((t15 & 0x00080008u) << 12)));
    const float2 p37 = float2(as_type<half2>(((t37 & 0x00070007u) << 9) | ((t37 & 0x00080008u) << 12)));
    const float S = s * 16384.0f;
    a = float4(p04.x, p15.x, p26.x, p37.x) * S;
    b = float4(p04.y, p15.y, p26.y, p37.y) * S;
#endif
}

static inline float nv_dot8(uint w, float s, float4 x0, float4 x1) {
    float4 a, b;
    nv_dec8_hf(w, s, a, b);
    return dot(a, x0) + dot(b, x1);
}

// Four MXFP8 elements from one uint: e4m3 · 2^(e − 127) (exact), decoded in SWAR half2 pairs.
static inline float4 mx_dec4(uint w, float s) {
    const float2 v02 = e4m3_swar2(w & 0x00FF00FFu);
    const float2 v13 = e4m3_swar2((w >> 8) & 0x00FF00FFu);
    return float4(v02.x, v13.x, v02.y, v13.y) * s;
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// Apple Metal's tanh(x) under MTLMathModeSafe overflows to NaN when |x| > ~44.36 (exp(2x) = inf,
// inf / inf = NaN). Evaluating tanh(x) directly and replacing ONLY non-NaN inputs that overflowed
// to NaN with copysign(1.0f, x) is 100% bit-identical to raw tanh(x) on every non-overflowing
// finite input, saturates |x| > 44.36 and +-inf to +-1.0f (matching IEEE f32::tanh), and preserves
// NaN inputs cleanly.
static inline float safe_tanh(float x) {
    const float t = tanh(x);
    return (isnan(t) && !isnan(x)) ? copysign(1.0f, x) : t;
}

// Same overflow-safe, NaN-preserving tanh for softcap quotients `num / den` (den > 0).
// Keeping `num / den` single-use inside `tanh(num / den)` preserves Metal 4.0's exact division
// lowering (768/768 bit-identical to unmodified `main`) while saturating |num/den| > 44.36 to +-1.
static inline float safe_tanh_div(float num, float den) {
    const float t = tanh(num / den);
    return (isnan(t) && !isnan(num)) ? copysign(1.0f, num) : t;
}

// M2's measurement of a narrower KV cache (INKPOT_KV_ROUND): mode 1 rounds to IEEE half, 2 to BF16
// (to nearest, ties to even), 0 leaves the value. M5: with half storage the host sets mode 1.
static inline float round_kv(float x, uint mode) {
    if (mode == 1u) return float(half(x));
    if (mode == 2u) {
        const uint b = as_type<uint>(x);
        return as_type<float>((b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u);
    }
    return x;
}

// mlx-lm `_softcapped_swiglu`: the sigmoid takes the UNcapped gate.
static inline float swiglu(float g, float u, float gc, float uc) {
    return safe_tanh_div(g, gc) * gc * sigmoid(g) * (safe_tanh_div(u, uc) * uc);
}

// The sum of `v` over a threadgroup (≤ 32 simdgroups); every thread gets it. `s` holds 33 floats.
static inline float tg_sum(float v, threadgroup float *s, uint sgi, uint nsg, uint lane) {
    v = simd_sum(v);
    if (lane == 0) s[sgi] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0) {
        float t = simd_sum(lane < nsg ? s[lane] : 0.0f);
        if (lane == 0) s[32] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = s[32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

#define TG_IDS uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint ntg [[threads_per_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]], \
    uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// ---------------------------------------------------------------------------------------------
// The embedding: bf16 row of the token in I[tok], then embed_norm: w · (x · n), n = 1/√(mean x² + ε).
struct EmbedP { uint d, tok, out; float eps; };

kernel void embed(constant EmbedP &p [[buffer(0)]], device float *A [[buffer(1)]],
                  device const ushort *E [[buffer(2)]], device const ushort *w [[buffer(3)]],
                  device const uint *I [[buffer(8)]], TG_IDS) {
    threadgroup float s[33];
    device const ushort *row = E + ulong(I[p.tok]) * p.d;
    float ss = 0.0f;
    for (uint c = tid; c < p.d; c += ntg) { const float x = bf(row[c]); ss += x * x; }
    const float n = 1.0f / sqrt(tg_sum(ss, s, sgi, nsg, lane) / float(p.d) + p.eps);
    for (uint c = tid; c < p.d; c += ntg) A[p.out + c] = bf(w[c]) * (bf(row[c]) * n);
}

// ---------------------------------------------------------------------------------------------
// RMS norms, up to four vectors a dispatch (one threadgroup each): y = x · n, or w · (x · n) when
// bit j of `weighted` is set (weight j bound at buffer(2 + j), BF16).
struct NormP { uint d; float eps; uint weighted; uint src[4]; uint dst[4]; };

kernel void rms_norm(constant NormP &p [[buffer(0)]], device float *A [[buffer(1)]],
                     device const ushort *w0 [[buffer(2)]], device const ushort *w1 [[buffer(3)]],
                     device const ushort *w2 [[buffer(4)]], device const ushort *w3 [[buffer(5)]], TG_IDS) {
    threadgroup float s[33];
    device const ushort *w = tg == 0 ? w0 : (tg == 1 ? w1 : (tg == 2 ? w2 : w3));
    const bool weighted = (p.weighted >> tg) & 1u;
    device const float *x = A + p.src[tg];
    device float *y = A + p.dst[tg];
    float ss = 0.0f;
    for (uint c = tid; c < p.d; c += ntg) ss += x[c] * x[c];
    const float n = 1.0f / sqrt(tg_sum(ss, s, sgi, nsg, lane) / float(p.d) + p.eps);
    for (uint c = tid; c < p.d; c += ntg) {
        const float v = x[c] * n;
        y[c] = weighted ? bf(w[c]) * v : v;
    }
}

// ---------------------------------------------------------------------------------------------
// The depth mix (mlx-lm `_depth_attention`): out_j = Σ_i softmax_i(S_i · q_j · scale) S_i over up to
// eight sources in the arena, one query per threadgroup (queries j = 0..3 bound at buffer(2 + j),
// F32 in the file); out_j at out + j·d.
struct MixP { uint n, d, out; float scale; uint src[8]; };

kernel void depth_mix(constant MixP &p [[buffer(0)]], device float *A [[buffer(1)]],
                      device const float *q0 [[buffer(2)]], device const float *q1 [[buffer(3)]],
                      device const float *q2 [[buffer(4)]], device const float *q3 [[buffer(5)]], TG_IDS) {
    threadgroup float s[33];
    device const float *q = tg == 0 ? q0 : (tg == 1 ? q1 : (tg == 2 ? q2 : q3));
    float lg[8];
    for (uint i = 0; i < p.n; ++i) {
        device const float *src = A + p.src[i];
        float acc = 0.0f;
        for (uint c = tid; c < p.d; c += ntg) acc += src[c] * q[c];
        lg[i] = tg_sum(acc, s, sgi, nsg, lane) * p.scale;
    }
    float m = -INFINITY;
    for (uint i = 0; i < p.n; ++i) m = max(m, lg[i]);
    float e[8];
    float z = 0.0f;
    for (uint i = 0; i < p.n; ++i) { e[i] = exp(lg[i] - m); z += e[i]; }
    for (uint i = 0; i < p.n; ++i) e[i] = e[i] / z;
    for (uint c = tid; c < p.d; c += ntg) {
        float v = 0.0f;
        for (uint i = 0; i < p.n; ++i) v = fma(e[i], A[p.src[i] + c], v);
        A[p.out + tg * p.d + c] = v;
    }
}

// ---------------------------------------------------------------------------------------------
// y = W · x for a BF16 matrix in place (rows × cols, cols a multiple of 8, rows 16-byte aligned):
// a simdgroup per row, each lane 16-byte loads strided by 32, reduced with simd_sum (M0's probe).
// cap > 0: y = tanh(y / cap) · cap (the head's soft cap).
struct GemvP { uint rows, cols, x, y; float cap; };

kernel void gemv_bf16(constant GemvP &p [[buffer(0)]], device float *A [[buffer(1)]],
                      device const ushort *W [[buffer(2)]], TG_IDS) {
    const uint r = tg * nsg + sgi;
    if (r >= p.rows) return;
    device const uint4 *w = (device const uint4 *)(W + ulong(r) * p.cols);
    device const float4 *x = (device const float4 *)(A + p.x);
    float acc = 0.0f;
    const uint n8 = p.cols / 8;
    for (uint c = lane; c < n8; c += 32) {
        const uint4 v = w[c];
        acc += dot(bf16x4(v.xy), x[2 * c]) + dot(bf16x4(v.zw), x[2 * c + 1]);
    }
    acc = simd_sum(acc);
    if (lane == 0) A[p.y + r] = p.cap > 0.0f ? safe_tanh_div(acc, p.cap) * p.cap : acc;
}

// ---------------------------------------------------------------------------------------------
// The router's choice (mlx-lm `TopKRouter`, `expert_routing`): score = sigmoid(logit) in the
// reference's form, the k largest score + bias with ties to the LOWER index, in rank order; weights
// = score / (Σ of the k scores in rank order + 1e-20) · route_scale. If I[forced] is not ~0 the k
// experts at I[forced..] are used instead (weights from these scores, the same formula).
// One simdgroup; ne ≤ 128, k ≤ 8.
struct RouteP { uint ne, k, logits, wts, ids, forced; float route_scale; };

// The routing of one row: logits at A[logits], weights to A[wts], experts to I[ids]; forced at I[forced].
static inline void route_row(constant RouteP &p, device float *A, device const float *bias, device uint *I, uint logits,
                             uint wts, uint ids, uint forced_at, uint lane, threadgroup float *score,
                             threadgroup float *biased, threadgroup uint *chosen) {
    for (uint e = lane; e < p.ne; e += 32) {
        const float x = A[logits + e];
        const float y = 1.0f / (1.0f + exp(fabs(x)));
        const float sc = x < 0.0f ? y : 1.0f - y;
        score[e] = sc;
        biased[e] = sc + bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool forced = I[forced_at] != 0xffffffffu;
    for (uint k = 0; k < p.k; ++k) {
        uint best;
        if (forced) {
            best = I[forced_at + k];
        } else {
            float bv = -INFINITY;
            uint bi = 0xffffffffu;
            for (uint e = lane; e < p.ne; e += 32) {
                const float v = biased[e];
                if (v > bv) { bv = v; bi = e; }
            }
            for (uint off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(bv, off);
                const uint oi = simd_shuffle_down(bi, off);
                if (lane + off < 32 && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
            }
            best = simd_broadcast(bi, 0);
        }
        // A NaN stream leaves no finite score to win (bi stays ~0): keep the id inside the expert
        // buffers. The output is garbage then anyway; for finite inputs this never fires.
        if (best >= p.ne) best = min(k, p.ne - 1);
        if (lane == 0) { chosen[k] = best; biased[best] = -INFINITY; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        float total = 0.0f;
        for (uint k = 0; k < p.k; ++k) total += score[chosen[k]];
        for (uint k = 0; k < p.k; ++k) {
            I[ids + k] = chosen[k];
            A[wts + k] = score[chosen[k]] / (total + 1e-20f) * p.route_scale;
        }
    }
}

kernel void route_topk(constant RouteP &p [[buffer(0)]], device float *A [[buffer(1)]],
                       device const float *bias [[buffer(2)]], device uint *I [[buffer(8)]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float score[128];
    threadgroup float biased[128];
    threadgroup uint chosen[8];
    route_row(p, A, bias, I, p.logits, p.wts, p.ids, p.forced, lane, score, biased, chosen);
}

// ---------------------------------------------------------------------------------------------
// The experts' gate and up (w13: rows alternate gate, up) for the k chosen experts, decoded inside
// the product; a simdgroup per (rank slot, row pair j). Writes gu[slot][2j, 2j+1] and
// act[slot][j] = swiglu(gate, up). `rows` = 2 · inter per expert.
struct W13P { uint rows, cols, inter, k, x, gu, act, ids; float gc, uc; };

// NVFP4: codes (cols/2 bytes a row, two a byte), E4M3 scales (one per 16), gs[e] = g_e / 2688. A
// simdgroup takes four consecutive rows (the gate and up of j = 2q and 2q + 1): 4 × cols/32 uint4 of
// codes, contiguous, walked flat so every lane loads on every pass (cols = 2304: 288 = 9 × 32).
kernel void experts_w13_nvfp4(constant W13P &p [[buffer(0)]], device float *A [[buffer(1)]],
                              device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]],
                              device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]], TG_IDS) {
    const uint quad = tg * nsg + sgi, half_inter = p.inter / 2;
    if (quad >= p.k * half_inter) return;
    const uint slot = quad / half_inter, q = quad % half_inter;
    const uint e = I[p.ids + slot];
    const float g = gs[e];
    const uint n32 = p.cols / 32;
    const ulong r0 = ulong(e) * p.rows + 4 * q;
    device const uint4 *c4 = (device const uint4 *)(codes + r0 * (p.cols / 2));
    device const ushort *sc2 = (device const ushort *)(scales + r0 * (p.cols / 16));
    device const float4 *x = (device const float4 *)(A + p.x);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (p.cols == 2304u) {
        uint row = 0u, c = lane;
        #pragma unroll
        for (uint k = 0u; k < 9u; ++k) {
            const uint f = 32u * k + lane;
            const uint4 v = c4[f];
            const float2 sc = e4m3_pair(uint(sc2[f])) * g;
            const float t = nv_dot8(v.x, sc.x, x[8u * c], x[8u * c + 1u]) + nv_dot8(v.y, sc.x, x[8u * c + 2u], x[8u * c + 3u]) +
                            nv_dot8(v.z, sc.y, x[8u * c + 4u], x[8u * c + 5u]) + nv_dot8(v.w, sc.y, x[8u * c + 6u], x[8u * c + 7u]);
            if (k < 2u) a0 += t;
            else if (k == 2u) { if (row == 0u) a0 += t; else a1 += t; }
            else if (k == 3u) a1 += t;
            else if (k == 4u) { if (row == 1u) a1 += t; else a2 += t; }
            else if (k == 5u) a2 += t;
            else if (k == 6u) { if (row == 2u) a2 += t; else a3 += t; }
            else a3 += t;
            c += 32u;
            if (c >= 72u) { c -= 72u; ++row; }
        }
    } else {
        for (uint f = lane; f < 4u * n32; f += 32u) {
            const uint row = f / n32, c = f % n32;
            const uint4 v = c4[f];
            const float2 sc = e4m3_pair(uint(sc2[f])) * g;
            const float t = nv_dot8(v.x, sc.x, x[8u * c], x[8u * c + 1u]) + nv_dot8(v.y, sc.x, x[8u * c + 2u], x[8u * c + 3u]) +
                            nv_dot8(v.z, sc.y, x[8u * c + 4u], x[8u * c + 5u]) + nv_dot8(v.w, sc.y, x[8u * c + 6u], x[8u * c + 7u]);
            if (row == 0u) a0 += t;
            else if (row == 1u) a1 += t;
            else if (row == 2u) a2 += t;
            else a3 += t;
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (lane == 0) {
        device float *gu = A + p.gu + slot * p.rows + 4 * q;
        gu[0] = a0;
        gu[1] = a1;
        gu[2] = a2;
        gu[3] = a3;
        A[p.act + slot * p.inter + 2 * q] = swiglu(a0, a1, p.gc, p.uc);
        A[p.act + slot * p.inter + 2 * q + 1] = swiglu(a2, a3, p.gc, p.uc);
    }
}

// MXFP8: E4M3 values (cols bytes a row), E8M0 scales (one per 32). A simdgroup takes a row pair (the
// gate and up of j), 2 × cols/16 uint4 walked flat (cols = 2304: 288 = 9 × 32).
kernel void experts_w13_mxfp8(constant W13P &p [[buffer(0)]], device float *A [[buffer(1)]],
                              device const uchar *vals [[buffer(2)]], device const uchar *scales [[buffer(3)]],
                              device const uint *I [[buffer(8)]], TG_IDS) {
    const uint pair = tg * nsg + sgi;
    if (pair >= p.k * p.inter) return;
    const uint slot = pair / p.inter, j = pair % p.inter;
    const uint e = I[p.ids + slot];
    const uint n16 = p.cols / 16;
    const ulong r0 = ulong(e) * p.rows + 2 * j;
    device const uint4 *v4 = (device const uint4 *)(vals + r0 * p.cols);
    device const uchar *sc = scales + r0 * (p.cols / 32);
    device const float4 *x = (device const float4 *)(A + p.x);
    float a0 = 0.0f, a1 = 0.0f;
    if (p.cols == 2304u) {
        uint row = 0u, c = lane;
        #pragma unroll
        for (uint k = 0u; k < 9u; ++k) {
            const uint f = 32u * k + lane;
            const uint4 v = v4[f];
            const float s = e8m0(sc[row * 72u + (c >> 1)]);
            const float t = dot(mx_dec4(v.x, s), x[4u * c]) + dot(mx_dec4(v.y, s), x[4u * c + 1u]) +
                            dot(mx_dec4(v.z, s), x[4u * c + 2u]) + dot(mx_dec4(v.w, s), x[4u * c + 3u]);
            if (k < 4u) a0 += t;
            else if (k == 4u) { if (row == 0u) a0 += t; else a1 += t; }
            else a1 += t;
            c += 32u;
            if (c >= 144u) { c -= 144u; ++row; }
        }
    } else {
        for (uint f = lane; f < 2u * n16; f += 32u) {
            const uint row = f / n16, c = f % n16;
            const uint4 v = v4[f];
            const float s = e8m0(sc[row * (p.cols / 32u) + c / 2u]);
            const float t = dot(mx_dec4(v.x, s), x[4u * c]) + dot(mx_dec4(v.y, s), x[4u * c + 1u]) +
                            dot(mx_dec4(v.z, s), x[4u * c + 2u]) + dot(mx_dec4(v.w, s), x[4u * c + 3u]);
            if (row == 0u) a0 += t; else a1 += t;
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        A[p.gu + slot * p.rows + 2 * j] = a0;
        A[p.gu + slot * p.rows + 2 * j + 1] = a1;
        A[p.act + slot * p.inter + j] = swiglu(a0, a1, p.gc, p.uc);
    }
}

// The experts' down projection and the combination: a threadgroup per 8 output rows, simdgroup s for
// the expert in rank slot s (so the 8 experts are read side by side): its 8 rows, contiguous, walked
// flat (NVFP4 8 × cols/32 uint4: cols = 1152, 288 = 9 × 32; MXFP8 8 × cols/16: 576 = 18 × 32). Writes
// down[slot][r]; then moe[r] = Σ_slot down · weight in rank order, through threadgroup memory.
struct W2P { uint rows, cols, k, act, down, out, ids, wts, conv, y, s_in, s_out, resid, sum; float div; };
#define W2R 8

// conv: the convolution after the MoE (taps at buffer 5, state at 9) on moe[r], then out = resid + y,
// as short_conv; otherwise moe only.
static inline void w2_finish(constant W2P &p, device float *A, uint r0, uint slot, uint lane, float acc[W2R],
                             threadgroup float *d, device const ushort *taps, device float *S) {
    for (uint i = 0; i < W2R; ++i) acc[i] = simd_sum(acc[i]);
    if (lane < W2R && r0 + lane < p.rows) {
        float v = acc[0];
        for (uint i = 1; i < W2R; ++i) v = lane == i ? acc[i] : v;
        A[p.down + slot * p.rows + r0 + lane] = v;
        d[slot * W2R + lane] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane < W2R && r0 + lane < p.rows) {
        float o = 0.0f;
        for (uint s = 0; s < p.k; ++s) o += d[s * W2R + lane] * A[p.wts + s];
        const uint r = r0 + lane;
        A[p.out + r] = o;
        if (p.conv) {
            const uint c = p.rows;
            const float x0 = S[p.s_in + r], x1 = S[p.s_in + c + r], x2 = S[p.s_in + 2 * c + r];
            device const ushort *t = taps + r * 4;
            float s = 0.0f;
            s = fma(bf(t[0]), x0, s);
            s = fma(bf(t[1]), x1, s);
            s = fma(bf(t[2]), x2, s);
            s = fma(bf(t[3]), o, s);
            const float y = (s + o) / p.div;
            A[p.y + r] = y;
            A[p.sum + r] = A[p.resid + r] + y;
            S[p.s_out + r] = x1;
            S[p.s_out + c + r] = x2;
            S[p.s_out + 2 * c + r] = o;
        }
    }
}

kernel void experts_w2_nvfp4(constant W2P &p [[buffer(0)]], device float *A [[buffer(1)]],
                             device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]],
                             device const float *gs [[buffer(4)]], device const ushort *taps [[buffer(5)]],
                             device const uint *I [[buffer(8)]], device float *S [[buffer(9)]], TG_IDS) {
    threadgroup float d[8 * W2R];
    const uint r0 = tg * W2R, slot = sgi;
    const uint e = I[p.ids + slot];
    const float g = gs[e];
    const uint n32 = p.cols / 32;
    const uint nr = min(uint(W2R), p.rows - r0);
    const ulong rr = ulong(e) * p.rows + r0;
    device const uint4 *c4 = (device const uint4 *)(codes + rr * (p.cols / 2));
    device const ushort *sc2 = (device const ushort *)(scales + rr * (p.cols / 16));
    device const float4 *x = (device const float4 *)(A + p.act + slot * p.cols);
    float acc[W2R];
    for (uint i = 0; i < W2R; ++i) acc[i] = 0.0f;
    if (p.cols == 1152u && nr == 8u) {
        uint row = 0u, c = lane;
        #pragma unroll
        for (uint k = 0u; k < 9u; ++k) {
            const uint f = 32u * k + lane;
            const uint4 v = c4[f];
            const float2 sc = e4m3_pair(uint(sc2[f])) * g;
            const float t = nv_dot8(v.x, sc.x, x[8u * c], x[8u * c + 1u]) + nv_dot8(v.y, sc.x, x[8u * c + 2u], x[8u * c + 3u]) +
                            nv_dot8(v.z, sc.y, x[8u * c + 4u], x[8u * c + 5u]) + nv_dot8(v.w, sc.y, x[8u * c + 6u], x[8u * c + 7u]);
            if (k == 0u) acc[0] += t;
            else if (k == 8u) acc[7] += t;
            else {
                #pragma unroll
                for (uint i = 0u; i < W2R; ++i) if (row == i) acc[i] += t;
            }
            c += 32u;
            if (c >= 36u) { c -= 36u; ++row; }
        }
    } else {
        for (uint f = lane; f < nr * n32; f += 32u) {
            const uint row = f / n32, c = f % n32;
            const uint4 v = c4[f];
            const float2 sc = e4m3_pair(uint(sc2[f])) * g;
            const float t = nv_dot8(v.x, sc.x, x[8u * c], x[8u * c + 1u]) + nv_dot8(v.y, sc.x, x[8u * c + 2u], x[8u * c + 3u]) +
                            nv_dot8(v.z, sc.y, x[8u * c + 4u], x[8u * c + 5u]) + nv_dot8(v.w, sc.y, x[8u * c + 6u], x[8u * c + 7u]);
            #pragma unroll
            for (uint i = 0u; i < W2R; ++i) if (row == i) acc[i] += t;
        }
    }
    w2_finish(p, A, r0, slot, lane, acc, d, taps, S);
}

kernel void experts_w2_mxfp8(constant W2P &p [[buffer(0)]], device float *A [[buffer(1)]],
                             device const uchar *vals [[buffer(2)]], device const uchar *scales [[buffer(3)]],
                             device const ushort *taps [[buffer(5)]], device const uint *I [[buffer(8)]],
                             device float *S [[buffer(9)]], TG_IDS) {
    threadgroup float d[8 * W2R];
    const uint r0 = tg * W2R, slot = sgi;
    const uint e = I[p.ids + slot];
    const uint n16 = p.cols / 16;
    const uint nr = min(uint(W2R), p.rows - r0);
    const ulong rr = ulong(e) * p.rows + r0;
    device const uint4 *v4 = (device const uint4 *)(vals + rr * p.cols);
    device const uchar *sc = scales + rr * (p.cols / 32);
    device const float4 *x = (device const float4 *)(A + p.act + slot * p.cols);
    float acc[W2R];
    for (uint i = 0; i < W2R; ++i) acc[i] = 0.0f;
    if (p.cols == 1152u && nr == 8u) {
        uint row = 0u, c = lane;
        #pragma unroll
        for (uint k = 0u; k < 18u; ++k) {
            const uint f = 32u * k + lane;
            const uint4 v = v4[f];
            const float s = e8m0(sc[row * 36u + (c >> 1)]);
            const float t = dot(mx_dec4(v.x, s), x[4u * c]) + dot(mx_dec4(v.y, s), x[4u * c + 1u]) +
                            dot(mx_dec4(v.z, s), x[4u * c + 2u]) + dot(mx_dec4(v.w, s), x[4u * c + 3u]);
            if (k < 2u) acc[0] += t;
            else if (k >= 16u) acc[7] += t;
            else {
                #pragma unroll
                for (uint i = 0u; i < W2R; ++i) if (row == i) acc[i] += t;
            }
            c += 32u;
            if (c >= 72u) { c -= 72u; ++row; }
        }
    } else {
        for (uint f = lane; f < nr * n16; f += 32u) {
            const uint row = f / n16, c = f % n16;
            const uint4 v = v4[f];
            const float s = e8m0(sc[row * (p.cols / 32u) + c / 2u]);
            const float t = dot(mx_dec4(v.x, s), x[4u * c]) + dot(mx_dec4(v.y, s), x[4u * c + 1u]) +
                            dot(mx_dec4(v.z, s), x[4u * c + 2u]) + dot(mx_dec4(v.w, s), x[4u * c + 3u]);
            #pragma unroll
            for (uint i = 0u; i < W2R; ++i) if (row == i) acc[i] += t;
        }
    }
    w2_finish(p, A, r0, slot, lane, acc, d, taps, S);
}

// ---------------------------------------------------------------------------------------------
// The relative bias table: bias[h][x] = Σ_j r[h][j] · proj[j][x] over the extent R (proj BF16).
struct BiasP { uint heads, drel, R, r, out; };

kernel void bias_table(constant BiasP &p [[buffer(0)]], device float *A [[buffer(1)]],
                       device const ushort *proj [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint h = gid / p.R, x = gid % p.R;
    if (h >= p.heads) return;
    float s = 0.0f;
    for (uint j = 0; j < p.drel; ++j) s = fma(A[p.r + h * p.drel + j], bf(proj[j * p.R + x]), s);
    A[p.out + h * p.R + x] = s;
}

// ---------------------------------------------------------------------------------------------
// argmax with ties to the LOWER index (the reference's top2): partials per threadgroup over chunks
// of `chunk`, then one threadgroup over the partials. I[out] = the index, A[outv] = the value.
struct ArgP { uint n, src, chunk, pv, pi, out, outv; };

static inline void better(thread float &bv, thread uint &bi, float v, uint i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

static inline void argmax_tg(thread float &bv, thread uint &bi, threadgroup float *sv, threadgroup uint *si,
                             uint sgi, uint nsg, uint lane) {
    for (uint off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(bv, off);
        const uint oi = simd_shuffle_down(bi, off);
        if (lane + off < 32) better(bv, bi, ov, oi);
    }
    if (lane == 0) { sv[sgi] = bv; si[sgi] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0 && lane == 0) {
        for (uint s = 1; s < nsg; ++s) better(bv, bi, sv[s], si[s]);
    }
}

kernel void argmax_part(constant ArgP &p [[buffer(0)]], device float *A [[buffer(1)]],
                        device uint *I [[buffer(8)]], TG_IDS) {
    threadgroup float sv[32];
    threadgroup uint si[32];
    const uint lo = tg * p.chunk, hi = min(lo + p.chunk, p.n);
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = lo + tid; i < hi; i += ntg) better(bv, bi, A[p.src + i], i);
    argmax_tg(bv, bi, sv, si, sgi, nsg, lane);
    if (tid == 0) { A[p.pv + tg] = bv; I[p.pi + tg] = bi; }
}

kernel void argmax_final(constant ArgP &p [[buffer(0)]], device float *A [[buffer(1)]],
                         device uint *I [[buffer(8)]], TG_IDS) {
    threadgroup float sv[32];
    threadgroup uint si[32];
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = tid; i < p.n; i += ntg) better(bv, bi, A[p.pv + i], I[p.pi + i]);
    argmax_tg(bv, bi, sv, si, sgi, nsg, lane);
    if (tid == 0) { I[p.out] = bi; A[p.outv] = bv; }
}

// ---------------------------------------------------------------------------------------------
// Tests only: the in-kernel expert decoders, writing the decoded f32 (NVFP4: 32 elements per uint4
// of codes, two scales; MXFP8: 16 per uint4, one scale per two).
struct DecP { uint n; float gs; };

kernel void decode_nvfp4(constant DecP &p [[buffer(0)]], device float *out [[buffer(1)]],
                         device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    const uint4 v = ((device const uint4 *)codes)[gid];
    const float s0 = e4m3(scales[2 * gid]) * p.gs, s1 = e4m3(scales[2 * gid + 1]) * p.gs;
    device float4 *o = (device float4 *)(out + 32 * gid);
    float4 a, b;
    nv_dec8_hf(v.x, s0, a, b); o[0] = a; o[1] = b;
    nv_dec8_hf(v.y, s0, a, b); o[2] = a; o[3] = b;
    nv_dec8_hf(v.z, s1, a, b); o[4] = a; o[5] = b;
    nv_dec8_hf(v.w, s1, a, b); o[6] = a; o[7] = b;
}

kernel void decode_mxfp8(constant DecP &p [[buffer(0)]], device float *out [[buffer(1)]],
                         device const uchar *vals [[buffer(2)]], device const uchar *scales [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    const uint4 v = ((device const uint4 *)vals)[gid];
    const float s = e8m0(scales[gid / 2]);
    device float4 *o = (device float4 *)(out + 16 * gid);
    o[0] = mx_dec4(v.x, s); o[1] = mx_dec4(v.y, s); o[2] = mx_dec4(v.z, s); o[3] = mx_dec4(v.w, s);
}
