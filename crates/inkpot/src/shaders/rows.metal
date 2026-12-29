// ---------------------------------------------------------------------------------------------
// Multi-row (B-row) twins of the decode kernels (the packed head GEMV and
// gemv_multi_px). Appended after pack.metal (its helpers and structs are in scope).
//
// One dispatch takes up to NR rows (streams): row k's activations sit in its own arena block, base[k]
// floats into A, and every other offset is the one-row kernel's. Each weight block is decoded once and
// feeds every row's dot; each row's dot is the one-row kernel's, the same lanes, chunks, order and
// expressions, accumulated in its own register. So a row's bits are the one-row kernel's whatever the
// other rows hold (a loaded weight used in several rows' sums changes none of them). The kernels come
// in NR = 2, 4 and 8 (`nr` ≤ NR rows run; the host takes the smallest NR that holds them).

// px_dot for up to NR rows: one decode of each block, then each row's `acc += dot(...) + dot(...)` as
// px_dot forms it.
template <typename X, uint NR>
static inline void px_dot_rows(device const uint *P, uint gb0, uint len, uint c0, uint lane, thread const X (&xs)[NR], uint nr,
                               thread float (&acc)[NR]) {
    device const uint *data = P + P[2];
    device const uint *dir = P + 4;
    const uint2 pal = uint2(P[0], P[1]);
    for (uint k = 0; k < NR; ++k) acc[k] = 0.0f;
    const uint nfull = len >> 10, tail = len & 1023u;
    uint lw[8];
    uint ex[32];
    for (uint b = 0; b < nfull; ++b) {
        px_full(data, dir[gb0 + b], lane, pal, lw, ex);
        #pragma unroll
        for (uint q = 0; q < 4u; ++q) {
            const uint c = c0 + 128u * b + lane + 32u * q;
            const float4 wa = PX_W4(lw, ex, 8u * q), wb = PX_W4(lw, ex, 8u * q + 4u);
            for (uint k = 0; k < NR; ++k) {
                if (k < nr) acc[k] += dot(wa, xs[k].a(c)) + dot(wb, xs[k].b(c));
            }
        }
    }
    if (tail != 0u) {
        uint sl[2];
        uint se[8];
        bool on;
        px_short(data, dir[gb0 + nfull], tail, lane, lane, 32u, pal, sl, se, on);
        if (on) {
            const uint c = c0 + 128u * nfull + lane;
            const float4 wa = PX_W4(sl, se, 0u), wb = PX_W4(sl, se, 4u);
            for (uint k = 0; k < NR; ++k) {
                if (k < nr) acc[k] += dot(wa, xs[k].a(c)) + dot(wb, xs[k].b(c));
            }
        }
    }
}

// gemv_px (the head, with its cap) for nr rows.
struct GemvRowsP { uint rows, cols, x, y; float cap; uint nr; uint base[8]; };

template <uint NR>
static inline void gemv_px_rows_t(constant GemvRowsP &p, device float *A, device const uint *P, uint tg, uint nsg, uint sgi, uint lane) {
    const uint r = tg * nsg + sgi;
    if (r >= p.rows) return;
    XPlain xs[NR];
    for (uint k = 0; k < NR; ++k) xs[k].x = (device const float4 *)(A + p.base[k < p.nr ? k : 0] + p.x);
    float acc[NR];
    px_dot_rows<XPlain, NR>(P, r * P[3], p.cols, 0u, lane, xs, p.nr, acc);
    for (uint k = 0; k < NR; ++k) {
        if (k < p.nr) {
            const float a = simd_sum(acc[k]);
            if (lane == 0) A[p.base[k] + p.y + r] = p.cap > 0.0f ? safe_tanh_div(a, p.cap) * p.cap : a;
        }
    }
}

#define GEMV_PX_ROWS(NR)                                                                                         \
kernel void gemv_px_rows##NR(constant GemvRowsP &p [[buffer(0)]], device float *A [[buffer(1)]],                 \
                             device const uint *P [[buffer(2)]], TG_IDS) {                                       \
    gemv_px_rows_t<NR>(p, A, P, tg, nsg, sgi, lane);                                                             \
}
GEMV_PX_ROWS(2)
GEMV_PX_ROWS(4)
GEMV_PX_ROWS(8)

// gemv_multi_px's parameters (GemvMPx), then the rows'.
struct GemvMPxRows { uint cols, n; uint start[9]; uint rows[8]; uint src[8]; uint x[8]; uint y[8]; uint wsel[8]; float eps; uint packed; uint nr; uint base[8]; };

// Attempt 5: gemv_multi_px for nr rows in two passes. First every row's normed inputs, each distinct (source,
// norm weight, x) of the jobs once: one threadgroup a (input, row), the one-row kernel's partition, tg_sum
// tree and expression, written to the row's x (the one-row kernel writes the same x in its first
// threadgroup, and forms the same values on the fly in every one). Then the GEMV reads x as the head does.
struct NormRowsP { uint cols, n; uint src[8]; uint wsel[8]; uint x[8]; float eps; uint nr; uint base[8]; };

kernel void gemv_multi_norm_rows(constant NormRowsP &p [[buffer(0)]], device float *A [[buffer(1)]],
                                 device const ushort *N0 [[buffer(10)]], device const ushort *N1 [[buffer(11)]],
                                 device const ushort *N2 [[buffer(12)]], TG_IDS) {
    threadgroup float sh[33];
    const uint d = tg % p.n, k = tg / p.n;
    if (k >= p.nr) return;
    device const ushort *wn = p.wsel[d] == 0 ? N0 : (p.wsel[d] == 1 ? N1 : N2);
    device const float *s = A + p.base[k] + p.src[d];
    float ss = 0.0f;
    for (uint c = tid; c < p.cols; c += ntg) ss += s[c] * s[c];
    const float n = 1.0f / sqrt(tg_sum(ss, sh, sgi, nsg, lane) / float(p.cols) + p.eps);
    for (uint c = tid; c < p.cols; c += ntg) A[p.base[k] + p.x[d] + c] = bf(wn[c]) * (s[c] * n);
}

template <uint NR>
static inline void gemv_multi_pre_t(constant GemvMPxRows &p, device float *A, device const ushort *W0, device const ushort *W1,
                                    device const ushort *W2, device const ushort *W3, device const ushort *W4, device const ushort *W5,
                                    device const ushort *W6, device const ushort *W7, uint tg, uint sgi, uint nsg, uint lane) {
    const uint r0 = tg * nsg;
    if (r0 >= p.start[p.n]) return;
    uint j = 0;
    while (j + 1 < p.n && r0 >= p.start[j + 1]) ++j;
    const uint rr = r0 + sgi - p.start[j];
    if (rr >= p.rows[j]) return;
    device const ushort *W = j == 0 ? W0 : j == 1 ? W1 : j == 2 ? W2 : j == 3 ? W3 : j == 4 ? W4 : j == 5 ? W5 : j == 6 ? W6 : W7;
    float acc[NR];
    if ((p.packed >> j) & 1u) {
        XPlain xs[NR];
        for (uint k = 0; k < NR; ++k) xs[k].x = (device const float4 *)(A + p.base[k < p.nr ? k : 0] + p.x[j]);
        px_dot_rows<XPlain, NR>((device const uint *)W, rr * ((device const uint *)W)[3], p.cols, 0u, lane, xs, p.nr, acc);
    } else {
        device const uint4 *w = (device const uint4 *)(W + ulong(rr) * p.cols);
        const uint n8 = p.cols / 8;
        for (uint k = 0; k < NR; ++k) acc[k] = 0.0f;
        for (uint c = lane; c < n8; c += 32) {
            const uint4 v = w[c];
            const float4 wa = bf16x4(v.xy), wb = bf16x4(v.zw);
            for (uint k = 0; k < NR; ++k) {
                if (k < p.nr) {
                    device const float4 *x4 = (device const float4 *)(A + p.base[k] + p.x[j]);
                    acc[k] += dot(wa, x4[2 * c]) + dot(wb, x4[2 * c + 1]);
                }
            }
        }
    }
    for (uint k = 0; k < NR; ++k) {
        if (k < p.nr) {
            const float a = simd_sum(acc[k]);
            if (lane == 0) A[p.base[k] + p.y[j] + rr] = a;
        }
    }
}

#define GEMV_MULTI_PRE_ROWS(NR)                                                                                   \
kernel void gemv_multi_pre_rows##NR(constant GemvMPxRows &p [[buffer(0)]], device float *A [[buffer(1)]],         \
                                    device const ushort *W0 [[buffer(2)]], device const ushort *W1 [[buffer(3)]], \
                                    device const ushort *W2 [[buffer(4)]], device const ushort *W3 [[buffer(5)]], \
                                    device const ushort *W4 [[buffer(6)]], device const ushort *W5 [[buffer(7)]], \
                                    device const ushort *W6 [[buffer(8)]], device const ushort *W7 [[buffer(9)]], \
                                    TG_IDS) {                                                                     \
    gemv_multi_pre_t<NR>(p, A, W0, W1, W2, W3, W4, W5, W6, W7, tg, sgi, nsg, lane);                               \
}
GEMV_MULTI_PRE_ROWS(2)
GEMV_MULTI_PRE_ROWS(4)
GEMV_MULTI_PRE_ROWS(8)

// gemv_conv_px (the o projection, the post-attention conv and the residual) for nr rows. The GEMV as
// gemv_px_rows; then each row's epilogue is the one-row kernel's on its own state: its session's conv
// buffer (S0..S7 at buffers 16..23), at its own parity (s_in[k], s_out[k]), and its arena block.
struct GemvConvRowsP { uint rows, cols, x, y, yc, s_in0, s_out0, resid, sum, has_resid; float div; uint nr; uint base[8]; uint s_in[8]; uint s_out[8]; };

template <uint NR>
static inline void gemv_conv_px_rows_t(constant GemvConvRowsP &p, device float *A, device const uint *P, device const ushort *taps,
                                       device float *S0, device float *S1, device float *S2, device float *S3,
                                       device float *S4, device float *S5, device float *S6, device float *S7,
                                       uint tg, uint nsg, uint sgi, uint lane) {
    const uint r = tg * nsg + sgi;
    if (r >= p.rows) return;
    XPlain xs[NR];
    for (uint k = 0; k < NR; ++k) xs[k].x = (device const float4 *)(A + p.base[k < p.nr ? k : 0] + p.x);
    float acc[NR];
    px_dot_rows<XPlain, NR>(P, r * P[3], p.cols, 0u, lane, xs, p.nr, acc);
    for (uint k = 0; k < NR; ++k) {
        if (k >= p.nr) continue;
        const float a = simd_sum(acc[k]);
        if (lane != 0) continue;
        device float *S = k == 0 ? S0 : k == 1 ? S1 : k == 2 ? S2 : k == 3 ? S3 : k == 4 ? S4 : k == 5 ? S5 : k == 6 ? S6 : S7;
        const uint b = p.base[k], si = p.s_in[k], so = p.s_out[k];
        A[b + p.y + r] = a;
        const uint c = p.rows;
        const float x0 = S[si + r], x1 = S[si + c + r], x2 = S[si + 2 * c + r];
        device const ushort *t = taps + r * 4;
        float s = 0.0f;
        s = fma(bf(t[0]), x0, s);
        s = fma(bf(t[1]), x1, s);
        s = fma(bf(t[2]), x2, s);
        s = fma(bf(t[3]), a, s);
        const float y = (s + a) / p.div;
        A[b + p.yc + r] = y;
        if (p.has_resid) A[b + p.sum + r] = A[b + p.resid + r] + y;
        S[so + r] = x1;
        S[so + c + r] = x2;
        S[so + 2 * c + r] = a;
    }
}

#define GEMV_CONV_PX_ROWS(NR)                                                                                     \
kernel void gemv_conv_px_rows##NR(constant GemvConvRowsP &p [[buffer(0)]], device float *A [[buffer(1)]],         \
                                  device const uint *P [[buffer(2)]], device const ushort *taps [[buffer(3)]],    \
                                  device float *S0 [[buffer(16)]], device float *S1 [[buffer(17)]],               \
                                  device float *S2 [[buffer(18)]], device float *S3 [[buffer(19)]],               \
                                  device float *S4 [[buffer(20)]], device float *S5 [[buffer(21)]],               \
                                  device float *S6 [[buffer(22)]], device float *S7 [[buffer(23)]], TG_IDS) {     \
    gemv_conv_px_rows_t<NR>(p, A, P, taps, S0, S1, S2, S3, S4, S5, S6, S7, tg, nsg, sgi, lane);                   \
}
GEMV_CONV_PX_ROWS(2)
GEMV_CONV_PX_ROWS(4)
GEMV_CONV_PX_ROWS(8)

// ---------------------------------------------------------------------------------------------
// Experts grouped across active rows, and
// route_topk for several rows.
//
// Row k's activations are at A + base[k] and its integers (the experts it chose) at I + ibase[k]; every
// other offset is the one-row kernel's. At a visit the (row, slot) pairs holding one expert are its
// holders, in (row, slot) order; a row holds an expert at most once (its top-8 are distinct). The grid is
// the one-row kernel's for every row. A simdgroup whose pair does not start a run of up to NR holders
// exits at once; the one that does reads the expert's weights once and accumulates every holder of the
// run, each in the one-row kernel's lane walk, expression and registers. So every (row, slot)'s sums are
// the one-row kernel's bit for bit, whatever the other rows chose (a loaded weight used in several sums
// changes none of them). w2 writes every (row, slot)'s down rows; then each row combines its own 8 slots
// in rank order and runs its own conv and residual (experts_w2_combine_rows), as w2_finish does.

// The run that pair `me` (row · k + slot, of nr · k ≤ 64) owns: the holders of its expert in pair order,
// cut into runs of NR. The run's pairs go to run[]; returns its length (0: `me` does not start a run).
template <uint NR>
static inline uint expert_run(device const uint *I, constant uint *ibase, uint ids, uint nr, uint k, uint me, uint lane,
                              thread uint (&run)[NR]) {
    const uint n = nr * k;
    const uint e = I[ibase[me / k] + ids + me % k];
    const uint q0 = lane, q1 = lane + 32u;
    const bool h0 = q0 < n && I[ibase[q0 / k] + ids + q0 % k] == e;
    const bool h1 = q1 < n && I[ibase[q1 / k] + ids + q1 % k] == e;
    uint m0 = uint(simd_vote::vote_t(simd_ballot(h0))), m1 = uint(simd_vote::vote_t(simd_ballot(h1)));
    const uint below = me < 32u ? popcount(m0 & ((1u << me) - 1u)) : popcount(m0) + popcount(m1 & ((1u << (me - 32u)) - 1u));
    if (below % NR != 0u) return 0u;
    if (me < 32u) {
        m0 &= ~((1u << me) - 1u);
    } else {
        m0 = 0u;
        m1 &= ~((1u << (me - 32u)) - 1u);
    }
    uint len = 0u;
    for (uint j = 0; j < NR; ++j) {
        if (m0 != 0u) {
            run[j] = ctz(m0);
            m0 &= m0 - 1u;
            len = j + 1u;
        } else if (m1 != 0u) {
            run[j] = 32u + ctz(m1);
            m1 &= m1 - 1u;
            len = j + 1u;
        }
    }
    return len;
}

// nv_dot8 on a block decoded once (nv_dec8_hf's a, b): its return expression.
static inline float nv_dot8_dec(float4 a, float4 b, float4 x0, float4 x1) { return dot(a, x0) + dot(b, x1); }

// experts_w13_*'s parameters (W13P), then the rows'.
struct W13RowsP { uint rows, cols, inter, k, x, gu, act, ids; float gc, uc; uint nr; uint base[8]; uint ibase[8]; };

// experts_w13_nvfp4 for nr rows: row k's quads follow row k − 1's (the one-row grid, nr times).
template <uint NR>
static inline void w13_nvfp4_rows_t(constant W13RowsP &p, device float *A, device const uchar *codes, device const uchar *scales,
                                    device const float *gs, device const uint *I, uint tg, uint nsg, uint sgi, uint lane) {
    const uint half_inter = p.inter / 2, per_row = p.k * half_inter;
    const uint all = tg * nsg + sgi;
    if (all >= p.nr * per_row) return;
    const uint row = all / per_row, quad = all % per_row;
    const uint slot = quad / half_inter, q = quad % half_inter;
    uint run[NR];
    const uint len = expert_run<NR>(I, p.ibase, p.ids, p.nr, p.k, row * p.k + slot, lane, run);
    if (len == 0u) return;
    const uint e = I[p.ibase[row] + p.ids + slot];
    const float g = gs[e];
    const uint n32 = p.cols / 32;
    const ulong r0 = ulong(e) * p.rows + 4 * q;
    device const uint4 *c4 = (device const uint4 *)(codes + r0 * (p.cols / 2));
    device const ushort *sc2 = (device const ushort *)(scales + r0 * (p.cols / 16));
    device const float4 *xs[NR];
    for (uint j = 0; j < NR; ++j) xs[j] = (device const float4 *)(A + p.base[run[j < len ? j : 0u] / p.k] + p.x);
    float a0[NR], a1[NR], a2[NR], a3[NR];
    for (uint j = 0; j < NR; ++j) {
        a0[j] = 0.0f;
        a1[j] = 0.0f;
        a2[j] = 0.0f;
        a3[j] = 0.0f;
    }
    for (uint f = lane; f < 4 * n32; f += 32) {
        const uint rw = f / n32, c = f % n32;
        const uint4 v = c4[f];
        const uint s2 = uint(sc2[f]);
        const float s0 = e4m3(s2 & 255u) * g, s1 = e4m3(s2 >> 8) * g;
        float4 wa0, wb0, wa1, wb1, wa2, wb2, wa3, wb3;
        nv_dec8_hf(v.x, s0, wa0, wb0);
        nv_dec8_hf(v.y, s0, wa1, wb1);
        nv_dec8_hf(v.z, s1, wa2, wb2);
        nv_dec8_hf(v.w, s1, wa3, wb3);
        for (uint j = 0; j < NR; ++j) {
            if (j < len) {
                device const float4 *x = xs[j];
                const float t = nv_dot8_dec(wa0, wb0, x[8 * c], x[8 * c + 1]) + nv_dot8_dec(wa1, wb1, x[8 * c + 2], x[8 * c + 3]) +
                                nv_dot8_dec(wa2, wb2, x[8 * c + 4], x[8 * c + 5]) + nv_dot8_dec(wa3, wb3, x[8 * c + 6], x[8 * c + 7]);
                a0[j] += rw == 0 ? t : 0.0f;
                a1[j] += rw == 1 ? t : 0.0f;
                a2[j] += rw == 2 ? t : 0.0f;
                a3[j] += rw == 3 ? t : 0.0f;
            }
        }
    }
    for (uint j = 0; j < NR; ++j) {
        if (j >= len) break;
        const float b0 = simd_sum(a0[j]), b1 = simd_sum(a1[j]), b2 = simd_sum(a2[j]), b3 = simd_sum(a3[j]);
        if (lane == 0) {
            const uint rk = run[j] / p.k, sk = run[j] % p.k;
            device float *gu = A + p.base[rk] + p.gu + sk * p.rows + 4 * q;
            gu[0] = b0;
            gu[1] = b1;
            gu[2] = b2;
            gu[3] = b3;
            A[p.base[rk] + p.act + sk * p.inter + 2 * q] = swiglu(b0, b1, p.gc, p.uc);
            A[p.base[rk] + p.act + sk * p.inter + 2 * q + 1] = swiglu(b2, b3, p.gc, p.uc);
        }
    }
}

// experts_w13_mxfp8 for nr rows (row k's row pairs follow row k − 1's).
template <uint NR>
static inline void w13_mxfp8_rows_t(constant W13RowsP &p, device float *A, device const uchar *vals, device const uchar *scales,
                                    device const uint *I, uint tg, uint nsg, uint sgi, uint lane) {
    const uint per_row = p.k * p.inter;
    const uint all = tg * nsg + sgi;
    if (all >= p.nr * per_row) return;
    const uint row = all / per_row, pair = all % per_row;
    const uint slot = pair / p.inter, jj = pair % p.inter;
    uint run[NR];
    const uint len = expert_run<NR>(I, p.ibase, p.ids, p.nr, p.k, row * p.k + slot, lane, run);
    if (len == 0u) return;
    const uint e = I[p.ibase[row] + p.ids + slot];
    const uint n16 = p.cols / 16;
    const ulong r0 = ulong(e) * p.rows + 2 * jj;
    device const uint4 *v4 = (device const uint4 *)(vals + r0 * p.cols);
    device const uchar *sc = scales + r0 * (p.cols / 32);
    device const float4 *xs[NR];
    for (uint j = 0; j < NR; ++j) xs[j] = (device const float4 *)(A + p.base[run[j < len ? j : 0u] / p.k] + p.x);
    float a0[NR], a1[NR];
    for (uint j = 0; j < NR; ++j) {
        a0[j] = 0.0f;
        a1[j] = 0.0f;
    }
    for (uint f = lane; f < 2 * n16; f += 32) {
        const uint rw = f / n16, c = f % n16;
        const uint4 v = v4[f];
        const float s = e8m0(sc[rw * (p.cols / 32) + c / 2]);
        const float4 m0 = mx_dec4(v.x, s), m1 = mx_dec4(v.y, s), m2 = mx_dec4(v.z, s), m3 = mx_dec4(v.w, s);
        for (uint j = 0; j < NR; ++j) {
            if (j < len) {
                device const float4 *x = xs[j];
                const float t = dot(m0, x[4 * c]) + dot(m1, x[4 * c + 1]) + dot(m2, x[4 * c + 2]) + dot(m3, x[4 * c + 3]);
                a0[j] += rw == 0 ? t : 0.0f;
                a1[j] += rw == 1 ? t : 0.0f;
            }
        }
    }
    for (uint j = 0; j < NR; ++j) {
        if (j >= len) break;
        const float b0 = simd_sum(a0[j]), b1 = simd_sum(a1[j]);
        if (lane == 0) {
            const uint rk = run[j] / p.k, sk = run[j] % p.k;
            A[p.base[rk] + p.gu + sk * p.rows + 2 * jj] = b0;
            A[p.base[rk] + p.gu + sk * p.rows + 2 * jj + 1] = b1;
            A[p.base[rk] + p.act + sk * p.inter + jj] = swiglu(b0, b1, p.gc, p.uc);
        }
    }
}

#define W13_ROWS(NR)                                                                                              \
kernel void experts_w13_nvfp4_rows##NR(constant W13RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],        \
                                       device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
                                       device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]], TG_IDS) { \
    w13_nvfp4_rows_t<NR>(p, A, codes, scales, gs, I, tg, nsg, sgi, lane);                                         \
}                                                                                                                 \
kernel void experts_w13_mxfp8_rows##NR(constant W13RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],        \
                                       device const uchar *vals [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
                                       device const uint *I [[buffer(8)]], TG_IDS) {                              \
    w13_mxfp8_rows_t<NR>(p, A, vals, scales, I, tg, nsg, sgi, lane);                                              \
}
W13_ROWS(2)
W13_ROWS(4)
W13_ROWS(8)

// experts_w2_*'s parameters (W2P: s_in and s_out are row 0's), then the rows' (their parities).
struct W2RowsP { uint rows, cols, k, act, down, out, ids, wts, conv, y, s_in0, s_out0, resid, sum; float div; uint nr; uint base[8]; uint ibase[8];
                 uint s_in[8]; uint s_out[8]; };

// The down projections of experts_w2_* for nr rows: a threadgroup per (row, 8 output rows), simdgroup s for
// the row's rank slot s, as the one-row kernel; a run's owner writes every holder's down[slot][r].
template <uint NR, bool NV>
static inline void w2_rows_t(constant W2RowsP &p, device float *A, device const uchar *data, device const uchar *scales,
                             device const float *gs, device const uint *I, uint tg, uint sgi, uint lane) {
    const uint nblk = (p.rows + W2R - 1) / W2R;
    if (tg >= p.nr * nblk) return;
    const uint row = tg / nblk, r0 = (tg % nblk) * W2R, slot = sgi;
    uint run[NR];
    const uint len = expert_run<NR>(I, p.ibase, p.ids, p.nr, p.k, row * p.k + slot, lane, run);
    if (len == 0u) return;
    const uint e = I[p.ibase[row] + p.ids + slot];
    const uint nrr = min(uint(W2R), p.rows - r0);
    const ulong rr = ulong(e) * p.rows + r0;
    device const float4 *xs[NR];
    for (uint j = 0; j < NR; ++j) {
        const uint h = run[j < len ? j : 0u];
        xs[j] = (device const float4 *)(A + p.base[h / p.k] + p.act + (h % p.k) * p.cols);
    }
    float acc[NR][W2R];
    for (uint j = 0; j < NR; ++j) {
        for (uint i = 0; i < W2R; ++i) acc[j][i] = 0.0f;
    }
    if (NV) {
        const float g = gs[e];
        const uint n32 = p.cols / 32;
        device const uint4 *c4 = (device const uint4 *)(data + rr * (p.cols / 2));
        device const ushort *sc2 = (device const ushort *)(scales + rr * (p.cols / 16));
        for (uint f = lane; f < nrr * n32; f += 32) {
            const uint rw = f / n32, c = f % n32;
            const uint4 v = c4[f];
            const uint s2 = uint(sc2[f]);
            const float s0 = e4m3(s2 & 255u) * g, s1 = e4m3(s2 >> 8) * g;
            float4 wa0, wb0, wa1, wb1, wa2, wb2, wa3, wb3;
            nv_dec8_hf(v.x, s0, wa0, wb0);
            nv_dec8_hf(v.y, s0, wa1, wb1);
            nv_dec8_hf(v.z, s1, wa2, wb2);
            nv_dec8_hf(v.w, s1, wa3, wb3);
            for (uint j = 0; j < NR; ++j) {
                if (j < len) {
                    device const float4 *x = xs[j];
                    const float t = nv_dot8_dec(wa0, wb0, x[8 * c], x[8 * c + 1]) + nv_dot8_dec(wa1, wb1, x[8 * c + 2], x[8 * c + 3]) +
                                    nv_dot8_dec(wa2, wb2, x[8 * c + 4], x[8 * c + 5]) + nv_dot8_dec(wa3, wb3, x[8 * c + 6], x[8 * c + 7]);
                    for (uint i = 0; i < W2R; ++i) acc[j][i] += rw == i ? t : 0.0f;
                }
            }
        }
    } else {
        const uint n16 = p.cols / 16;
        device const uint4 *v4 = (device const uint4 *)(data + rr * p.cols);
        device const uchar *sc = scales + rr * (p.cols / 32);
        for (uint f = lane; f < nrr * n16; f += 32) {
            const uint rw = f / n16, c = f % n16;
            const uint4 v = v4[f];
            const float s = e8m0(sc[rw * (p.cols / 32) + c / 2]);
            const float4 m0 = mx_dec4(v.x, s), m1 = mx_dec4(v.y, s), m2 = mx_dec4(v.z, s), m3 = mx_dec4(v.w, s);
            for (uint j = 0; j < NR; ++j) {
                if (j < len) {
                    device const float4 *x = xs[j];
                    const float t = dot(m0, x[4 * c]) + dot(m1, x[4 * c + 1]) + dot(m2, x[4 * c + 2]) + dot(m3, x[4 * c + 3]);
                    for (uint i = 0; i < W2R; ++i) acc[j][i] += rw == i ? t : 0.0f;
                }
            }
        }
    }
    for (uint j = 0; j < NR; ++j) {
        if (j >= len) break;
        for (uint i = 0; i < W2R; ++i) acc[j][i] = simd_sum(acc[j][i]);
        if (lane < W2R && r0 + lane < p.rows) {
            float v = acc[j][0];
            for (uint i = 1; i < W2R; ++i) v = lane == i ? acc[j][i] : v;
            A[p.base[run[j] / p.k] + p.down + (run[j] % p.k) * p.rows + r0 + lane] = v;
        }
    }
}

#define W2_ROWS(NR)                                                                                               \
kernel void experts_w2_nvfp4_rows##NR(constant W2RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],          \
                                      device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
                                      device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]], TG_IDS) { \
    w2_rows_t<NR, true>(p, A, codes, scales, gs, I, tg, sgi, lane);                                               \
}                                                                                                                 \
kernel void experts_w2_mxfp8_rows##NR(constant W2RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],          \
                                      device const uchar *vals [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
                                      device const uint *I [[buffer(8)]], TG_IDS) {                               \
    w2_rows_t<NR, false>(p, A, vals, scales, (device const float *)scales, I, tg, sgi, lane);                     \
}
W2_ROWS(2)
W2_ROWS(4)
W2_ROWS(8)

// The combination after experts_w2_*_rows, for nr rows: row k's moe[r] = Σ_slot down · weight over its
// own slots in rank order, then (conv) its conv after the MoE on its own state (its session's conv buffer,
// S0..S7 at buffers 16..23, at its parity) and the stream out: w2_finish's slot-0 lanes, one thread an
// output row r of a row (threadgroups (r blocks, rows)).
kernel void experts_w2_combine_rows(constant W2RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],
                                    device const ushort *taps [[buffer(5)]],
                                    device float *S0 [[buffer(16)]], device float *S1 [[buffer(17)]],
                                    device float *S2 [[buffer(18)]], device float *S3 [[buffer(19)]],
                                    device float *S4 [[buffer(20)]], device float *S5 [[buffer(21)]],
                                    device float *S6 [[buffer(22)]], device float *S7 [[buffer(23)]],
                                    uint2 tgp [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
                                    uint2 ntg [[threads_per_threadgroup]]) {
    const uint k = tgp.y, r = tgp.x * ntg.x + tid.x;
    if (k >= p.nr || r >= p.rows) return;
    const uint b = p.base[k];
    float o = 0.0f;
    for (uint s = 0; s < p.k; ++s) o += A[b + p.down + s * p.rows + r] * A[b + p.wts + s];
    A[b + p.out + r] = o;
    if (p.conv) {
        device float *S = k == 0 ? S0 : k == 1 ? S1 : k == 2 ? S2 : k == 3 ? S3 : k == 4 ? S4 : k == 5 ? S5 : k == 6 ? S6 : S7;
        const uint si = p.s_in[k], so = p.s_out[k];
        const uint c = p.rows;
        const float x0 = S[si + r], x1 = S[si + c + r], x2 = S[si + 2 * c + r];
        device const ushort *t = taps + r * 4;
        float s = 0.0f;
        s = fma(bf(t[0]), x0, s);
        s = fma(bf(t[1]), x1, s);
        s = fma(bf(t[2]), x2, s);
        s = fma(bf(t[3]), o, s);
        const float y = (s + o) / p.div;
        A[b + p.y + r] = y;
        A[b + p.sum + r] = A[b + p.resid + r] + y;
        S[so + r] = x1;
        S[so + c + r] = x2;
        S[so + 2 * c + r] = o;
    }
}

// route_topk for nr rows: threadgroup k (one simdgroup) routes row k, as route_topk (route_row) does.
struct RouteRowsP { RouteP r; uint nr; uint base[8]; uint ibase[8]; };

kernel void route_topk_rows(constant RouteRowsP &p [[buffer(0)]], device float *A [[buffer(1)]],
                            device const float *bias [[buffer(2)]], device uint *I [[buffer(8)]],
                            uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float score[128];
    threadgroup float biased[128];
    threadgroup uint chosen[8];
    if (tg >= p.nr) return;
    const uint b = p.base[tg], ib = p.ibase[tg];
    route_row(p.r, A, bias, I, p.r.logits + b, p.r.wts + b, p.r.ids + ib, p.r.forced + ib, lane, score, biased, chosen);
}

// Attempt 2, w13 NVFP4: a simdgroup takes two neighbouring quads of the one-row grid (q and q + 1 of a slot,
// the next 4 rows), whose lane walks are the same: so each holder's x chunk is loaded once for both. Each
// (holder, quad)'s sum is still the one-row kernel's expression, in its lane walk and order. The host checks
// that half of inter is even. (w2's form of it, the blocks r0 and r0 + 8, was slower at every R: dropped.)
template <uint NR>
static inline void w13_nvfp4_rowsq_t(constant W13RowsP &p, device float *A, device const uchar *codes, device const uchar *scales,
                                     device const float *gs, device const uint *I, uint tg, uint nsg, uint sgi, uint lane) {
    const uint half_inter = p.inter / 2, pairs = half_inter / 2, per_row = p.k * pairs;
    const uint all = tg * nsg + sgi;
    if (all >= p.nr * per_row) return;
    const uint row = all / per_row, qp = all % per_row;
    const uint slot = qp / pairs, q = 2 * (qp % pairs);
    uint run[NR];
    const uint len = expert_run<NR>(I, p.ibase, p.ids, p.nr, p.k, row * p.k + slot, lane, run);
    if (len == 0u) return;
    const uint e = I[p.ibase[row] + p.ids + slot];
    const float g = gs[e];
    const uint n32 = p.cols / 32, m = 4 * n32;
    const ulong r0 = ulong(e) * p.rows + 4 * q;
    device const uint4 *c4 = (device const uint4 *)(codes + r0 * (p.cols / 2));
    device const ushort *sc2 = (device const ushort *)(scales + r0 * (p.cols / 16));
    device const float4 *xs[NR];
    for (uint j = 0; j < NR; ++j) xs[j] = (device const float4 *)(A + p.base[run[j < len ? j : 0u] / p.k] + p.x);
    float a0[NR], a1[NR], a2[NR], a3[NR], b0[NR], b1[NR], b2[NR], b3[NR];
    for (uint j = 0; j < NR; ++j) {
        a0[j] = 0.0f;
        a1[j] = 0.0f;
        a2[j] = 0.0f;
        a3[j] = 0.0f;
        b0[j] = 0.0f;
        b1[j] = 0.0f;
        b2[j] = 0.0f;
        b3[j] = 0.0f;
    }
    for (uint f = lane; f < m; f += 32) {
        const uint rw = f / n32, c = f % n32;
        const uint4 v = c4[f], u = c4[f + m];
        const uint s2 = uint(sc2[f]), z2 = uint(sc2[f + m]);
        const float s0 = e4m3(s2 & 255u) * g, s1 = e4m3(s2 >> 8) * g;
        const float z0 = e4m3(z2 & 255u) * g, z1 = e4m3(z2 >> 8) * g;
        float4 wa0, wb0, wa1, wb1, wa2, wb2, wa3, wb3, ua0, ub0, ua1, ub1, ua2, ub2, ua3, ub3;
        nv_dec8_hf(v.x, s0, wa0, wb0);
        nv_dec8_hf(v.y, s0, wa1, wb1);
        nv_dec8_hf(v.z, s1, wa2, wb2);
        nv_dec8_hf(v.w, s1, wa3, wb3);
        nv_dec8_hf(u.x, z0, ua0, ub0);
        nv_dec8_hf(u.y, z0, ua1, ub1);
        nv_dec8_hf(u.z, z1, ua2, ub2);
        nv_dec8_hf(u.w, z1, ua3, ub3);
        for (uint j = 0; j < NR; ++j) {
            if (j < len) {
                device const float4 *x = xs[j];
                const float4 x0 = x[8 * c], x1 = x[8 * c + 1], x2 = x[8 * c + 2], x3 = x[8 * c + 3];
                const float4 x4 = x[8 * c + 4], x5 = x[8 * c + 5], x6 = x[8 * c + 6], x7 = x[8 * c + 7];
                const float t = nv_dot8_dec(wa0, wb0, x0, x1) + nv_dot8_dec(wa1, wb1, x2, x3) + nv_dot8_dec(wa2, wb2, x4, x5) +
                                nv_dot8_dec(wa3, wb3, x6, x7);
                const float tu = nv_dot8_dec(ua0, ub0, x0, x1) + nv_dot8_dec(ua1, ub1, x2, x3) + nv_dot8_dec(ua2, ub2, x4, x5) +
                                 nv_dot8_dec(ua3, ub3, x6, x7);
                a0[j] += rw == 0 ? t : 0.0f;
                a1[j] += rw == 1 ? t : 0.0f;
                a2[j] += rw == 2 ? t : 0.0f;
                a3[j] += rw == 3 ? t : 0.0f;
                b0[j] += rw == 0 ? tu : 0.0f;
                b1[j] += rw == 1 ? tu : 0.0f;
                b2[j] += rw == 2 ? tu : 0.0f;
                b3[j] += rw == 3 ? tu : 0.0f;
            }
        }
    }
    for (uint j = 0; j < NR; ++j) {
        if (j >= len) break;
        const float h0 = simd_sum(a0[j]), h1 = simd_sum(a1[j]), h2 = simd_sum(a2[j]), h3 = simd_sum(a3[j]);
        const float k0 = simd_sum(b0[j]), k1 = simd_sum(b1[j]), k2 = simd_sum(b2[j]), k3 = simd_sum(b3[j]);
        if (lane == 0) {
            const uint rk = run[j] / p.k, sk = run[j] % p.k;
            device float *gu = A + p.base[rk] + p.gu + sk * p.rows + 4 * q;
            gu[0] = h0;
            gu[1] = h1;
            gu[2] = h2;
            gu[3] = h3;
            gu[4] = k0;
            gu[5] = k1;
            gu[6] = k2;
            gu[7] = k3;
            device float *act = A + p.base[rk] + p.act + sk * p.inter + 2 * q;
            act[0] = swiglu(h0, h1, p.gc, p.uc);
            act[1] = swiglu(h2, h3, p.gc, p.uc);
            act[2] = swiglu(k0, k1, p.gc, p.uc);
            act[3] = swiglu(k2, k3, p.gc, p.uc);
        }
    }
}

#define WQ_ROWS(NR)                                                                                               \
kernel void experts_w13_nvfp4_rowsq##NR(constant W13RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],       \
                                        device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
                                        device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]], TG_IDS) { \
    w13_nvfp4_rowsq_t<NR>(p, A, codes, scales, gs, I, tg, nsg, sgi, lane);                                        \
}
WQ_ROWS(2)
WQ_ROWS(4)
WQ_ROWS(8)

// ---------------------------------------------------------------------------------------------
// Row grids for the small kernels that bind only the arena and shared weights (the depth
// mixes, the controllers' down and out). One dispatch takes every row: threadgroup tg runs row tg / ntg's
// threadgroup tg % ntg of the one-row kernel, its code copied verbatim, with the arena at the row's block (A +
// base[k]). The same threadgroup size, partition, reductions and expressions: each row's bits are the one-row
// kernel's. The rows' parameters follow the one-row kernel's: nr, ntg (its threadgroups), base[8].
struct MixNRowsP { MixNP m; uint nr, ntg; uint base[8]; };

kernel void depth_mix_n_rows(constant MixNRowsP &pp [[buffer(0)]], device float *A0 [[buffer(1)]],
                             device const float *q0 [[buffer(2)]], device const float *q1 [[buffer(3)]],
                             device const float *q2 [[buffer(4)]], device const float *q3 [[buffer(5)]], TG_IDS) {
    if (tg / pp.ntg >= pp.nr) return;
    constant MixNP &p = pp.m;
    device float *A = A0 + pp.base[tg / pp.ntg];
    const uint t = tg % pp.ntg;
    threadgroup float s[33];
    threadgroup float lgs[8];
    device const float *q = t == 0 ? q0 : (t == 1 ? q1 : (t == 2 ? q2 : q3));
    device const float *h = A + p.h;
    float ss = 0.0f;
    for (uint c = tid; c < p.d; c += ntg) ss += h[c] * h[c];
    const float nf = 1.0f / sqrt(tg_sum(ss, s, sgi, nsg, lane) / float(p.d) + p.eps);
    if (t == 0) {
        for (uint c = tid; c < p.d; c += ntg) A[p.nout + c] = h[c] * nf;
    }
    const uint last = p.n - 1;
    if (sgi < p.n) {
        const bool isn = sgi == last;
        device const float4 *src4 = (device const float4 *)(isn ? h : A + p.src[sgi]);
        device const float4 *q4 = (device const float4 *)q;
        float acc = 0.0f;
        for (uint c = lane; c < p.d / 4; c += 32) {
            float4 v = src4[c];
            if (isn) v = v * nf;
            acc += dot(v, q4[c]);
        }
        acc = simd_sum(acc);
        if (lane == 0) lgs[sgi] = acc * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lg[8];
    for (uint i = 0; i < p.n; ++i) lg[i] = lgs[i];
    float m = -INFINITY;
    for (uint i = 0; i < p.n; ++i) m = max(m, lg[i]);
    float e[8];
    float z = 0.0f;
    for (uint i = 0; i < p.n; ++i) { e[i] = exp(lg[i] - m); z += e[i]; }
    for (uint i = 0; i < p.n; ++i) e[i] = e[i] / z;
    for (uint c = tid; c < p.d; c += ntg) {
        float v = 0.0f;
        for (uint i = 0; i < p.n; ++i) v = fma(e[i], i == last ? h[c] * nf : A[p.src[i] + c], v);
        A[p.out + t * p.d + c] = v;
    }
}

struct MixRowsP { MixP m; uint nr, ntg; uint base[8]; };

kernel void depth_mix_rows(constant MixRowsP &pp [[buffer(0)]], device float *A0 [[buffer(1)]],
                           device const float *q0 [[buffer(2)]], device const float *q1 [[buffer(3)]],
                           device const float *q2 [[buffer(4)]], device const float *q3 [[buffer(5)]], TG_IDS) {
    if (tg / pp.ntg >= pp.nr) return;
    constant MixP &p = pp.m;
    device float *A = A0 + pp.base[tg / pp.ntg];
    const uint t = tg % pp.ntg;
    threadgroup float s[33];
    device const float *q = t == 0 ? q0 : (t == 1 ? q1 : (t == 2 ? q2 : q3));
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
        A[p.out + t * p.d + c] = v;
    }
}

struct CtlDownPxRows { CtlDownPx m; uint nr, ntg; uint base[8]; };

kernel void ctl_down_px_rows(constant CtlDownPxRows &pp [[buffer(0)]], device float *A0 [[buffer(1)]],
                             device const ushort *W0 [[buffer(2)]], device const ushort *W1 [[buffer(3)]],
                             device const ushort *W2 [[buffer(4)]], TG_IDS) {
    if (tg / pp.ntg >= pp.nr) return;
    constant CtlDownPx &p = pp.m;
    device float *A = A0 + pp.base[tg / pp.ntg];
    const uint t = tg % pp.ntg;
    threadgroup float sh[33];
    threadgroup float part[8];
    const uint per_job = p.rank / 2, job = t / per_job, jt = t % per_job;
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

struct CtlOutPxRows { CtlOutPx m; uint nr, ntg; uint base[8]; };

kernel void ctl_out_px_rows(constant CtlOutPxRows &pp [[buffer(0)]], device float *A0 [[buffer(1)]],
                            device const ushort *F0 [[buffer(2)]], device const ushort *G0 [[buffer(3)]],
                            device const ushort *F1 [[buffer(4)]], device const ushort *G1 [[buffer(5)]],
                            device const ushort *F2 [[buffer(6)]], device const ushort *G2 [[buffer(7)]], TG_IDS) {
    if (tg / pp.ntg >= pp.nr) return;
    constant CtlOutPx &p = pp.m;
    device float *A = A0 + pp.base[tg / pp.ntg];
    const uint t = tg % pp.ntg;
    const uint job = t / p.tgs;
    if (job >= p.jobs) return;
    device const ushort *F = job == 0 ? F0 : (job == 1 ? F1 : F2);
    device const ushort *G = job == 0 ? G0 : (job == 1 ? G1 : G2);
    const uint L = p.rank / 8;
    const uint per = 32 / L;
    const uint c = ((t % p.tgs) * nsg + sgi) * per + lane / L, part = lane % L;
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

// ---------------------------------------------------------------------------------------------
// C1: the dense B-row GEMVs with two weight rows a simdgroup. px_dot_rows' lane walk depends only on the row's
// length, so rows r and r + 1 walk the same chunks c in the same order: each batch row's x chunk is loaded once
// for both. Each (weight row, batch row)'s sum is px_dot_rows', the same expression in the same order.
template <typename X, uint NR>
static inline void px_dot_rows2(device const uint *P, uint gb0, uint gb1, uint len, uint c0, uint lane, thread const X (&xs)[NR], uint nr,
                                thread float (&acc)[NR], thread float (&acd)[NR]) {
    device const uint *data = P + P[2];
    device const uint *dir = P + 4;
    const uint2 pal = uint2(P[0], P[1]);
    for (uint k = 0; k < NR; ++k) {
        acc[k] = 0.0f;
        acd[k] = 0.0f;
    }
    const uint nfull = len >> 10, tail = len & 1023u;
    uint lw[8];
    uint ex[32];
    for (uint b = 0; b < nfull; ++b) {
        px_full(data, dir[gb0 + b], lane, pal, lw, ex);
        float4 w0[8];
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) w0[i] = PX_W4(lw, ex, 4u * i);
        px_full(data, dir[gb1 + b], lane, pal, lw, ex);
        #pragma unroll
        for (uint q = 0; q < 4u; ++q) {
            const uint c = c0 + 128u * b + lane + 32u * q;
            const float4 va = PX_W4(lw, ex, 8u * q), vb = PX_W4(lw, ex, 8u * q + 4u);
            for (uint k = 0; k < NR; ++k) {
                if (k < nr) {
                    const float4 xa = xs[k].a(c), xb = xs[k].b(c);
                    acc[k] += dot(w0[2u * q], xa) + dot(w0[2u * q + 1u], xb);
                    acd[k] += dot(va, xa) + dot(vb, xb);
                }
            }
        }
    }
    if (tail != 0u) {
        uint sl[2];
        uint se[8];
        bool on, on1;
        px_short(data, dir[gb0 + nfull], tail, lane, lane, 32u, pal, sl, se, on);
        const float4 ta = PX_W4(sl, se, 0u), tb = PX_W4(sl, se, 4u);
        px_short(data, dir[gb1 + nfull], tail, lane, lane, 32u, pal, sl, se, on1);
        const uint c = c0 + 128u * nfull + lane;
        if (on || on1) {
            const float4 ua = PX_W4(sl, se, 0u), ub = PX_W4(sl, se, 4u);
            for (uint k = 0; k < NR; ++k) {
                if (k < nr) {
                    const float4 xa = xs[k].a(c), xb = xs[k].b(c);
                    if (on) acc[k] += dot(ta, xa) + dot(tb, xb);
                    if (on1) acd[k] += dot(ua, xa) + dot(ub, xb);
                }
            }
        }
    }
}

// gemv_px_rows (the head, with its cap) with two weight rows a simdgroup.
template <uint NR>
static inline void gemv_px_rowsq_t(constant GemvRowsP &p, device float *A, device const uint *P, uint tg, uint nsg, uint sgi, uint lane) {
    const uint r = 2u * (tg * nsg + sgi);
    if (r >= p.rows) return;
    const bool two = r + 1u < p.rows;
    XPlain xs[NR];
    for (uint k = 0; k < NR; ++k) xs[k].x = (device const float4 *)(A + p.base[k < p.nr ? k : 0] + p.x);
    float acc[NR], acd[NR];
    px_dot_rows2<XPlain, NR>(P, r * P[3], (two ? r + 1u : r) * P[3], p.cols, 0u, lane, xs, p.nr, acc, acd);
    for (uint k = 0; k < NR; ++k) {
        if (k < p.nr) {
            const float a = simd_sum(acc[k]), b = simd_sum(acd[k]);
            if (lane == 0) {
                A[p.base[k] + p.y + r] = p.cap > 0.0f ? safe_tanh_div(a, p.cap) * p.cap : a;
                if (two) A[p.base[k] + p.y + r + 1u] = p.cap > 0.0f ? safe_tanh_div(b, p.cap) * p.cap : b;
            }
        }
    }
}

#define GEMV_PX_ROWSQ(NR)                                                                                        \
kernel void gemv_px_rowsq##NR(constant GemvRowsP &p [[buffer(0)]], device float *A [[buffer(1)]],                \
                              device const uint *P [[buffer(2)]], TG_IDS) {                                      \
    gemv_px_rowsq_t<NR>(p, A, P, tg, nsg, sgi, lane);                                                            \
}
GEMV_PX_ROWSQ(2)
GEMV_PX_ROWSQ(4)
GEMV_PX_ROWSQ(8)

// gemv_multi_pre_rows with two weight rows a simdgroup: simdgroup g takes rows 2g and 2g + 1 of the jobs'
// padded row space (a job starts at a multiple of RPG, so a pair never straddles two jobs).
template <uint NR>
static inline void gemv_multi_pre_q_t(constant GemvMPxRows &p, device float *A, device const ushort *W0, device const ushort *W1,
                                      device const ushort *W2, device const ushort *W3, device const ushort *W4, device const ushort *W5,
                                      device const ushort *W6, device const ushort *W7, uint tg, uint sgi, uint nsg, uint lane) {
    const uint r = 2u * (tg * nsg + sgi);
    if (r >= p.start[p.n]) return;
    uint j = 0;
    while (j + 1 < p.n && r >= p.start[j + 1]) ++j;
    const uint rr = r - p.start[j];
    if (rr >= p.rows[j]) return;
    const bool two = rr + 1u < p.rows[j];
    device const ushort *W = j == 0 ? W0 : j == 1 ? W1 : j == 2 ? W2 : j == 3 ? W3 : j == 4 ? W4 : j == 5 ? W5 : j == 6 ? W6 : W7;
    float acc[NR], acd[NR];
    if ((p.packed >> j) & 1u) {
        XPlain xs[NR];
        for (uint k = 0; k < NR; ++k) xs[k].x = (device const float4 *)(A + p.base[k < p.nr ? k : 0] + p.x[j]);
        device const uint *P = (device const uint *)W;
        px_dot_rows2<XPlain, NR>(P, rr * P[3], (two ? rr + 1u : rr) * P[3], p.cols, 0u, lane, xs, p.nr, acc, acd);
    } else {
        // Raw BF16 rows: gemv_multi_pre_rows' loop, once a row.
        const uint n8 = p.cols / 8;
        for (uint h = 0; h < 2u; ++h) {
            device const uint4 *w = (device const uint4 *)(W + ulong(two ? rr + h : rr) * p.cols);
            float a[NR];
            for (uint k = 0; k < NR; ++k) a[k] = 0.0f;
            for (uint c = lane; c < n8; c += 32) {
                const uint4 v = w[c];
                const float4 wa = bf16x4(v.xy), wb = bf16x4(v.zw);
                for (uint k = 0; k < NR; ++k) {
                    if (k < p.nr) {
                        device const float4 *x4 = (device const float4 *)(A + p.base[k] + p.x[j]);
                        a[k] += dot(wa, x4[2 * c]) + dot(wb, x4[2 * c + 1]);
                    }
                }
            }
            for (uint k = 0; k < NR; ++k) {
                if (h == 0) acc[k] = a[k]; else acd[k] = a[k];
            }
        }
    }
    for (uint k = 0; k < NR; ++k) {
        if (k < p.nr) {
            const float a = simd_sum(acc[k]), b = simd_sum(acd[k]);
            if (lane == 0) {
                A[p.base[k] + p.y[j] + rr] = a;
                if (two) A[p.base[k] + p.y[j] + rr + 1u] = b;
            }
        }
    }
}

#define GEMV_MULTI_PRE_ROWSQ(NR)                                                                                  \
kernel void gemv_multi_pre_rowsq##NR(constant GemvMPxRows &p [[buffer(0)]], device float *A [[buffer(1)]],        \
                                     device const ushort *W0 [[buffer(2)]], device const ushort *W1 [[buffer(3)]], \
                                     device const ushort *W2 [[buffer(4)]], device const ushort *W3 [[buffer(5)]], \
                                     device const ushort *W4 [[buffer(6)]], device const ushort *W5 [[buffer(7)]], \
                                     device const ushort *W6 [[buffer(8)]], device const ushort *W7 [[buffer(9)]], \
                                     TG_IDS) {                                                                    \
    gemv_multi_pre_q_t<NR>(p, A, W0, W1, W2, W3, W4, W5, W6, W7, tg, sgi, nsg, lane);                             \
}
GEMV_MULTI_PRE_ROWSQ(2)
GEMV_MULTI_PRE_ROWSQ(4)
GEMV_MULTI_PRE_ROWSQ(8)

// gemv_conv_px_rows with two weight rows a simdgroup; each row's epilogue as gemv_conv_px_rows'.
static inline void conv_px_row_epi(constant GemvConvRowsP &p, device float *A, device const ushort *taps, device float *S, uint k, uint r, float a) {
    const uint b = p.base[k], si = p.s_in[k], so = p.s_out[k];
    A[b + p.y + r] = a;
    const uint c = p.rows;
    const float x0 = S[si + r], x1 = S[si + c + r], x2 = S[si + 2 * c + r];
    device const ushort *t = taps + r * 4;
    float s = 0.0f;
    s = fma(bf(t[0]), x0, s);
    s = fma(bf(t[1]), x1, s);
    s = fma(bf(t[2]), x2, s);
    s = fma(bf(t[3]), a, s);
    const float y = (s + a) / p.div;
    A[b + p.yc + r] = y;
    if (p.has_resid) A[b + p.sum + r] = A[b + p.resid + r] + y;
    S[so + r] = x1;
    S[so + c + r] = x2;
    S[so + 2 * c + r] = a;
}

template <uint NR>
static inline void gemv_conv_px_rowsq_t(constant GemvConvRowsP &p, device float *A, device const uint *P, device const ushort *taps,
                                        device float *S0, device float *S1, device float *S2, device float *S3,
                                        device float *S4, device float *S5, device float *S6, device float *S7,
                                        uint tg, uint nsg, uint sgi, uint lane) {
    const uint r = 2u * (tg * nsg + sgi);
    if (r >= p.rows) return;
    const bool two = r + 1u < p.rows;
    XPlain xs[NR];
    for (uint k = 0; k < NR; ++k) xs[k].x = (device const float4 *)(A + p.base[k < p.nr ? k : 0] + p.x);
    float acc[NR], acd[NR];
    px_dot_rows2<XPlain, NR>(P, r * P[3], (two ? r + 1u : r) * P[3], p.cols, 0u, lane, xs, p.nr, acc, acd);
    for (uint k = 0; k < NR; ++k) {
        if (k >= p.nr) continue;
        const float a = simd_sum(acc[k]), b = simd_sum(acd[k]);
        if (lane != 0) continue;
        device float *S = k == 0 ? S0 : k == 1 ? S1 : k == 2 ? S2 : k == 3 ? S3 : k == 4 ? S4 : k == 5 ? S5 : k == 6 ? S6 : S7;
        conv_px_row_epi(p, A, taps, S, k, r, a);
        if (two) conv_px_row_epi(p, A, taps, S, k, r + 1u, b);
    }
}

#define GEMV_CONV_PX_ROWSQ(NR)                                                                                    \
kernel void gemv_conv_px_rowsq##NR(constant GemvConvRowsP &p [[buffer(0)]], device float *A [[buffer(1)]],        \
                                   device const uint *P [[buffer(2)]], device const ushort *taps [[buffer(3)]],   \
                                   device float *S0 [[buffer(16)]], device float *S1 [[buffer(17)]],              \
                                   device float *S2 [[buffer(18)]], device float *S3 [[buffer(19)]],              \
                                   device float *S4 [[buffer(20)]], device float *S5 [[buffer(21)]],              \
                                   device float *S6 [[buffer(22)]], device float *S7 [[buffer(23)]], TG_IDS) {    \
    gemv_conv_px_rowsq_t<NR>(p, A, P, taps, S0, S1, S2, S3, S4, S5, S6, S7, tg, nsg, sgi, lane);                  \
}
GEMV_CONV_PX_ROWSQ(2)
GEMV_CONV_PX_ROWSQ(4)
GEMV_CONV_PX_ROWSQ(8)

// ---------------------------------------------------------------------------------------------
// Controllers with the weights read once for every row (the row grids above read them a
// row at a time). The one-row grid; each threadgroup forms every row's norms (the one-row kernel's tg_sum, row
// by row) and every weight block is decoded once and feeds each row's dot, the one-row kernel's expression in
// its order (px_dot_rows). Parameters: the one-row kernel's, then nr, base[8].
struct CtlDownPxW { CtlDownPx m; uint nr; uint base[8]; };

template <uint NR>
static inline void ctl_down_px_w_t(constant CtlDownPxW &pp, device float *A0, device const ushort *W0, device const ushort *W1,
                                   device const ushort *W2, threadgroup float *sh, threadgroup float *part, uint tg, uint tid, uint ntg,
                                   uint sgi, uint nsg, uint lane) {
    constant CtlDownPx &p = pp.m;
    const uint per_job = p.rank / 2, job = tg / per_job, jt = tg % per_job;
    if (job >= p.jobs) return;
    device const ushort *W = job == 0 ? W0 : (job == 1 ? W1 : W2);
    float nx[NR], nm[NR];
    for (uint k = 0; k < NR; ++k) {
        if (k >= pp.nr) break;
        device float *A = A0 + pp.base[k];
        device const float *x = A + p.x[job];
        device const float *m = A + p.m[job];
        float sx = 0.0f, sm = 0.0f;
        for (uint c = tid; c < p.d; c += ntg) sx += x[c] * x[c];
        nx[k] = 1.0f / sqrt(tg_sum(sx, sh, sgi, nsg, lane) / float(p.d) + p.eps);
        for (uint c = tid; c < p.d; c += ntg) sm += m[c] * m[c];
        nm[k] = 1.0f / sqrt(tg_sum(sm, sh, sgi, nsg, lane) / float(p.d) + p.eps);
        if (jt == 0) {
            for (uint c = tid; c < p.d; c += ntg) {
                A[p.cat[job] + c] = x[c] * nx[k];
                A[p.cat[job] + p.d + c] = m[c] * nm[k];
            }
        }
    }
    const uint r = 2 * jt + sgi / 4, qtr = sgi % 4;
    const uint h8 = p.d / 8, per = 2 * h8 / 4;
    float acc[NR];
    for (uint k = 0; k < NR; ++k) acc[k] = 0.0f;
    if (r < p.rank) {
        if ((p.packed >> job) & 1u) {
            device const uint *P = (device const uint *)W;
            const uint bps = (8u * per + 1023u) >> 10;
            XCtl xs[NR];
            for (uint k = 0; k < NR; ++k) {
                const uint kk = k < pp.nr ? k : 0u;
                device const float *A = A0 + pp.base[kk];
                xs[k].x4 = (device const float4 *)(A + p.x[job]);
                xs[k].m4 = (device const float4 *)(A + p.m[job]);
                xs[k].h8 = h8;
                xs[k].nx = nx[kk];
                xs[k].nm = nm[kk];
            }
            px_dot_rows<XCtl, NR>(P, r * P[3] + qtr * bps, 8u * per, qtr * per, lane, xs, pp.nr, acc);
        } else {
            device const uint4 *w = (device const uint4 *)(W + ulong(r) * 2 * p.d);
            for (uint k = 0; k < NR; ++k) {
                if (k >= pp.nr) break;
                device const float *A = A0 + pp.base[k];
                device const float4 *x4 = (device const float4 *)(A + p.x[job]);
                device const float4 *m4 = (device const float4 *)(A + p.m[job]);
                float a = 0.0f;
                for (uint c = qtr * per + lane; c < (qtr + 1) * per; c += 32) {
                    const uint4 v = w[c];
                    const bool second = c >= h8;
                    const uint cc = second ? c - h8 : c;
                    const float n = second ? nm[k] : nx[k];
                    const float4 aa = (second ? m4[2 * cc] : x4[2 * cc]) * n, b = (second ? m4[2 * cc + 1] : x4[2 * cc + 1]) * n;
                    a += dot(bf16x4(v.xy), aa) + dot(bf16x4(v.zw), b);
                }
                acc[k] = a;
            }
        }
    }
    for (uint k = 0; k < NR; ++k) {
        if (k >= pp.nr) break;
        const float a = simd_sum(acc[k]);
        if (lane == 0) part[8 * k + sgi] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qtr == 0 && lane == 0 && r < p.rank) {
        for (uint k = 0; k < NR; ++k) {
            if (k >= pp.nr) break;
            A0[pp.base[k] + p.s[job] + r] = ((part[8 * k + sgi] + part[8 * k + sgi + 1]) + part[8 * k + sgi + 2]) + part[8 * k + sgi + 3];
        }
    }
}

#define CTL_DOWN_PX_W(NR)                                                                                         \
kernel void ctl_down_px_w##NR(constant CtlDownPxW &pp [[buffer(0)]], device float *A0 [[buffer(1)]],              \
                              device const ushort *W0 [[buffer(2)]], device const ushort *W1 [[buffer(3)]],       \
                              device const ushort *W2 [[buffer(4)]], TG_IDS) {                                    \
    threadgroup float sh[33];                                                                                     \
    threadgroup float part[8 * NR];                                                                               \
    ctl_down_px_w_t<NR>(pp, A0, W0, W1, W2, sh, part, tg, tid, ntg, sgi, nsg, lane);                              \
}
CTL_DOWN_PX_W(2)
CTL_DOWN_PX_W(4)
CTL_DOWN_PX_W(8)

struct CtlOutPxW { CtlOutPx m; uint nr; uint base[8]; };

// ctl_proj for nr rows: the row's block decoded once, each row's dot with its own s (A0 + base[k] + s_off).
template <uint NR>
static inline void ctl_proj_rows(device const ushort *W, bool coded, uint c, uint ok, uint rank, uint part, uint lane, uint L,
                                 device const float *A0, constant uint *base, uint s_off, uint nr, thread float (&out)[NR]) {
    for (uint k = 0; k < NR; ++k) out[k] = 0.0f;
    if (coded) {
        device const uint *P = (device const uint *)W;
        uint lw[2];
        uint ex[8];
        bool on;
        px_short(P + P[2], P[4 + (ok ? c : 0u)], ok ? rank : 0u, part, lane, L, uint2(P[0], P[1]), lw, ex, on);
        const float4 wa = PX_W4(lw, ex, 0u), wb = PX_W4(lw, ex, 4u);
        for (uint k = 0; k < NR; ++k) {
            if (k >= nr) break;
            device const float4 *s4 = (device const float4 *)(A0 + base[k] + s_off);
            out[k] = on ? dot(wa, s4[2 * part]) + dot(wb, s4[2 * part + 1]) : 0.0f;
        }
        return;
    }
    if (!ok) return;
    const uint4 v = ((device const uint4 *)(W + ulong(c) * rank))[part];
    const float4 wa = bf16x4(v.xy), wb = bf16x4(v.zw);
    for (uint k = 0; k < NR; ++k) {
        if (k >= nr) break;
        device const float4 *s4 = (device const float4 *)(A0 + base[k] + s_off);
        out[k] = dot(wa, s4[2 * part]) + dot(wb, s4[2 * part + 1]);
    }
}

template <uint NR>
static inline void ctl_out_px_w_t(constant CtlOutPxW &pp, device float *A0, device const ushort *F0, device const ushort *G0,
                                  device const ushort *F1, device const ushort *G1, device const ushort *F2, device const ushort *G2,
                                  uint tg, uint sgi, uint nsg, uint lane) {
    constant CtlOutPx &p = pp.m;
    const uint job = tg / p.tgs;
    if (job >= p.jobs) return;
    device const ushort *F = job == 0 ? F0 : (job == 1 ? F1 : F2);
    device const ushort *G = job == 0 ? G0 : (job == 1 ? G1 : G2);
    const uint L = p.rank / 8;
    const uint per = 32 / L;
    const uint c = ((tg % p.tgs) * nsg + sgi) * per + lane / L, part = lane % L;
    const uint ok = c < p.d;
    float f[NR], g[NR];
    ctl_proj_rows<NR>(F, (p.packed >> (2 * job)) & 1u, c, ok, p.rank, part, lane, L, A0, pp.base, p.s[job], pp.nr, f);
    ctl_proj_rows<NR>(G, (p.packed >> (2 * job + 1)) & 1u, c, ok, p.rank, part, lane, L, A0, pp.base, p.s[job], pp.nr, g);
    for (uint k = 0; k < NR; ++k) {
        if (k >= pp.nr) break;
        for (uint off = 1; off < L; off <<= 1) {
            f[k] += simd_shuffle_xor(f[k], off);
            g[k] += simd_shuffle_xor(g[k], off);
        }
    }
    if (c < p.d && part == 0) {
        for (uint k = 0; k < NR; ++k) {
            if (k >= pp.nr) break;
            device float *A = A0 + pp.base[k];
            A[p.f[job] + c] = f[k];
            A[p.g[job] + c] = g[k];
            A[p.out[job] + c] = (1.0f - safe_tanh(f[k])) * A[p.x[job] + c] + safe_tanh(g[k]) * A[p.m[job] + c];
        }
    }
}

#define CTL_OUT_PX_W(NR)                                                                                          \
kernel void ctl_out_px_w##NR(constant CtlOutPxW &pp [[buffer(0)]], device float *A0 [[buffer(1)]],                \
                             device const ushort *F0 [[buffer(2)]], device const ushort *G0 [[buffer(3)]],        \
                             device const ushort *F1 [[buffer(4)]], device const ushort *G1 [[buffer(5)]],        \
                             device const ushort *F2 [[buffer(6)]], device const ushort *G2 [[buffer(7)]], TG_IDS) { \
    ctl_out_px_w_t<NR>(pp, A0, F0, G0, F1, G1, F2, G2, tg, sgi, nsg, lane);                                       \
}
CTL_OUT_PX_W(2)
CTL_OUT_PX_W(4)
CTL_OUT_PX_W(8)

// ctl_down_px for nr rows in two passes (as gemv_multi's twin, B1's P0.5): first each row's [rms(x), rms(m)]
// into its cat (one threadgroup a job and row: the one-row kernel's norms and its cat write), then the GEMV
// over cat. cat holds x · nx and m · nm, the values the one-row kernel's XCtl forms on the fly, so each row's
// dot is the same terms in the same order.
kernel void ctl_down_norm_rows(constant CtlDownPxW &pp [[buffer(0)]], device float *A0 [[buffer(1)]], TG_IDS) {
    constant CtlDownPx &p = pp.m;
    threadgroup float sh[33];
    const uint job = tg % p.jobs, k = tg / p.jobs;
    if (k >= pp.nr) return;
    device float *A = A0 + pp.base[k];
    device const float *x = A + p.x[job];
    device const float *m = A + p.m[job];
    float sx = 0.0f, sm = 0.0f;
    for (uint c = tid; c < p.d; c += ntg) sx += x[c] * x[c];
    const float nx = 1.0f / sqrt(tg_sum(sx, sh, sgi, nsg, lane) / float(p.d) + p.eps);
    for (uint c = tid; c < p.d; c += ntg) sm += m[c] * m[c];
    const float nm = 1.0f / sqrt(tg_sum(sm, sh, sgi, nsg, lane) / float(p.d) + p.eps);
    for (uint c = tid; c < p.d; c += ntg) {
        A[p.cat[job] + c] = x[c] * nx;
        A[p.cat[job] + p.d + c] = m[c] * nm;
    }
}

template <uint NR>
static inline void ctl_down_pre_t(constant CtlDownPxW &pp, device float *A0, device const ushort *W0, device const ushort *W1,
                                  device const ushort *W2, threadgroup float *part, uint tg, uint sgi, uint lane) {
    constant CtlDownPx &p = pp.m;
    const uint per_job = p.rank / 2, job = tg / per_job, jt = tg % per_job;
    if (job >= p.jobs) return;
    device const ushort *W = job == 0 ? W0 : (job == 1 ? W1 : W2);
    const uint r = 2 * jt + sgi / 4, qtr = sgi % 4;
    const uint h8 = p.d / 8, per = 2 * h8 / 4;
    float acc[NR];
    for (uint k = 0; k < NR; ++k) acc[k] = 0.0f;
    if (r < p.rank) {
        if ((p.packed >> job) & 1u) {
            device const uint *P = (device const uint *)W;
            const uint bps = (8u * per + 1023u) >> 10;
            XPlain xs[NR];
            for (uint k = 0; k < NR; ++k) xs[k].x = (device const float4 *)(A0 + pp.base[k < pp.nr ? k : 0u] + p.cat[job]);
            px_dot_rows<XPlain, NR>(P, r * P[3] + qtr * bps, 8u * per, qtr * per, lane, xs, pp.nr, acc);
        } else {
            device const uint4 *w = (device const uint4 *)(W + ulong(r) * 2 * p.d);
            for (uint k = 0; k < NR; ++k) {
                if (k >= pp.nr) break;
                device const float4 *cat4 = (device const float4 *)(A0 + pp.base[k] + p.cat[job]);
                float a = 0.0f;
                for (uint c = qtr * per + lane; c < (qtr + 1) * per; c += 32) {
                    const uint4 v = w[c];
                    a += dot(bf16x4(v.xy), cat4[2 * c]) + dot(bf16x4(v.zw), cat4[2 * c + 1]);
                }
                acc[k] = a;
            }
        }
    }
    for (uint k = 0; k < NR; ++k) {
        if (k >= pp.nr) break;
        const float a = simd_sum(acc[k]);
        if (lane == 0) part[8 * k + sgi] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qtr == 0 && lane == 0 && r < p.rank) {
        for (uint k = 0; k < NR; ++k) {
            if (k >= pp.nr) break;
            A0[pp.base[k] + p.s[job] + r] = ((part[8 * k + sgi] + part[8 * k + sgi + 1]) + part[8 * k + sgi + 2]) + part[8 * k + sgi + 3];
        }
    }
}

#define CTL_DOWN_PRE(NR)                                                                                          \
kernel void ctl_down_pre_rows##NR(constant CtlDownPxW &pp [[buffer(0)]], device float *A0 [[buffer(1)]],          \
                                  device const ushort *W0 [[buffer(2)]], device const ushort *W1 [[buffer(3)]],   \
                                  device const ushort *W2 [[buffer(4)]], TG_IDS) {                                \
    threadgroup float part[8 * NR];                                                                               \
    ctl_down_pre_t<NR>(pp, A0, W0, W1, W2, part, tg, sgi, lane);                                                  \
}
CTL_DOWN_PRE(2)
CTL_DOWN_PRE(4)
CTL_DOWN_PRE(8)

// ---------------------------------------------------------------------------------------------
// Grouped experts' x side staged in threadgroup memory. A holder's
// sums keep the one-row kernel's lane walk, expressions and order: only where its x floats are read from
// changes (device memory through the cache, or a threadgroup copy of the same floats).

// E1a, w13 NVFP4: attempt 2 (w13_nvfp4_rowsq_t) with each holder's x staged a pass window at a time. A
// threadgroup's simdgroups are quad pairs of one (row, slot) (the host checks that a slot's pairs fill whole
// threadgroups), so they hold the same run, return together and walk the same f sequence: pass ps (f = 32 ps +
// lane) reads chunks c = (32 ps + w) % n32, w = 0..31, of every holder's x. The threadgroup loads that window
// once (coalesced: float4 i of chunk w at xw[((buf · NR + j) · 8 + i) · 32 + w]) and lane w then reads its own
// chunk from it. NB = 2: double-buffered, one barrier a pass (NR · 8 KB); NB = 1: two barriers a pass (NR · 4 KB).
typedef device const float4 *DevF4;

template <uint NR>
static inline void w13_stage_window(threadgroup float4 *xw, uint buf, thread const DevF4 (&xs)[NR], uint len, uint ps, uint n32,
                                    uint m, uint tid, uint ntg) {
    for (uint j = 0; j < NR; ++j) {
        if (j >= len) break;
        for (uint u = tid; u < 256u; u += ntg) {
            const uint w = u >> 3, i = u & 7u, f = 32u * ps + w;
            if (f < m) xw[((buf * NR + j) * 8u + i) * 32u + w] = xs[j][8u * (f % n32) + i];
        }
    }
}

template <uint NR, uint NB>
static inline void w13_nvfp4_rowss_t(constant W13RowsP &p, device float *A, device const uchar *codes, device const uchar *scales,
                                     device const float *gs, device const uint *I, threadgroup float4 *xw, uint tg, uint nsg,
                                     uint sgi, uint lane, uint tid, uint ntg) {
    const uint half_inter = p.inter / 2, pairs = half_inter / 2, per_row = p.k * pairs;
    const uint all = tg * nsg + sgi;
    if (all >= p.nr * per_row) return;
    const uint row = all / per_row, qp = all % per_row;
    const uint slot = qp / pairs, q = 2 * (qp % pairs);
    uint run[NR];
    const uint len = expert_run<NR>(I, p.ibase, p.ids, p.nr, p.k, row * p.k + slot, lane, run);
    if (len == 0u) return;
    const uint e = I[p.ibase[row] + p.ids + slot];
    const float g = gs[e];
    const uint n32 = p.cols / 32, m = 4 * n32, np = (m + 31u) / 32u;
    const ulong r0 = ulong(e) * p.rows + 4 * q;
    device const uint4 *c4 = (device const uint4 *)(codes + r0 * (p.cols / 2));
    device const ushort *sc2 = (device const ushort *)(scales + r0 * (p.cols / 16));
    DevF4 xs[NR];
    for (uint j = 0; j < NR; ++j) xs[j] = (device const float4 *)(A + p.base[run[j < len ? j : 0u] / p.k] + p.x);
    float a0[NR], a1[NR], a2[NR], a3[NR], b0[NR], b1[NR], b2[NR], b3[NR];
    for (uint j = 0; j < NR; ++j) {
        a0[j] = 0.0f;
        a1[j] = 0.0f;
        a2[j] = 0.0f;
        a3[j] = 0.0f;
        b0[j] = 0.0f;
        b1[j] = 0.0f;
        b2[j] = 0.0f;
        b3[j] = 0.0f;
    }
    if (NB == 2) {
        w13_stage_window<NR>(xw, 0u, xs, len, 0u, n32, m, tid, ntg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint ps = 0; ps < np; ++ps) {
        const uint cur = NB == 2 ? (ps & 1u) : 0u;
        if (NB == 1) {
            if (ps > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            w13_stage_window<NR>(xw, 0u, xs, len, ps, n32, m, tid, ntg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (ps + 1 < np) {
            w13_stage_window<NR>(xw, cur ^ 1u, xs, len, ps + 1, n32, m, tid, ntg);
        }
        const uint f = 32u * ps + lane;
        if (f < m) {
            const uint rw = f / n32;
            const uint4 v = c4[f], u = c4[f + m];
            const uint s2 = uint(sc2[f]), z2 = uint(sc2[f + m]);
            const float s0 = e4m3(s2 & 255u) * g, s1 = e4m3(s2 >> 8) * g;
            const float z0 = e4m3(z2 & 255u) * g, z1 = e4m3(z2 >> 8) * g;
            float4 wa0, wb0, wa1, wb1, wa2, wb2, wa3, wb3, ua0, ub0, ua1, ub1, ua2, ub2, ua3, ub3;
            nv_dec8_hf(v.x, s0, wa0, wb0);
            nv_dec8_hf(v.y, s0, wa1, wb1);
            nv_dec8_hf(v.z, s1, wa2, wb2);
            nv_dec8_hf(v.w, s1, wa3, wb3);
            nv_dec8_hf(u.x, z0, ua0, ub0);
            nv_dec8_hf(u.y, z0, ua1, ub1);
            nv_dec8_hf(u.z, z1, ua2, ub2);
            nv_dec8_hf(u.w, z1, ua3, ub3);
            for (uint j = 0; j < NR; ++j) {
                if (j < len) {
                    threadgroup const float4 *x = xw + (cur * NR + j) * 256u + lane;
                    const float4 x0 = x[0], x1 = x[32], x2 = x[64], x3 = x[96];
                    const float4 x4 = x[128], x5 = x[160], x6 = x[192], x7 = x[224];
                    const float t = nv_dot8_dec(wa0, wb0, x0, x1) + nv_dot8_dec(wa1, wb1, x2, x3) + nv_dot8_dec(wa2, wb2, x4, x5) +
                                    nv_dot8_dec(wa3, wb3, x6, x7);
                    const float tu = nv_dot8_dec(ua0, ub0, x0, x1) + nv_dot8_dec(ua1, ub1, x2, x3) + nv_dot8_dec(ua2, ub2, x4, x5) +
                                     nv_dot8_dec(ua3, ub3, x6, x7);
                    a0[j] += rw == 0 ? t : 0.0f;
                    a1[j] += rw == 1 ? t : 0.0f;
                    a2[j] += rw == 2 ? t : 0.0f;
                    a3[j] += rw == 3 ? t : 0.0f;
                    b0[j] += rw == 0 ? tu : 0.0f;
                    b1[j] += rw == 1 ? tu : 0.0f;
                    b2[j] += rw == 2 ? tu : 0.0f;
                    b3[j] += rw == 3 ? tu : 0.0f;
                }
            }
        }
        if (NB == 2) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < NR; ++j) {
        if (j >= len) break;
        const float h0 = simd_sum(a0[j]), h1 = simd_sum(a1[j]), h2 = simd_sum(a2[j]), h3 = simd_sum(a3[j]);
        const float k0 = simd_sum(b0[j]), k1 = simd_sum(b1[j]), k2 = simd_sum(b2[j]), k3 = simd_sum(b3[j]);
        if (lane == 0) {
            const uint rk = run[j] / p.k, sk = run[j] % p.k;
            device float *gu = A + p.base[rk] + p.gu + sk * p.rows + 4 * q;
            gu[0] = h0;
            gu[1] = h1;
            gu[2] = h2;
            gu[3] = h3;
            gu[4] = k0;
            gu[5] = k1;
            gu[6] = k2;
            gu[7] = k3;
            device float *act = A + p.base[rk] + p.act + sk * p.inter + 2 * q;
            act[0] = swiglu(h0, h1, p.gc, p.uc);
            act[1] = swiglu(h2, h3, p.gc, p.uc);
            act[2] = swiglu(k0, k1, p.gc, p.uc);
            act[3] = swiglu(k2, k3, p.gc, p.uc);
        }
    }
}

// rowss: double-buffered where it fits in 32 KB (NR 2, 4), one buffer at NR 8; rowsb: one buffer at every NR.
#define WS_ROWS(NAME, NR, NB)                                                                                     \
kernel void experts_w13_nvfp4_##NAME##NR(constant W13RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],      \
                                         device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
                                         device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]], TG_IDS) { \
    threadgroup float4 xw[NB * NR * 256];                                                                         \
    w13_nvfp4_rowss_t<NR, NB>(p, A, codes, scales, gs, I, xw, tg, nsg, sgi, lane, tid, ntg);                      \
}
WS_ROWS(rowss, 2, 2)
WS_ROWS(rowss, 4, 2)
WS_ROWS(rowss, 8, 1)
#ifdef INKPOT_PROBES
WS_ROWS(rowsb, 2, 1)
WS_ROWS(rowsb, 4, 1)
WS_ROWS(rowsb, 8, 1)
#endif

// E2, w2 regrouped (NVFP4; E3: MXFP8): a threadgroup per (run owner (row, slot), 8 · nsg output rows), its
// simdgroup s the one-row kernel's 8-row block r0 + 8 s, in its exact walk (w2_rows_t's, which is
// experts_w2_*'s). The run's holders' act vectors (cols ≤ 1,152 floats) are staged once into xw[j][i · nch + c]
// (float4 i of chunk c: 8 float4 a 32-value NVFP4 chunk, 4 a 16-value MXFP8 one), so each staged float serves
// 8 · nsg weight rows. Simdgroups past the matrix stage and then stop.
template <uint NR, bool NV, bool LIGHT = false>
static inline void w2_rowsg_t(constant W2RowsP &p, device float *A, device const uchar *data, device const uchar *scales,
                              device const float *gs, device const uint *I, threadgroup float4 *xw, uint tg, uint nsg, uint sgi,
                              uint lane, uint tid, uint ntg) {
    const uint span = W2R * nsg, nblk = (p.rows + span - 1u) / span;
    if (tg >= p.nr * p.k * nblk) return;
    const uint me = tg / nblk, r0 = (tg % nblk) * span + W2R * sgi;
    const uint row = me / p.k, slot = me % p.k;
    uint run[NR];
    const uint len = expert_run<NR>(I, p.ibase, p.ids, p.nr, p.k, me, lane, run);
    if (len == 0u) return;
    const uint e = I[p.ibase[row] + p.ids + slot];
    const uint G = NV ? 8u : 4u, nch = p.cols / (4u * G), n4 = p.cols / 4;
    for (uint j = 0; j < NR; ++j) {
        if (j >= len) break;
        const uint h = run[j];
        device const float4 *x = (device const float4 *)(A + p.base[h / p.k] + p.act + (h % p.k) * p.cols);
        for (uint u = tid; u < n4; u += ntg) xw[j * n4 + (u % G) * nch + u / G] = x[u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r0 >= p.rows) return;
    const uint nrr = min(uint(W2R), p.rows - r0);
    const ulong rr = ulong(e) * p.rows + r0;
    float acc[NR][W2R];
    for (uint j = 0; j < NR; ++j) {
        for (uint i = 0; i < W2R; ++i) acc[j][i] = 0.0f;
    }
    if (NV) {
        const float g = gs[e];
        device const uint4 *c4 = (device const uint4 *)(data + rr * (p.cols / 2));
        device const ushort *sc2 = (device const ushort *)(scales + rr * (p.cols / 16));
        for (uint f = lane; f < nrr * nch; f += 32) {
            const uint rw = f / nch, c = f % nch;
            const uint4 v = c4[f];
            const uint s2 = uint(sc2[f]);
            const float s0 = e4m3(s2 & 255u) * g, s1 = e4m3(s2 >> 8) * g;
            if (LIGHT) {
                // E1e's register-light form: a component at a time for every holder, t = ((d0 + d1) + d2) + d3.
                float t[NR];
                for (uint h = 0; h < 4; ++h) {
                    float4 wa, wb;
                    nv_dec8_hf(v[h], h < 2 ? s0 : s1, wa, wb);
                    for (uint j = 0; j < NR; ++j) {
                        if (j < len) {
                            threadgroup const float4 *x = xw + j * n4 + c;
                            if (h == 0) {
                                t[j] = nv_dot8_dec(wa, wb, x[0], x[nch]);
                            } else {
                                t[j] = t[j] + nv_dot8_dec(wa, wb, x[2 * h * nch], x[(2 * h + 1) * nch]);
                            }
                        }
                    }
                }
                for (uint j = 0; j < NR; ++j) {
                    if (j < len) {
                        for (uint i = 0; i < W2R; ++i) acc[j][i] += rw == i ? t[j] : 0.0f;
                    }
                }
            } else {
                float4 wa0, wb0, wa1, wb1, wa2, wb2, wa3, wb3;
                nv_dec8_hf(v.x, s0, wa0, wb0);
                nv_dec8_hf(v.y, s0, wa1, wb1);
                nv_dec8_hf(v.z, s1, wa2, wb2);
                nv_dec8_hf(v.w, s1, wa3, wb3);
                for (uint j = 0; j < NR; ++j) {
                    if (j < len) {
                        threadgroup const float4 *x = xw + j * n4 + c;
                        const float t = nv_dot8_dec(wa0, wb0, x[0], x[nch]) + nv_dot8_dec(wa1, wb1, x[2 * nch], x[3 * nch]) +
                                        nv_dot8_dec(wa2, wb2, x[4 * nch], x[5 * nch]) + nv_dot8_dec(wa3, wb3, x[6 * nch], x[7 * nch]);
                        for (uint i = 0; i < W2R; ++i) acc[j][i] += rw == i ? t : 0.0f;
                    }
                }
            }
        }
    } else {
        device const uint4 *v4 = (device const uint4 *)(data + rr * p.cols);
        device const uchar *sc = scales + rr * (p.cols / 32);
        for (uint f = lane; f < nrr * nch; f += 32) {
            const uint rw = f / nch, c = f % nch;
            const uint4 v = v4[f];
            const float s = e8m0(sc[rw * (p.cols / 32) + c / 2]);
            const float4 m0 = mx_dec4(v.x, s), m1 = mx_dec4(v.y, s), m2 = mx_dec4(v.z, s), m3 = mx_dec4(v.w, s);
            for (uint j = 0; j < NR; ++j) {
                if (j < len) {
                    threadgroup const float4 *x = xw + j * n4 + c;
                    const float t = dot(m0, x[0]) + dot(m1, x[nch]) + dot(m2, x[2 * nch]) + dot(m3, x[3 * nch]);
                    for (uint i = 0; i < W2R; ++i) acc[j][i] += rw == i ? t : 0.0f;
                }
            }
        }
    }
    for (uint j = 0; j < NR; ++j) {
        if (j >= len) break;
        for (uint i = 0; i < W2R; ++i) acc[j][i] = simd_sum(acc[j][i]);
        if (lane < W2R && r0 + lane < p.rows) {
            float v = acc[j][0];
            for (uint i = 1; i < W2R; ++i) v = lane == i ? acc[j][i] : v;
            A[p.base[run[j] / p.k] + p.down + (run[j] % p.k) * p.rows + r0 + lane] = v;
        }
    }
}

#define W2G_ROWS(NR)                                                                                              \
kernel void experts_w2_nvfp4_rowsg##NR(constant W2RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],         \
                                       device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
                                       device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]], TG_IDS) { \
    threadgroup float4 xw[NR * 288];                                                                              \
    w2_rowsg_t<NR, true>(p, A, codes, scales, gs, I, xw, tg, nsg, sgi, lane, tid, ntg);                           \
}                                                                                                                 \
kernel void experts_w2_mxfp8_rowsg##NR(constant W2RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],         \
                                       device const uchar *vals [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
                                       device const uint *I [[buffer(8)]], TG_IDS) {                              \
    threadgroup float4 xw[NR * 288];                                                                              \
    w2_rowsg_t<NR, false>(p, A, vals, scales, (device const float *)scales, I, xw, tg, nsg, sgi, lane, tid, ntg); \
}
W2G_ROWS(2)
W2G_ROWS(4)

// E2 with E1e's register-light decode (w2 NVFP4; INKPOT_C2_W2=light).
#define W2GL_ROWS(NR)                                                                                             \
kernel void experts_w2_nvfp4_rowsgl##NR(constant W2RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],        \
                                        device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
                                        device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]], TG_IDS) { \
    threadgroup float4 xw[NR * 288];                                                                              \
    w2_rowsg_t<NR, true, true>(p, A, codes, scales, gs, I, xw, tg, nsg, sgi, lane, tid, ntg);                     \
}
W2GL_ROWS(2)
W2GL_ROWS(4)

// E3, w13 MXFP8: w13_mxfp8_rows_t with the holders' x staged a pass window at a time, as E1a. A simdgroup's
// pass reads 32 chunks of 16 values (4 float4, at xw[((buf · NR + j) · 4 + i) · 32 + w]); 2 KB a holder a
// window, double-buffered at every NR. The host checks that a slot's row pairs fill whole threadgroups.
template <uint NR>
static inline void w13_mx_stage_window(threadgroup float4 *xw, uint buf, thread const DevF4 (&xs)[NR], uint len, uint ps, uint n16,
                                       uint m, uint tid, uint ntg) {
    for (uint j = 0; j < NR; ++j) {
        if (j >= len) break;
        for (uint u = tid; u < 128u; u += ntg) {
            const uint w = u >> 2, i = u & 3u, f = 32u * ps + w;
            if (f < m) xw[((buf * NR + j) * 4u + i) * 32u + w] = xs[j][4u * (f % n16) + i];
        }
    }
}

template <uint NR>
static inline void w13_mxfp8_rowss_t(constant W13RowsP &p, device float *A, device const uchar *vals, device const uchar *scales,
                                     device const uint *I, threadgroup float4 *xw, uint tg, uint nsg, uint sgi, uint lane, uint tid,
                                     uint ntg) {
    const uint per_row = p.k * p.inter;
    const uint all = tg * nsg + sgi;
    if (all >= p.nr * per_row) return;
    const uint row = all / per_row, pair = all % per_row;
    const uint slot = pair / p.inter, jj = pair % p.inter;
    uint run[NR];
    const uint len = expert_run<NR>(I, p.ibase, p.ids, p.nr, p.k, row * p.k + slot, lane, run);
    if (len == 0u) return;
    const uint e = I[p.ibase[row] + p.ids + slot];
    const uint n16 = p.cols / 16, m = 2 * n16, np = (m + 31u) / 32u;
    const ulong r0 = ulong(e) * p.rows + 2 * jj;
    device const uint4 *v4 = (device const uint4 *)(vals + r0 * p.cols);
    device const uchar *sc = scales + r0 * (p.cols / 32);
    DevF4 xs[NR];
    for (uint j = 0; j < NR; ++j) xs[j] = (device const float4 *)(A + p.base[run[j < len ? j : 0u] / p.k] + p.x);
    float a0[NR], a1[NR];
    for (uint j = 0; j < NR; ++j) {
        a0[j] = 0.0f;
        a1[j] = 0.0f;
    }
    w13_mx_stage_window<NR>(xw, 0u, xs, len, 0u, n16, m, tid, ntg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ps = 0; ps < np; ++ps) {
        const uint cur = ps & 1u;
        if (ps + 1 < np) w13_mx_stage_window<NR>(xw, cur ^ 1u, xs, len, ps + 1, n16, m, tid, ntg);
        const uint f = 32u * ps + lane;
        if (f < m) {
            const uint rw = f / n16, c = f % n16;
            const uint4 v = v4[f];
            const float s = e8m0(sc[rw * (p.cols / 32) + c / 2]);
            const float4 m0 = mx_dec4(v.x, s), m1 = mx_dec4(v.y, s), m2 = mx_dec4(v.z, s), m3 = mx_dec4(v.w, s);
            for (uint j = 0; j < NR; ++j) {
                if (j < len) {
                    threadgroup const float4 *x = xw + (cur * NR + j) * 128u + lane;
                    const float t = dot(m0, x[0]) + dot(m1, x[32]) + dot(m2, x[64]) + dot(m3, x[96]);
                    a0[j] += rw == 0 ? t : 0.0f;
                    a1[j] += rw == 1 ? t : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < NR; ++j) {
        if (j >= len) break;
        const float b0 = simd_sum(a0[j]), b1 = simd_sum(a1[j]);
        if (lane == 0) {
            const uint rk = run[j] / p.k, sk = run[j] % p.k;
            A[p.base[rk] + p.gu + sk * p.rows + 2 * jj] = b0;
            A[p.base[rk] + p.gu + sk * p.rows + 2 * jj + 1] = b1;
            A[p.base[rk] + p.act + sk * p.inter + jj] = swiglu(b0, b1, p.gc, p.uc);
        }
    }
}

#define WMS_ROWS(NR)                                                                                              \
kernel void experts_w13_mxfp8_rowss##NR(constant W13RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],       \
                                        device const uchar *vals [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
                                        device const uint *I [[buffer(8)]], TG_IDS) {                             \
    threadgroup float4 xw[2 * NR * 128];                                                                          \
    w13_mxfp8_rowss_t<NR>(p, A, vals, scales, I, xw, tg, nsg, sgi, lane, tid, ntg);                               \
}
WMS_ROWS(2)
WMS_ROWS(4)
WMS_ROWS(8)

// Staged grouped experts with x load instructions amortized across holders,
// not in the lines): attempt 2 register-light. Each uint4 component of both quads is decoded and used for every
// holder in turn, so 4 float4 of decoded weights are live instead of 16; each holder's t is still
// ((d0 + d1) + d2) + d3 in nv_dot8_dec's form, accumulated as w13_nvfp4_rowsq_t does (the kernel tests and the
// probe found every bit the one-row kernel's).
template <uint NR>
static inline void w13_nvfp4_rowsl_t(constant W13RowsP &p, device float *A, device const uchar *codes, device const uchar *scales,
                                     device const float *gs, device const uint *I, uint tg, uint nsg, uint sgi, uint lane) {
    const uint half_inter = p.inter / 2, pairs = half_inter / 2, per_row = p.k * pairs;
    const uint all = tg * nsg + sgi;
    if (all >= p.nr * per_row) return;
    const uint row = all / per_row, qp = all % per_row;
    const uint slot = qp / pairs, q = 2 * (qp % pairs);
    uint run[NR];
    const uint len = expert_run<NR>(I, p.ibase, p.ids, p.nr, p.k, row * p.k + slot, lane, run);
    if (len == 0u) return;
    const uint e = I[p.ibase[row] + p.ids + slot];
    const float g = gs[e];
    const uint n32 = p.cols / 32, m = 4 * n32;
    const ulong r0 = ulong(e) * p.rows + 4 * q;
    device const uint4 *c4 = (device const uint4 *)(codes + r0 * (p.cols / 2));
    device const ushort *sc2 = (device const ushort *)(scales + r0 * (p.cols / 16));
    DevF4 xs[NR];
    for (uint j = 0; j < NR; ++j) xs[j] = (device const float4 *)(A + p.base[run[j < len ? j : 0u] / p.k] + p.x);
    float a0[NR], a1[NR], a2[NR], a3[NR], b0[NR], b1[NR], b2[NR], b3[NR];
    for (uint j = 0; j < NR; ++j) {
        a0[j] = 0.0f;
        a1[j] = 0.0f;
        a2[j] = 0.0f;
        a3[j] = 0.0f;
        b0[j] = 0.0f;
        b1[j] = 0.0f;
        b2[j] = 0.0f;
        b3[j] = 0.0f;
    }
    for (uint f = lane; f < m; f += 32) {
        const uint rw = f / n32, c = f % n32;
        const uint4 v = c4[f], u = c4[f + m];
        const uint s2 = uint(sc2[f]), z2 = uint(sc2[f + m]);
        const float s0 = e4m3(s2 & 255u) * g, s1 = e4m3(s2 >> 8) * g;
        const float z0 = e4m3(z2 & 255u) * g, z1 = e4m3(z2 >> 8) * g;
        float t[NR], tu[NR];
        {
            float4 wa, wb, ua, ub;
            nv_dec8_hf(v.x, s0, wa, wb);
            nv_dec8_hf(u.x, z0, ua, ub);
            for (uint j = 0; j < NR; ++j) {
                if (j < len) {
                    const float4 x0 = xs[j][8 * c], x1 = xs[j][8 * c + 1];
                    t[j] = nv_dot8_dec(wa, wb, x0, x1);
                    tu[j] = nv_dot8_dec(ua, ub, x0, x1);
                }
            }
        }
        {
            float4 wa, wb, ua, ub;
            nv_dec8_hf(v.y, s0, wa, wb);
            nv_dec8_hf(u.y, z0, ua, ub);
            for (uint j = 0; j < NR; ++j) {
                if (j < len) {
                    const float4 x2 = xs[j][8 * c + 2], x3 = xs[j][8 * c + 3];
                    t[j] = t[j] + nv_dot8_dec(wa, wb, x2, x3);
                    tu[j] = tu[j] + nv_dot8_dec(ua, ub, x2, x3);
                }
            }
        }
        {
            float4 wa, wb, ua, ub;
            nv_dec8_hf(v.z, s1, wa, wb);
            nv_dec8_hf(u.z, z1, ua, ub);
            for (uint j = 0; j < NR; ++j) {
                if (j < len) {
                    const float4 x4 = xs[j][8 * c + 4], x5 = xs[j][8 * c + 5];
                    t[j] = t[j] + nv_dot8_dec(wa, wb, x4, x5);
                    tu[j] = tu[j] + nv_dot8_dec(ua, ub, x4, x5);
                }
            }
        }
        {
            float4 wa, wb, ua, ub;
            nv_dec8_hf(v.w, s1, wa, wb);
            nv_dec8_hf(u.w, z1, ua, ub);
            for (uint j = 0; j < NR; ++j) {
                if (j < len) {
                    const float4 x6 = xs[j][8 * c + 6], x7 = xs[j][8 * c + 7];
                    t[j] = t[j] + nv_dot8_dec(wa, wb, x6, x7);
                    tu[j] = tu[j] + nv_dot8_dec(ua, ub, x6, x7);
                }
            }
        }
        for (uint j = 0; j < NR; ++j) {
            if (j < len) {
                a0[j] += rw == 0 ? t[j] : 0.0f;
                a1[j] += rw == 1 ? t[j] : 0.0f;
                a2[j] += rw == 2 ? t[j] : 0.0f;
                a3[j] += rw == 3 ? t[j] : 0.0f;
                b0[j] += rw == 0 ? tu[j] : 0.0f;
                b1[j] += rw == 1 ? tu[j] : 0.0f;
                b2[j] += rw == 2 ? tu[j] : 0.0f;
                b3[j] += rw == 3 ? tu[j] : 0.0f;
            }
        }
    }
    for (uint j = 0; j < NR; ++j) {
        if (j >= len) break;
        const float h0 = simd_sum(a0[j]), h1 = simd_sum(a1[j]), h2 = simd_sum(a2[j]), h3 = simd_sum(a3[j]);
        const float k0 = simd_sum(b0[j]), k1 = simd_sum(b1[j]), k2 = simd_sum(b2[j]), k3 = simd_sum(b3[j]);
        if (lane == 0) {
            const uint rk = run[j] / p.k, sk = run[j] % p.k;
            device float *gu = A + p.base[rk] + p.gu + sk * p.rows + 4 * q;
            gu[0] = h0;
            gu[1] = h1;
            gu[2] = h2;
            gu[3] = h3;
            gu[4] = k0;
            gu[5] = k1;
            gu[6] = k2;
            gu[7] = k3;
            device float *act = A + p.base[rk] + p.act + sk * p.inter + 2 * q;
            act[0] = swiglu(h0, h1, p.gc, p.uc);
            act[1] = swiglu(h2, h3, p.gc, p.uc);
            act[2] = swiglu(k0, k1, p.gc, p.uc);
            act[3] = swiglu(k2, k3, p.gc, p.uc);
        }
    }
}

// E1c, register-light: four neighbouring quads a simdgroup (q .. q + 3 of a slot, 16 weight rows), whose lane
// walks are the same, so each holder's x float4 is loaded once for the four (E1e's form, a component at a time).
// Each (holder, quad)'s t and its accumulation are E1e's. The host checks that a quarter of half of inter is whole.
template <uint NR>
static inline void w13_nvfp4_rowsh_t(constant W13RowsP &p, device float *A, device const uchar *codes, device const uchar *scales,
                                     device const float *gs, device const uint *I, uint tg, uint nsg, uint sgi, uint lane) {
    const uint half_inter = p.inter / 2, fours = half_inter / 4, per_row = p.k * fours;
    const uint all = tg * nsg + sgi;
    if (all >= p.nr * per_row) return;
    const uint row = all / per_row, qf = all % per_row;
    const uint slot = qf / fours, q = 4 * (qf % fours);
    uint run[NR];
    const uint len = expert_run<NR>(I, p.ibase, p.ids, p.nr, p.k, row * p.k + slot, lane, run);
    if (len == 0u) return;
    const uint e = I[p.ibase[row] + p.ids + slot];
    const float g = gs[e];
    const uint n32 = p.cols / 32, m = 4 * n32;
    const ulong r0 = ulong(e) * p.rows + 4 * q;
    device const uint4 *c4 = (device const uint4 *)(codes + r0 * (p.cols / 2));
    device const ushort *sc2 = (device const ushort *)(scales + r0 * (p.cols / 16));
    DevF4 xs[NR];
    for (uint j = 0; j < NR; ++j) xs[j] = (device const float4 *)(A + p.base[run[j < len ? j : 0u] / p.k] + p.x);
    float acc[NR][4][4];
    for (uint j = 0; j < NR; ++j) {
        for (uint qq = 0; qq < 4; ++qq) {
            for (uint i = 0; i < 4; ++i) acc[j][qq][i] = 0.0f;
        }
    }
    for (uint f = lane; f < m; f += 32) {
        const uint rw = f / n32, c = f % n32;
        uint4 v[4];
        float s0[4], s1[4];
        for (uint qq = 0; qq < 4; ++qq) {
            v[qq] = c4[f + qq * m];
            const uint s2 = uint(sc2[f + qq * m]);
            s0[qq] = e4m3(s2 & 255u) * g;
            s1[qq] = e4m3(s2 >> 8) * g;
        }
        float t[NR][4];
        for (uint h = 0; h < 4; ++h) {
            float4 wa[4], wb[4];
            for (uint qq = 0; qq < 4; ++qq) nv_dec8_hf(v[qq][h], h < 2 ? s0[qq] : s1[qq], wa[qq], wb[qq]);
            for (uint j = 0; j < NR; ++j) {
                if (j < len) {
                    const float4 xa = xs[j][8 * c + 2 * h], xb = xs[j][8 * c + 2 * h + 1];
                    for (uint qq = 0; qq < 4; ++qq) {
                        if (h == 0) {
                            t[j][qq] = nv_dot8_dec(wa[qq], wb[qq], xa, xb);
                        } else {
                            t[j][qq] = t[j][qq] + nv_dot8_dec(wa[qq], wb[qq], xa, xb);
                        }
                    }
                }
            }
        }
        for (uint j = 0; j < NR; ++j) {
            if (j < len) {
                for (uint qq = 0; qq < 4; ++qq) {
                    acc[j][qq][0] += rw == 0 ? t[j][qq] : 0.0f;
                    acc[j][qq][1] += rw == 1 ? t[j][qq] : 0.0f;
                    acc[j][qq][2] += rw == 2 ? t[j][qq] : 0.0f;
                    acc[j][qq][3] += rw == 3 ? t[j][qq] : 0.0f;
                }
            }
        }
    }
    for (uint j = 0; j < NR; ++j) {
        if (j >= len) break;
        float hs[4][4];
        for (uint qq = 0; qq < 4; ++qq) {
            for (uint i = 0; i < 4; ++i) hs[qq][i] = simd_sum(acc[j][qq][i]);
        }
        if (lane == 0) {
            const uint rk = run[j] / p.k, sk = run[j] % p.k;
            device float *gu = A + p.base[rk] + p.gu + sk * p.rows + 4 * q;
            device float *act = A + p.base[rk] + p.act + sk * p.inter + 2 * q;
            for (uint qq = 0; qq < 4; ++qq) {
                for (uint i = 0; i < 4; ++i) gu[4 * qq + i] = hs[qq][i];
                act[2 * qq] = swiglu(hs[qq][0], hs[qq][1], p.gc, p.uc);
                act[2 * qq + 1] = swiglu(hs[qq][2], hs[qq][3], p.gc, p.uc);
            }
        }
    }
}

#define WL_ROWS(NR)                                                                                               \
kernel void experts_w13_nvfp4_rowsl##NR(constant W13RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],       \
                                        device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
                                        device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]], TG_IDS) { \
    w13_nvfp4_rowsl_t<NR>(p, A, codes, scales, gs, I, tg, nsg, sgi, lane);                                        \
}                                                                                                                 \
kernel void experts_w13_nvfp4_rowsh##NR(constant W13RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],       \
                                        device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
                                        device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]], TG_IDS) { \
    w13_nvfp4_rowsh_t<NR>(p, A, codes, scales, gs, I, tg, nsg, sgi, lane);                                        \
}
WL_ROWS(2)
WL_ROWS(4)
WL_ROWS(8)

// Fused gemv_conv_px_rowsq_t with its epilogues run side by side. simd_sum leaves each
// sum in every lane, so lane 2k + h runs batch row k's epilogue for weight row r + h (conv_px_row_epi, the same
// expression) where lane 0 ran all 2 · nr in turn. Exact for rows of separate sessions only: each row's conv state
// is its own buffer and no epilogue reads what another writes. Rows of ONE session (S1's verify) need the serial
// form, which walks k = 0 .. nr − 1 in order (INKPOT_C2_CONV=serial keeps it).
template <uint NR>
static inline void gemv_conv_px_rowsp_t(constant GemvConvRowsP &p, device float *A, device const uint *P, device const ushort *taps,
                                        device float *S0, device float *S1, device float *S2, device float *S3,
                                        device float *S4, device float *S5, device float *S6, device float *S7,
                                        uint tg, uint nsg, uint sgi, uint lane) {
    const uint r = 2u * (tg * nsg + sgi);
    if (r >= p.rows) return;
    const bool two = r + 1u < p.rows;
    XPlain xs[NR];
    for (uint k = 0; k < NR; ++k) xs[k].x = (device const float4 *)(A + p.base[k < p.nr ? k : 0] + p.x);
    float acc[NR], acd[NR];
    px_dot_rows2<XPlain, NR>(P, r * P[3], (two ? r + 1u : r) * P[3], p.cols, 0u, lane, xs, p.nr, acc, acd);
    const uint mk = lane >> 1, mh = lane & 1u;
    float mine = 0.0f;
    for (uint k = 0; k < NR; ++k) {
        if (k >= p.nr) continue;
        const float a = simd_sum(acc[k]), b = simd_sum(acd[k]);
        if (k == mk) mine = mh == 0u ? a : b;
    }
    if (mk >= p.nr || (mh == 1u && !two)) return;
    device float *S = mk == 0 ? S0 : mk == 1 ? S1 : mk == 2 ? S2 : mk == 3 ? S3 : mk == 4 ? S4 : mk == 5 ? S5 : mk == 6 ? S6 : S7;
    conv_px_row_epi(p, A, taps, S, mk, r + mh, mine);
}

#define GEMV_CONV_PX_ROWSP(NR)                                                                                    \
kernel void gemv_conv_px_rowsp##NR(constant GemvConvRowsP &p [[buffer(0)]], device float *A [[buffer(1)]],        \
                                   device const uint *P [[buffer(2)]], device const ushort *taps [[buffer(3)]],   \
                                   device float *S0 [[buffer(16)]], device float *S1 [[buffer(17)]],              \
                                   device float *S2 [[buffer(18)]], device float *S3 [[buffer(19)]],              \
                                   device float *S4 [[buffer(20)]], device float *S5 [[buffer(21)]],              \
                                   device float *S6 [[buffer(22)]], device float *S7 [[buffer(23)]], TG_IDS) {    \
    gemv_conv_px_rowsp_t<NR>(p, A, P, taps, S0, S1, S2, S3, S4, S5, S6, S7, tg, nsg, sgi, lane);                  \
}
GEMV_CONV_PX_ROWSP(2)
GEMV_CONV_PX_ROWSP(4)
GEMV_CONV_PX_ROWSP(8)

// ---------------------------------------------------------------------------------------------
// Row grids for the two small per-row kernels left (one dispatch,
// threadgroup tg runs row tg / ntg's threadgroup tg % ntg of the one-row kernel, its body copied verbatim).

// bias_table for nr rows (its parameters the same for every row: the layer's), each at its arena block.
struct BiasRowsP { BiasP m; uint nr, ntg; uint base[8]; };

kernel void bias_table_rows(constant BiasRowsP &pp [[buffer(0)]], device float *A0 [[buffer(1)]],
                            device const ushort *proj [[buffer(2)]], uint tgp [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]], uint ntd [[threads_per_threadgroup]]) {
    const uint k = tgp / pp.ntg;
    if (k >= pp.nr) return;
    constant BiasP &p = pp.m;
    device float *A = A0 + pp.base[k];
    const uint gid = (tgp % pp.ntg) * ntd + tid;
    // bias_table's body (inkpot.metal), verbatim.
    const uint h = gid / p.R, x = gid % p.R;
    if (h >= p.heads) return;
    float s = 0.0f;
    for (uint j = 0; j < p.drel; ++j) s = fma(A[p.r + h * p.drel + j], bf(proj[j * p.R + x]), s);
    A[p.out + h * p.R + x] = s;
}

kernel void pf_bias16_rows(constant BiasRowsP &pp [[buffer(0)]], device float *A0 [[buffer(1)]],
                           device const ushort *proj [[buffer(2)]], uint tgp [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]], uint ntd [[threads_per_threadgroup]]) {
    const uint k = tgp / pp.ntg;
    if (k >= pp.nr) return;
    constant BiasP &p = pp.m;
    device float *A = A0 + pp.base[k];
    const uint gid = (tgp % pp.ntg) * ntd + tid;
    const uint q = p.R / 4;
    const uint h = gid / q, x = (gid % q) * 4;
    if (h >= p.heads) return;
    float r[16];
#pragma unroll
    for (uint j = 0; j < 16; ++j) r[j] = A[p.r + h * 16 + j];
    float4 s = float4(0.0f);
#pragma unroll
    for (uint j = 0; j < 16; ++j) {
        const ushort4 w = *(device const ushort4 *)(proj + j * p.R + x);
        s = fma(float4(r[j]), float4(bf(w.x), bf(w.y), bf(w.z), bf(w.w)), s);
    }
    *(device float4 *)(A + p.out + h * p.R + x) = s;
}

// attn_rows for nr rows of SEPARATE sessions: row k's parameters (its positions' KV slots, conv parities, τ),
// its arena block, its conv state (S0..S7 at 6..13) and its KV cache (KV0..KV7 at 14..21). Each row writes only
// its own session's ring and state, so the rows may run side by side. Rows of ONE session (S1's verify) share the
// ring and the conv state and must keep writing in row order: this twin is not for them.
static inline void attn_rows_body(constant AttnRowsP &p, device float *A, device const ushort *ktaps, device const ushort *vtaps,
                                  device const ushort *qscale, device const ushort *rscale, device float *S, device kv_t *KV,
                                  uint tg, uint nsg, uint sgi, uint lane) {
    // attn_rows' body (fused.metal), verbatim.
    const uint job = tg * nsg + sgi;
    if (job >= 2 * p.hkv + 2 * p.hq) return;
    float v[4];
    float ss = 0.0f;
    if (job < 2 * p.hkv) {
        // k (job < hkv) or v of KV head g: convolution, then the clip or the norm into the cache.
        const bool isk = job < p.hkv;
        const uint g = isk ? job : job - p.hkv;
        for (uint i = 0; i < 4; ++i) {
            const uint c = lane + 32 * i;
            float t = 0.0f;
            if (c < p.hd) {
                const uint ch = g * p.hd + c;
                t = isk ? rows_conv(p, A, ktaps, S, p.k, p.dynk, p.ks_in, p.ks_out, ch, g)
                        : rows_conv(p, A, vtaps, S, p.v, p.dynv, p.vs_in, p.vs_out, ch, g);
                A[(isk ? p.kconv : p.vconv) + ch] = t;
            }
            v[i] = t;
            ss += t * t;
        }
        ss = simd_sum(ss);
        const float f = isk ? min(p.thr_qk / (sqrt(ss) + 1e-6f), 1.0f) : 1.0f / sqrt(ss / float(p.hd) + p.eps);
        for (uint i = 0; i < 4; ++i) {
            const uint c = lane + 32 * i;
            if (c < p.hd) {
                float o = v[i] * f;
                if (isk) o *= 1.0f;
                KV[(isk ? p.kv_k : p.kv_v) + g * p.hd + c] = kv_t(round_kv(o, p.kv_round));
            }
        }
        return;
    }
    // q (job − 2·hkv < hq) or r of head h: the clip with its scale, then τ.
    const uint jq = job - 2 * p.hkv;
    const bool isq = jq < p.hq;
    const uint h = isq ? jq : jq - p.hq;
    const uint d = isq ? p.hd : p.drel;
    device const float *x = A + (isq ? p.q : p.r) + h * d;
    device const ushort *scale = isq ? qscale : rscale;
    for (uint i = 0; i < 4; ++i) {
        const uint c = lane + 32 * i;
        float t = 0.0f;
        if (c < d) t = x[c] * bf(scale[h * d + c]);
        v[i] = t;
        ss += t * t;
    }
    ss = simd_sum(ss);
    const float f = min((isq ? p.thr_qk : p.thr_r) / (sqrt(ss) + 1e-6f), 1.0f);
    for (uint i = 0; i < 4; ++i) {
        const uint c = lane + 32 * i;
        float o = v[i] * f;
        o *= p.tau;
        v[i] = o;
        if (c < d) A[(isq ? p.qc : p.rc) + h * d + c] = o;
    }
}

struct AttnRowsRowsP { AttnRowsP p[8]; uint nr, ntg; uint base[8]; };

kernel void attn_rows_rows(constant AttnRowsRowsP &pp [[buffer(0)]], device float *A0 [[buffer(1)]],
                           device const ushort *ktaps [[buffer(2)]], device const ushort *vtaps [[buffer(3)]],
                           device const ushort *qscale [[buffer(4)]], device const ushort *rscale [[buffer(5)]],
                           device float *S0 [[buffer(6)]], device float *S1 [[buffer(7)]], device float *S2 [[buffer(8)]],
                           device float *S3 [[buffer(9)]], device float *S4 [[buffer(10)]], device float *S5 [[buffer(11)]],
                           device float *S6 [[buffer(12)]], device float *S7 [[buffer(13)]],
                           device kv_t *KV0 [[buffer(14)]], device kv_t *KV1 [[buffer(15)]], device kv_t *KV2 [[buffer(16)]],
                           device kv_t *KV3 [[buffer(17)]], device kv_t *KV4 [[buffer(18)]], device kv_t *KV5 [[buffer(19)]],
                           device kv_t *KV6 [[buffer(20)]], device kv_t *KV7 [[buffer(21)]], TG_IDS) {
    const uint k = tg / pp.ntg;
    if (k >= pp.nr) return;
    device float *S = k == 0 ? S0 : k == 1 ? S1 : k == 2 ? S2 : k == 3 ? S3 : k == 4 ? S4 : k == 5 ? S5 : k == 6 ? S6 : S7;
    device kv_t *KV = k == 0 ? KV0 : k == 1 ? KV1 : k == 2 ? KV2 : k == 3 ? KV3 : k == 4 ? KV4 : k == 5 ? KV5 : k == 6 ? KV6 : KV7;
    attn_rows_body(pp.p[k], A0 + pp.base[k], ktaps, vtaps, qscale, rscale, S, KV, tg % pp.ntg, nsg, sgi, lane);
}

// Fused form for the head (per-row tanh cap): gemv_px_rowsq_t with its
// epilogues side by side, lane 2k + h writing batch row k's capped logit of weight row r + h (the same expression)
// where lane 0 wrote all 2 · nr in turn. Each output is written once by one lane, so the order does not matter.
template <uint NR>
static inline void gemv_px_rowsp_t(constant GemvRowsP &p, device float *A, device const uint *P, uint tg, uint nsg, uint sgi, uint lane) {
    const uint r = 2u * (tg * nsg + sgi);
    if (r >= p.rows) return;
    const bool two = r + 1u < p.rows;
    XPlain xs[NR];
    for (uint k = 0; k < NR; ++k) xs[k].x = (device const float4 *)(A + p.base[k < p.nr ? k : 0] + p.x);
    float acc[NR], acd[NR];
    px_dot_rows2<XPlain, NR>(P, r * P[3], (two ? r + 1u : r) * P[3], p.cols, 0u, lane, xs, p.nr, acc, acd);
    const uint mk = lane >> 1, mh = lane & 1u;
    float mine = 0.0f;
    for (uint k = 0; k < NR; ++k) {
        if (k < p.nr) {
            const float a = simd_sum(acc[k]), b = simd_sum(acd[k]);
            if (k == mk) mine = mh == 0u ? a : b;
        }
    }
    if (mk < p.nr && (mh == 0u || two)) A[p.base[mk] + p.y + r + mh] = p.cap > 0.0f ? safe_tanh_div(mine, p.cap) * p.cap : mine;
}

#define GEMV_PX_ROWSP(NR)                                                                                        \
kernel void gemv_px_rowsp##NR(constant GemvRowsP &p [[buffer(0)]], device float *A [[buffer(1)]],                \
                              device const uint *P [[buffer(2)]], TG_IDS) {                                      \
    gemv_px_rowsp_t<NR>(p, A, P, tg, nsg, sgi, lane);                                                            \
}
GEMV_PX_ROWSP(2)
GEMV_PX_ROWSP(4)
GEMV_PX_ROWSP(8)

// ---------------------------------------------------------------------------------------------
// Multi-row speculative verify: N consecutive positions p .. p + N - 1 of ONE session in
// one step. The rows share the session's conv state and KV ring, so what writes the conv state walks the rows in
// order (gemv_conv_px's serial twins, experts_w2_combine_serial below, attn_rows row by row: never attn_rows_rows
// or the parallel epilogues, which are for rows of separate sessions).

// experts_w2_combine_rows for the rows of ONE session: one thread an output row r walks the rows 0 .. nr - 1 in
// order, each row's combination, conv and residual in experts_w2_combine_rows' expression (vr_w2_combine_one), so row
// k + 1 reads the conv state row k wrote, in one thread's program order. The state is S (buffer 16).
static inline void vr_w2_combine_one(constant W2RowsP &p, device float *A, device const ushort *taps, device float *S,
                                     uint k, uint r) {
    const uint b = p.base[k];
    float o = 0.0f;
    for (uint s = 0; s < p.k; ++s) o += A[b + p.down + s * p.rows + r] * A[b + p.wts + s];
    A[b + p.out + r] = o;
    if (p.conv) {
        const uint si = p.s_in[k], so = p.s_out[k];
        const uint c = p.rows;
        const float x0 = S[si + r], x1 = S[si + c + r], x2 = S[si + 2 * c + r];
        device const ushort *t = taps + r * 4;
        float s = 0.0f;
        s = fma(bf(t[0]), x0, s);
        s = fma(bf(t[1]), x1, s);
        s = fma(bf(t[2]), x2, s);
        s = fma(bf(t[3]), o, s);
        const float y = (s + o) / p.div;
        A[b + p.y + r] = y;
        A[b + p.sum + r] = A[b + p.resid + r] + y;
        S[so + r] = x1;
        S[so + c + r] = x2;
        S[so + 2 * c + r] = o;
    }
}

kernel void experts_w2_combine_serial(constant W2RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],
                                      device const ushort *taps [[buffer(5)]], device float *S [[buffer(16)]],
                                      uint r [[thread_position_in_grid]]) {
    if (r >= p.rows) return;
    for (uint k = 0; k < p.nr; ++k) vr_w2_combine_one(p, A, taps, S, k, r);
}

// attention_gqa for the rows of ONE session in one dispatch: grid (hkv, N · NS),
// threadgroup (g, n + N · sp) is row n's own attention_gqa threadgroup (g, sp), with row n's AttnDP (its pos, lo,
// nsplit, keys_per; its offsets in its arena block, at base[n]); a threadgroup past its row's nsplit returns at once.
// vr_gqa_body is attention_gqa's body (fused.metal) verbatim with (g, sp) given (FIX: the head size taken as 128,
// Z2's round 10, an option). Every row's KV is written before any row's core reads, so the sliding visits need a ring
// of window + N - 1 slots (Engine::session_verify).
struct VrAttnP { uint n, ns; uint base[8]; AttnDP p[8]; };

template <bool FIX>
static inline void vr_gqa_body(constant AttnDP &p, device float *A, device const kv_t *KV, uint g, uint sp, uint sgx, uint lane,
                               threadgroup float *tm, threadgroup float *tl, threadgroup float *tacc) {
    const uint hh = sgx / AD_SG, sgi = sgx % AD_SG;
    const uint h = g * p.group + hh;
    const uint grp = lane >> 3, sub = lane & 7;
    const uint D = FIX ? 128u : p.d;
    const uint nf4 = D / 4;
    device const float4 *q4 = (device const float4 *)(A + p.q + h * D);
    float4 qv[4], acc[4];
    for (uint i = 0; i < 4; ++i) {
        const uint idx = sub + 8 * i;
        qv[i] = idx < nf4 ? q4[idx] : float4(0.0f);
        acc[i] = float4(0.0f);
    }
    const bool first = sp == 0 && sgi == 0 && grp == 0;
    float m = first ? A[p.sinks + h] : -INFINITY;
    float l = first ? 1.0f : 0.0f;
    const uint j0 = p.lo + sp * p.keys_per, j1 = min(j0 + p.keys_per, p.pos + 1);
    const uint step = AD_SG * 4, stepm = step % p.cap;
    uint slot = (j0 + sgi * 4 + grp) % p.cap;
    for (uint j = j0 + sgi * 4 + grp; j < j1; j += step) {
        kv4_t kr[4], vr[4];
        device const kv4_t *k4 = (device const kv4_t *)(KV + p.kbase + slot * p.kvd + g * D);
        device const kv4_t *v4 = (device const kv4_t *)(KV + p.vbase + slot * p.kvd + g * D);
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) kr[i] = k4[idx];
        }
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) vr[i] = v4[idx];
        }
        slot += stepm;
        if (slot >= p.cap) slot -= p.cap;
        float s = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) s += dot(qv[i], float4(kr[i]));
        }
        s += simd_shuffle_xor(s, 1);
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 4);
        s = s * p.scale;
        const uint dist = p.pos - j;
        if (dist < p.R) s += A[p.bias + h * p.R + dist];
        const float mn = max(m, s);
        const float a = exp(m - mn), b = exp(s - mn);
        l = l * a + b;
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) acc[i] = acc[i] * a + b * float4(vr[i]);
        }
        m = mn;
    }
    for (uint off = 8; off <= 16; off <<= 1) {
        float4 oacc[4];
        for (uint i = 0; i < 4; ++i) oacc[i] = simd_shuffle_xor(acc[i], off);
        soft_merge(m, l, acc, simd_shuffle_xor(m, off), simd_shuffle_xor(l, off), oacc);
    }
    if (lane == 0) { tm[sgx] = m; tl[sgx] = l; }
    if (lane < 8) {
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) *(threadgroup float4 *)(tacc + sgx * 128 + 4 * idx) = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi != 0) return;
    const uint b0 = hh * AD_SG;
    float M = -INFINITY;
    for (uint s = 0; s < AD_SG; ++s) M = max(M, tm[b0 + s]);
    float L = 0.0f, o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0; s < AD_SG; ++s) {
        const float w = tm[b0 + s] == -INFINITY ? 0.0f : exp(tm[b0 + s] - M);
        L += tl[b0 + s] * w;
        for (uint i = 0; i < 4; ++i) {
            const uint c = lane + 32 * i;
            if (c < D) o[i] += tacc[(b0 + s) * 128 + c] * w;
        }
    }
    if (p.nsplit == 1) {
        for (uint i = 0; i < 4; ++i) {
            const uint c = lane + 32 * i;
            if (c < D) {
                const float out = o[i] / L;
                A[p.out + h * D + c] = out;
                A[p.gated + h * D + c] = out * sigmoid(A[p.gate + h * D + c]);
            }
        }
        return;
    }
    device float *pt = A + p.part + (h * p.nsplit + sp) * (D + 2);
    if (lane == 0) { pt[0] = M; pt[1] = L; }
    for (uint i = 0; i < 4; ++i) {
        const uint c = lane + 32 * i;
        if (c < D) pt[2 + c] = o[i];
    }
}

template <bool FIX>
kernel void attention_gqa_vrows(constant VrAttnP &r [[buffer(0)]], device float *A0 [[buffer(1)]],
                                device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                                uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    const uint g = tg2.x, n = tg2.y % r.n, sp = tg2.y / r.n;
    constant AttnDP &p = r.p[n];
    if (sp >= p.nsplit) return;
    vr_gqa_body<FIX>(p, A0 + r.base[n], KV, g, sp, sgx, lane, tm, tl, tacc);
}
template [[host_name("attention_gqa_vrows")]] kernel void attention_gqa_vrows<false>(constant VrAttnP &r [[buffer(0)]],
    device float *A0 [[buffer(1)]], device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
    uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
template [[host_name("attention_gqa_vrows_d128")]] kernel void attention_gqa_vrows<true>(constant VrAttnP &r [[buffer(0)]],
    device float *A0 [[buffer(1)]], device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
    uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);

// attention_merge for the rows of ONE session in one dispatch: threadgroup (h, n) is row n's attention_merge
// threadgroup h (its body, fused.metal, verbatim); a row of one split has nothing to merge.
kernel void attention_merge_vrows(constant VrAttnP &r [[buffer(0)]], device float *A0 [[buffer(1)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= r.n) return;
    constant AttnDP &p = r.p[tg.y];
    if (p.nsplit <= 1) return;
    device float *A = A0 + r.base[tg.y];
    const uint h = tg.x;
    device const float *pt = A + p.part + h * p.nsplit * (p.d + 2);
    float M = -INFINITY;
    for (uint s = 0; s < p.nsplit; ++s) M = max(M, pt[s * (p.d + 2)]);
    float L = 0.0f, o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0; s < p.nsplit; ++s) {
        device const float *ps = pt + s * (p.d + 2);
        float x[4];
        for (uint i = 0; i < 4; ++i) {
            const uint c = lane + 32 * i;
            if (c < p.d) x[i] = ps[2 + c];
        }
        const float ms = ps[0], ls = ps[1];
        const float w = ms == -INFINITY ? 0.0f : exp(ms - M);
        L += ls * w;
        for (uint i = 0; i < 4; ++i) {
            const uint c = lane + 32 * i;
            if (c < p.d) o[i] += x[i] * w;
        }
    }
    for (uint i = 0; i < 4; ++i) {
        const uint c = lane + 32 * i;
        if (c < p.d) {
            const float out = o[i] / L;
            A[p.out + h * p.d + c] = out;
            A[p.gated + h * p.d + c] = out * sigmoid(A[p.gate + h * p.d + c]);
        }
    }
}

// The verify's conv snapshot and commit (S1 §4: write in order, snapshot first, commit after). Every (visit, state j)
// of a session's conv buffer is a region of two parities of 3 rows of C floats, parity q at base + q · 3C: the last
// three inputs, oldest first (position t reads parity t % 2, x(t-3) .. x(t-1)). `regs[i]` = (base, C, the arena
// offset of the state's input in a row's block (vs.k, vs.v, vs.o, vs.moe), the region's offset in the snapshot).
struct VrConvP { uint q, a, block; };

// The snapshot: parity q (the one row 0 reads, p % 2) of every region, 3C floats each. Grid (3C_max / 256, regions).
kernel void vr_conv_snap(constant VrConvP &p [[buffer(0)]], device const uint4 *regs [[buffer(2)]],
                         device float *snap [[buffer(3)]], device const float *S [[buffer(9)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint4 g = regs[tg.y];
    const uint i = tg.x * 256u + tid;
    if (i >= 3u * g.y) return;
    snap[g.w + i] = S[g.x + p.q * 3u * g.y + i];
}

// The commit after a verify at positions p .. p + N - 1 that accepted a < N - 1 drafts: the state after position
// p + a. Input x(p + a - 3 + i), i = 0 .. 3, is the snapshot's row a + i when a + i < 3 (inputs before p; the snapshot
// holds x(p - 3), x(p - 2), x(p - 1), zeros before 0, as plain decode's state does), else row a + i - 3's own input
// in its arena block. Parity (p + a + 1) % 2 (q1: what p + a + 1 reads) gets x(p+a-2), x(p+a-1), x(p+a); parity
// (p + a) % 2 (q0) gets x(p+a-3), x(p+a-2), x(p+a-1). Copies only. Grid (C_max / 256, regions); p.q holds q1.
kernel void vr_conv_commit(constant VrConvP &p [[buffer(0)]], device const float *A [[buffer(1)]],
                           device const uint4 *regs [[buffer(2)]], device const float *snap [[buffer(3)]],
                           device float *S [[buffer(9)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint4 g = regs[tg.y];
    const uint ch = tg.x * 256u + tid, c = g.y;
    if (ch >= c) return;
    float x[4];
    for (uint i = 0; i < 4; ++i) {
        const uint t = p.a + i;
        x[i] = t < 3u ? snap[g.w + t * c + ch] : A[(t - 3u) * p.block + g.z + ch];
    }
    const uint q1 = p.q, q0 = 1u - p.q;
    S[g.x + q1 * 3u * c + ch] = x[1];
    S[g.x + q1 * 3u * c + c + ch] = x[2];
    S[g.x + q1 * 3u * c + 2u * c + ch] = x[3];
    S[g.x + q0 * 3u * c + ch] = x[0];
    S[g.x + q0 * 3u * c + c + ch] = x[1];
    S[g.x + q0 * 3u * c + 2u * c + ch] = x[2];
}
