// ---------------------------------------------------------------------------------------------
// inkpot G1: prefill kernels on the Metal 4 tensor ops (MetalPerformancePrimitives `matmul2d`),
// compiled only under INKPOT_PF_TENSOR (appended to the engine's source, its helpers in scope), so
// the default build neither needs nor runs them. Written from Apple's MPPTensorOpsMatMul2d.h; see
// tensor.metal for the probes and what was read for the API.
//   1: the dense GEMMs with relaxed precision (X read at reduced precision): OUTPUT-CHANGING.
//   2: 1, and the experts' tiles with relaxed precision: OUTPUT-CHANGING.
//   3: the experts' tiles at f32 precision (f32 × f32 products, f32 accumulators in the units' own
//      order): f32 summation order only, a candidate to land if its checks hold.

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// pf_gemm_bf16's job (a 64 × 64 tile, simdgroups 2 × 2 of 32 × 32, K in slices of 32; K % 32 == 0).
[[kernel, max_total_threads_per_threadgroup(128)]] void pf_gemm_tmm(
    constant PfGemmP &p [[buffer(0)]], device float *A [[buffer(1)]], device const bfloat *W [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    using ext = dextents<int32_t, 2>;
    using st = array<int32_t, 2>;
    const int M = int(p.M), N = int(p.N), K = int(p.K);
    const int m_off = int(tg.x) * 64 + (int(sg) % 2) * 32;
    const int n_off = int(tg.y) * 64 + (int(sg) / 2) * 32;
    if (m_off >= M || n_off >= N) return;
    const int rows = min(32, M - m_off), cols = min(32, N - n_off);
    device float *X = A + p.x + ulong(m_off) * p.ldx;
    device bfloat *Wn = (device bfloat *)W + ulong(n_off) * p.K;
    tensor<device float, ext, tensor_inline> tA(X, ext(K, rows), st{1, int(p.ldx)});
    tensor<device bfloat, ext, tensor_inline> tB(Wn, ext(K, cols), st{1, K});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 32, false, true, true,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using a_t = decltype(tA.template slice<32, 32>(0, 0));
    using b_t = decltype(tB.template slice<32, 32>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    if (rows == 32 && cols == 32) {
        for (int k = 0; k < K; k += 32) {
            auto a = tA.template slice<32, 32>(k, 0);
            auto b = tB.template slice<32, 32>(k, 0);
            op.run(a, b, acc);
        }
    } else {
        for (int k = 0; k < K; k += 32) {
            tensor<device float, ext, tensor_inline> vA(X + k, ext(32, rows), st{1, int(p.ldx)});
            tensor<device bfloat, ext, tensor_inline> vB(Wn + k, ext(32, cols), st{1, K});
            op.run(vA, vB, acc);
        }
    }
    if (p.cap > 0.0f) {
#pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = safe_tanh_div(acc[i], p.cap) * p.cap;
    }
    tensor<device float, ext, tensor_inline> tC(A + p.y + ulong(m_off) * p.ldy + n_off, ext(cols, rows), st{1, int(p.ldy)});
    acc.store(tC);
}

// The experts' tile as experts_tile (32 assignments × 128 matrix rows, the same staging: X rows
// gathered and W decoded into threadgroup memory a K step of 32 at a time, the next step's bits
// prefetched), the product on the tensor ops: simdgroup s takes matrix rows 32s..32s+31 against all
// 32 rows of the tile. After the K loop the accumulators go through threadgroup memory (reusing ws)
// to the epilogue: w13's SwiGLU of each (gate, up) pair, w2's rows to down[assignment].
template <uint FMT, bool W2, bool RELAX>
static inline void experts_tmm(constant PfExpP &p, device float *A, device const uchar *data, device const uchar *scales,
                               device const float *gs, device const uint *I, uint2 tgp, uint tid, uint sgi,
                               threadgroup float *xs, threadgroup float *ws) {
    if (tgp.y >= I[p.ntiles_at]) return;
    const uint e = I[p.tiles + 3 * tgp.y], start = I[p.tiles + 3 * tgp.y + 1], cnt = I[p.tiles + 3 * tgp.y + 2];
    const uint n0 = tgp.x * EN;
    const uint sn = sgi * 32;
    const float g = FMT == 0 ? gs[e] : 0.0f;
    constexpr uint XU = EM * 8 / 128;
    uint xsrc[XU];
    bool xok[XU];
#pragma unroll
    for (uint u = 0; u < XU; ++u) {
        const uint i = tid + 128 * u, r = i >> 3;
        xok[u] = r < cnt;
        xsrc[u] = !xok[u] ? 0u : (W2 ? p.act + (start + r) * p.cols : p.x + (I[p.list + start + r] / p.k) * p.cols) + (i & 7) * 4;
    }
    const uint n = n0 + tid;
    const bool wok = n < p.rows;
    const ulong rr = ulong(e) * p.rows + n;
    float4 xr[XU];
    WRaw wr;
#pragma unroll
    for (uint u = 0; u < XU; ++u) xr[u] = xok[u] ? *(device const float4 *)(A + xsrc[u]) : float4(0.0f);
    if (wok) wr = wraw_load<FMT>(data, scales, rr, p.cols, 0);
    using ext = dextents<int32_t, 2>;
    using st = array<int32_t, 2>;
    tensor<threadgroup float, ext, tensor_inline> tX(xs, ext(GK, EM), st{1, GKP});
    tensor<threadgroup float, ext, tensor_inline> tW(ws + sn * GKP, ext(GK, 32), st{1, GKP});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(EM, 32, GK, false, true, RELAX,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint k0 = 0; k0 < p.cols; k0 += GK) {
#pragma unroll
        for (uint u = 0; u < XU; ++u) {
            const uint i = tid + 128 * u;
            *(threadgroup float4 *)(xs + (i >> 3) * GKP + (i & 7) * 4) = xr[u];
        }
        threadgroup float *dst = ws + tid * GKP;
        if (wok) {
            wraw_decode<FMT>(wr, g, dst);
        } else {
            for (uint c = 0; c < GK; c += 4) *(threadgroup float4 *)(dst + c) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k1 = k0 + GK;
        if (k1 < p.cols) {
#pragma unroll
            for (uint u = 0; u < XU; ++u) xr[u] = xok[u] ? *(device const float4 *)(A + xsrc[u] + k1) : float4(0.0f);
            if (wok) wr = wraw_load<FMT>(data, scales, rr, p.cols, k1);
        }
        op.run(tX, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The tile's outputs [row][col] (row stride EN) in ws; this simdgroup's 32 columns.
    tensor<threadgroup float, ext, tensor_inline> tO(ws + sn, ext(32, EM), st{1, EN});
    acc.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (W2) {
        for (uint i = tid; i < cnt * EN; i += 128) {
            const uint r = i / EN, c = i % EN;
            if (n0 + c < p.rows) A[p.down + I[p.list + start + r] * p.rows + n0 + c] = ws[r * EN + c];
        }
    } else {
        for (uint i = tid; i < cnt * (EN / 2); i += 128) {
            const uint r = i / (EN / 2), j = i % (EN / 2);
            if (n0 + 2 * j + 1 < p.rows) A[p.act + (start + r) * p.inter + n0 / 2 + j] = swiglu(ws[r * EN + 2 * j], ws[r * EN + 2 * j + 1], p.gc, p.uc);
        }
    }
}

#define EXPERT_TMM(name, FMT, W2, RELAX)                                                                     \
kernel void name(constant PfExpP &p [[buffer(0)]], device float *A [[buffer(1)]],                            \
                 device const uchar *data [[buffer(2)]], device const uchar *scales [[buffer(3)]],           \
                 device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]],                   \
                 uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],       \
                 uint sgi [[simdgroup_index_in_threadgroup]]) {                                              \
    threadgroup float xs[EM * GKP];                                                                          \
    threadgroup float ws[EN * GKP];                                                                          \
    experts_tmm<FMT, W2, RELAX>(p, A, data, scales, gs, I, tgp, tid, sgi, xs, ws);                           \
}
EXPERT_TMM(pf_w13_nvfp4_tr, 0, false, true)
EXPERT_TMM(pf_w13_mxfp8_tr, 1, false, true)
EXPERT_TMM(pf_w2_nvfp4_tr, 0, true, true)
EXPERT_TMM(pf_w2_mxfp8_tr, 1, true, true)
EXPERT_TMM(pf_w13_nvfp4_tx, 0, false, false)
EXPERT_TMM(pf_w13_mxfp8_tx, 1, false, false)
EXPERT_TMM(pf_w2_nvfp4_tx, 0, true, false)
EXPERT_TMM(pf_w2_mxfp8_tx, 1, true, false)

// ---------------------------------------------------------------------------------------------
// T2: the dense GEMMs of modes 1 and 2 under --pack. A coded matrix's rows row0 .. row0 + rows are
// decoded back to their BF16 patterns, row-major (row stride cols), into a staging buffer, which
// pf_gemm_tmm then reads as it reads the BF16 weights in place: the same bits in the same order into
// the same kernel. The decode is px_decode_rows' (shaders/pack.metal: px_full and px_short, one
// simdgroup per block, the lane-major chunk order), with a row offset into the directory and one
// 16-byte store of a lane's 8 patterns per chunk (cols and seg multiples of 8).
struct PxStageP { uint rows, cols, seg, row0; };

static inline uint px_bf_pair(uint l0, uint l1, uint e0, uint e1) {
    const uint b0 = (l0 & 0x7Fu) | ((l0 & 0x80u) << 8) | (e0 << 7);
    const uint b1 = (l1 & 0x7Fu) | ((l1 & 0x80u) << 8) | (e1 << 7);
    return b0 | (b1 << 16);
}
static inline uint px_bf2(thread const uint (&lw)[8], thread const uint (&ex)[32], uint i) {
    return px_bf_pair(PX_LIT(lw, i), PX_LIT(lw, i + 1u), ex[i], ex[i + 1u]);
}
static inline uint px_bf2s(thread const uint (&lw)[2], thread const uint (&ex)[8], uint i) {
    return px_bf_pair(PX_LIT(lw, i), PX_LIT(lw, i + 1u), ex[i], ex[i + 1u]);
}

kernel void px_stage(constant PxStageP &p [[buffer(0)]], device ushort *out [[buffer(1)]],
                     device const uint *P [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                     uint nsg [[simdgroups_per_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    device const uint *data = P + P[2];
    const uint NB = P[3], bps = (p.seg + 1023u) >> 10;
    const uint blk = tg * nsg + sgi;
    const uint row = blk / NB, b = blk % NB;
    if (row >= p.rows) return;
    const uint c0 = (b / bps) * p.seg + (b % bps) * 1024u, n = min(1024u, p.seg - (b % bps) * 1024u);
    const uint2 pal = uint2(P[0], P[1]);
    device ushort *o = out + ulong(row) * p.cols + c0;
    const uint pos = P[4 + (p.row0 + row) * NB + b];
    if (n == 1024u) {
        uint lw[8];
        uint ex[32];
        px_full(data, pos, lane, pal, lw, ex);
#pragma unroll
        for (uint q = 0; q < 4u; ++q) {
            const uint i = 8u * q;
            *(device uint4 *)(o + 8u * (lane + 32u * q)) = uint4(px_bf2(lw, ex, i), px_bf2(lw, ex, i + 2u), px_bf2(lw, ex, i + 4u), px_bf2(lw, ex, i + 6u));
        }
    } else {
        uint lw[2];
        uint ex[8];
        bool on;
        px_short(data, pos, n, lane, lane, 32u, pal, lw, ex, on);
        if (on) *(device uint4 *)(o + 8u * lane) = uint4(px_bf2s(lw, ex, 0u), px_bf2s(lw, ex, 2u), px_bf2s(lw, ex, 4u), px_bf2s(lw, ex, 6u));
    }
}

// ---------------------------------------------------------------------------------------------
// ---------------------------------------------------------------------------------------------
// T2 (item 3), INKPOT_PF_TENSOR=4 and 6: the experts' tiles on 16-bit operands. The tile is experts_tmm's (32
// assignments × 128 matrix rows, simdgroup s on matrix rows 32s..32s + 31, grid (N blocks, tiles)) with:
//   - W decoded to BF16 EXACTLY: an NVFP4 weight is e2m1 · e4m3(scale) (at most 6 significant bits), an MXFP8 one
//     e4m3 · 2^(e − 127) (exact but for f32-subnormal products), so the per-expert f32 scale gs is not in it: it
//     multiplies the accumulator in the epilogue, before the SwiGLU (w13) or at the store (w2). (MLX folds it into
//     the group scale before its BF16 cast, fp_quantized_nax.h:134-151 of v0.32.4; so W here is closer to the file.)
//   - X rounded to half (an 11-bit significand: closer to f32 than mode 2's relaxed f32; the w2
//     input is the softcapped SwiGLU, |act| < gc · uc = 100).
//   - W staged in threadgroup memory a K step of GK3 = 32 at a time, DOUBLE-BUFFERED, each step's product issued
//     before the next step's decode, one barrier a step (a single-buffered stage serialised the decode, about 2.6 ms
//     of a 6 ms w13 dispatch at ctx2k, with the product).
//   - w13 stages X too (its rows are the chunk's tokens, gathered) and writes the SwiGLU output as half; w2 reads
//     that half act straight from device memory as the left operand (its rows are in list order).
//   - The NVFP4 decode is nv_dec8_hf (inkpot.metal: the table-free e2m1 · s, the same f32 values as nv_dec8).
// Values are packed as BF16 by truncation, exact for the values above. OUTPUT-CHANGING (X rounded; gs moved).
#define GK3 32u
#define GKP3 40u

// Two exact BF16 values (the high halves of their f32 bits) in one word, a first.
static inline uint bf2(float a, float b) { return (as_type<uint>(a) >> 16) | (as_type<uint>(b) & 0xFFFF0000u); }
static inline uint4 bf8(float4 a, float4 b) { return uint4(bf2(a.x, a.y), bf2(a.z, a.w), bf2(b.x, b.y), bf2(b.z, b.w)); }

// One weight row's 32 values from WRaw (wraw_load's K step of 32), as BF16, to dst (16-byte aligned); HF: the
// table-free NVFP4 decode.
template <uint FMT, bool HF = false>
static inline void wraw_decode_bf(WRaw w, threadgroup uint4 *dst) {
    if (FMT == 0) {
        const float2 sc = e4m3_pair(w.sc);
        float4 a, b;
        if (HF) {
            nv_dec8_hf(w.v.x, sc.x, a, b); dst[0] = bf8(a, b);
            nv_dec8_hf(w.v.y, sc.x, a, b); dst[1] = bf8(a, b);
            nv_dec8_hf(w.v.z, sc.y, a, b); dst[2] = bf8(a, b);
            nv_dec8_hf(w.v.w, sc.y, a, b); dst[3] = bf8(a, b);
            return;
        }
        nv_dec8(w.v.x, sc.x, a, b); dst[0] = bf8(a, b);
        nv_dec8(w.v.y, sc.x, a, b); dst[1] = bf8(a, b);
        nv_dec8(w.v.z, sc.y, a, b); dst[2] = bf8(a, b);
        nv_dec8(w.v.w, sc.y, a, b); dst[3] = bf8(a, b);
    } else {
        const float s = e8m0(w.sc);
        dst[0] = bf8(mx_dec4t(w.v.x, s), mx_dec4t(w.v.y, s));
        dst[1] = bf8(mx_dec4t(w.v.z, s), mx_dec4t(w.v.w, s));
        dst[2] = bf8(mx_dec4t(w.u.x, s), mx_dec4t(w.u.y, s));
        dst[3] = bf8(mx_dec4t(w.u.z, s), mx_dec4t(w.u.w, s));
    }
}

template <uint FMT, bool W2, typename XT, bool HF = false, bool ACT16 = false>
static inline void experts_db(constant PfExpP &p, device float *A, device const uchar *data, device const uchar *scales,
                              device const float *gs, device const uint *I, uint2 tgp, uint tid, uint sgi,
                              threadgroup XT *xs, threadgroup float *wsf) {
    if (tgp.y >= I[p.ntiles_at]) return;
    const uint e = I[p.tiles + 3 * tgp.y], start = I[p.tiles + 3 * tgp.y + 1], cnt = I[p.tiles + 3 * tgp.y + 2];
    const uint n0 = tgp.x * EN;
    const uint sn = sgi * 32;
    const float g = FMT == 0 ? gs[e] : 1.0f;
    threadgroup bfloat *ws = (threadgroup bfloat *)wsf;
    constexpr uint XS = EM * GKP3, WS = EN * GKP3;               // one stage's elements
    // X: 32 rows × 32 floats a step = 256 float4, two a thread (rows i >> 3, columns (i & 7) · 4).
    constexpr uint XU = 2;
    uint xsrc[XU];
    bool xok[XU];
#pragma unroll
    for (uint u = 0; u < XU; ++u) {
        const uint i = tid + 128 * u, r = i >> 3;
        xok[u] = r < cnt;
        xsrc[u] = !xok[u] ? 0u : (W2 ? p.act + (start + r) * p.cols : p.x + (I[p.list + start + r] / p.k) * p.cols) + (i & 7) * 4;
    }
    const uint n = n0 + tid;
    const bool wok = n < p.rows;
    const ulong rr = ulong(e) * p.rows + n;
    float4 xr[XU];
    WRaw wr;
    auto put = [&](uint s) {
#pragma unroll
        for (uint u = 0; u < XU; ++u) {
            const uint i = tid + 128 * u;
            *(threadgroup vec<XT, 4> *)(xs + s * XS + (i >> 3) * GKP3 + (i & 7) * 4) = vec<XT, 4>(xr[u]);
        }
        threadgroup uint4 *dst = (threadgroup uint4 *)(ws + s * WS + tid * GKP3);
        if (wok) {
            wraw_decode_bf<FMT, HF>(wr, dst);
        } else {
            for (uint c = 0; c < 4u; ++c) dst[c] = uint4(0u);
        }
    };
    auto get = [&](uint k) {
#pragma unroll
        for (uint u = 0; u < XU; ++u) xr[u] = xok[u] ? *(device const float4 *)(A + xsrc[u] + k) : float4(0.0f);
        if (wok) wr = wraw_load<FMT>(data, scales, rr, p.cols, k);
    };
    using ext = dextents<int32_t, 2>;
    using st = array<int32_t, 2>;
    tensor<threadgroup XT, ext, tensor_inline> tX0(xs, ext(GK3, EM), st{1, int(GKP3)});
    tensor<threadgroup XT, ext, tensor_inline> tX1(xs + XS, ext(GK3, EM), st{1, int(GKP3)});
    tensor<threadgroup bfloat, ext, tensor_inline> tW0(ws + sn * GKP3, ext(GK3, 32), st{1, int(GKP3)});
    tensor<threadgroup bfloat, ext, tensor_inline> tW1(ws + WS + sn * GKP3, ext(GK3, 32), st{1, int(GKP3)});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(EM, 32, GK3, false, true, false,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tX0), decltype(tW0), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    get(0);
    put(0);
    if (GK3 < p.cols) get(GK3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0, s = 0; k0 < p.cols; k0 += GK3, s ^= 1u) {
        if (s == 0) op.run(tX0, tW0, acc); else op.run(tX1, tW1, acc);
        if (k0 + GK3 < p.cols) {
            put(s ^ 1u);
            if (k0 + 2 * GK3 < p.cols) get(k0 + 2 * GK3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The outputs [row][col] (row stride EN) as f32 over the W stages (32 × 128 × 4 B of 2 × 10,240 B).
    tensor<threadgroup float, ext, tensor_inline> tO(wsf + sn, ext(32, EM), st{1, EN});
    acc.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (W2) {
        for (uint i = tid; i < cnt * EN; i += 128) {
            const uint r = i / EN, c = i % EN;
            if (n0 + c < p.rows) A[p.down + I[p.list + start + r] * p.rows + n0 + c] = wsf[r * EN + c] * g;
        }
    } else {
        for (uint i = tid; i < cnt * (EN / 2); i += 128) {
            const uint r = i / (EN / 2), j = i % (EN / 2);
            if (n0 + 2 * j + 1 < p.rows) {
                const float v = swiglu(wsf[r * EN + 2 * j] * g, wsf[r * EN + 2 * j + 1] * g, p.gc, p.uc);
                if (ACT16) ((device half *)(A + p.act))[ulong(start + r) * p.inter + n0 / 2 + j] = half(v);
                else A[p.act + (start + r) * p.inter + n0 / 2 + j] = v;
            }
        }
    }
}

// The tile with X (half, list order: w2's act as w13 writes it) straight from device memory as the left operand:
// no X stage, W alone staged as in experts_db. For w2 (W2); a w13 version would need its rows gathered first.
template <uint FMT, bool W2, bool HF = false>
static inline void experts_xd(constant PfExpP &p, device float *A, device const uchar *data, device const uchar *scales,
                              device const float *gs, device const uint *I, uint2 tgp, uint tid, uint sgi,
                              threadgroup float *wsf) {
    if (tgp.y >= I[p.ntiles_at]) return;
    const uint e = I[p.tiles + 3 * tgp.y], start = I[p.tiles + 3 * tgp.y + 1], cnt = I[p.tiles + 3 * tgp.y + 2];
    const uint n0 = tgp.x * EN;
    const uint sn = sgi * 32;
    const float g = FMT == 0 ? gs[e] : 1.0f;
    threadgroup bfloat *ws = (threadgroup bfloat *)wsf;
    constexpr uint WS = EN * GKP3;
    // X (half, list order): w13's in the down block, w2's the act block.
    device half *X = (device half *)(A + (W2 ? p.act : p.down)) + ulong(start) * p.cols;
    const uint n = n0 + tid;
    const bool wok = n < p.rows;
    const ulong rr = ulong(e) * p.rows + n;
    WRaw wr;
    using ext = dextents<int32_t, 2>;
    using st = array<int32_t, 2>;
    const int K = int(p.cols);
    tensor<device half, ext, tensor_inline> tX(X, ext(K, int(cnt)), st{1, K});
    tensor<threadgroup bfloat, ext, tensor_inline> tW0(ws + sn * GKP3, ext(GK3, 32), st{1, int(GKP3)});
    tensor<threadgroup bfloat, ext, tensor_inline> tW1(ws + WS + sn * GKP3, ext(GK3, 32), st{1, int(GKP3)});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(EM, 32, GK3, false, true, false,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using a_t = decltype(tX.template slice<GK3, EM>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<a_t, decltype(tW0), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    auto put = [&](uint s) {
        threadgroup uint4 *dst = (threadgroup uint4 *)(ws + s * WS + tid * GKP3);
        if (wok) {
            wraw_decode_bf<FMT, HF>(wr, dst);
        } else {
            for (uint c = 0; c < 4u; ++c) dst[c] = uint4(0u);
        }
    };
    if (wok) wr = wraw_load<FMT>(data, scales, rr, p.cols, 0);
    put(0);
    if (wok && GK3 < p.cols) wr = wraw_load<FMT>(data, scales, rr, p.cols, GK3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool full = cnt == EM;
    for (uint k0 = 0, s = 0; k0 < p.cols; k0 += GK3, s ^= 1u) {
        if (full) {
            auto a = tX.template slice<GK3, EM>(int(k0), 0);
            if (s == 0) op.run(a, tW0, acc); else op.run(a, tW1, acc);
        } else {
            tensor<device half, ext, tensor_inline> v(X + k0, ext(int(GK3), int(cnt)), st{1, K});
            if (s == 0) op.run(v, tW0, acc); else op.run(v, tW1, acc);
        }
        if (k0 + GK3 < p.cols) {
            put(s ^ 1u);
            if (wok && k0 + 2 * GK3 < p.cols) wr = wraw_load<FMT>(data, scales, rr, p.cols, k0 + 2 * GK3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<threadgroup float, ext, tensor_inline> tO(wsf + sn, ext(32, EM), st{1, EN});
    acc.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (W2) {
        for (uint i = tid; i < cnt * EN; i += 128) {
            const uint r = i / EN, c = i % EN;
            if (n0 + c < p.rows) A[p.down + I[p.list + start + r] * p.rows + n0 + c] = wsf[r * EN + c] * g;
        }
    } else {
        device half *act = (device half *)(A + p.act);
        for (uint i = tid; i < cnt * (EN / 2); i += 128) {
            const uint r = i / (EN / 2), j = i % (EN / 2);
            if (n0 + 2 * j + 1 < p.rows) act[ulong(start + r) * p.inter + n0 / 2 + j] = half(swiglu(wsf[r * EN + 2 * j] * g, wsf[r * EN + 2 * j + 1] * g, p.gc, p.uc));
        }
    }
}

// w13 on experts_db (X staged, the table-free decode, half act out), w2 on experts_xd: the 32-row kernels (modes 4
// and 6 run their w2 on these, and their w13 on the 64-row tile below, which gives these kernels' bits).
#define EXPERT_HX13(name, FMT)                                                                               \
kernel void name(constant PfExpP &p [[buffer(0)]], device float *A [[buffer(1)]],                            \
                 device const uchar *data [[buffer(2)]], device const uchar *scales [[buffer(3)]],           \
                 device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]],                   \
                 uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],       \
                 uint sgi [[simdgroup_index_in_threadgroup]]) {                                              \
    threadgroup half xs[2 * EM * GKP3];                                                                      \
    threadgroup float wsf[EN * GKP3];                                                                        \
    experts_db<FMT, false, half, true, true>(p, A, data, scales, gs, I, tgp, tid, sgi, xs, wsf);             \
}
#define EXPERT_HX2(name, FMT)                                                                                \
kernel void name(constant PfExpP &p [[buffer(0)]], device float *A [[buffer(1)]],                            \
                 device const uchar *data [[buffer(2)]], device const uchar *scales [[buffer(3)]],           \
                 device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]],                   \
                 uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],       \
                 uint sgi [[simdgroup_index_in_threadgroup]]) {                                              \
    threadgroup float wsf[EN * GKP3];                                                                        \
    experts_xd<FMT, true, true>(p, A, data, scales, gs, I, tgp, tid, sgi, wsf);                              \
}
EXPERT_HX13(pf_w13_nvfp4_t4, 0)
EXPERT_HX13(pf_w13_mxfp8_t4, 1)
EXPERT_HX2(pf_w2_nvfp4_t4, 0)
EXPERT_HX2(pf_w2_mxfp8_t4, 1)

// ---------------------------------------------------------------------------------------------
// T2 (item 4), INKPOT_PF_TENSOR=6: 4, with the dense GEMMs on half X (an 11-bit significand: closer to f32 than
// mode 2's relaxed f32) over a 1-D grid walked M-fastest (the tiles of one N block of W run
// together: 1.5x the 2-D grid's rate for 16-bit operands in the probe, guide_*_linear). pf_x16 converts a GEMM's
// X once (packed m × k half, in the arena's x16 block); pf_gemm_tmh is pf_gemm_tmm on it with BK 64.
struct PfX16 { uint m, k, x, ldx; };
kernel void pf_x16(constant PfX16 &p [[buffer(0)]], device float *A [[buffer(1)]], device half *H [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
    const uint per = p.k / 4, r = gid / per, c = (gid % per) * 4;
    if (r >= p.m) return;
    *(device half4 *)(H + ulong(r) * p.k + c) = half4(*(device const float4 *)(A + p.x + ulong(r) * p.ldx + c));
}

[[kernel, max_total_threads_per_threadgroup(128)]] void pf_gemm_tmh(
    constant PfGemmP &p [[buffer(0)]], device float *A [[buffer(1)]], device const bfloat *W [[buffer(2)]],
    device const half *H [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    using ext = dextents<int32_t, 2>;
    using st = array<int32_t, 2>;
    const int M = int(p.M), N = int(p.N), K = int(p.K);
    const int mt = (M + 63) / 64;
    const int m_off = (int(tg.x) % mt) * 64 + (int(sg) % 2) * 32;
    const int n_off = (int(tg.x) / mt) * 64 + (int(sg) / 2) * 32;
    if (m_off >= M || n_off >= N) return;
    const int rows = min(32, M - m_off), cols = min(32, N - n_off);
    device half *X = (device half *)H + ulong(m_off) * p.K;
    device bfloat *Wn = (device bfloat *)W + ulong(n_off) * p.K;
    tensor<device half, ext, tensor_inline> tA(X, ext(K, rows), st{1, K});
    tensor<device bfloat, ext, tensor_inline> tB(Wn, ext(K, cols), st{1, K});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 64, false, true, false,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using a_t = decltype(tA.template slice<64, 32>(0, 0));
    using b_t = decltype(tB.template slice<64, 32>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    if (rows == 32 && cols == 32) {
        for (int k = 0; k < K; k += 64) {
            auto a = tA.template slice<64, 32>(k, 0);
            auto b = tB.template slice<64, 32>(k, 0);
            op.run(a, b, acc);
        }
    } else {
        for (int k = 0; k < K; k += 64) {
            tensor<device half, ext, tensor_inline> vA(X + k, ext(64, rows), st{1, K});
            tensor<device bfloat, ext, tensor_inline> vB(Wn + k, ext(64, cols), st{1, K});
            op.run(vA, vB, acc);
        }
    }
    if (p.cap > 0.0f) {
#pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = safe_tanh_div(acc[i], p.cap) * p.cap;
    }
    tensor<device float, ext, tensor_inline> tC(A + p.y + ulong(m_off) * p.ldy + n_off, ext(cols, rows), st{1, int(p.ldy)});
    acc.store(tC);
}

// ---------------------------------------------------------------------------------------------
// T2 (item 3, a second shape), modes 4 and 6's w13: the experts' tile at 64 assignments × 128 matrix rows on
// EIGHT simdgroups (256 threads; pf_moe_group_par with bm = 64): simdgroups 0-3 take rows 0..31 and 4-7 rows
// 32..63 of the tile against matrix rows 32 (s mod 4) .., one accumulator each, on ONE W stage decoded by all 256
// threads (half a row each: 16 values, one NVFP4 scale). So an expert's W block is decoded once per 64 of its rows
// instead of 32, and every row is computed by the 32-row op, operands and K order of a 32-row tile (rows are
// independent of their place): the same bits as the 32-row tile (experts_db with the table-free decode; 60 of 60
// 60/60 test dumps). w13 stages X (64 rows, double-buffered): 4.49 ms a dispatch at ctx2k against
// 5.02. The w2 version (X from device) is 3.11 against 2.66 for experts_xd, so w2 stays on the 32-row tile.
// Epilogue half a tile at a time.
struct WRawH { uint4 v; uint sc; };

template <uint FMT>
static inline WRawH wrawh_load(device const uchar *data, device const uchar *scales, ulong rr, uint cols, uint k0, uint hf) {
    WRawH w;
    if (FMT == 0) {
        const uint2 c = *(device const uint2 *)(data + rr * (cols / 2) + k0 / 2 + 8 * hf);
        w.v = uint4(c.x, c.y, 0u, 0u);
        w.sc = uint(scales[rr * (cols / 16) + k0 / 16 + hf]);
    } else {
        w.v = *(device const uint4 *)(data + rr * cols + k0 + 16 * hf);
        w.sc = uint(scales[rr * (cols / 32) + k0 / 32]);
    }
    return w;
}

// Half a row (16 values) as BF16 to dst (16-byte aligned): two uint4.
template <uint FMT>
static inline void wrawh_decode(WRawH w, threadgroup uint4 *dst) {
    float4 a, b;
    if (FMT == 0) {
        const float s = e4m3(w.sc);
        nv_dec8_hf(w.v.x, s, a, b); dst[0] = bf8(a, b);
        nv_dec8_hf(w.v.y, s, a, b); dst[1] = bf8(a, b);
    } else {
        const float s = e8m0(w.sc);
        dst[0] = bf8(mx_dec4t(w.v.x, s), mx_dec4t(w.v.y, s));
        dst[1] = bf8(mx_dec4t(w.v.z, s), mx_dec4t(w.v.w, s));
    }
}

template <uint FMT, bool W2>
static inline void experts_e8(constant PfExpP &p, device float *A, device const uchar *data, device const uchar *scales,
                              device const float *gs, device const uint *I, uint2 tgp, uint tid, uint sgi,
                              threadgroup half *xs, threadgroup float *wsf) {
    if (tgp.y >= I[p.ntiles_at]) return;
    const uint e = I[p.tiles + 3 * tgp.y], start = I[p.tiles + 3 * tgp.y + 1], cnt = I[p.tiles + 3 * tgp.y + 2];
    const uint n0 = tgp.x * EN;
    const uint hlf = sgi >> 2, sn = (sgi & 3u) * 32;
    const bool two = cnt > 32u;
    const uint rn = hlf == 0 ? min(cnt, 32u) : (two ? cnt - 32u : 0u);   // this simdgroup's rows
    const float g = FMT == 0 ? gs[e] : 1.0f;
    threadgroup bfloat *ws = (threadgroup bfloat *)wsf;
    constexpr uint XS = 2 * EM * GKP3, WS = EN * GKP3;
    // W: thread t decodes half (t & 1) of matrix row t >> 1.
    const uint wrow = tid >> 1, whf = tid & 1u;
    const uint n = n0 + wrow;
    const bool wok = n < p.rows;
    const ulong rr = ulong(e) * p.rows + n;
    WRawH wr;
    // w13's X: 64 rows × 32 floats a step = 512 float4, two a thread.
    constexpr uint XU = 2;
    uint xsrc[XU];
    bool xok[XU];
    float4 xr[XU];
    if (!W2) {
#pragma unroll
        for (uint u = 0; u < XU; ++u) {
            const uint i = tid + 256 * u, r = i >> 3;
            xok[u] = r < cnt;
            xsrc[u] = !xok[u] ? 0u : p.x + (I[p.list + start + r] / p.k) * p.cols + (i & 7) * 4;
        }
    }
    auto get = [&](uint k) {
        if (!W2) {
#pragma unroll
            for (uint u = 0; u < XU; ++u) xr[u] = xok[u] ? *(device const float4 *)(A + xsrc[u] + k) : float4(0.0f);
        }
        if (wok) wr = wrawh_load<FMT>(data, scales, rr, p.cols, k, whf);
    };
    auto put = [&](uint s) {
        if (!W2) {
#pragma unroll
            for (uint u = 0; u < XU; ++u) {
                const uint i = tid + 256 * u;
                *(threadgroup half4 *)(xs + s * XS + (i >> 3) * GKP3 + (i & 7) * 4) = half4(xr[u]);
            }
        }
        threadgroup uint4 *dst = (threadgroup uint4 *)(ws + s * WS + wrow * GKP3 + 16 * whf);
        if (wok) {
            wrawh_decode<FMT>(wr, dst);
        } else {
            dst[0] = uint4(0u);
            dst[1] = uint4(0u);
        }
    };
    using ext = dextents<int32_t, 2>;
    using st = array<int32_t, 2>;
    const int K = int(p.cols);
    tensor<threadgroup half, ext, tensor_inline> tX0(xs + hlf * EM * GKP3, ext(GK3, EM), st{1, int(GKP3)});
    tensor<threadgroup half, ext, tensor_inline> tX1(xs + XS + hlf * EM * GKP3, ext(GK3, EM), st{1, int(GKP3)});
    tensor<threadgroup bfloat, ext, tensor_inline> tW0(ws + sn * GKP3, ext(GK3, 32), st{1, int(GKP3)});
    tensor<threadgroup bfloat, ext, tensor_inline> tW1(ws + WS + sn * GKP3, ext(GK3, 32), st{1, int(GKP3)});
    device half *Xd = (device half *)(A + p.act) + ulong(start + 32 * hlf) * p.cols;
    tensor<device half, ext, tensor_inline> tXd(Xd, ext(K, int(max(rn, 1u))), st{1, K});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(EM, 32, GK3, false, true, false,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tX0), decltype(tW0), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    get(0);
    put(0);
    if (GK3 < p.cols) get(GK3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0, s = 0; k0 < p.cols; k0 += GK3, s ^= 1u) {
        if (rn > 0) {
            if (W2) {
                if (rn == EM) {
                    auto a = tXd.template slice<GK3, EM>(int(k0), 0);
                    if (s == 0) op.run(a, tW0, acc); else op.run(a, tW1, acc);
                } else {
                    tensor<device half, ext, tensor_inline> v(Xd + k0, ext(int(GK3), int(rn)), st{1, K});
                    if (s == 0) op.run(v, tW0, acc); else op.run(v, tW1, acc);
                }
            } else {
                if (s == 0) op.run(tX0, tW0, acc); else op.run(tX1, tW1, acc);
            }
        }
        if (k0 + GK3 < p.cols) {
            put(s ^ 1u);
            if (k0 + 2 * GK3 < p.cols) get(k0 + 2 * GK3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<threadgroup float, ext, tensor_inline> tO(wsf + sn, ext(32, EM), st{1, EN});
    for (uint h = 0; h < (two ? 2u : 1u); ++h) {
        if (hlf == h) acc.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint r0 = 32u * h, nr = min(32u, cnt - r0);
        if (W2) {
            for (uint i = tid; i < nr * EN; i += 256) {
                const uint r = i / EN, c = i % EN;
                if (n0 + c < p.rows) A[p.down + I[p.list + start + r0 + r] * p.rows + n0 + c] = wsf[r * EN + c] * g;
            }
        } else {
            device half *act = (device half *)(A + p.act);
            for (uint i = tid; i < nr * (EN / 2); i += 256) {
                const uint r = i / (EN / 2), j = i % (EN / 2);
                if (n0 + 2 * j + 1 < p.rows) act[ulong(start + r0 + r) * p.inter + n0 / 2 + j] = half(swiglu(wsf[r * EN + 2 * j] * g, wsf[r * EN + 2 * j + 1] * g, p.gc, p.uc));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define EXPERT_E8(name, FMT, W2)                                                                             \
[[kernel, max_total_threads_per_threadgroup(256)]] void name(constant PfExpP &p [[buffer(0)]], device float *A [[buffer(1)]], \
                 device const uchar *data [[buffer(2)]], device const uchar *scales [[buffer(3)]],           \
                 device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]],                   \
                 uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],       \
                 uint sgi [[simdgroup_index_in_threadgroup]]) {                                              \
    threadgroup half xs[4 * EM * GKP3];                                                                      \
    threadgroup float wsf[EN * GKP3];                                                                        \
    experts_e8<FMT, W2>(p, A, data, scales, gs, I, tgp, tid, sgi, xs, wsf);                                  \
}
EXPERT_E8(pf_w13_nvfp4_t8, 0, false)
EXPERT_E8(pf_w13_mxfp8_t8, 1, false)
EXPERT_E8(pf_w2_nvfp4_t8, 0, true)
EXPERT_E8(pf_w2_mxfp8_t8, 1, true)
