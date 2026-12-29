// inkpot M2 compute probe: the GPU's arithmetic throughput, for prefill's wall (FLOPs, not bytes).
// Written for inkpot; nothing here is adapted from another engine. Every kernel runs `iters` rounds of
// independent multiply-adds held in registers and writes one value per thread so nothing is elided.

#include <metal_stdlib>
using namespace metal;

struct ProbeP { uint iters; float a, b; };

// Scalar f32 FMA: 16 independent chains per thread (four float4), 2 FLOPs per element per round.
kernel void fma_f32(constant ProbeP &p [[buffer(0)]], device float *out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    float4 x0 = float4(gid * 1e-9f), x1 = x0 + 1e-3f, x2 = x0 + 2e-3f, x3 = x0 + 3e-3f;
    for (uint i = 0; i < p.iters; ++i) {
        x0 = fma(x0, p.a, p.b); x1 = fma(x1, p.a, p.b); x2 = fma(x2, p.a, p.b); x3 = fma(x3, p.a, p.b);
        x0 = fma(x0, p.a, p.b); x1 = fma(x1, p.a, p.b); x2 = fma(x2, p.a, p.b); x3 = fma(x3, p.a, p.b);
    }
    out[gid] = dot(x0 + x1, x2 + x3);
}

// simdgroup 8×8 multiply-accumulate: four independent accumulators per simdgroup, 8 MMAs a round
// (each 8·8·8 multiply-adds = 1,024 FLOPs).
template <typename T>
static inline void mma_probe(constant ProbeP &p, device float *out, uint gid, uint lane, threadgroup float *s) {
    simdgroup_matrix<T, 8, 8> a = make_filled_simdgroup_matrix<T, 8, 8>(T(p.a));
    simdgroup_matrix<T, 8, 8> b = make_filled_simdgroup_matrix<T, 8, 8>(T(p.b));
    simdgroup_matrix<float, 8, 8> c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), c1 = c0, c2 = c0, c3 = c0;
    for (uint i = 0; i < p.iters; ++i) {
        simdgroup_multiply_accumulate(c0, a, b, c0); simdgroup_multiply_accumulate(c1, a, b, c1);
        simdgroup_multiply_accumulate(c2, a, b, c2); simdgroup_multiply_accumulate(c3, a, b, c3);
        simdgroup_multiply_accumulate(c0, a, b, c0); simdgroup_multiply_accumulate(c1, a, b, c1);
        simdgroup_multiply_accumulate(c2, a, b, c2); simdgroup_multiply_accumulate(c3, a, b, c3);
    }
    simdgroup_matrix<float, 8, 8> t;
    simdgroup_multiply_accumulate(t, a, b, c0);
    t.thread_elements()[0] += c1.thread_elements()[0] + c2.thread_elements()[0] + c3.thread_elements()[0];
    simdgroup_store(t, s, 8);
    out[gid] = s[lane];
}

kernel void mma_f32(constant ProbeP &p [[buffer(0)]], device float *out [[buffer(1)]], uint gid [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s[8 * 64];
    mma_probe<float>(p, out, gid, lane, s + 64 * (gid / 32 % 8));
}

kernel void mma_f16(constant ProbeP &p [[buffer(0)]], device float *out [[buffer(1)]], uint gid [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s[8 * 64];
    mma_probe<half>(p, out, gid, lane, s + 64 * (gid / 32 % 8));
}

kernel void mma_bf16(constant ProbeP &p [[buffer(0)]], device float *out [[buffer(1)]], uint gid [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s[8 * 64];
    mma_probe<bfloat>(p, out, gid, lane, s + 64 * (gid / 32 % 8));
}

// The layout of a simdgroup 8×8 matrix in its lanes: load M[r][c] = 8r + c, then each lane writes
// its two thread_elements; the host checks them against the layout the kernels assume.
kernel void mma_layout(device float *out [[buffer(1)]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float m[64];
    for (uint i = lane; i < 64; i += 32) m[i] = float(i);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 x;
    simdgroup_load(x, m, 8);
    out[2 * lane] = x.thread_elements()[0];
    out[2 * lane + 1] = x.thread_elements()[1];
}

// The prefill GEMM's inner loop alone: 16 accumulators (4 × 4 tiles of 8 × 8) fed by 4 + 4
// fragments loaded from threadgroup memory per step of 8 along k; no device loads, no barriers in
// the loop. TR: load the B fragments transposed. ACC: accumulators per simdgroup (16 or 4).
template <bool TR, uint FM, uint FN>
static inline void mma_tg_probe(constant ProbeP &p, device float *out, uint gid, uint lane, uint sgi, threadgroup float *xs,
                                threadgroup float *ws) {
    for (uint i = lane; i < 64 * 36; i += 32) { xs[i] = float(i % 7) * 0.01f; ws[i] = float(i % 5) * 0.01f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sm = (sgi >> 1) * 32, sn = (sgi & 1) * 32;
    simdgroup_float8x8 acc[FM][FN];
    for (uint i = 0; i < FM; ++i)
        for (uint j = 0; j < FN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint it = 0; it < p.iters; ++it) {
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 a[FM], b[FN];
            for (uint i = 0; i < FM; ++i) simdgroup_load(a[i], xs + (sm + 8 * i) * 36 + kk, 36);
            for (uint j = 0; j < FN; ++j) simdgroup_load(b[j], ws + (sn + 8 * j) * 36 + kk, 36, ulong2(0, 0), TR);
            for (uint i = 0; i < FM; ++i)
                for (uint j = 0; j < FN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }
    float t = 0.0f;
    for (uint i = 0; i < FM; ++i)
        for (uint j = 0; j < FN; ++j) t += acc[i][j].thread_elements()[0];
    out[gid] = t;
}

[[kernel, max_total_threads_per_threadgroup(256)]] void mma_tg_16a(constant ProbeP &p [[buffer(0)]], device float *out [[buffer(1)]], uint gid [[thread_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[64 * 36], ws[64 * 36];
    mma_tg_probe<true, 4, 4>(p, out, gid, lane, sgi % 4, xs, ws);
}

kernel void mma_tg_16(constant ProbeP &p [[buffer(0)]], device float *out [[buffer(1)]], uint gid [[thread_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[64 * 36], ws[64 * 36];
    mma_tg_probe<true, 4, 4>(p, out, gid, lane, sgi % 4, xs, ws);
}

kernel void mma_tg_16n(constant ProbeP &p [[buffer(0)]], device float *out [[buffer(1)]], uint gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[64 * 36], ws[64 * 36];
    mma_tg_probe<false, 4, 4>(p, out, gid, lane, sgi % 4, xs, ws);
}

kernel void mma_tg_4(constant ProbeP &p [[buffer(0)]], device float *out [[buffer(1)]], uint gid [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[64 * 36], ws[64 * 36];
    mma_tg_probe<false, 2, 2>(p, out, gid, lane, sgi % 4, xs, ws);
}

// As mma_tg_probe, the accumulators and fragments held as each lane's two elements (float2) and
// put into simdgroup matrices only for the multiply.
static inline float2 fget(thread simdgroup_float8x8 &m) { return *(thread float2 *)&m.thread_elements(); }
static inline void fset(thread simdgroup_float8x8 &m, float2 v) { *(thread float2 *)&m.thread_elements() = v; }
template <uint FM, uint FN>
static inline void mma_tg_probe2(constant ProbeP &p, device float *out, uint gid, uint lane, uint sgi, threadgroup float *xs,
                                 threadgroup float *ws) {
    for (uint i = lane; i < 64 * 36; i += 32) { xs[i] = float(i % 7) * 0.01f; ws[i] = float(i % 5) * 0.01f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sm = (sgi >> 1) * 32, sn = (sgi & 1) * 32;
    float2 acc[FM * FN];
    for (uint i = 0; i < FM * FN; ++i) acc[i] = float2(0.0f);
    for (uint it = 0; it < p.iters; ++it) {
        for (uint kk = 0; kk < 32; kk += 8) {
            float2 a[FM], b[FN];
            for (uint i = 0; i < FM; ++i) {
                simdgroup_float8x8 m;
                simdgroup_load(m, xs + (sm + 8 * i) * 36 + kk, 36);
                a[i] = fget(m);
            }
            for (uint j = 0; j < FN; ++j) {
                simdgroup_float8x8 m;
                simdgroup_load(m, ws + (sn + 8 * j) * 36 + kk, 36, ulong2(0, 0), true);
                b[j] = fget(m);
            }
            for (uint i = 0; i < FM; ++i)
                for (uint j = 0; j < FN; ++j) {
                    simdgroup_float8x8 ma, mb, mc;
                    fset(ma, a[i]);
                    fset(mb, b[j]);
                    fset(mc, acc[i * FN + j]);
                    simdgroup_multiply_accumulate(mc, ma, mb, mc);
                    acc[i * FN + j] = fget(mc);
                }
        }
    }
    float t = 0.0f;
    for (uint i = 0; i < FM * FN; ++i) t += acc[i].x;
    out[gid] = t;
}

kernel void mma_tg2_16(constant ProbeP &p [[buffer(0)]], device float *out [[buffer(1)]], uint gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[64 * 36], ws[64 * 36];
    mma_tg_probe2<4, 4>(p, out, gid, lane, sgi % 4, xs, ws);
}

kernel void mma_tg_8(constant ProbeP &p [[buffer(0)]], device float *out [[buffer(1)]], uint gid [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[64 * 36], ws[64 * 36];
    mma_tg_probe<true, 2, 4>(p, out, gid, lane, sgi % 4, xs, ws);
}

kernel void mma_tg_9(constant ProbeP &p [[buffer(0)]], device float *out [[buffer(1)]], uint gid [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[64 * 36], ws[64 * 36];
    mma_tg_probe<true, 3, 3>(p, out, gid, lane, sgi % 4, xs, ws);
}
