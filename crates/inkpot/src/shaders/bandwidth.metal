// inkpot M0 bandwidth probe: streaming-read kernels shaped like decode.
// The host prepends `#define ROWS_PER_SG <r>` (rows, or row pairs for u8, owned by one simdgroup).
// Written for inkpot from the problem's shapes; nothing here is adapted from another engine.

#include <metal_stdlib>
using namespace metal;

#ifndef ROWS_PER_SG
#define ROWS_PER_SG 4
#endif

// The model's hidden size: every row of A is 2,304 columns.
constant constexpr uint K = 2304;

// ---------------------------------------------------------------------------------------------
// y = A·x, A = rows × K BF16 row-major, x f32, y f32.
// A row is 4,608 bytes = 288 uint4. Lane l of a simdgroup reads uint4 number (32·s + l) of the
// row at step s, so one step of the 32 lanes covers 512 contiguous bytes and a row takes 9 steps.
// A simdgroup owns ROWS_PER_SG consecutive rows and walks them together, so each lane has
// ROWS_PER_SG × 9 independent 16-byte loads to keep in flight; x (9 KB) is reused across rows
// from cache. The row sums are reduced across lanes with simd_sum.
constant constexpr uint BF16_U4_PER_ROW = K / 8;              // 288
constant constexpr uint BF16_STEPS = BF16_U4_PER_ROW / 32;    // 9
static_assert(BF16_U4_PER_ROW % 32 == 0, "a BF16 row must split evenly over 32 lanes");

// A BF16 is the top half of an f32: widen two per uint with one shift and one mask.
static inline float4 bf16x4(uint2 w) {
    return float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xffff0000u),
                  as_type<float>(w.y << 16), as_type<float>(w.y & 0xffff0000u));
}

kernel void gemv_bf16(device const uint4 *A [[buffer(0)]],
                      device const float4 *x [[buffer(1)]],
                      device float *y [[buffer(2)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint sgi [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const ulong row0 = ulong(tg * nsg + sgi) * ROWS_PER_SG;
    device const uint4 *a = A + row0 * BF16_U4_PER_ROW + lane;
    float acc[ROWS_PER_SG];
    for (uint r = 0; r < ROWS_PER_SG; ++r) acc[r] = 0.0f;
#pragma unroll
    for (uint s = 0; s < BF16_STEPS; ++s) {
        const uint c = s * 32 + lane;
        const float4 x0 = x[2 * c], x1 = x[2 * c + 1];
#pragma unroll
        for (uint r = 0; r < ROWS_PER_SG; ++r) {
            const uint4 w = a[r * BF16_U4_PER_ROW + s * 32];
            acc[r] += dot(bf16x4(w.xy), x0) + dot(bf16x4(w.zw), x1);
        }
    }
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0) y[row0 + r] = v;
    }
}

// ---------------------------------------------------------------------------------------------
// The same product over a u8 matrix (rows × K bytes) with a trivial per-byte decode, w = b − 128.
// A u8 row is 2,304 bytes = 144 uint4, which does not split over 32 lanes, so a simdgroup walks
// rows in PAIRS: a pair is 4,608 contiguous bytes, the same 288-uint4 / 9-step pattern as BF16,
// with lanes in the second half of the pair adding into the second row's sum. Same bytes, same
// access pattern; only the decode differs.
constant constexpr uint U8_U4_PER_ROW = K / 16;               // 144
constant constexpr uint U8_U4_PER_PAIR = 2 * U8_U4_PER_ROW;   // 288
constant constexpr uint U8_STEPS = U8_U4_PER_PAIR / 32;       // 9

static inline float4 u8x4(uint w) {
    return float4(as_type<uchar4>(w)) - 128.0f;
}

kernel void gemv_u8(device const uint4 *A [[buffer(0)]],
                    device const float4 *x [[buffer(1)]],
                    device float *y [[buffer(2)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint sgi [[simdgroup_index_in_threadgroup]],
                    uint nsg [[simdgroups_per_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const ulong pair0 = ulong(tg * nsg + sgi) * ROWS_PER_SG;
    device const uint4 *a = A + pair0 * U8_U4_PER_PAIR + lane;
    float acc0[ROWS_PER_SG], acc1[ROWS_PER_SG];
    for (uint r = 0; r < ROWS_PER_SG; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
#pragma unroll
    for (uint s = 0; s < U8_STEPS; ++s) {
        const uint c = s * 32 + lane;
        const bool second = c >= U8_U4_PER_ROW;
        const uint col = second ? c - U8_U4_PER_ROW : c;       // uint4 index within its row
        const float4 x0 = x[4 * col], x1 = x[4 * col + 1], x2 = x[4 * col + 2], x3 = x[4 * col + 3];
#pragma unroll
        for (uint r = 0; r < ROWS_PER_SG; ++r) {
            const uint4 w = a[r * U8_U4_PER_PAIR + s * 32];
            const float d = dot(u8x4(w.x), x0) + dot(u8x4(w.y), x1) + dot(u8x4(w.z), x2) + dot(u8x4(w.w), x3);
            acc0[r] += second ? 0.0f : d;
            acc1[r] += second ? d : 0.0f;
        }
    }
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const float v0 = simd_sum(acc0[r]), v1 = simd_sum(acc1[r]);
        if (lane == 0) { y[2 * (pair0 + r)] = v0; y[2 * (pair0 + r) + 1] = v1; }
    }
}

// ---------------------------------------------------------------------------------------------
// The plain wall: every thread XORs a grid-strided run of uint4s, four loads in flight per step.
kernel void stream_read(device const uint4 *A [[buffer(0)]],
                        device uint4 *out [[buffer(1)]],
                        constant uint &n [[buffer(2)]],
                        uint gid [[thread_position_in_grid]],
                        uint grid [[threads_per_grid]]) {
    uint4 acc = 0;
    uint i = gid;
    for (; i + 3 * grid < n; i += 4 * grid) {
        acc ^= A[i] ^ A[i + grid] ^ A[i + 2 * grid] ^ A[i + 3 * grid];
    }
    for (; i < n; i += grid) acc ^= A[i];
    out[gid] = acc;
}
