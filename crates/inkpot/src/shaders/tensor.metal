// ---------------------------------------------------------------------------------------------
// inkpot G1: probes of the Metal 4 tensor ops (MetalPerformancePrimitives `matmul2d`, the GPU's
// matrix units) for `inkpot flops --tensor M,N,K`. Its own library, compiled apart from the
// inference kernels, so a compiler without the tensor headers fails only this probe.
//
// Written from Apple's MPPTensorOpsMatMul2d.h (its API comments and examples, in the Mac's
// /System/Library/Frameworks/MetalPerformancePrimitives.framework). How MLX (MIT, ml-explore/mlx
// v0.32.4, mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_thin_nax.h) builds
// tensor_inline views over device pointers and chains K slices into one cooperative accumulator was
// read as an example of that API; no MLX kernel is reproduced here.
//
// C (M × N, f32, row-major) = A (M × K, TA) · Bᵀ (B is N × K, TB: a weight matrix as the file
// stores it). Tensor extents are innermost first: a row-major R × C matrix is extents (C, R),
// strides {1, C}. A simdgroup computes a TSM × TSN block of C; a threadgroup of SM × SN
// simdgroups; K in slices of BK into one f32 cooperative accumulator. Sizes must be multiples of
// the tile (a probe, not a kernel for the model).

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct TmmP { uint M, N, K; };

template <typename TA, typename TB, bool RELAX, int TSM, int TSN, int BK, int SM, int SN>
static inline void tmm(constant TmmP &p, device const TA *A, device const TB *B, device float *C, uint2 tg, uint sg) {
    using ext = dextents<int32_t, 2>;
    using st = array<int32_t, 2>;
    const int m_off = (int(tg.x) * SM + int(sg) % SM) * TSM;
    const int n_off = (int(tg.y) * SN + int(sg) / SM) * TSN;
    if (m_off >= int(p.M) || n_off >= int(p.N)) return;
    const int K = int(p.K);
    tensor<device TA, ext, tensor_inline> tA((device TA *)A + ulong(m_off) * p.K, ext(K, TSM), st{1, K});
    tensor<device TB, ext, tensor_inline> tB((device TB *)B + ulong(n_off) * p.K, ext(K, TSN), st{1, K});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(TSM, TSN, BK, false, true, RELAX,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using a_t = decltype(tA.template slice<BK, TSM>(0, 0));
    using b_t = decltype(tB.template slice<BK, TSN>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (int k = 0; k < K; k += BK) {
        auto a = tA.template slice<BK, TSM>(k, 0);
        auto b = tB.template slice<BK, TSN>(k, 0);
        op.run(a, b, acc);
    }
    tensor<device float, ext, tensor_inline> tC(C + ulong(m_off) * p.N + n_off, ext(TSN, TSM), st{1, int(p.N)});
    acc.store(tC);
}

#define TMM(name, TA, TB, RELAX, TSM, TSN, BK, SM, SN)                                                       \
[[kernel, max_total_threads_per_threadgroup(32 * SM * SN)]] void name(                                        \
    constant TmmP &p [[buffer(0)]], device const TA *A [[buffer(1)]], device const TB *B [[buffer(2)]],      \
    device float *C [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],                                \
    uint sg [[simdgroup_index_in_threadgroup]]) {                                                            \
    tmm<TA, TB, RELAX, TSM, TSN, BK, SM, SN>(p, A, B, C, tg, sg);                                            \
}
// name: operand types, exact (x) or relaxed (r) precision, simdgroup block, BK.
TMM(tmm_h_h_x_32x32k32, half, half, false, 32, 32, 32, 2, 2)
TMM(tmm_b_b_x_32x32k32, bfloat, bfloat, false, 32, 32, 32, 2, 2)
TMM(tmm_b_b_x_32x32k64, bfloat, bfloat, false, 32, 32, 64, 2, 2)
TMM(tmm_b_b_x_16x32k16, bfloat, bfloat, false, 16, 32, 16, 2, 2)
TMM(tmm_b_b_r_32x32k32, bfloat, bfloat, true, 32, 32, 32, 2, 2)
TMM(tmm_f_f_x_32x32k32, float, float, false, 32, 32, 32, 2, 2)
TMM(tmm_f_f_r_32x32k32, float, float, true, 32, 32, 32, 2, 2)
TMM(tmm_f_b_x_32x32k32, float, bfloat, false, 32, 32, 32, 2, 2)
TMM(tmm_f_b_r_32x32k32, float, bfloat, true, 32, 32, 32, 2, 2)
TMM(tmm_f_b_x_32x32k64, float, bfloat, false, 32, 32, 64, 2, 2)
TMM(tmm_f_b_x_32x32k128, float, bfloat, false, 32, 32, 128, 2, 2)
TMM(tmm_f_b_x_64x32k64, float, bfloat, false, 64, 32, 64, 2, 2)
TMM(tmm_f_b_x_32x64k64, float, bfloat, false, 32, 64, 64, 2, 2)
TMM(tmm_f_f_x_32x32k64, float, float, false, 32, 32, 64, 2, 2)
TMM(tmm_b_b_x_32x32k128, bfloat, bfloat, false, 32, 32, 128, 2, 2)
TMM(tmm_b_b_x_64x32k64, bfloat, bfloat, false, 64, 32, 64, 2, 2)

// ---------------------------------------------------------------------------------------------
// T2 (item 2): more of the same family, and other tiles. Names: operand types (h half, b bfloat, f float),
// x exact / r relaxed, the simdgroup block and BK; a suffix _44 for 4 × 4 simdgroups (MLX's dense tile on
// a base chip, 128 × 128 a threadgroup, matmul.cpp:207-208 of MLX v0.32.4, read for its shape only).
TMM(tmm_b_b_r_32x32k64, bfloat, bfloat, true, 32, 32, 64, 2, 2)
TMM(tmm_b_b_r_32x32k128, bfloat, bfloat, true, 32, 32, 128, 2, 2)
TMM(tmm_b_b_r_32x32k32_44, bfloat, bfloat, true, 32, 32, 32, 4, 4)
TMM(tmm_b_b_x_32x32k32_44, bfloat, bfloat, false, 32, 32, 32, 4, 4)
TMM(tmm_b_b_r_32x32k64_44, bfloat, bfloat, true, 32, 32, 64, 4, 4)
TMM(tmm_h_h_r_32x32k32, half, half, true, 32, 32, 32, 2, 2)
TMM(tmm_h_h_x_32x32k64, half, half, false, 32, 32, 64, 2, 2)
TMM(tmm_h_h_r_32x32k64, half, half, true, 32, 32, 64, 2, 2)
TMM(tmm_h_b_x_32x32k32, half, bfloat, false, 32, 32, 32, 2, 2)
TMM(tmm_h_b_r_32x32k32, half, bfloat, true, 32, 32, 32, 2, 2)
TMM(tmm_h_b_x_32x32k64, half, bfloat, false, 32, 32, 64, 2, 2)
TMM(tmm_h_b_r_32x32k64, half, bfloat, true, 32, 32, 64, 2, 2)
TMM(tmm_f_b_r_32x32k64, float, bfloat, true, 32, 32, 64, 2, 2)

// Apple's guide tile (MPP Programming Guide v1, pp. 6-9): 2 × 2 simdgroups of 32 × 32, operands straight from
// device memory, BK 128, static extents (each K step's views have compile-time shapes: no bounds checks), and,
// with MORTON, the threadgroups walked in Morton order within 8 × 8 blocks of tiles (blocks in row order along
// N; the grid is 1-D, M / 64 must be 8). Rows past M return (the rows-in-place check runs M − 32 rows).
template <typename TA, typename TB, bool RELAX, int BK, int MORTON>
static inline void tmm_guide(constant TmmP &p, device const TA *A, device const TB *B, device float *C, uint2 tg, uint sg) {
    using st = array<int32_t, 2>;
    int tm, tn;
    if (MORTON == 2) {
        tm = int(tg.x & 7u);
        tn = int(tg.x >> 3);
    } else if (MORTON == 1) {
        const uint t = tg.x, b = t >> 6, z = t & 63u;
        const uint x = (z & 1u) | ((z >> 1) & 2u) | ((z >> 2) & 4u);
        const uint y = ((z >> 1) & 1u) | ((z >> 2) & 2u) | ((z >> 3) & 4u);
        tm = int(x);
        tn = int(b * 8u + y);
    } else {
        tm = int(tg.x);
        tn = int(tg.y);
    }
    const int m_off = (tm * 2 + int(sg) % 2) * 32;
    const int n_off = (tn * 2 + int(sg) / 2) * 32;
    if (m_off >= int(p.M) || n_off >= int(p.N)) return;
    const int K = int(p.K);
    device const TA *a0 = A + ulong(m_off) * p.K;
    device const TB *b0 = B + ulong(n_off) * p.K;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, BK, false, true, RELAX,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using ea = extents<int32_t, BK, 32>;
    using ta_t = tensor<device TA, ea, tensor_inline>;
    using tb_t = tensor<device TB, ea, tensor_inline>;
    auto acc = op.template get_destination_cooperative_tensor<ta_t, tb_t, float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (int k = 0; k < K; k += BK) {
        ta_t a((device TA *)a0 + k, ea(), st{1, K});
        tb_t b((device TB *)b0 + k, ea(), st{1, K});
        op.run(a, b, acc);
    }
    tensor<device float, extents<int32_t, 32, 32>, tensor_inline> tC(C + ulong(m_off) * p.N + n_off, extents<int32_t, 32, 32>(), st{1, int(p.N)});
    acc.store(tC);
}
#define TMMG(name, TA, TB, RELAX, BK, MORTON)                                                                \
[[kernel, max_total_threads_per_threadgroup(128)]] void name(                                                \
    constant TmmP &p [[buffer(0)]], device const TA *A [[buffer(1)]], device const TB *B [[buffer(2)]],      \
    device float *C [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],                                \
    uint sg [[simdgroup_index_in_threadgroup]]) {                                                            \
    tmm_guide<TA, TB, RELAX, BK, MORTON>(p, A, B, C, tg, sg);                                                \
}
TMMG(guide_b_b_x_k128_static, bfloat, bfloat, false, 128, 0)
TMMG(guide_b_b_x_k128_morton, bfloat, bfloat, false, 128, 1)
TMMG(guide_b_b_r_k128_morton, bfloat, bfloat, true, 128, 1)
TMMG(guide_b_b_x_k64_static, bfloat, bfloat, false, 64, 0)
TMMG(guide_b_b_x_k64_morton, bfloat, bfloat, false, 64, 1)
TMMG(guide_b_b_r_k64_morton, bfloat, bfloat, true, 64, 1)
// T2 controls: the same tile walked as a 1-D grid in row order (M fastest, 8 tiles a column of N), so the Morton
// walk's effect is told from a 1-D grid's; and mode 2's dense operands (f32 X × BF16 W, relaxed) on both walks.
TMMG(guide_b_b_x_k64_linear, bfloat, bfloat, false, 64, 2)
TMMG(guide_b_b_x_k32_morton, bfloat, bfloat, false, 32, 1)
TMMG(guide_f_b_r_k32_static, float, bfloat, true, 32, 0)
TMMG(guide_f_b_r_k32_morton, float, bfloat, true, 32, 1)
TMMG(guide_f_b_r_k32_linear, float, bfloat, true, 32, 2)
TMMG(guide_f_b_r_k64_morton, float, bfloat, true, 64, 1)
TMMG(guide_h_b_x_k64_linear, half, bfloat, false, 64, 2)
TMMG(guide_h_h_x_k64_linear, half, half, false, 64, 2)
TMMG(guide_b_b_x_k32_linear, bfloat, bfloat, false, 32, 2)

// The guide's tile as one op of the threadgroup's 4 simdgroups (execution_simdgroups<4>, the header's own
// example scope): a 64 × 64 block, K in steps of BK, device operands with dynamic extents (rows past M clipped).
template <typename TA, typename TB, bool RELAX, int BK>
static inline void tmm_sg4(constant TmmP &p, device const TA *A, device const TB *B, device float *C, uint2 tg) {
    using ext = dextents<int32_t, 2>;
    using st = array<int32_t, 2>;
    const int m_off = int(tg.x) * 64, n_off = int(tg.y) * 64;
    const int K = int(p.K), rows = min(64, int(p.M) - m_off);
    tensor<device TA, ext, tensor_inline> tA((device TA *)A + ulong(m_off) * p.K, ext(K, rows), st{1, K});
    tensor<device TB, ext, tensor_inline> tB((device TB *)B + ulong(n_off) * p.K, ext(K, 64), st{1, K});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, BK, false, true, RELAX,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    using a_t = decltype(tA.template slice<BK, 64>(0, 0));
    using b_t = decltype(tB.template slice<BK, 64>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    if (rows == 64) {
        for (int k = 0; k < K; k += BK) {
            auto a = tA.template slice<BK, 64>(k, 0);
            auto b = tB.template slice<BK, 64>(k, 0);
            op.run(a, b, acc);
        }
    } else {
        for (int k = 0; k < K; k += BK) {
            tensor<device TA, ext, tensor_inline> vA((device TA *)A + ulong(m_off) * p.K + k, ext(BK, rows), st{1, K});
            tensor<device TB, ext, tensor_inline> vB((device TB *)B + ulong(n_off) * p.K + k, ext(BK, 64), st{1, K});
            op.run(vA, vB, acc);
        }
    }
    tensor<device float, ext, tensor_inline> tC(C + ulong(m_off) * p.N + n_off, ext(64, rows), st{1, int(p.N)});
    acc.store(tC);
}
#define TMM4(name, TA, TB, RELAX, BK)                                                                        \
[[kernel, max_total_threads_per_threadgroup(128)]] void name(                                                \
    constant TmmP &p [[buffer(0)]], device const TA *A [[buffer(1)]], device const TB *B [[buffer(2)]],      \
    device float *C [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {                              \
    tmm_sg4<TA, TB, RELAX, BK>(p, A, B, C, tg);                                                              \
}
TMM4(sg4_b_b_x_k32, bfloat, bfloat, false, 32)
TMM4(sg4_b_b_x_k64, bfloat, bfloat, false, 64)
TMM4(sg4_b_b_x_k128, bfloat, bfloat, false, 128)
TMM4(sg4_b_b_r_k64, bfloat, bfloat, true, 64)

// The experts' tile shape (pf_tensor.metal experts_tmm: 32 rows × 128 matrix rows a threadgroup, simdgroup s
// on matrix rows 32s..32s + 31 against all 32 rows) with BOTH operands from threadgroup memory, staged a K step
// of GK at a time (the next step's values in registers meanwhile, two barriers a step), in TS (bfloat, half
// or float). Here the staging copies W from device memory where the model's tile decodes it, so this is the
// tile's product and staging, not its decode. Rows past M are zeros and not stored.
template <typename TS, bool RELAX, uint GK>
static inline void tmm_etile(constant TmmP &p, device const TS *A, device const TS *B, device float *C, uint2 tg, uint tid, uint sg,
                             threadgroup TS *xs, threadgroup TS *ws) {
    using ext = dextents<int32_t, 2>;
    using st = array<int32_t, 2>;
    constexpr uint EM = 32, EN = 128, GKP = GK + 8;
    constexpr uint VE = 16 / sizeof(TS);                       // elements of a 16-byte vector
    constexpr uint XV = EM * GK / VE / 128, WV = EN * GK / VE / 128;
    typedef uint4 vec;
    const uint m0 = tg.x * EM, n0 = tg.y * EN;
    vec xr[XV > 0 ? XV : 1], wr[WV];
    auto xload = [&](uint k0) {
#pragma unroll
        for (uint u = 0; u < XV; ++u) {
            const uint i = tid + 128 * u, r = i / (GK / VE), c = (i % (GK / VE)) * VE;
            xr[u] = m0 + r < p.M ? *(device const vec *)(A + ulong(m0 + r) * p.K + k0 + c) : vec(0u);
        }
#pragma unroll
        for (uint u = 0; u < WV; ++u) {
            const uint i = tid + 128 * u, r = i / (GK / VE), c = (i % (GK / VE)) * VE;
            wr[u] = *(device const vec *)(B + ulong(n0 + r) * p.K + k0 + c);
        }
    };
    xload(0);
    tensor<threadgroup TS, ext, tensor_inline> tX(xs, ext(GK, EM), st{1, int(GKP)});
    tensor<threadgroup TS, ext, tensor_inline> tW(ws + sg * 32 * GKP, ext(GK, 32), st{1, int(GKP)});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(EM, 32, GK, false, true, RELAX,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint k0 = 0; k0 < p.K; k0 += GK) {
#pragma unroll
        for (uint u = 0; u < XV; ++u) {
            const uint i = tid + 128 * u, r = i / (GK / VE), c = (i % (GK / VE)) * VE;
            *(threadgroup vec *)(xs + r * GKP + c) = xr[u];
        }
#pragma unroll
        for (uint u = 0; u < WV; ++u) {
            const uint i = tid + 128 * u, r = i / (GK / VE), c = (i % (GK / VE)) * VE;
            *(threadgroup vec *)(ws + r * GKP + c) = wr[u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + GK < p.K) xload(k0 + GK);
        op.run(tX, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int rows = min(int(EM), int(p.M) - int(m0));
    tensor<device float, ext, tensor_inline> tC(C + ulong(m0) * p.N + n0 + sg * 32, ext(32, rows), st{1, int(p.N)});
    acc.store(tC);
}
#define TMME(name, TS, RELAX, GK)                                                                            \
[[kernel, max_total_threads_per_threadgroup(128)]] void name(                                                \
    constant TmmP &p [[buffer(0)]], device const TS *A [[buffer(1)]], device const TS *B [[buffer(2)]],      \
    device float *C [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],                                \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                  \
    threadgroup TS xs[32 * (GK + 8)];                                                                        \
    threadgroup TS ws[128 * (GK + 8)];                                                                       \
    tmm_etile<TS, RELAX, GK>(p, A, B, C, tg, tid, sg, xs, ws);                                               \
}
TMME(etile_f_f_r_gk32, float, true, 32)
TMME(etile_b_b_x_gk32, bfloat, false, 32)
TMME(etile_b_b_r_gk32, bfloat, true, 32)
TMME(etile_b_b_x_gk64, bfloat, false, 64)
TMME(etile_b_b_r_gk64, bfloat, true, 64)
TMME(etile_h_h_x_gk64, half, false, 64)

// MLX's sorted-MoE tile (fp_gather_qmm_rhs_nax, fp_quantized_nax.h:832-1051 of v0.32.4, read for its shape
// only): 2 × 2 simdgroups, BM × 64 × BK 64, W staged in threadgroup bfloat (copied here, dequantized there),
// X straight from device memory; each simdgroup BM/2 × 32 (BM 64: 32 × 32; BM 32: 16 × 32).
template <uint BM>
static inline void tmm_moe(constant TmmP &p, device const bfloat *A, device const bfloat *B, device float *C, uint2 tg, uint tid, uint sg,
                           threadgroup bfloat *ws) {
    using ext = dextents<int32_t, 2>;
    using st = array<int32_t, 2>;
    constexpr uint BN = 64, BK = 64, BKP = BK + 8, SM = BM / 2, WV = BN * BK / 8 / 128;
    const uint m0 = tg.x * BM, n0 = tg.y * BN;
    const int sm = int(sg % 2) * int(SM), sn = int(sg / 2) * 32;
    const int K = int(p.K), rows = max(0, min(int(SM), int(p.M) - int(m0) - sm));
    uint4 wr[WV];
    auto wload = [&](uint k0) {
#pragma unroll
        for (uint u = 0; u < WV; ++u) {
            const uint i = tid + 128 * u, r = i / (BK / 8), c = (i % (BK / 8)) * 8;
            wr[u] = *(device const uint4 *)(B + ulong(n0 + r) * p.K + k0 + c);
        }
    };
    wload(0);
    tensor<device bfloat, ext, tensor_inline> tA((device bfloat *)A + ulong(m0 + uint(sm)) * p.K, ext(K, max(rows, 1)), st{1, K});
    tensor<threadgroup bfloat, ext, tensor_inline> tW(ws + sn * BKP, ext(BK, 32), st{1, int(BKP)});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(SM, 32, BK, false, true, true,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using a_t = decltype(tA.template slice<BK, SM>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<a_t, decltype(tW), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint k0 = 0; k0 < p.K; k0 += BK) {
#pragma unroll
        for (uint u = 0; u < WV; ++u) {
            const uint i = tid + 128 * u, r = i / (BK / 8), c = (i % (BK / 8)) * 8;
            *(threadgroup uint4 *)(ws + r * BKP + c) = wr[u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + BK < p.K) wload(k0 + BK);
        if (rows > 0) {
            auto a = tA.template slice<BK, SM>(int(k0), 0);
            op.run(a, tW, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (rows > 0) {
        tensor<device float, ext, tensor_inline> tC(C + ulong(m0 + uint(sm)) * p.N + n0 + sn, ext(32, rows), st{1, int(p.N)});
        acc.store(tC);
    }
}
#define TMMM(name, BM)                                                                                       \
[[kernel, max_total_threads_per_threadgroup(128)]] void name(                                                \
    constant TmmP &p [[buffer(0)]], device const bfloat *A [[buffer(1)]], device const bfloat *B [[buffer(2)]], \
    device float *C [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],                                \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                  \
    threadgroup bfloat ws[64 * 72];                                                                          \
    tmm_moe<BM>(p, A, B, C, tg, tid, sg, ws);                                                                \
}
TMMM(moe_b_b_r_bm64, 64)
TMMM(moe_b_b_r_bm32, 32)

// The experts' threadgroup shape (32 rows × 128 matrix rows, simdgroup s on matrix rows 32s..) with both operands
// straight from device memory: the comparison for tensor41.metal's FP8 probe at the same shape.
TMM(tmm_b_b_r_32x32k64_14, bfloat, bfloat, true, 32, 32, 64, 1, 4)
TMM(tmm_h_h_r_32x32k64_14, half, half, true, 32, 32, 64, 1, 4)
TMM(tmm_h_h_x_32x32k64_14, half, half, false, 32, 32, 64, 1, 4)

// Conversions for the probe's operands (round to nearest even, as the casts do).
kernel void cvt_half(device const float *x [[buffer(1)]], device half *y [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    y[i] = half(x[i]);
}
kernel void cvt_bfloat(device const float *x [[buffer(1)]], device bfloat *y [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    y[i] = bfloat(x[i]);
}


// T2 (item 3): the layout of matmul2d's input cooperative tensors (32 × 32 × 32, execution_simdgroup, half left,
// bfloat right, f32 destination): capacity, and per lane and element the multidimensional index and the mask.
// out: [0] right capacity, [1] left capacity, then 32 lanes × 64 × 3 ints for the right (index 0, index 1, mask),
// then the same for the left.
kernel void coop_layout(device int *out [[buffer(1)]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 32, false, false, false,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto r = op.template get_right_input_cooperative_tensor<half, bfloat, float>();
    auto l = op.template get_left_input_cooperative_tensor<half, bfloat, float>();
    if (lane == 0) {
        out[0] = int(r.get_capacity());
        out[1] = int(l.get_capacity());
    }
    for (uint16_t i = 0; i < r.get_capacity() && i < 64; ++i) {
        auto ix = r.get_multidimensional_index(i);
        device int *o = out + 2 + (lane * 64 + i) * 3;
        o[0] = int(ix[0]);
        o[1] = int(ix[1]);
        o[2] = r.is_valid_element(i) ? 1 : 0;
    }
    for (uint16_t i = 0; i < l.get_capacity() && i < 64; ++i) {
        auto ix = l.get_multidimensional_index(i);
        device int *o = out + 2 + 32 * 64 * 3 + (lane * 64 + i) * 3;
        o[0] = int(ix[0]);
        o[1] = int(ix[1]);
        o[2] = l.is_valid_element(i) ? 1 : 0;
    }
}

// C (32 × 32) = A (32 × K, half, device) · B (K × 32) with B filled element by element into the right-input
// cooperative tensor from W (32 × K BF16 bits, W[n][k] = B[k][n]) using the indices above (index 0 = n,
// index 1 = k, as coop_layout reports for this descriptor; checked by the result).
kernel void coop_check(constant TmmP &p [[buffer(0)]], device const half *A [[buffer(1)]], device const bfloat *W [[buffer(2)]],
                       device float *C [[buffer(3)]], uint lane [[thread_index_in_simdgroup]]) {
    using ext = dextents<int32_t, 2>;
    using st = array<int32_t, 2>;
    const int K = int(p.K);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 32, false, false, false,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    tensor<device half, ext, tensor_inline> tA((device half *)A, ext(K, 32), st{1, K});
    auto r = op.template get_right_input_cooperative_tensor<half, bfloat, float>();
    using a_t = decltype(tA.template slice<32, 32>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<a_t, decltype(r), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (uint16_t i = 0; i < r.get_capacity(); ++i) {
            auto ix = r.get_multidimensional_index(i);
            r[i] = r.is_valid_element(i) ? W[ulong(ix[0]) * p.K + k0 + ix[1]] : bfloat(0.0f);
        }
        auto a = tA.template slice<32, 32>(k0, 0);
        op.run(a, r, acc);
    }
    tensor<device float, ext, tensor_inline> tC(C, ext(32, 32), st{1, 32});
    acc.store(tC);
}
