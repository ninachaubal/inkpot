// ---------------------------------------------------------------------------------------------
// MSL 4.1 FP8 operand probes: compiled at load at MSL 4.1 (MTLLanguageVersion 4.1), apart from
// tensor.metal so that a compiler without the macOS 27 types fails only this. Written from Apple's MSL 4.1
// specification (§2.22: tensor_blockwise, the shader-allocated multiplane constructor) and
// MPPTensorOpsMatMul2d.h (half × metal_fp8_e4m3_format → float; a scale plane of metal_fp8_ue8m0_format per 32
// along K, on a transposed right operand).
//   macros41: what the load-time compile defines: __METAL_VERSION__, __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__,
//     whether the MPP header's 27.0 deployment-target test holds, and the FP8 format and multiplane macros.
//   fp8_*: C (M × N, f32) = X (M × K, half) · Wᵀ (W N × K E4M3, a UE8M0 scale per 32 of K), the experts'
//     threadgroup shape (32 rows × 128 matrix rows, simdgroup s on matrix rows 32s..), operands from device memory.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct TmmP { uint M, N, K; };

kernel void macros41(device int *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i != 0) return;
    out[0] = __METAL_VERSION__;
#ifdef __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__
    out[1] = __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__;
#else
    out[1] = -1;
#endif
#ifdef __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0
    out[2] = 1;
    out[3] = (__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0) ? 1 : 0;
#else
    out[2] = 0;
    out[3] = -1;
#endif
#ifdef __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2
    out[4] = (__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2) ? 1 : 0;
#else
    out[4] = -1;
#endif
#ifdef __HAVE_METAL_FP8_E4M3_FORMAT_TYPE__
    out[5] = 1;
#else
    out[5] = 0;
#endif
#ifdef __HAVE_TENSOR_MULTIPLANE__
    out[6] = 1;
#else
    out[6] = 0;
#endif
#ifdef __HAVE_TENSOR__
    out[7] = 1;
#else
    out[7] = 0;
#endif
#ifdef __HAVE_BFLOAT__
    out[8] = 1;
#else
    out[8] = 0;
#endif
}

#if defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__) && defined(__HAVE_TENSOR_MULTIPLANE__) && defined(__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0)
#if __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0
#define T2_FP8 1
template <bool SCALED, bool RELAX, int BK>
static inline void tmm_fp8(constant TmmP &p, device const half *A, device const uchar *B, device const uchar *S, device float *C, uint2 tg, uint sg) {
    using ext = dextents<int32_t, 2>;
    using st = array<int32_t, 2>;
    const int m_off = int(tg.x) * 32, n_off = int(tg.y) * 128 + int(sg) * 32;
    if (m_off >= int(p.M)) return;
    const int K = int(p.K);
    tensor<device half, ext, tensor_inline> tA((device half *)A + ulong(m_off) * p.K, ext(K, 32), st{1, K});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, BK, false, true, RELAX,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using a_t = decltype(tA.template slice<BK, 32>(0, 0));
    if (SCALED) {
        using bw = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
        bw plane((device uchar *)(S + ulong(n_off) * (p.K / 32)));
        tensor<device metal_fp8_e4m3_format, ext, tensor_inline, bw> tB((device uchar *)(B + ulong(n_off) * p.K), ext(K, 32), st{1, K}, plane);
        using b_t = decltype(tB.template slice<BK, 32>(0, 0));
        auto acc = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
#pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        for (int k = 0; k < K; k += BK) {
            auto a = tA.template slice<BK, 32>(k, 0);
            auto b = tB.template slice<BK, 32>(k, 0);
            op.run(a, b, acc);
        }
        tensor<device float, ext, tensor_inline> tC(C + ulong(m_off) * p.N + n_off, ext(32, 32), st{1, int(p.N)});
        acc.store(tC);
    } else {
        tensor<device metal_fp8_e4m3_format, ext, tensor_inline> tB((device uchar *)(B + ulong(n_off) * p.K), ext(K, 32), st{1, K});
        using b_t = decltype(tB.template slice<BK, 32>(0, 0));
        auto acc = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
#pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        for (int k = 0; k < K; k += BK) {
            auto a = tA.template slice<BK, 32>(k, 0);
            auto b = tB.template slice<BK, 32>(k, 0);
            op.run(a, b, acc);
        }
        tensor<device float, ext, tensor_inline> tC(C + ulong(m_off) * p.N + n_off, ext(32, 32), st{1, int(p.N)});
        acc.store(tC);
    }
}
#define TMM8(name, SCALED, RELAX, BK)                                                                        \
[[kernel, max_total_threads_per_threadgroup(128)]] void name(                                                \
    constant TmmP &p [[buffer(0)]], device const half *A [[buffer(1)]], device const uchar *B [[buffer(2)]], \
    device float *C [[buffer(3)]], device const uchar *S [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]]) {                                                            \
    tmm_fp8<SCALED, RELAX, BK>(p, A, B, S, C, tg, sg);                                                       \
}
TMM8(fp8_h_e4m3s_x_k64, true, false, 64)
TMM8(fp8_h_e4m3s_r_k64, true, true, 64)
TMM8(fp8_h_e4m3s_x_k32, true, false, 32)
TMM8(fp8_h_e4m3_x_k64, false, false, 64)
#endif
#endif
