// ---------------------------------------------------------------------------------------------
// P1: Runtime low-rank cartridge & live-knob side-path kernels (`y += scale * B @ (A @ x)`),
// plus unfused decode epilogues (`short_conv_resid_1`, `gate_combine_1`) used ONLY on layers
// where `wo_ud` or a loop controller `forget`/`gain` has an active non-zero low-rank term.
// Appended to SOURCE after `taps.metal`.

struct LoraAP {
    uint rows;
    uint rank;
    uint in_dim;
    uint x;
    uint ldx;
    uint tmp;
    uint tmp_stride;
};

struct LoraBP {
    uint rows;
    uint rank;
    uint out_dim;
    uint tmp;
    uint tmp_stride;
    uint y;
    uint ldy;
    float scale;
};

// tmp[m, r] = dot(W_A[r, :], x[m, :]) for BF16 W_A [rank, in_dim].
// Grid: (ceil(rank / nsg), rows), threads: TPG (256 = 8 simdgroups).
kernel void lora_a_bf16(constant LoraAP &p [[buffer(0)]], device float *A [[buffer(1)]],
                        device const ushort *W [[buffer(2)]],
                        uint2 tg2 [[threadgroup_position_in_grid]],
                        uint sgi [[simdgroup_index_in_threadgroup]],
                        uint nsg [[simdgroups_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg2.x * nsg + sgi;
    const uint m = tg2.y;
    if (r >= p.rank || m >= p.rows) return;
    device const float *x = A + p.x + ulong(m) * p.ldx;
    device const ushort *w = W + ulong(r) * p.in_dim;
    float acc = 0.0f;
    const uint n4 = p.in_dim >> 2;
    if ((p.x & 3u) == 0u && (p.ldx & 3u) == 0u && ((ulong(r) * p.in_dim) & 3u) == 0u) {
        device const float4 *x4 = (device const float4 *)x;
        device const uint2 *w4 = (device const uint2 *)w;
        for (uint c = lane; c < n4; c += 32) {
            acc += dot(bf16x4(w4[c]), x4[c]);
        }
        const uint tail = n4 << 2;
        if (tail + lane < p.in_dim) {
            acc += bf(w[tail + lane]) * x[tail + lane];
        }
    } else {
        for (uint c = lane; c < p.in_dim; c += 32) {
            acc += bf(w[c]) * x[c];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        A[p.tmp + ulong(m) * p.tmp_stride + r] = acc;
    }
}

// tmp[m, r] = dot(W_A[r, :], x[m, :]) for F32 W_A [rank, in_dim].
kernel void lora_a_f32(constant LoraAP &p [[buffer(0)]], device float *A [[buffer(1)]],
                       device const float *W [[buffer(2)]],
                       uint2 tg2 [[threadgroup_position_in_grid]],
                       uint sgi [[simdgroup_index_in_threadgroup]],
                       uint nsg [[simdgroups_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg2.x * nsg + sgi;
    const uint m = tg2.y;
    if (r >= p.rank || m >= p.rows) return;
    device const float *x = A + p.x + ulong(m) * p.ldx;
    device const float *w = W + ulong(r) * p.in_dim;
    float acc = 0.0f;
    const uint n4 = p.in_dim >> 2;
    if ((p.x & 3u) == 0u && (p.ldx & 3u) == 0u && ((ulong(r) * p.in_dim) & 3u) == 0u) {
        device const float4 *x4 = (device const float4 *)x;
        device const float4 *w4 = (device const float4 *)w;
        for (uint c = lane; c < n4; c += 32) {
            acc += dot(w4[c], x4[c]);
        }
        const uint tail = n4 << 2;
        if (tail + lane < p.in_dim) {
            acc += w[tail + lane] * x[tail + lane];
        }
    } else {
        for (uint c = lane; c < p.in_dim; c += 32) {
            acc += w[c] * x[c];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        A[p.tmp + ulong(m) * p.tmp_stride + r] = acc;
    }
}

// y[m, o] += scale * dot(W_B[o, :], tmp[m, :]) for BF16 W_B [out_dim, rank] (rank <= 512).
// Grid: (ceil(out_dim / ntg), rows), threads: TPG (256).
kernel void lora_b_add_bf16(constant LoraBP &p [[buffer(0)]], device float *A [[buffer(1)]],
                            device const ushort *W [[buffer(2)]],
                            uint2 tg2 [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 ntg2 [[threads_per_threadgroup]]) {
    threadgroup float t[512];
    const uint ntg = ntg2.x;
    const uint m = tg2.y;
    if (m >= p.rows) return;
    device const float *tm = A + p.tmp + ulong(m) * p.tmp_stride;
    for (uint j = tid; j < p.rank; j += ntg) {
        t[j] = tm[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint o = tg2.x * ntg + tid;
    if (o >= p.out_dim) return;
    device const ushort *w = W + ulong(o) * p.rank;
    float acc = 0.0f;
    for (uint j = 0; j < p.rank; ++j) {
        acc = fma(bf(w[j]), t[j], acc);
    }
    A[p.y + ulong(m) * p.ldy + o] += p.scale * acc;
}

// y[m, o] += scale * dot(W_B[o, :], tmp[m, :]) for F32 W_B [out_dim, rank] (rank <= 512).
kernel void lora_b_add_f32(constant LoraBP &p [[buffer(0)]], device float *A [[buffer(1)]],
                           device const float *W [[buffer(2)]],
                           uint2 tg2 [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint2 ntg2 [[threads_per_threadgroup]]) {
    threadgroup float t[512];
    const uint ntg = ntg2.x;
    const uint m = tg2.y;
    if (m >= p.rows) return;
    device const float *tm = A + p.tmp + ulong(m) * p.tmp_stride;
    for (uint j = tid; j < p.rank; j += ntg) {
        t[j] = tm[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint o = tg2.x * ntg + tid;
    if (o >= p.out_dim) return;
    device const float *w = W + ulong(o) * p.rank;
    float acc = 0.0f;
    for (uint j = 0; j < p.rank; ++j) {
        acc = fma(w[j], t[j], acc);
    }
    A[p.y + ulong(m) * p.ldy + o] += p.scale * acc;
}

// Unfused epilogue of `gemv_conv` / `gemv_conv_px` for 1 decode row when `wo_ud` has an active
// low-rank update: reads A[p.y + r] (after wo + low-rank delta), applies the post-attention short
// conv + optional residual add, and updates conv state parity `p.s_out`. Exact same arithmetic as
// `gemv_conv`.
kernel void short_conv_resid_1(constant GemvConvP &p [[buffer(0)]], device float *A [[buffer(1)]],
                               device const ushort *taps [[buffer(3)]],
                               device float *S [[buffer(9)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]],
                               uint ntg [[threads_per_threadgroup]]) {
    const uint r = tg * ntg + tid;
    if (r >= p.rows) return;
    const float acc = A[p.y + r];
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

// Unfused MessageGate combination for 1 decode row after low-rank updates to `f` and/or `g`.
struct Gate1P { uint d, x, m, f, g, out; };

kernel void gate_combine_1(constant Gate1P &p [[buffer(0)]], device float *A [[buffer(1)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint ntg [[threads_per_threadgroup]]) {
    const uint c = tg * ntg + tid;
    if (c >= p.d) return;
    A[p.out + c] = (1.0f - safe_tanh(A[p.f + c])) * A[p.x + c] + safe_tanh(A[p.g + c]) * A[p.m + c];
}
