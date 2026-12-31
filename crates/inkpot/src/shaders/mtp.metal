
// ---------------------------------------------------------------------------------------------
// Bundled MTP drafter (`mtp.safetensors`) kernels on Metal (`gpu/mtp.rs`).
// Compiled together with the engine's shaders and `shaders/dflash2.metal` (`d2_gemv`, `d2_glu`,
// `d2_rms`, `d2_qk`, `embed`, `embed_px`, `gemv_px_rowsp8` in scope).
// Activations are f32; checkpoint weights are BF16 read in place. The context K/V store is f32
// or half; the Markov fold is f32 or BF16.
//
// Attribution: drafter architecture follows Inkling-2-Mini's bundled MTP module (reference:
// `jundot/omlx` Apache-2.0 and `crates/inkpot/src/reference/draft.rs`).

#define MTP_NONE 0xffffffffu

// Tap mix of one drafter layer (or the Markov head) and its RMSNorm: row r of the taps
// (T[src + r*ss], slots 0..3 of `d` each), y = sum_k alpha_k * tap_k (k in slot order),
// then y * (1 / sqrt(mean(y^2) + eps)) * w, to A[dst + r*ds]. One threadgroup per row.
struct MtpMixP { uint d, src, ss, dst, ds; float eps; float a0, a1, a2, a3; };

kernel void mtp_mix(constant MtpMixP &p [[buffer(0)]], device float *A [[buffer(1)]], device const ushort *Wt [[buffer(2)]],
                    device const float *T [[buffer(3)]], TG_IDS) {
    threadgroup float sh[33];
    device const float *t = T + p.src + ulong(tg) * p.ss;
    device float *y = A + p.dst + tg * p.ds;
    float ss = 0.0f;
    for (uint c = tid; c < p.d; c += ntg) {
        float s = p.a0 * t[c];
        s += p.a1 * t[p.d + c];
        s += p.a2 * t[2u * p.d + c];
        s += p.a3 * t[3u * p.d + c];
        y[c] = s;
        ss += s * s;
    }
    const float n = 1.0f / sqrt(tg_sum(ss, sh, sgi, nsg, lane) / float(p.d) + p.eps);
    for (uint c = tid; c < p.d; c += ntg) y[c] = bf(Wt[c]) * (y[c] * n);
}

// Context keys and values of `nr` pushed rows into the store: k (A[k + r*1024], raw k_proj_ctx)
// per head through k_norm_ctx and RoPE at the row's position (cos and sin at A[cs + r*128]),
// v (A[v + r*1024]) as-is; both to slot (pos0 + r) % cap of the store (S[kc + slot*1024],
// S[vc + slot*1024]), in the store's element type. Grid (kv heads, nr), 64 threads:
// thread i takes pair (i, i + 64).
struct MtpStoreP { uint k, v, cs, kc, vc, cap, pos0; float eps; };

template <typename T>
static inline void mtp_store_t(constant MtpStoreP &p, device const float *A, device const ushort *Wt, device T *S,
                               uint2 tg2, uint tid, uint sgi, uint lane, threadgroup float *sh) {
    const uint h = tg2.x, r = tg2.y, i = tid;
    device const float *x = A + p.k + r * 1024u + h * 128u;
    const float a = x[i], b = x[i + 64u];
    const float q = simd_sum(a * a + b * b);
    if (lane == 0) sh[sgi] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float n = 1.0f / sqrt((sh[0] + sh[1]) / 128.0f + p.eps);
    const float an = bf(Wt[i]) * (a * n), bn = bf(Wt[i + 64u]) * (b * n);
    const float c = A[p.cs + r * 128u + i], sn = A[p.cs + r * 128u + 64u + i];
    const ulong slot = (p.pos0 + r) % p.cap;
    device T *ko = S + p.kc + slot * 1024u + h * 128u;
    device T *vo = S + p.vc + slot * 1024u + h * 128u;
    ko[i] = T(an * c - bn * sn);
    ko[i + 64u] = T(an * sn + bn * c);
    device const float *v = A + p.v + r * 1024u + h * 128u;
    vo[i] = T(v[i]);
    vo[i + 64u] = T(v[i + 64u]);
}

kernel void mtp_store_f32(constant MtpStoreP &p [[buffer(0)]], device const float *A [[buffer(1)]],
                          device const ushort *Wt [[buffer(2)]], device float *S [[buffer(3)]],
                          uint2 tg2 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[2];
    mtp_store_t<float>(p, A, Wt, S, tg2, tid, sgi, lane, sh);
}

kernel void mtp_store_half(constant MtpStoreP &p [[buffer(0)]], device const float *A [[buffer(1)]],
                           device const ushort *Wt [[buffer(2)]], device half *S [[buffer(3)]],
                           uint2 tg2 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[2];
    mtp_store_t<half>(p, A, Wt, S, tg2, tid, sgi, lane, sh);
}

// y = a + b over n floats of the arena (residual add; in place when y == a).
struct MtpAddP { uint n, a, b, y; };

kernel void mtp_add(constant MtpAddP &p [[buffer(0)]], device float *A [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) A[p.y + i] = A[p.a + i] + A[p.b + i];
}

// Block attention at anchor m: every block row (positions m .. m + 7) attends to context
// positions [lo, m) (c = m - lo keys, position pos in store slot pos % cap) and all 8 block
// rows (non-causal), scale 1 / sqrt(128), one softmax, no sink, GQA 3 query heads per KV head.
// Grid (8 KV heads, nsplit), 256 threads: stages a tile of MTP_TK keys and values of its KV
// head in threadgroup memory once for all 24 query rows (8 block rows x 3 query heads;
// simdgroup r = block row r, lane l holds dims 4l .. 4l + 3).
#define MTP_TK 16u
struct MtpAttnP { uint m, lo, c, cap, q, k, v, kc, vc, part, nsplit, kp, out; float scale; };

template <typename T, typename T4>
static inline void mtp_attn_t(constant MtpAttnP &p, device float *A, device const T *S, uint2 tg2, uint tid, uint sgi,
                              uint lane, threadgroup float4 *kt, threadgroup float4 *vt) {
    const uint j = tg2.x, sp = tg2.y, r = sgi;
    const uint t0 = sp * p.kp, t1 = min(p.c + 8u, t0 + p.kp);
    float4 qv[3], acc[3];
    float mx[3], l[3];
    for (uint g = 0; g < 3u; ++g) {
        qv[g] = ((device const float4 *)(A + p.q + r * 3072u + (3u * j + g) * 128u))[lane];
        acc[g] = float4(0.0f);
        mx[g] = -INFINITY;
        l[g] = 0.0f;
    }
    for (uint tb = t0; tb < t1; tb += MTP_TK) {
        const uint nk = min(MTP_TK, t1 - tb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < nk * 32u; e += 256u) {
            const uint kk = e / 32u, c4 = e % 32u, t = tb + kk;
            float4 k4, v4;
            if (t < p.c) {
                const ulong slot = (p.lo + t) % p.cap;
                k4 = float4(((device const T4 *)(S + p.kc + slot * 1024u + j * 128u))[c4]);
                v4 = float4(((device const T4 *)(S + p.vc + slot * 1024u + j * 128u))[c4]);
            } else {
                const uint b = t - p.c;
                k4 = ((device const float4 *)(A + p.k + b * 1024u + j * 128u))[c4];
                v4 = ((device const float4 *)(A + p.v + b * 1024u + j * 128u))[c4];
            }
            kt[e] = k4;
            vt[e] = v4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0; g < 3u; ++g) {
            float s[MTP_TK];
            float tm = mx[g];
            for (uint kk = 0; kk < MTP_TK; ++kk) {
                if (kk < nk) {
                    s[kk] = simd_sum(dot(qv[g], kt[kk * 32u + lane])) * p.scale;
                    tm = max(tm, s[kk]);
                }
            }
            const float corr = exp(mx[g] - tm);
            float lsum = 0.0f;
            float4 a = float4(0.0f);
            for (uint kk = 0; kk < MTP_TK; ++kk) {
                if (kk < nk) {
                    const float w = exp(s[kk] - tm);
                    lsum += w;
                    a += w * vt[kk * 32u + lane];
                }
            }
            l[g] = l[g] * corr + lsum;
            acc[g] = acc[g] * corr + a;
            mx[g] = tm;
        }
    }
    for (uint g = 0; g < 3u; ++g) {
        device float *o = A + p.part + (((3u * j + g) * 8u + r) * p.nsplit + sp) * 132u;
        if (lane == 0) {
            o[0] = mx[g];
            o[1] = l[g];
        }
        ((device float4 *)(o + 4))[lane] = acc[g];
    }
}

kernel void mtp_attn_f32(constant MtpAttnP &p [[buffer(0)]], device float *A [[buffer(1)]], device const float *S [[buffer(4)]],
                         uint2 tg2 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 kt[MTP_TK * 32u], vt[MTP_TK * 32u];
    mtp_attn_t<float, float4>(p, A, S, tg2, tid, sgi, lane, kt, vt);
}

kernel void mtp_attn_half(constant MtpAttnP &p [[buffer(0)]], device float *A [[buffer(1)]], device const half *S [[buffer(4)]],
                          uint2 tg2 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 kt[MTP_TK * 32u], vt[MTP_TK * 32u];
    mtp_attn_t<half, half4>(p, A, S, tg2, tid, sgi, lane, kt, vt);
}

// Combine attention splits for (query head h, row r): grid (24 heads, 8 rows), 32 threads.
kernel void mtp_attn_merge(constant MtpAttnP &p [[buffer(0)]], device float *A [[buffer(1)]],
                           uint2 tg2 [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg2.x, r = tg2.y;
    device const float *base = A + p.part + ((h * 8u + r) * p.nsplit) * 132u;
    float M = -INFINITY;
    for (uint s = 0; s < p.nsplit; ++s) M = max(M, base[s * 132u]);
    float L = 0.0f;
    float4 o = float4(0.0f);
    for (uint s = 0; s < p.nsplit; ++s) {
        device const float *b = base + s * 132u;
        if (b[1] == 0.0f) continue;
        const float c = exp(b[0] - M);
        L += b[1] * c;
        o += ((device const float4 *)(b + 4))[lane] * c;
    }
    ((device float4 *)(A + p.out + r * 3072u + h * 128u))[lane] = o / L;
}

// ---------------------------------------------------------------------------------------------
// Markov chain (up to 7 steps). RNN input row at A[inp] is:
// [state (256), markov_w1[prev] (256), normed block row s + 1 (2304), f_rnn (2304)] = 5,120.

struct MtpChainInP { uint inp, prev, row, frnn, first, r, d; };

kernel void mtp_chain_in(constant MtpChainInP &p [[buffer(0)]], device float *A [[buffer(1)]], device const ushort *W1 [[buffer(2)]],
                         device const uint *I [[buffer(8)]], uint tid [[thread_position_in_threadgroup]], uint ntg [[threads_per_threadgroup]]) {
    device const ushort *w = W1 + ulong(I[p.prev]) * p.r;
    for (uint c = tid; c < p.r; c += ntg) A[p.inp + p.r + c] = bf(w[c]);
    for (uint c = tid; c < p.d; c += ntg) A[p.inp + 2u * p.r + c] = A[p.row + c];
    if (p.first != 0u) {
        for (uint c = tid; c < p.r; c += ntg) A[p.inp + c] = 0.0f;
        for (uint c = tid; c < p.d; c += ntg) A[p.inp + 2u * p.r + p.d + c] = p.frnn == MTP_NONE ? 0.0f : A[p.frnn + c];
    }
}

struct MtpGatesP { uint proj, inp, lat, r; };

kernel void mtp_gates(constant MtpGatesP &p [[buffer(0)]], device float *A [[buffer(1)]], device const ushort *B [[buffer(2)]],
                      uint j [[thread_position_in_grid]]) {
    if (j >= p.r) return;
    const float g = sigmoid(A[p.proj + j] + bf(B[j]));
    const float u = A[p.proj + p.r + j] + bf(B[p.r + j]);
    const float z = A[p.proj + 2u * p.r + j] + bf(B[2u * p.r + j]);
    const float st = A[p.inp + j];
    A[p.inp + j] = g * st + (1.0f - g) * tanh(u);
    A[p.lat + j] = tanh(z);
}

// ---------------------------------------------------------------------------------------------
// Greedy Markov fold + two-pass argmax & softmax probability.
#define MTP_FR 256u
struct MtpFoldP { uint n, lat, base, part, dbg; float cap; };

static inline void mtp_better(thread float &m, thread uint &id, thread float &se, float m2, uint id2, float se2) {
    if (m2 > m || (m2 == m && id2 < id)) {
        se = se2 + se * exp(m - m2);
        m = m2;
        id = id2;
    } else {
        se = se + se2 * exp(m2 - m);
    }
}

template <typename F, uint W>
static inline void mtp_fold_t(constant MtpFoldP &p, device float *A, device const F *Fw, device const float *FB, uint tg,
                              uint sgi, uint lane, threadgroup float *sm, threadgroup uint *si, threadgroup float *ss) {
    float lat[8];
    for (uint e = 0; e < 8u; ++e) lat[e] = A[p.lat + 8u * lane + e];
    float m = -INFINITY, se = 0.0f;
    uint id = MTP_NONE;
    const uint r0 = tg * MTP_FR;
    for (uint v = r0 + sgi; v < min(p.n, r0 + MTP_FR); v += 8u) {
        float a;
        if (W == 2u) {
            const uint4 w = ((device const uint4 *)((device const ushort *)Fw + ulong(v) * 256u))[lane];
            const float4 wa = bf16x4(w.xy), wb = bf16x4(w.zw);
            a = dot(wa, float4(lat[0], lat[1], lat[2], lat[3])) + dot(wb, float4(lat[4], lat[5], lat[6], lat[7]));
        } else {
            device const float4 *w = (device const float4 *)((device const float *)Fw + ulong(v) * 256u) + 2u * lane;
            a = dot(w[0], float4(lat[0], lat[1], lat[2], lat[3])) + dot(w[1], float4(lat[4], lat[5], lat[6], lat[7]));
        }
        const float b = simd_sum(a);
        const float x = A[p.base + v] + (b + FB[v]);
        const float lg = tanh(x / p.cap) * p.cap;
        if (lane == 0 && p.dbg != MTP_NONE) A[p.dbg + v] = lg;
        mtp_better(m, id, se, lg, v, 1.0f);
    }
    if (lane == 0) {
        sm[sgi] = m;
        si[sgi] = id;
        ss[sgi] = se;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0 && lane == 0) {
        for (uint g = 1; g < 8u; ++g) {
            if (si[g] != MTP_NONE) mtp_better(m, id, se, sm[g], si[g], ss[g]);
        }
        A[p.part + 3u * tg] = m;
        A[p.part + 3u * tg + 1u] = as_type<float>(id);
        A[p.part + 3u * tg + 2u] = se;
    }
}

kernel void mtp_fold_bf16(constant MtpFoldP &p [[buffer(0)]], device float *A [[buffer(1)]], device const ushort *Fw [[buffer(2)]],
                          device const float *FB [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
                          uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8], ss[8];
    threadgroup uint si[8];
    mtp_fold_t<ushort, 2u>(p, A, Fw, FB, tg, sgi, lane, sm, si, ss);
}

kernel void mtp_fold_f32(constant MtpFoldP &p [[buffer(0)]], device float *A [[buffer(1)]], device const float *Fw [[buffer(2)]],
                         device const float *FB [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
                         uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8], ss[8];
    threadgroup uint si[8];
    mtp_fold_t<float, 4u>(p, A, Fw, FB, tg, sgi, lane, sm, si, ss);
}

struct MtpPickP { uint part, npart, out, prev, qout, s; };

kernel void mtp_pick(constant MtpPickP &p [[buffer(0)]], device float *A [[buffer(1)]], device uint *I [[buffer(8)]],
                     uint tid [[thread_position_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8], ss[8];
    threadgroup uint si[8];
    float m = -INFINITY, se = 0.0f;
    uint id = MTP_NONE;
    for (uint c = tid; c < p.npart; c += 256u) {
        const uint i2 = as_type<uint>(A[p.part + 3u * c + 1u]);
        if (i2 != MTP_NONE) mtp_better(m, id, se, A[p.part + 3u * c], i2, A[p.part + 3u * c + 2u]);
    }
    for (uint o = 16u; o > 0u; o >>= 1u) {
        const float m2 = simd_shuffle_xor(m, o), se2 = simd_shuffle_xor(se, o);
        const uint i2 = simd_shuffle_xor(id, o);
        if (i2 != MTP_NONE) {
            if (id == MTP_NONE) {
                m = m2;
                id = i2;
                se = se2;
            } else {
                mtp_better(m, id, se, m2, i2, se2);
            }
        }
    }
    if (lane == 0) {
        sm[sgi] = m;
        si[sgi] = id;
        ss[sgi] = se;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint g = 1; g < 8u; ++g) {
            if (si[g] == MTP_NONE) continue;
            if (id == MTP_NONE) {
                m = sm[g];
                id = si[g];
                se = ss[g];
            } else {
                mtp_better(m, id, se, sm[g], si[g], ss[g]);
            }
        }
        I[p.out + p.s] = id;
        I[p.prev] = id;
        A[p.qout + p.s] = 1.0f / se;
    }
}

// ---------------------------------------------------------------------------------------------
// Sampled Gumbel-Max Markov fold + two-pass pick for temperature > 0 speculative decoding.
// Uses 23-bit SplitMix64 uniform u = (float(uint(z >> 41)) + 0.5f) * (1.0f / 8388608.0f),
// keeping both extreme endpoints strictly inside (0, 1) in IEEE-754 float32 so -log(-log(u))
// is always strictly finite. Writes raw softcapped logits to A[out_lg + v] in unified memory
// so CPU residual sampling can read ONLY the rejected step's logits on a mismatch.
struct MtpFoldSampledP {
    uint n;
    uint lat;
    uint base;
    uint part;
    uint out_lg;
    float cap;
    float inv_t;
    uint seed_lo;
    uint seed_hi;
};

static inline float mtp_gumbel_noise(uint seed_lo, uint seed_hi, uint v) {
    ulong z = ((ulong(seed_hi) << 32) | ulong(seed_lo)) + ulong(v) * 0x9E3779B97F4A7C15UL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
    z = z ^ (z >> 31);
    const float u = (float(uint(z >> 41)) + 0.5f) * (1.0f / 8388608.0f);
    return -log(-log(u));
}

static inline void mtp_sampled_merge(
    thread float &gk, thread uint &id, thread float &bs, thread float &ms, thread float &se,
    float gk2, uint id2, float bs2, float ms2, float se2
) {
    if (id2 == MTP_NONE) return;
    if (id == MTP_NONE) {
        gk = gk2;
        id = id2;
        bs = bs2;
        ms = ms2;
        se = se2;
        return;
    }
    if (gk2 > gk || (gk2 == gk && id2 < id)) {
        gk = gk2;
        id = id2;
        bs = bs2;
    }
    if (ms2 > ms) {
        se = se2 + se * exp(ms - ms2);
        ms = ms2;
    } else {
        se = se + se2 * exp(ms2 - ms);
    }
}

template <typename F, uint W>
static inline void mtp_fold_sampled_t(
    constant MtpFoldSampledP &p, device float *A, device const F *Fw, device const float *FB,
    uint tg, uint sgi, uint lane,
    threadgroup float *sgk, threadgroup uint *sid, threadgroup float *sbs,
    threadgroup float *sms, threadgroup float *sse
) {
    float lat[8];
    for (uint e = 0; e < 8u; ++e) lat[e] = A[p.lat + 8u * lane + e];
    float gk = -INFINITY, bs = -INFINITY, ms = -INFINITY, se = 0.0f;
    uint id = MTP_NONE;
    const uint r0 = tg * MTP_FR;
    for (uint v = r0 + sgi; v < min(p.n, r0 + MTP_FR); v += 8u) {
        float a;
        if (W == 2u) {
            const uint4 w = ((device const uint4 *)((device const ushort *)Fw + ulong(v) * 256u))[lane];
            const float4 wa = bf16x4(w.xy), wb = bf16x4(w.zw);
            a = dot(wa, float4(lat[0], lat[1], lat[2], lat[3])) + dot(wb, float4(lat[4], lat[5], lat[6], lat[7]));
        } else {
            device const float4 *w = (device const float4 *)((device const float *)Fw + ulong(v) * 256u) + 2u * lane;
            a = dot(w[0], float4(lat[0], lat[1], lat[2], lat[3])) + dot(w[1], float4(lat[4], lat[5], lat[6], lat[7]));
        }
        const float b = simd_sum(a);
        if (lane == 0) {
            const float x = A[p.base + v] + (b + FB[v]);
            const float lg = tanh(x / p.cap) * p.cap;
            if (p.out_lg != MTP_NONE) A[p.out_lg + v] = lg;
            const float scaled = lg * p.inv_t;
            const float gkey = scaled + mtp_gumbel_noise(p.seed_lo, p.seed_hi, v);
            mtp_sampled_merge(gk, id, bs, ms, se, gkey, v, scaled, scaled, 1.0f);
        }
    }
    if (lane == 0) {
        sgk[sgi] = gk;
        sid[sgi] = id;
        sbs[sgi] = bs;
        sms[sgi] = ms;
        sse[sgi] = se;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0 && lane == 0) {
        for (uint g = 1; g < 8u; ++g) {
            mtp_sampled_merge(gk, id, bs, ms, se, sgk[g], sid[g], sbs[g], sms[g], sse[g]);
        }
        A[p.part + 5u * tg] = gk;
        A[p.part + 5u * tg + 1u] = as_type<float>(id);
        A[p.part + 5u * tg + 2u] = bs;
        A[p.part + 5u * tg + 3u] = ms;
        A[p.part + 5u * tg + 4u] = se;
    }
}

kernel void mtp_fold_sampled_bf16(
    constant MtpFoldSampledP &p [[buffer(0)]], device float *A [[buffer(1)]],
    device const ushort *Fw [[buffer(2)]], device const float *FB [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sgk[8], sbs[8], sms[8], sse[8];
    threadgroup uint sid[8];
    mtp_fold_sampled_t<ushort, 2u>(p, A, Fw, FB, tg, sgi, lane, sgk, sid, sbs, sms, sse);
}

kernel void mtp_fold_sampled_f32(
    constant MtpFoldSampledP &p [[buffer(0)]], device float *A [[buffer(1)]],
    device const float *Fw [[buffer(2)]], device const float *FB [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sgk[8], sbs[8], sms[8], sse[8];
    threadgroup uint sid[8];
    mtp_fold_sampled_t<float, 4u>(p, A, Fw, FB, tg, sgi, lane, sgk, sid, sbs, sms, sse);
}

kernel void mtp_pick_sampled(
    constant MtpPickP &p [[buffer(0)]], device float *A [[buffer(1)]], device uint *I [[buffer(8)]],
    uint tid [[thread_position_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sgk[8], sbs[8], sms[8], sse[8];
    threadgroup uint sid[8];
    float gk = -INFINITY, bs = -INFINITY, ms = -INFINITY, se = 0.0f;
    uint id = MTP_NONE;
    for (uint c = tid; c < p.npart; c += 256u) {
        const uint i2 = as_type<uint>(A[p.part + 5u * c + 1u]);
        mtp_sampled_merge(
            gk, id, bs, ms, se,
            A[p.part + 5u * c], i2, A[p.part + 5u * c + 2u], A[p.part + 5u * c + 3u], A[p.part + 5u * c + 4u]
        );
    }
    for (uint o = 16u; o > 0u; o >>= 1u) {
        const float gk2 = simd_shuffle_xor(gk, o);
        const uint i2 = simd_shuffle_xor(id, o);
        const float bs2 = simd_shuffle_xor(bs, o);
        const float ms2 = simd_shuffle_xor(ms, o);
        const float se2 = simd_shuffle_xor(se, o);
        mtp_sampled_merge(gk, id, bs, ms, se, gk2, i2, bs2, ms2, se2);
    }
    if (lane == 0) {
        sgk[sgi] = gk;
        sid[sgi] = id;
        sbs[sgi] = bs;
        sms[sgi] = ms;
        sse[sgi] = se;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint g = 1; g < 8u; ++g) {
            mtp_sampled_merge(gk, id, bs, ms, se, sgk[g], sid[g], sbs[g], sms[g], sse[g]);
        }
        I[p.out + p.s] = id;
        I[p.prev] = id;
        A[p.qout + p.s] = exp(bs - ms) / se;
    }
}
