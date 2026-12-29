
// ---------------------------------------------------------------------------------------------
// S1c: the DFlash2 draft on the GPU (gpu/dflash2.rs). Its spec is our CPU port, reference/dflash2.rs; appended after
// the engine's source in a library of its own (the engine's helpers, `embed` and the head's B-row twins in scope).
// f32 activations, the checkpoint's BF16 weights read in place. Not bit-exact with the port: the draft only proposes,
// and the exact verify judges every draft.

#define D2_NONE 0xffffffffu

// A BF16 GEMV over up to D2_NR rows: y[r][i] = Σ_c W[i][c] · x[r][c], i < n, c < k (k a multiple of D2_KT), x[r] at
// X[x + r·xs], y[r] at Y[y + yr·ys] with yr = r, or (in the ring) the context ring's slot (pos0 + r) % ring. The rows'
// x are staged in threadgroup memory a tile of D2_KT columns at a time (lane l takes columns 8l .. 8l + 7 of a tile,
// one uint4 of BF16), so each weight is read once for every row. Plain: two weight rows a simdgroup. GLU: weight row
// i of W0 (gate) and of W1 (up) a simdgroup, written as silu(g) · u (the MLP's act).
#define D2_KT 256u
#define D2_NR 8u
// Up to three jobs share x (q, k and v; the push's k and v): rows [0, s1) of W0, [s1, s2) of W1, [s2, n) of W2, each
// job's row count even (a simdgroup's two rows in one job), job j's y at y[j] with stride ys[j], in the ring when bit
// j of rmask is set.
struct D2GemvP { uint n, k, nr, x, xs, ring, pos0, s1, s2, rmask; uint y[3]; uint ys[3]; };

template <bool GLU>
static inline void d2_gemv_t(constant D2GemvP &p, device const float *X, device const ushort *W0, device const ushort *W1,
                             device const ushort *W2, device float *Y, threadgroup float4 *xt, uint tg, uint tid, uint ntg,
                             uint sgi, uint nsg, uint lane) {
    const uint s = tg * nsg + sgi;
    const uint g0 = GLU ? s : 2u * s;
    const uint job = GLU ? 0u : (g0 >= p.s2 ? 2u : (g0 >= p.s1 ? 1u : 0u));
    const uint base = job == 2u ? p.s2 : (job == 1u ? p.s1 : 0u);
    const uint i0 = g0 - base, i1 = GLU ? i0 : i0 + 1u;
    const uint jn = (job == 2u ? p.n : (job == 1u ? p.s2 : p.s1)) - base;
    const bool on0 = g0 < p.n && i0 < jn, on1 = g0 < p.n && i1 < jn;
    device const ushort *Wj = job == 2u ? W2 : (job == 1u ? W1 : W0);
    device const uint4 *w0 = (device const uint4 *)(Wj + ulong(on0 ? i0 : 0u) * p.k);
    device const uint4 *w1 = (device const uint4 *)((GLU ? W1 : Wj) + ulong(on1 ? i1 : 0u) * p.k);
    float a0[D2_NR], a1[D2_NR];
    for (uint r = 0; r < D2_NR; ++r) {
        a0[r] = 0.0f;
        a1[r] = 0.0f;
    }
    constexpr uint T4 = D2_KT / 4u;
    for (uint kt = 0; kt < p.k; kt += D2_KT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < D2_NR * T4; e += ntg) {
            const uint r = e / T4, c = e % T4;
            xt[e] = r < p.nr ? ((device const float4 *)(X + p.x + r * p.xs + kt))[c] : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c8 = kt / 8u + lane;
        const uint4 v0 = on0 ? w0[c8] : uint4(0u), v1 = on1 ? w1[c8] : uint4(0u);
        const float4 wa0 = bf16x4(v0.xy), wb0 = bf16x4(v0.zw), wa1 = bf16x4(v1.xy), wb1 = bf16x4(v1.zw);
        for (uint r = 0; r < D2_NR; ++r) {
            if (r < p.nr) {
                const float4 xa = xt[r * T4 + 2u * lane], xb = xt[r * T4 + 2u * lane + 1u];
                a0[r] += dot(wa0, xa) + dot(wb0, xb);
                a1[r] += dot(wa1, xa) + dot(wb1, xb);
            }
        }
    }
    for (uint r = 0; r < D2_NR; ++r) {
        if (r < p.nr) {
            const float s0 = simd_sum(a0[r]), s1 = simd_sum(a1[r]);
            const uint yr = ((p.rmask >> job) & 1u) != 0u ? (p.pos0 + r) % p.ring : r;
            device float *y = Y + p.y[job] + ulong(yr) * p.ys[job];
            if (GLU) {
                if (lane == 0 && on0) y[i0] = s0 * sigmoid(s0) * s1;
            } else {
                if (lane == 0 && on0) y[i0] = s0;
                if (lane == 1 && on1) y[i1] = s1;
            }
        }
    }
}

kernel void d2_gemv(constant D2GemvP &p [[buffer(0)]], device const float *X [[buffer(1)]],
                    device const ushort *W [[buffer(2)]], device float *Y [[buffer(3)]],
                    device const ushort *W1 [[buffer(4)]], device const ushort *W2 [[buffer(5)]], TG_IDS) {
    threadgroup float4 xt[D2_NR * D2_KT / 4u];
    d2_gemv_t<false>(p, X, W, W1, W2, Y, xt, tg, tid, ntg, sgi, nsg, lane);
}

kernel void d2_glu(constant D2GemvP &p [[buffer(0)]], device const float *X [[buffer(1)]],
                   device const ushort *W [[buffer(2)]], device float *Y [[buffer(3)]],
                   device const ushort *W1 [[buffer(4)]], TG_IDS) {
    threadgroup float4 xt[D2_NR * D2_KT / 4u];
    d2_gemv_t<true>(p, X, W, W1, W1, Y, xt, tg, tid, ntg, sgi, nsg, lane);
}

// RMSNorm with a BF16 weight, one threadgroup a vector: y = x · (1 / √(mean x² + ε)) · w (the port's rms_weighted),
// vector v from X[src + v·ss] to Y[dst + v·ds], `w` wide.
struct D2RmsP { uint w, src, ss, dst, ds; float eps; };

kernel void d2_rms(constant D2RmsP &p [[buffer(0)]], device const float *X [[buffer(1)]],
                   device const ushort *Wt [[buffer(2)]], device float *Y [[buffer(3)]], TG_IDS) {
    threadgroup float sh[33];
    device const float *x = X + p.src + tg * p.ss;
    float ss = 0.0f;
    for (uint c = tid; c < p.w; c += ntg) ss += x[c] * x[c];
    const float n = 1.0f / sqrt(tg_sum(ss, sh, sgi, nsg, lane) / float(p.w) + p.eps);
    device float *y = Y + p.dst + tg * p.ds;
    for (uint c = tid; c < p.w; c += ntg) y[c] = x[c] * n * bf(Wt[c]);
}

// The heads' RMSNorm (q_norm / k_norm, 128 wide) and RoPE (rotate-half, pairs (i, i + 64)) at row r's position: the
// cos and sin of row r's angles at X[cs + r·128] (cos 0..63, sin 64..127; made on the host as the port makes them).
// Grid (heads, rows), 64 threads: thread i takes the pair (i, i + 64). Row r's vector of head h from
// X[src + r·ss + 128h] to Y[dst + yr·ds + 128h], yr = r or (ring > 0) the ring slot (pos0 + r) % ring.
struct D2QkP { uint src, ss, dst, ds, ring, pos0, cs; float eps; };

kernel void d2_qk(constant D2QkP &p [[buffer(0)]], device const float *X [[buffer(1)]],
                  device const ushort *Wt [[buffer(2)]], device float *Y [[buffer(3)]],
                  uint2 tg2 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[2];
    const uint h = tg2.x, r = tg2.y, i = tid;
    device const float *x = X + p.src + r * p.ss + h * 128u;
    const float a = x[i], b = x[i + 64u];
    const float q = simd_sum(a * a + b * b);
    if (lane == 0) sh[sgi] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float n = 1.0f / sqrt((sh[0] + sh[1]) / 128.0f + p.eps);
    const float an = a * n * bf(Wt[i]), bn = b * n * bf(Wt[i + 64u]);
    const float c = X[p.cs + r * 128u + i], sn = X[p.cs + r * 128u + 64u + i];
    const uint yr = p.ring > 0u ? (p.pos0 + r) % p.ring : r;
    device float *y = Y + p.dst + ulong(yr) * p.ds + h * 128u;
    y[i] = an * c - bn * sn;
    y[i + 64u] = bn * c + an * sn;
}

// The 2-tap dynamic convolution along a block's rows (the port's `conv`): channel c of row r,
// out = u[r][c]·(B[s][0][c] + d[r][(2s)·G + c/g]) + u[r−1][c]·(B[s][1][c] + d[r][(2s+1)·G + c/g]) (+ res[r][c]),
// the second term for r > 0 only, in that order of additions. B BF16 [stage][tap][h]; d rows of dw (= 4G) floats.
struct D2ConvP { uint h, g, stage, u, d, dw, out, res; };

kernel void d2_conv(constant D2ConvP &p [[buffer(0)]], device float *A [[buffer(1)]],
                    device const ushort *B [[buffer(2)]], uint2 tg2 [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint2 ntg2 [[threads_per_threadgroup]]) {
    const uint r = tg2.y, c = tg2.x * ntg2.x + tid;
    if (c >= p.h) return;
    const uint G = p.h / p.g, grp = c / p.g;
    device const float *dr = A + p.d + r * p.dw;
    const float w0 = bf(B[(2u * p.stage) * p.h + c]), w1 = bf(B[(2u * p.stage + 1u) * p.h + c]);
    float v = A[p.u + r * p.h + c] * (w0 + dr[(2u * p.stage) * G + grp]);
    if (r > 0u) v += A[p.u + (r - 1u) * p.h + c] * (w1 + dr[(2u * p.stage + 1u) * G + grp]);
    if (p.res != D2_NONE) v += A[p.res + r * p.h + c];
    A[p.out + r * p.h + c] = v;
}

// The block's attention (the port's `attention`): block row r at position m + r scores the context positions
// [max(0, m + r − win1), m) and all 8 rows of its own block, scale 1/√128, one softmax, no sink. Split over the keys:
// grid (kv heads, nsplit), 8 simdgroups, simdgroup r = block row r with the kv head's 4 query heads; lane l holds
// dims 4l .. 4l + 3. Key t < c is context position lo0 + t (ring slot (lo0 + t) % ring of R at kc / vc, rows of
// 1024), t ≥ c the block's row t − c (A at k / v, rows of 1024). Each (head, row, split) leaves (max, sum, acc[128])
// at part (132 floats); d2_attn_merge combines the splits.
struct D2AttnP { uint m, lo0, c, ring, win1, q, k, v, kc, vc, part, nsplit, kp, out; float scale; };

kernel void d2_attn(constant D2AttnP &p [[buffer(0)]], device float *A [[buffer(1)]], device const float *R [[buffer(4)]],
                    uint2 tg2 [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint j = tg2.x, sp = tg2.y, r = sgi;
    const uint lo = min(p.m, p.m + r > p.win1 ? p.m + r - p.win1 : 0u);
    const uint t0 = sp * p.kp, t1 = min(p.c + 8u, t0 + p.kp);
    float4 qv[4], acc[4];
    float mx[4], l[4];
    for (uint g = 0; g < 4u; ++g) {
        qv[g] = ((device const float4 *)(A + p.q + r * 4096u + (4u * j + g) * 128u))[lane];
        acc[g] = float4(0.0f);
        mx[g] = -INFINITY;
        l[g] = 0.0f;
    }
    for (uint t = t0; t < t1; ++t) {
        float4 kk, vv;
        if (t < p.c) {
            const uint pos = p.lo0 + t;
            if (pos < lo) continue;
            const uint slot = pos % p.ring;
            kk = ((device const float4 *)(R + p.kc + slot * 1024u + j * 128u))[lane];
            vv = ((device const float4 *)(R + p.vc + slot * 1024u + j * 128u))[lane];
        } else {
            const uint b = t - p.c;
            kk = ((device const float4 *)(A + p.k + b * 1024u + j * 128u))[lane];
            vv = ((device const float4 *)(A + p.v + b * 1024u + j * 128u))[lane];
        }
        for (uint g = 0; g < 4u; ++g) {
            const float s = simd_sum(dot(qv[g], kk)) * p.scale;
            const float mn = max(mx[g], s);
            const float corr = exp(mx[g] - mn), w = exp(s - mn);
            l[g] = l[g] * corr + w;
            acc[g] = acc[g] * corr + w * vv;
            mx[g] = mn;
        }
    }
    for (uint g = 0; g < 4u; ++g) {
        device float *o = A + p.part + (((4u * j + g) * 8u + r) * p.nsplit + sp) * 132u;
        if (lane == 0) {
            o[0] = mx[g];
            o[1] = l[g];
        }
        ((device float4 *)(o + 4))[lane] = acc[g];
    }
}

// The splits of (head h, row r) combined: grid (32 heads, 8 rows), 32 threads (lane l: dims 4l .. 4l + 3); the row's
// output at A[out + r·4096 + 128h].
kernel void d2_attn_merge(constant D2AttnP &p [[buffer(0)]], device float *A [[buffer(1)]],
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
    ((device float4 *)(A + p.out + r * 4096u + h * 128u))[lane] = o / L;
}

// The 16 largest of each of `rows` rows (value descending, the lower index first on ties: the port's top_k), in two
// passes of one kernel. Pass 1 (cand == 0): grid (chunks, rows), each threadgroup the 16 of a chunk of 2048 values of
// row r (A[src + r·ss + i], i < n), to the partials (values A[pv + (r·nchunk + chunk)·16 + k], ids I[pi + …]). Pass 2
// (cand == 1): grid (1, rows), the 16 of row r's n = nchunk·16 partials, to A[ov + 16r + k] and I[oi + 16r + k].
// 256 threads, 8 values each; each simdgroup takes its 256's 16 by 16 rounds of a (value, id) argmax, then simdgroup 0
// the 16 of the 8 × 16.
struct D2TopP { uint n, src, ss, cand, nchunk, pv, pi, ov, oi; };

static inline bool d2_beats(float a, uint ia, float b, uint ib) { return a > b || (a == b && ia < ib); }

static inline void d2_simd_best(thread float &bv, thread uint &bi) {
    for (uint o = 16u; o > 0u; o >>= 1u) {
        const float ov = simd_shuffle_xor(bv, o);
        const uint oi = simd_shuffle_xor(bi, o);
        if (d2_beats(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
}

// The 16 best of the simdgroup's lanes' `N` values each, in order, to out_v / out_i (lane 0 writes).
template <uint N>
static inline void d2_take16(thread float (&v)[N], thread uint (&id)[N], uint lane, threadgroup float *out_v,
                             threadgroup uint *out_i) {
    for (uint k = 0; k < 16u; ++k) {
        float bv = -INFINITY;
        uint bi = D2_NONE;
        for (uint e = 0; e < N; ++e) {
            if (d2_beats(v[e], id[e], bv, bi)) {
                bv = v[e];
                bi = id[e];
            }
        }
        d2_simd_best(bv, bi);
        for (uint e = 0; e < N; ++e) {
            if (id[e] == bi && bi != D2_NONE) {
                v[e] = -INFINITY;
                id[e] = D2_NONE;
            }
        }
        if (lane == 0) {
            out_v[k] = bv;
            out_i[k] = bi;
        }
    }
}

kernel void d2_topk(constant D2TopP &p [[buffer(0)]], device float *A [[buffer(1)]], device uint *I [[buffer(8)]],
                    uint2 tg2 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[8 * 16];
    threadgroup uint si[8 * 16];
    const uint ch = tg2.x, r = tg2.y;
    float v[8];
    uint id[8];
    for (uint e = 0; e < 8u; ++e) {
        const uint c = ch * 2048u + e * 256u + tid;
        if (c < p.n) {
            if (p.cand == 0u) {
                v[e] = A[p.src + r * p.ss + c];
                id[e] = c;
            } else {
                v[e] = A[p.pv + r * p.n + c];
                id[e] = I[p.pi + r * p.n + c];
            }
        } else {
            v[e] = -INFINITY;
            id[e] = D2_NONE;
        }
    }
    d2_take16<8>(v, id, lane, sv + sgi * 16u, si + sgi * 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0) {
        float w[4];
        uint wi[4];
        for (uint e = 0; e < 4u; ++e) {
            w[e] = sv[4u * lane + e];
            wi[e] = si[4u * lane + e];
        }
        for (uint k = 0; k < 16u; ++k) {
            float cv = -INFINITY;
            uint ci = D2_NONE;
            for (uint e = 0; e < 4u; ++e) {
                if (d2_beats(w[e], wi[e], cv, ci)) {
                    cv = w[e];
                    ci = wi[e];
                }
            }
            d2_simd_best(cv, ci);
            for (uint e = 0; e < 4u; ++e) {
                if (wi[e] == ci && ci != D2_NONE) {
                    w[e] = -INFINITY;
                    wi[e] = D2_NONE;
                }
            }
            if (lane == k) {
                if (p.cand == 0u) {
                    A[p.pv + (r * p.nchunk + ch) * 16u + k] = cv;
                    I[p.pi + (r * p.nchunk + ch) * 16u + k] = ci;
                } else {
                    A[p.ov + r * 16u + k] = cv;
                    I[p.oi + r * 16u + k] = ci;
                }
            }
        }
    }
}
