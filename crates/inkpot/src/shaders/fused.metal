// ---------------------------------------------------------------------------------------------
// Decode kernels fused to cut dispatches. Each repeats its unfused
// kernels' arithmetic in their order and still writes every intermediate those wrote, so the kernel
// checks (gpu/check.rs) read the same slots; where a reduction is regrouped it is said below.
// Appended to inkpot.metal and prefill.metal.

// The attention input norms and the projections of one visit in one dispatch: up to 8 BF16 matrices
// of `cols` columns (q, r, gate, sink from x_q; k from x_k; v from x_v; the full layers' dynamic-conv
// taps). Job j's rows start at start[j] (a multiple of 8, so a threadgroup is one job's), its input is
// x_j = w · (s_j · n), n formed by every threadgroup as rms_norm forms it (weight wsel[j] of the
// three at buffers 10..12); the job's first threadgroup writes x_j (the checks read it). Each row as
// gemv_bf16.
struct GemvMP { uint cols, n; uint start[9]; uint rows[8]; uint src[8]; uint x[8]; uint y[8]; uint wsel[8]; float eps; };

kernel void gemv_multi(constant GemvMP &p [[buffer(0)]], device float *A [[buffer(1)]],
                       device const ushort *W0 [[buffer(2)]], device const ushort *W1 [[buffer(3)]],
                       device const ushort *W2 [[buffer(4)]], device const ushort *W3 [[buffer(5)]],
                       device const ushort *W4 [[buffer(6)]], device const ushort *W5 [[buffer(7)]],
                       device const ushort *W6 [[buffer(8)]], device const ushort *W7 [[buffer(9)]],
                       device const ushort *N0 [[buffer(10)]], device const ushort *N1 [[buffer(11)]],
                       device const ushort *N2 [[buffer(12)]], TG_IDS) {
    threadgroup float sh[33];
    const uint r0 = tg * nsg;
    if (r0 >= p.start[p.n]) return;
    uint j = 0;
    while (j + 1 < p.n && r0 >= p.start[j + 1]) ++j;
    device const ushort *wn = p.wsel[j] == 0 ? N0 : (p.wsel[j] == 1 ? N1 : N2);
    device const float *s = A + p.src[j];
    float ss = 0.0f;
    for (uint c = tid; c < p.cols; c += ntg) ss += s[c] * s[c];
    const float n = 1.0f / sqrt(tg_sum(ss, sh, sgi, nsg, lane) / float(p.cols) + p.eps);
    if (r0 == p.start[j]) {
        for (uint c = tid; c < p.cols; c += ntg) A[p.x[j] + c] = bf(wn[c]) * (s[c] * n);
    }
    const uint rr = r0 + sgi - p.start[j];
    if (rr >= p.rows[j]) return;
    device const ushort *W = j == 0 ? W0 : j == 1 ? W1 : j == 2 ? W2 : j == 3 ? W3 : j == 4 ? W4 : j == 5 ? W5 : j == 6 ? W6 : W7;
    device const uint4 *w = (device const uint4 *)(W + ulong(rr) * p.cols);
    device const float4 *s4 = (device const float4 *)s;
    device const uint2 *wn4 = (device const uint2 *)wn;
    float acc = 0.0f;
    const uint n8 = p.cols / 8;
    for (uint c = lane; c < n8; c += 32) {
        const uint4 v = w[c];
        const float4 a = bf16x4(wn4[2 * c]) * (s4[2 * c] * n), b = bf16x4(wn4[2 * c + 1]) * (s4[2 * c + 1] * n);
        acc += dot(bf16x4(v.xy), a) + dot(bf16x4(v.zw), b);
    }
    acc = simd_sum(acc);
    if (lane == 0) A[p.y[j] + rr] = acc;
}

// The per-head rows of one visit after the projections, a simdgroup each: the k and v short
// convolutions of KV head g (static taps, or the full layers' dynamic ones) with their state, then
// the k clip and the v norm straight into the KV cache; the q and r clips (with τ). As short_conv /
// dyn_conv and rows_op. (The bias table stays its own dispatch, `bias_table`: folded in here, 24 or
// 96 simdgroups filling it ran 12 µs a visit slower than its 96 threadgroups.)
struct AttnRowsP {
    uint hq, hkv, hd, drel, R, dynamic;
    uint k, v, kconv, vconv, dynk, dynv;
    uint ks_in, ks_out, vs_in, vs_out;
    uint kv_k, kv_v;
    uint q, qc, r, rc, kv_round;
    float thr_qk, thr_r, tau, eps, div;
};

static inline float rows_conv(constant AttnRowsP &p, device float *A, device const ushort *taps, device float *S,
                              uint x, uint dynw, uint s_in, uint s_out, uint ch, uint g) {
    const uint c = p.hkv * p.hd;
    const float x0 = S[s_in + ch], x1 = S[s_in + c + ch], x2 = S[s_in + 2 * c + ch];
    const float xv = A[x + ch];
    float y;
    if (p.dynamic) {
        const float win[4] = {x0, x1, x2, xv};
        float s = 0.0f;
        for (uint lag = 0; lag < 4; ++lag) {
            const float tap = bf(taps[lag * c + ch]) + A[dynw + g * 4 + lag];
            s = fma(win[3 - lag], tap, s);
        }
        y = (s + win[3]) / p.div;
    } else {
        device const ushort *t = taps + ch * 4;
        float s = 0.0f;
        s = fma(bf(t[0]), x0, s);
        s = fma(bf(t[1]), x1, s);
        s = fma(bf(t[2]), x2, s);
        s = fma(bf(t[3]), xv, s);
        y = (s + xv) / p.div;
    }
    S[s_out + ch] = x1;
    S[s_out + c + ch] = x2;
    S[s_out + 2 * c + ch] = xv;
    return y;
}

kernel void attn_rows(constant AttnRowsP &p [[buffer(0)]], device float *A [[buffer(1)]],
                      device const ushort *ktaps [[buffer(2)]], device const ushort *vtaps [[buffer(3)]],
                      device const ushort *qscale [[buffer(4)]], device const ushort *rscale [[buffer(5)]],
                      device float *S [[buffer(9)]],
                      device kv_t *KV [[buffer(10)]], TG_IDS) {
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

// A controller's [rms(x), rms(m)] and its down projection (rank rows of 2d) in one dispatch: every
// threadgroup forms the two norm factors as rms_norm does, threadgroup 0 writes the normed pair (the
// checks read it), and each row's dot over the pair is taken on the fly by four simdgroups (a
// quarter of the columns each, as gemv_bf16 within it), their sums added in order.
// Up to three controllers at once (the q, k and v ones are independent): job j = tg / (rank / 2),
// its weights at buffer 2 + j.
struct CtlDownP { uint d, rank, jobs; uint x[3], m[3], cat[3], s[3]; float eps; };

kernel void ctl_down(constant CtlDownP &p [[buffer(0)]], device float *A [[buffer(1)]],
                     device const ushort *W0 [[buffer(2)]], device const ushort *W1 [[buffer(3)]],
                     device const ushort *W2 [[buffer(4)]], TG_IDS) {
    threadgroup float sh[33];
    threadgroup float part[8];
    const uint per_job = p.rank / 2, job = tg / per_job, jt = tg % per_job;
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
    device const uint4 *w = (device const uint4 *)(W + ulong(r) * 2 * p.d);
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *m4 = (device const float4 *)m;
    const uint h8 = p.d / 8, per = 2 * h8 / 4;
    float acc = 0.0f;
    if (r < p.rank) {
        for (uint c = qtr * per + lane; c < (qtr + 1) * per; c += 32) {
            const uint4 v = w[c];
            const bool second = c >= h8;
            const uint cc = second ? c - h8 : c;
            const float n = second ? nm : nx;
            const float4 a = (second ? m4[2 * cc] : x4[2 * cc]) * n, b = (second ? m4[2 * cc + 1] : x4[2 * cc + 1]) * n;
            acc += dot(bf16x4(v.xy), a) + dot(bf16x4(v.zw), b);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) part[sgi] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qtr == 0 && lane == 0 && r < p.rank) A[p.s[job] + r] = ((part[sgi] + part[sgi + 1]) + part[sgi + 2]) + part[sgi + 3];
}

// The controller's forget and gain projections (d rows of `rank`) and the combination, a group of
// rank/8 lanes per channel (each a uint4 of both rows), reduced across the group by shuffles:
// out = (1 − tanh f) · x + tanh g · m, as gate_combine; f and g are written for the checks.
// Up to three controllers at once: job j = tg / tgs (the threadgroups one controller takes),
// its forget and gain at buffers 2 + 2j, 3 + 2j.
struct CtlOutP { uint d, rank, jobs, tgs; uint s[3], f[3], g[3], x[3], m[3], out[3]; };

kernel void ctl_out(constant CtlOutP &p [[buffer(0)]], device float *A [[buffer(1)]],
                    device const ushort *F0 [[buffer(2)]], device const ushort *G0 [[buffer(3)]],
                    device const ushort *F1 [[buffer(4)]], device const ushort *G1 [[buffer(5)]],
                    device const ushort *F2 [[buffer(6)]], device const ushort *G2 [[buffer(7)]], TG_IDS) {
    const uint job = tg / p.tgs;
    if (job >= p.jobs) return;
    device const ushort *F = job == 0 ? F0 : (job == 1 ? F1 : F2);
    device const ushort *G = job == 0 ? G0 : (job == 1 ? G1 : G2);
    const uint L = p.rank / 8;                // lanes per channel (a power of two ≤ 32)
    const uint per = 32 / L;                  // channels per simdgroup
    const uint c = ((tg % p.tgs) * nsg + sgi) * per + lane / L, part = lane % L;
    device const float4 *s4 = (device const float4 *)(A + p.s[job]);
    float f = 0.0f, g = 0.0f;
    if (c < p.d) {
        const uint4 vf = ((device const uint4 *)(F + ulong(c) * p.rank))[part];
        const uint4 vg = ((device const uint4 *)(G + ulong(c) * p.rank))[part];
        f = dot(bf16x4(vf.xy), s4[2 * part]) + dot(bf16x4(vf.zw), s4[2 * part + 1]);
        g = dot(bf16x4(vg.xy), s4[2 * part]) + dot(bf16x4(vg.zw), s4[2 * part + 1]);
    }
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

// The depth mix whose last source is rms(h), formed in every threadgroup as rms_norm forms it
// (threadgroup 0 writes it: it is the visit's block state, and the checks read it). The logits are
// taken a simdgroup per source at once (depth_mix takes them one after another, a threadgroup
// reduction each), so they are summed in another order; the softmax and the output are depth_mix's.
struct MixNP { uint n, d, out, h, nout; float scale, eps; uint src[8]; };

kernel void depth_mix_n(constant MixNP &p [[buffer(0)]], device float *A [[buffer(1)]],
                        device const float *q0 [[buffer(2)]], device const float *q1 [[buffer(3)]],
                        device const float *q2 [[buffer(4)]], device const float *q3 [[buffer(5)]], TG_IDS) {
    threadgroup float s[33];
    threadgroup float lgs[8];
    device const float *q = tg == 0 ? q0 : (tg == 1 ? q1 : (tg == 2 ? q2 : q3));
    device const float *h = A + p.h;
    float ss = 0.0f;
    for (uint c = tid; c < p.d; c += ntg) ss += h[c] * h[c];
    const float nf = 1.0f / sqrt(tg_sum(ss, s, sgi, nsg, lane) / float(p.d) + p.eps);
    if (tg == 0) {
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
        A[p.out + tg * p.d + c] = v;
    }
}

// The o projection with the post-attention convolution (and the residual) of each row's channel:
// rows as gemv_bf16; then, in lane 0, the channel as short_conv over o.
struct GemvConvP { uint rows, cols, x, y, yc, s_in, s_out, resid, sum, has_resid; float div; };

kernel void gemv_conv(constant GemvConvP &p [[buffer(0)]], device float *A [[buffer(1)]],
                      device const ushort *W [[buffer(2)]], device const ushort *taps [[buffer(3)]],
                      device float *S [[buffer(9)]], TG_IDS) {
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
    if (lane != 0) return;
    A[p.y + r] = acc;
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

// ---------------------------------------------------------------------------------------------
// Decode attention for one query (as `attention`), the keys split across threadgroups as context
// grows: threadgroup (h, sp) takes keys lo + sp·keys_per .. (at most keys_per of them); in it, eight
// simdgroups take four keys a step, eight lanes a key (lane `sub` holds float4s sub, sub + 8, … of
// the head), each lane group with its own online softmax, merged across the groups by shuffles and
// across the simdgroups through threadgroup memory. The sink starts split 0's first group (m = sink,
// l = 1). One split: the threadgroup writes out and gated; more: it writes (m, l, acc) to `part`, and
// attention_merge combines the splits.
struct AttnDP { uint heads, group, d, kvd, R, pos, lo, cap, q, bias, sinks, gate, out, gated, kbase, vbase, nsplit, keys_per, part; float scale; };
#define AD_SG 8

static inline void soft_merge(thread float &m, thread float &l, thread float4 *acc, float om, float ol, thread float4 *oacc) {
    const float M = max(m, om);
    if (M == -INFINITY) return;
    const float wa = exp(m - M), wb = exp(om - M);
    l = l * wa + ol * wb;
    for (uint i = 0; i < 4; ++i) acc[i] = acc[i] * wa + oacc[i] * wb;
    m = M;
}

kernel void attention_split(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]],
                            device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                            uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[AD_SG], tl[AD_SG];
    threadgroup float tacc[AD_SG * 128];
    const uint h = tg2.x, sp = tg2.y, g = h / p.group;
    const uint grp = lane >> 3, sub = lane & 7;
    const uint nf4 = p.d / 4;
    device const float4 *q4 = (device const float4 *)(A + p.q + h * p.d);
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
    for (uint j = j0 + sgi * 4 + grp; j < j1; j += AD_SG * 4) {
        const uint slot = j % p.cap;
        device const kv4_t *k4 = (device const kv4_t *)(KV + p.kbase + slot * p.kvd + g * p.d);
        device const kv4_t *v4 = (device const kv4_t *)(KV + p.vbase + slot * p.kvd + g * p.d);
        float s = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) s += dot(qv[i], float4(k4[idx]));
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
            if (idx < nf4) acc[i] = acc[i] * a + b * float4(v4[idx]);
        }
        m = mn;
    }
    // The four lane groups (lane bits 3 and 4) into one.
    for (uint off = 8; off <= 16; off <<= 1) {
        float4 oacc[4];
        for (uint i = 0; i < 4; ++i) oacc[i] = simd_shuffle_xor(acc[i], off);
        soft_merge(m, l, acc, simd_shuffle_xor(m, off), simd_shuffle_xor(l, off), oacc);
    }
    if (lane == 0) { tm[sgi] = m; tl[sgi] = l; }
    if (lane < 8) {
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) *(threadgroup float4 *)(tacc + sgi * 128 + 4 * idx) = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi != 0) return;
    float M = -INFINITY;
    for (uint s = 0; s < AD_SG; ++s) M = max(M, tm[s]);
    float L = 0.0f, o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0; s < AD_SG; ++s) {
        const float w = tm[s] == -INFINITY ? 0.0f : exp(tm[s] - M);
        L += tl[s] * w;
        for (uint i = 0; i < 4; ++i) {
            const uint c = lane + 32 * i;
            if (c < p.d) o[i] += tacc[s * 128 + c] * w;
        }
    }
    if (p.nsplit == 1) {
        for (uint i = 0; i < 4; ++i) {
            const uint c = lane + 32 * i;
            if (c < p.d) {
                const float out = o[i] / L;
                A[p.out + h * p.d + c] = out;
                A[p.gated + h * p.d + c] = out * sigmoid(A[p.gate + h * p.d + c]);
            }
        }
        return;
    }
    device float *pt = A + p.part + (h * p.nsplit + sp) * (p.d + 2);
    if (lane == 0) { pt[0] = M; pt[1] = L; }
    for (uint i = 0; i < 4; ++i) {
        const uint c = lane + 32 * i;
        if (c < p.d) pt[2 + c] = o[i];
    }
}

#define GQA_MAX 3

// G2: attention_split for the p.group (≤ GQA_MAX) query heads of KV head g in ONE threadgroup of
// 8 · group simdgroups: simdgroup sgx runs attention_split's simdgroup sgx % 8 of head
// g · group + sgx / 8 unchanged (the same key-to-lane map, the same arithmetic, the same merge), so
// each head's out, gated and partials are attention_split's bit for bit. The heads' simdgroups load
// the same K and V rows at about the same time on the same core, so the rows come from memory about
// once instead of once per query head. (Measured against one simdgroup serving all three heads from
// registers: that ran slower wherever the threadgroups were few.)
kernel void attention_gqa(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]],
                          device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                          uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    const uint hh = sgx / AD_SG, sgi = sgx % AD_SG;
    const uint h = tg2.x * p.group + hh, sp = tg2.y, g = tg2.x;
    const uint grp = lane >> 3, sub = lane & 7;
    const uint nf4 = p.d / 4;
    device const float4 *q4 = (device const float4 *)(A + p.q + h * p.d);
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
    // Pipelined loads: a key's eight K and V loads issued into registers before its arithmetic, rather than each one inside
    // the `if` that uses it (which waits on each load in turn): saves ~1/3 of the kernel at 40k.
    // The ring slot is carried from key to key
    // (one j % cap a lane group, then + 32 % cap with one wrap); neutral, measured as part of E1. The same bits.
    const uint step = AD_SG * 4, stepm = step % p.cap;
    uint slot = (j0 + sgi * 4 + grp) % p.cap;
    for (uint j = j0 + sgi * 4 + grp; j < j1; j += step) {
        kv4_t kr[4], vr[4];
        device const kv4_t *k4 = (device const kv4_t *)(KV + p.kbase + slot * p.kvd + g * p.d);
        device const kv4_t *v4 = (device const kv4_t *)(KV + p.vbase + slot * p.kvd + g * p.d);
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
            if (c < p.d) o[i] += tacc[(b0 + s) * 128 + c] * w;
        }
    }
    if (p.nsplit == 1) {
        for (uint i = 0; i < 4; ++i) {
            const uint c = lane + 32 * i;
            if (c < p.d) {
                const float out = o[i] / L;
                A[p.out + h * p.d + c] = out;
                A[p.gated + h * p.d + c] = out * sigmoid(A[p.gate + h * p.d + c]);
            }
        }
        return;
    }
    device float *pt = A + p.part + (h * p.nsplit + sp) * (p.d + 2);
    if (lane == 0) { pt[0] = M; pt[1] = L; }
    for (uint i = 0; i < 4; ++i) {
        const uint c = lane + 32 * i;
        if (c < p.d) pt[2 + c] = o[i];
    }
}

// Z1: G2's attention_gqa as it was before Z1 (INKPOT_ATTN=gqa0 selects it; the device tests hold today's
// attention_gqa to it bit for bit). G2: attention_split for the p.group (≤ GQA_MAX) query heads of KV head g in ONE threadgroup of
// 8 · group simdgroups: simdgroup sgx runs attention_split's simdgroup sgx % 8 of head
// g · group + sgx / 8 unchanged (the same key-to-lane map, the same arithmetic, the same merge), so
// each head's out, gated and partials are attention_split's bit for bit. The heads' simdgroups load
// the same K and V rows at about the same time on the same core, so the rows come from memory about
// once instead of once per query head. (Measured against one simdgroup serving all three heads from
// registers: that ran slower wherever the threadgroups were few.)
kernel void attention_gqa0(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]],
                          device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                          uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    const uint hh = sgx / AD_SG, sgi = sgx % AD_SG;
    const uint h = tg2.x * p.group + hh, sp = tg2.y, g = tg2.x;
    const uint grp = lane >> 3, sub = lane & 7;
    const uint nf4 = p.d / 4;
    device const float4 *q4 = (device const float4 *)(A + p.q + h * p.d);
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
    for (uint j = j0 + sgi * 4 + grp; j < j1; j += AD_SG * 4) {
        const uint slot = j % p.cap;
        device const kv4_t *k4 = (device const kv4_t *)(KV + p.kbase + slot * p.kvd + g * p.d);
        device const kv4_t *v4 = (device const kv4_t *)(KV + p.vbase + slot * p.kvd + g * p.d);
        float s = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) s += dot(qv[i], float4(k4[idx]));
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
            if (idx < nf4) acc[i] = acc[i] * a + b * float4(v4[idx]);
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
            if (c < p.d) o[i] += tacc[(b0 + s) * 128 + c] * w;
        }
    }
    if (p.nsplit == 1) {
        for (uint i = 0; i < 4; ++i) {
            const uint c = lane + 32 * i;
            if (c < p.d) {
                const float out = o[i] / L;
                A[p.out + h * p.d + c] = out;
                A[p.gated + h * p.d + c] = out * sigmoid(A[p.gate + h * p.d + c]);
            }
        }
        return;
    }
    device float *pt = A + p.part + (h * p.nsplit + sp) * (p.d + 2);
    if (lane == 0) { pt[0] = M; pt[1] = L; }
    for (uint i = 0; i < 4; ++i) {
        const uint c = lane + 32 * i;
        if (c < p.d) pt[2 + c] = o[i];
    }
}

// The splits of each head (a simdgroup per head): out = Σ_s acc_s e^(m_s − M) / Σ_s l_s e^(m_s − M).
kernel void attention_merge(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]],
                            uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float *pt = A + p.part + h * p.nsplit * (p.d + 2);
    float M = -INFINITY;
    for (uint s = lane; s < p.nsplit; s += 32) M = max(M, pt[s * (p.d + 2)]);
    M = simd_max(M);
    float L = 0.0f, o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // Split s's l and values loaded into registers before its arithmetic, not each inside the `if` that uses
    // it (10.64 -> 10.37 ms at 40k); the same expressions, the same bits.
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

// Z1: attention_merge as it was before Z1's E5 (INKPOT_ATTN=gqa0 runs it with attention_gqa0).
kernel void attention_merge0(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]],
                            uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float *pt = A + p.part + h * p.nsplit * (p.d + 2);
    float M = -INFINITY;
    for (uint s = 0; s < p.nsplit; ++s) M = max(M, pt[s * (p.d + 2)]);
    float L = 0.0f, o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0; s < p.nsplit; ++s) {
        const float ms = pt[s * (p.d + 2)];
        const float w = ms == -INFINITY ? 0.0f : exp(ms - M);
        L += pt[s * (p.d + 2) + 1] * w;
        for (uint i = 0; i < 4; ++i) {
            const uint c = lane + 32 * i;
            if (c < p.d) o[i] += pt[s * (p.d + 2) + 2 + c] * w;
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

// A weighted RMS norm and a BF16 GEMV of its output (the MLP norm and the router): every threadgroup
// forms the norm factor as rms_norm does, threadgroup 0 writes x = w · (src · n) (w13 and the checks
// read it), and each row's dot takes x on the fly, as gemv_bf16.
struct NormGemvP { uint d, rows, src, x, y; float eps; };

kernel void norm_gemv(constant NormGemvP &p [[buffer(0)]], device float *A [[buffer(1)]],
                      device const ushort *W [[buffer(2)]], device const ushort *wn [[buffer(3)]], TG_IDS) {
    threadgroup float sh[33];
    device const float *x = A + p.src;
    float ss = 0.0f;
    for (uint c = tid; c < p.d; c += ntg) ss += x[c] * x[c];
    const float n = 1.0f / sqrt(tg_sum(ss, sh, sgi, nsg, lane) / float(p.d) + p.eps);
    if (tg == 0) {
        for (uint c = tid; c < p.d; c += ntg) A[p.x + c] = bf(wn[c]) * (x[c] * n);
    }
    const uint r = tg * nsg + sgi;
    if (r >= p.rows) return;
    device const uint4 *w = (device const uint4 *)(W + ulong(r) * p.d);
    device const float4 *x4 = (device const float4 *)x;
    device const uint2 *wn4 = (device const uint2 *)wn;
    float acc = 0.0f;
    const uint n8 = p.d / 8;
    for (uint c = lane; c < n8; c += 32) {
        const uint4 v = w[c];
        const float4 a = bf16x4(wn4[2 * c]) * (x4[2 * c] * n), b = bf16x4(wn4[2 * c + 1]) * (x4[2 * c + 1] * n);
        acc += dot(bf16x4(v.xy), a) + dot(bf16x4(v.zw), b);
    }
    acc = simd_sum(acc);
    if (lane == 0) A[p.y + r] = acc;
}
