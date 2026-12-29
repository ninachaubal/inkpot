// ---------------------------------------------------------------------------------------------
// inkpot M2: batched prefill. A chunk of T positions goes through each visit together, so each
// weight is read once per chunk: dense GEMMs over the chunk's rows, the experts grouped so each
// chosen expert's matrices are read once for every row that routed to it, attention over the chunk
// and the cached keys. Appended to inkpot.metal (its helpers and structs are in scope) and compiled
// with it, MTLMathModeSafe.
//
// Written for inkpot from docs/MODEL.md, the decode kernels above and the simdgroup-matrix lane
// layout that `inkpot flops` checks on the device; no other engine's source was opened.
//
// Layout: an activation is a T-row block in the prefill arena, row t of a slot at off + t·n. Every
// per-row kernel does the decode kernel's arithmetic in the decode kernel's order (same threads per
// row, same reductions), so its output equals the decode path's bit for bit on the same input. The
// GEMMs and attention sum in another order (8×8 simdgroup matrix products): that, and only that, is
// where the batched path may differ from decoding token by token.

// (Grid attributes must all be vectors of one size: the thread index is the linear one, and the
// threadgroup's size is a uint2 whose x is the 1-D size.)
#define TG2_IDS uint2 tg2 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint2 ntg2 [[threads_per_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]], \
    uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// The (row, column) of thread_elements()[0] of a simdgroup 8×8 matrix in `lane` ([1] is the next
// column). Checked on the device by `inkpot flops` and by the GPU tests.
static inline uint mrow(uint lane) { return ((lane >> 2) & 4u) + ((lane >> 1) & 3u); }
static inline uint mcol(uint lane) { return (((lane >> 2) & 2u) << 1) + ((lane & 1u) << 1); }

// Fragments are held as each lane's two elements (float2) and made 8×8 matrices only to multiply:
// an array of 16 simdgroup matrices does not stay in registers (`inkpot flops`: 0.36 TFLOP/s for
// the same loop that runs at 4.7 with float2 accumulators).
static inline float2 fget(thread simdgroup_float8x8 &m) { return *(thread float2 *)&m.thread_elements(); }
static inline void fset(thread simdgroup_float8x8 &m, float2 v) { *(thread float2 *)&m.thread_elements() = v; }
static inline float2 fload(threadgroup const float *src, uint ld, bool tr) {
    simdgroup_float8x8 m;
    simdgroup_load(m, src, ld, ulong2(0, 0), tr);
    return fget(m);
}
static inline float2 fload_dev(device const float *src, uint ld) {
    simdgroup_float8x8 m;
    simdgroup_load(m, src, ld);
    return fget(m);
}
// c += a · b on 8×8 fragments.
static inline void fmma(thread float2 &c, float2 a, float2 b) {
    simdgroup_float8x8 ma, mb, mc;
    fset(ma, a);
    fset(mb, b);
    fset(mc, c);
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    c = fget(mc);
}

// ---------------------------------------------------------------------------------------------
// Per-row kernels (a threadgroup or a thread per row, as their decode twins).

// The embedding of T tokens (I[tok + t]); as `embed`, one threadgroup per row.
kernel void pf_embed(constant EmbedP &p [[buffer(0)]], device float *A [[buffer(1)]],
                     device const ushort *E [[buffer(2)]], device const ushort *w [[buffer(3)]],
                     device const uint *I [[buffer(8)]], TG_IDS) {
    threadgroup float s[33];
    device const ushort *row = E + ulong(I[p.tok + tg]) * p.d;
    device float *out = A + p.out + tg * p.d;
    float ss = 0.0f;
    for (uint c = tid; c < p.d; c += ntg) { const float x = bf(row[c]); ss += x * x; }
    const float n = 1.0f / sqrt(tg_sum(ss, s, sgi, nsg, lane) / float(p.d) + p.eps);
    for (uint c = tid; c < p.d; c += ntg) out[c] = bf(w[c]) * (bf(row[c]) * n);
}

// RMS norms as `rms_norm`, job j = tg2.x (≤ 4), row tg2.y; job j's row r is at src[j] + r·ss[j],
// written to dst[j] + r·ds[j].
struct PfNormP { uint d; float eps; uint weighted; uint src[4]; uint dst[4]; uint ss[4]; uint ds[4]; };

kernel void pf_rms_norm(constant PfNormP &p [[buffer(0)]], device float *A [[buffer(1)]],
                        device const ushort *w0 [[buffer(2)]], device const ushort *w1 [[buffer(3)]],
                        device const ushort *w2 [[buffer(4)]], device const ushort *w3 [[buffer(5)]], TG2_IDS) {
    threadgroup float s[33];
    const uint j = tg2.x, r = tg2.y, ntg = ntg2.x;
    device const ushort *w = j == 0 ? w0 : (j == 1 ? w1 : (j == 2 ? w2 : w3));
    const bool weighted = (p.weighted >> j) & 1u;
    device const float *x = A + p.src[j] + r * p.ss[j];
    device float *y = A + p.dst[j] + r * p.ds[j];
    float ss = 0.0f;
    for (uint c = tid; c < p.d; c += ntg) ss += x[c] * x[c];
    const float n = 1.0f / sqrt(tg_sum(ss, s, sgi, nsg, lane) / float(p.d) + p.eps);
    for (uint c = tid; c < p.d; c += ntg) {
        const float v = x[c] * n;
        y[c] = weighted ? bf(w[c]) * v : v;
    }
}

// The depth mix as `depth_mix`, query j = tg2.x, row tg2.y: sources at src[i] + r·d, out_j at
// out + r·ostride + j·d.
struct PfMixP { uint n, d, out, ostride; float scale; uint src[8]; };

kernel void pf_depth_mix(constant PfMixP &p [[buffer(0)]], device float *A [[buffer(1)]],
                         device const float *q0 [[buffer(2)]], device const float *q1 [[buffer(3)]],
                         device const float *q2 [[buffer(4)]], device const float *q3 [[buffer(5)]], TG2_IDS) {
    threadgroup float s[33];
    const uint j = tg2.x, r = tg2.y, ntg = ntg2.x;
    device const float *q = j == 0 ? q0 : (j == 1 ? q1 : (j == 2 ? q2 : q3));
    float lg[8];
    for (uint i = 0; i < p.n; ++i) {
        device const float *src = A + p.src[i] + r * p.d;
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
        for (uint i = 0; i < p.n; ++i) v = fma(e[i], A[p.src[i] + r * p.d + c], v);
        A[p.out + r * p.ostride + j * p.d + c] = v;
    }
}

// pf_depth_mix with all of a mix's queries (up to 4; nq = ostride / d) in one threadgroup per row
// (G1): each source is read once for every query. Each logit is pf_depth_mix's per-thread chain and
// tg_sum, each softmax and each output's fma chain over the sources the same: the same bits.
kernel void pf_depth_mix_q(constant PfMixP &p [[buffer(0)]], device float *A [[buffer(1)]],
                           device const float *q0 [[buffer(2)]], device const float *q1 [[buffer(3)]],
                           device const float *q2 [[buffer(4)]], device const float *q3 [[buffer(5)]], TG2_IDS) {
    threadgroup float s[33];
    const uint r = tg2.y, ntg = ntg2.x, nq = p.ostride / p.d;
    float lg[4][8];
    for (uint i = 0; i < p.n; ++i) {
        device const float *src = A + p.src[i] + r * p.d;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c = tid; c < p.d; c += ntg) {
            const float x = src[c];
            acc[0] += x * q0[c];
            if (nq > 1) acc[1] += x * q1[c];
            if (nq > 2) acc[2] += x * q2[c];
            if (nq > 3) acc[3] += x * q3[c];
        }
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            if (j < nq) lg[j][i] = tg_sum(acc[j], s, sgi, nsg, lane) * p.scale;
        }
    }
    float w[4][8];
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
        if (j >= nq) continue;
        float m = -INFINITY;
        for (uint i = 0; i < p.n; ++i) m = max(m, lg[j][i]);
        float e[8];
        float z = 0.0f;
        for (uint i = 0; i < p.n; ++i) { e[i] = exp(lg[j][i] - m); z += e[i]; }
        for (uint i = 0; i < p.n; ++i) w[j][i] = e[i] / z;
    }
    for (uint c = tid; c < p.d; c += ntg) {
        float x[8];
        for (uint i = 0; i < p.n; ++i) x[i] = A[p.src[i] + r * p.d + c];
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            if (j >= nq) continue;
            float v = 0.0f;
            for (uint i = 0; i < p.n; ++i) v = fma(w[j][i], x[i], v);
            A[p.out + r * p.ostride + j * p.d + c] = v;
        }
    }
}

// The controller's combination as `gate_combine`, a thread per element of rows × d; x and m with
// their own row strides.
struct PfGateP { uint d, rows, x, xs, m, ms, f, g, out; };

kernel void pf_gate(constant PfGateP &p [[buffer(0)]], device float *A [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.d) return;
    const uint r = gid / p.d, c = gid % p.d;
    A[p.out + gid] = (1.0f - safe_tanh(A[p.f + gid])) * A[p.x + r * p.xs + c] + safe_tanh(A[p.g + gid]) * A[p.m + r * p.ms + c];
}

// The short convolution as `short_conv` for rows × c: the window of row t is rows t−3..t of x, the
// state's rows (parity s_in) standing in for rows before the chunk. The state is advanced by
// `pf_conv_state` afterwards (it may be the same parity).
struct PfConvP { uint c, rows, x, y, s_in, resid, sum, has_resid; float div; };

static inline float conv_in(device const float *A, device const float *S, uint x, uint s_in, uint c, int r, uint ch) {
    return r >= 0 ? A[x + uint(r) * c + ch] : S[s_in + uint(r + 3) * c + ch];
}

kernel void pf_conv(constant PfConvP &p [[buffer(0)]], device float *A [[buffer(1)]],
                    device const ushort *w [[buffer(2)]], device const float *S [[buffer(9)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.c) return;
    const uint t = gid / p.c, ch = gid % p.c;
    const float x0 = conv_in(A, S, p.x, p.s_in, p.c, int(t) - 3, ch);
    const float x1 = conv_in(A, S, p.x, p.s_in, p.c, int(t) - 2, ch);
    const float x2 = conv_in(A, S, p.x, p.s_in, p.c, int(t) - 1, ch);
    const float xv = A[p.x + gid];
    device const ushort *tp = w + ch * 4;
    float s = 0.0f;
    s = fma(bf(tp[0]), x0, s);
    s = fma(bf(tp[1]), x1, s);
    s = fma(bf(tp[2]), x2, s);
    s = fma(bf(tp[3]), xv, s);
    const float y = (s + xv) / p.div;
    A[p.y + gid] = y;
    if (p.has_resid) A[p.sum + gid] = A[p.resid + gid] + y;
}

// The dynamic convolution as `dyn_conv` for rows × c (taps per row: dynw + t·heads·4).
struct PfDynP { uint c, heads, rows, x, dynw, y, s_in; float div; };

kernel void pf_dyn_conv(constant PfDynP &p [[buffer(0)]], device float *A [[buffer(1)]],
                        device const ushort *sw [[buffer(2)]], device const float *S [[buffer(9)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.c) return;
    const uint t = gid / p.c, ch = gid % p.c;
    const uint h = ch / (p.c / p.heads);
    float win[4];
    win[0] = conv_in(A, S, p.x, p.s_in, p.c, int(t) - 3, ch);
    win[1] = conv_in(A, S, p.x, p.s_in, p.c, int(t) - 2, ch);
    win[2] = conv_in(A, S, p.x, p.s_in, p.c, int(t) - 1, ch);
    win[3] = A[p.x + gid];
    float s = 0.0f;
    for (uint lag = 0; lag < 4; ++lag) {
        const float tap = bf(sw[lag * p.c + ch]) + A[p.dynw + t * p.heads * 4 + h * 4 + lag];
        s = fma(win[3 - lag], tap, s);
    }
    A[p.y + gid] = (s + win[3]) / p.div;
}

// The state after the chunk: the last three rows of [state (parity s_in), x rows 0..T−1], to parity
// s_out (a thread per channel reads all three before writing, so s_out may equal s_in).
struct PfStateP { uint c, rows, x, s_in, s_out; };

kernel void pf_conv_state(constant PfStateP &p [[buffer(0)]], device const float *A [[buffer(1)]],
                          device float *S [[buffer(9)]], uint ch [[thread_position_in_grid]]) {
    if (ch >= p.c) return;
    float v[3];
    for (uint i = 0; i < 3; ++i) {
        const uint w = p.rows + i;  // index in the window
        v[i] = w < 3 ? S[p.s_in + w * p.c + ch] : A[p.x + (w - 3) * p.c + ch];
    }
    for (uint i = 0; i < 3; ++i) S[p.s_out + i * p.c + ch] = v[i];
}

// Per-head rows as `rows_op` (rows = T × heads, a simdgroup each), arena to arena; τ per position
// from A[tau + r / heads] (τ = ~0: 1), the scale's row is r % heads.
struct PfRowsP { uint rows, d, heads, src, dst, mode, has_scale, tau, kv_round; float thr, eps; };

kernel void pf_rows_op(constant PfRowsP &p [[buffer(0)]], device float *A [[buffer(1)]],
                       device const ushort *scale [[buffer(2)]], TG_IDS) {
    const uint r = tg * nsg + sgi;
    if (r >= p.rows) return;
    device const float *x = A + p.src + r * p.d;
    device float *y = A + p.dst + r * p.d;
    const uint hr = r % p.heads;
    const float tau = p.tau == 0xffffffffu ? 1.0f : A[p.tau + r / p.heads];
    float v[4];
    float ss = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        const uint c = lane + 32 * i;
        float t = 0.0f;
        if (c < p.d) {
            t = x[c];
            if (p.mode == 0 && p.has_scale) t *= bf(scale[hr * p.d + c]);
        }
        v[i] = t;
        ss += t * t;
    }
    ss = simd_sum(ss);
    const float f = p.mode == 0 ? min(p.thr / (sqrt(ss) + 1e-6f), 1.0f) : 1.0f / sqrt(ss / float(p.d) + p.eps);
    for (uint i = 0; i < 4; ++i) {
        const uint c = lane + 32 * i;
        if (c < p.d) {
            float o = v[i] * f;
            if (p.mode == 0) o *= tau;
            y[c] = round_kv(o, p.kv_round);
        }
    }
}

// The chunk's keys and values (rows kc, vc of kvd) into the KV ring after its attention: rows t0..T
// (the last `cap` at most) to slots (pos0 + t) % cap. Exact copies (to half storage too: the rows
// were rounded to half by pf_rows_op).
struct PfCommitP { uint kvd, rows, t0, pos0, cap, kc, vc, kbase, vbase; };

kernel void pf_kv_commit(constant PfCommitP &p [[buffer(0)]], device const float *A [[buffer(1)]],
                         device kv_t *KV [[buffer(10)]], uint gid [[thread_position_in_grid]]) {
    const uint n = (p.rows - p.t0) * p.kvd;
    if (gid >= n) return;
    const uint t = p.t0 + gid / p.kvd, e = gid % p.kvd;
    const uint slot = (p.pos0 + t) % p.cap;
    KV[p.kbase + slot * p.kvd + e] = kv_t(A[p.kc + t * p.kvd + e]);
    KV[p.vbase + slot * p.kvd + e] = kv_t(A[p.vc + t * p.kvd + e]);
}

// The routing of each row as `route_topk`, a simdgroup per row: logits + t·ne, wts/ids/forced + t·k.
kernel void pf_route_topk(constant RouteP &p [[buffer(0)]], device float *A [[buffer(1)]],
                          device const float *bias [[buffer(2)]], device uint *I [[buffer(8)]],
                          uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float score[128];
    threadgroup float biased[128];
    threadgroup uint chosen[8];
    route_row(p, A, bias, I, p.logits + tg * p.ne, p.wts + tg * p.k, p.ids + tg * p.k, p.forced + tg * p.k, lane,
              score, biased, chosen);
}

// The experts' combination as in `experts_w2_*`: moe[t][c] = Σ_slot down[t][slot][c] · w[t][slot] in
// rank order, a thread per element.
struct PfCombP { uint d, k, rows, down, wts, out; };

kernel void pf_moe_combine(constant PfCombP &p [[buffer(0)]], device float *A [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.d) return;
    const uint t = gid / p.d, c = gid % p.d;
    float o = 0.0f;
    for (uint slot = 0; slot < p.k; ++slot) o += A[p.down + (t * p.k + slot) * p.d + c] * A[p.wts + t * p.k + slot];
    A[p.out + gid] = o;
}

// The relative bias tables of a chunk's rows as `bias_table` (G1): with d_rel = 16, a thread per four
// distances x..x+3 of one (row, head) row h, its 16 r values held in registers and proj read four BF16
// at a time. Each element is bias_table's fma chain over j = 0..15 in the same order: the same bits.
kernel void pf_bias16(constant BiasP &p [[buffer(0)]], device float *A [[buffer(1)]],
                      device const ushort *proj [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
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

// ---------------------------------------------------------------------------------------------
// The experts grouped. pf_moe_group (one threadgroup, a thread per expert) lists the chunk's T·k
// assignments a = t·k + slot by expert, in increasing a (I[list..]), and cuts each expert's run into
// tiles of `bm`: I[tiles + 3i] = (expert, start in the list, rows); I[ntiles_at] = the tile count.
struct PfGroupP { uint n, ne, bm, ids, list, tiles, ntiles_at; };

kernel void pf_moe_group(constant PfGroupP &p [[buffer(0)]], device uint *I [[buffer(8)]],
                         uint tid [[thread_position_in_threadgroup]]) {
    threadgroup uint cnt[128], off[128], toff[128];
    uint c = 0;
    if (tid < p.ne) {
        for (uint a = 0; a < p.n; ++a) c += I[p.ids + a] == tid ? 1u : 0u;
        cnt[tid] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint o = 0, to = 0;
        for (uint e = 0; e < p.ne; ++e) {
            off[e] = o;
            toff[e] = to;
            o += cnt[e];
            to += (cnt[e] + p.bm - 1) / p.bm;
        }
        I[p.ntiles_at] = to;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= p.ne) return;
    uint w = off[tid];
    for (uint a = 0; a < p.n; ++a) {
        if (I[p.ids + a] == tid) I[p.list + w++] = a;
    }
    for (uint j = 0; j * p.bm < c; ++j) {
        const uint t = toff[tid] + j;
        I[p.tiles + 3 * t] = tid;
        I[p.tiles + 3 * t + 1] = off[tid] + j * p.bm;
        I[p.tiles + 3 * t + 2] = min(p.bm, c - j * p.bm);
    }
}

// pf_moe_group as a parallel stable counting sort (G1, the kernel audit's F8), one threadgroup of 1024
// threads: simdgroup s owns a contiguous range of the assignments and counts them per expert; a scan
// in (expert, simdgroup) order gives each (simdgroup, expert) its first place; then each simdgroup
// places its assignments 32 at a time in order, equal experts ranked by lane. So every expert's run
// is in increasing a, as pf_moe_group's: the same list and tiles, entry for entry (ne <= 128).
kernel void pf_moe_group_par(constant PfGroupP &p [[buffer(0)]], device uint *I [[buffer(8)]],
                             uint tid [[thread_position_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint cnt[32 * 128];  // [simdgroup][expert]: counts, then cursors
    threadgroup uint tot[128], eoff[128], toff[128];
    for (uint i = tid; i < 32 * 128; i += 1024) atomic_store_explicit(&cnt[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint per = ((p.n + 31) / 32 + 31) / 32 * 32;
    const uint a0 = min(sgi * per, p.n), a1 = min(a0 + per, p.n);
    for (uint a = a0 + lane; a < a1; a += 32) {
        const uint x = I[p.ids + a];
        if (x < p.ne) atomic_fetch_add_explicit(&cnt[sgi * 128 + x], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.ne) {
        uint t = 0;
        for (uint s = 0; s < 32; ++s) t += atomic_load_explicit(&cnt[s * 128 + tid], memory_order_relaxed);
        tot[tid] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint o = 0, to = 0;
        for (uint e = 0; e < p.ne; ++e) {
            eoff[e] = o;
            toff[e] = to;
            o += tot[e];
            to += (tot[e] + p.bm - 1) / p.bm;
        }
        I[p.ntiles_at] = to;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.ne) {
        uint c = eoff[tid];
        for (uint s = 0; s < 32; ++s) {
            const uint k = atomic_load_explicit(&cnt[s * 128 + tid], memory_order_relaxed);
            atomic_store_explicit(&cnt[s * 128 + tid], c, memory_order_relaxed);
            c += k;
        }
        const uint n = tot[tid];
        for (uint j = 0; j * p.bm < n; ++j) {
            const uint t = toff[tid] + j;
            I[p.tiles + 3 * t] = tid;
            I[p.tiles + 3 * t + 1] = eoff[tid] + j * p.bm;
            I[p.tiles + 3 * t + 2] = min(p.bm, n - j * p.bm);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = a0; b < a1; b += 32) {
        const uint a = b + lane;
        const uint x = a < a1 ? I[p.ids + a] : 0xffffffffu;
        uint rank = 0, same = 0;
        for (uint k = 0; k < 32; ++k) {
            const uint xk = simd_shuffle(x, ushort(k));
            if (xk == x) {
                ++same;
                if (k < lane) ++rank;
            }
        }
        const bool ok = x < p.ne;
        const uint base = ok ? atomic_load_explicit(&cnt[sgi * 128 + x], memory_order_relaxed) : 0u;
        if (ok) I[p.list + base + rank] = a;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (ok && rank + 1 == same) atomic_store_explicit(&cnt[sgi * 128 + x], base + same, memory_order_relaxed);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------
// GEMMs on simdgroup 8×8 matrices: Y[m][n] = Σ_k X[m][k] · W[n][k], X f32 rows, W one matrix of the
// file (BF16, or an expert's NVFP4 / MXFP8 rows decoded into threadgroup memory as the decode
// kernels decode them), f32 accumulators. A threadgroup of four simdgroups computes a BM × BN tile,
// K in steps of BK staged in threadgroup memory (rows padded to BK + 4 floats).

#define GK 32
#define GKP 36

// Dense, BF16: `gemm_tile` below (a 64 × 64 tile, simdgroups 2 × 2 of 32 × 32, W transposed into
// threadgroup memory as it is widened). Grid (M tiles, N tiles): the M tiles of one block of W run
// together, so each W block is read from memory about once. cap > 0: y = tanh(y / cap) · cap (the head).
struct PfGemmP { uint M, N, K, x, ldx, y, ldy; float cap; };

// The experts: a tile of up to 32 assignments of one expert × 128 rows of its matrix, simdgroups
// 1 × 4 of 32 × 32; grid (N tiles, expert tiles), so one tile's rows stay hot while the 18 blocks of
// the matrix stream past. w13 rows alternate gate, up: the epilogue stages the tile and writes
// act[list position][j] = swiglu(gate, up) for its 64 j. w2 reads act in list order and writes
// down[assignment][r] (assignment = t·k + slot), which `pf_moe_combine` sums in rank order.
struct PfExpP { uint rows, cols, inter, k, x, act, down, list, tiles, ntiles_at; float gc, uc; };

#define EM 32
#define EN 128

// The raw bits of one weight row's BK = 32 elements from k0 (prefetched into registers, decoded into
// threadgroup memory a step later): NVFP4 one uint4 of codes and two E4M3 scales; MXFP8 two uint4 of
// values and one E8M0 scale.
struct WRaw { uint4 v, u; uint sc; };

template <uint FMT>
static inline WRaw wraw_load(device const uchar *data, device const uchar *scales, ulong rr, uint cols, uint k0) {
    WRaw w;
    if (FMT == 0) {
        w.v = *(device const uint4 *)(data + rr * (cols / 2) + k0 / 2);
        w.u = uint4(0u);
        w.sc = uint(*(device const ushort *)(scales + rr * (cols / 16) + k0 / 16));
    } else {
        device const uint4 *v4 = (device const uint4 *)(data + rr * cols + k0);
        w.v = v4[0];
        w.u = v4[1];
        w.sc = uint(scales[rr * (cols / 32) + k0 / 32]);
    }
    return w;
}

// MXFP8 4-byte decode delegates to branchless half2 mx_dec4 (zero constant-cache gathers, exact on all 256 codes).
static inline float4 mx_dec4t(uint w, float s) {
    return mx_dec4(w, s);
}

template <uint FMT>
static inline void wraw_decode(WRaw w, float g, threadgroup float *dst) {
    threadgroup float4 *o = (threadgroup float4 *)dst;
    if (FMT == 0) {
        const float2 sc = e4m3_pair(w.sc) * g;
        float4 a, b;
        nv_dec8(w.v.x, sc.x, a, b); o[0] = a; o[1] = b;
        nv_dec8(w.v.y, sc.x, a, b); o[2] = a; o[3] = b;
        nv_dec8(w.v.z, sc.y, a, b); o[4] = a; o[5] = b;
        nv_dec8(w.v.w, sc.y, a, b); o[6] = a; o[7] = b;
    } else {
        const float s = e8m0(w.sc);
        o[0] = mx_dec4t(w.v.x, s); o[1] = mx_dec4t(w.v.y, s); o[2] = mx_dec4t(w.v.z, s); o[3] = mx_dec4t(w.v.w, s);
        o[4] = mx_dec4t(w.u.x, s); o[5] = mx_dec4t(w.u.y, s); o[6] = mx_dec4t(w.u.z, s); o[7] = mx_dec4t(w.u.w, s);
    }
}

// FMT 0: NVFP4 (codes, E4M3 scales, gs); 1: MXFP8 (values, E8M0 scales). W2: the down projection.
// The next step's X rows and weight bits are loaded into registers before this step's products.
template <uint FMT, bool W2, uint EMT>
static inline void experts_tile(constant PfExpP &p, device float *A, device const uchar *data, device const uchar *scales,
                                device const float *gs, device const uint *I, uint2 tgp, uint tid, uint sgi, uint lane,
                                threadgroup float *xs, threadgroup float *ws) {
    if (tgp.y >= I[p.ntiles_at]) return;
    const uint e = I[p.tiles + 3 * tgp.y], start = I[p.tiles + 3 * tgp.y + 1], cnt = I[p.tiles + 3 * tgp.y + 2];
    const uint n0 = tgp.x * EN;
    const uint sn = sgi * 32;
    // Only the 8-row blocks the tile has rows in (an expert with few rows in the chunk).
    const uint nb = (cnt + 7) / 8;
    const float g = FMT == 0 ? gs[e] : 0.0f;
    // This thread's X float4s a step (rows of the tile) and its weight row (n0 + tid).
    constexpr uint XU = EMT * 8 / 128, MB = EMT / 8;
    uint xsrc[XU];
    bool xok[XU];
#pragma unroll
    for (uint u = 0; u < XU; ++u) {
        const uint i = tid + 128 * u, r = i >> 3;
        xok[u] = i < nb * 64 && r < cnt;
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
    float2 acc[MB][4];
#pragma unroll
    for (uint i = 0; i < MB; ++i)
#pragma unroll
        for (uint j = 0; j < 4; ++j) acc[i][j] = float2(0.0f);
    for (uint k0 = 0; k0 < p.cols; k0 += GK) {
#pragma unroll
        for (uint u = 0; u < XU; ++u) {
            const uint i = tid + 128 * u;
            if (i < nb * 64) *(threadgroup float4 *)(xs + (i >> 3) * GKP + (i & 7) * 4) = xr[u];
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
#pragma unroll
        for (uint kk = 0; kk < GK; kk += 8) {
            float2 b[4];
#pragma unroll
            for (uint j = 0; j < 4; ++j) b[j] = fload(ws + (sn + 8 * j) * GKP + kk, GKP, true);
#pragma unroll
            for (uint i = 0; i < MB; ++i) {
                if (i < nb) {
                    const float2 a = fload(xs + 8 * i * GKP + kk, GKP, false);
#pragma unroll
                    for (uint j = 0; j < 4; ++j) fmma(acc[i][j], a, b[j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint er = mrow(lane), ec = mcol(lane);
    if (W2) {
        for (uint i = 0; i < MB; ++i) {
            const uint r = 8 * i + er;
            if (r >= cnt) continue;
            device float *y = A + p.down + I[p.list + start + r] * p.rows;
            for (uint j = 0; j < 4; ++j) {
                const uint n = n0 + sn + 8 * j + ec;
                const float2 v = acc[i][j];
                if (n < p.rows) y[n] = v[0];
                if (n + 1 < p.rows) y[n + 1] = v[1];
            }
        }
    } else {
        // ec is even, so each lane holds a (gate, up) pair: rows n, n + 1 of w13 = gate, up of j = n / 2.
        for (uint i = 0; i < MB; ++i) {
            const uint r = 8 * i + er;
            if (r >= cnt) continue;
            device float *y = A + p.act + (start + r) * p.inter;
            for (uint j = 0; j < 4; ++j) {
                const uint n = n0 + sn + 8 * j + ec;
                const float2 v = acc[i][j];
                if (n + 1 < p.rows) y[n / 2] = swiglu(v[0], v[1], p.gc, p.uc);
            }
        }
    }
}

#define EXPERT_KERNEL(name, FMT, W2, EMT)                                                                    \
kernel void name(constant PfExpP &p [[buffer(0)]], device float *A [[buffer(1)]],                            \
                 device const uchar *data [[buffer(2)]], device const uchar *scales [[buffer(3)]],           \
                 device const float *gs [[buffer(4)]], device const uint *I [[buffer(8)]],                   \
                 uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],       \
                 uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {     \
    threadgroup float xs[EMT * GKP];                                                                         \
    threadgroup float ws[EN * GKP];                                                                          \
    experts_tile<FMT, W2, EMT>(p, A, data, scales, gs, I, tgp, tid, sgi, lane, xs, ws);                      \
}
EXPERT_KERNEL(pf_w13_nvfp4, 0, false, EM)
EXPERT_KERNEL(pf_w13_mxfp8, 1, false, EM)
EXPERT_KERNEL(pf_w2_nvfp4, 0, true, EM)
EXPERT_KERNEL(pf_w2_mxfp8, 1, true, EM)

// ---------------------------------------------------------------------------------------------
// Attention for the chunk (mlx-lm `Attention._attend` over T queries at once): a threadgroup per
// (32 queries, head), four simdgroups of 8 query rows. Keys go in blocks of 16, staged in
// threadgroup memory for the four: positions before the chunk from the KV ring (slot j % cap), the
// chunk's own from its rows kc, vc (the ring takes them after, `pf_kv_commit`). Per row, an online
// softmax that starts from the sink logit (m = sink, l = 1, as the decode kernel's): score =
// q·k · scale + bias[t][h][pos − j] (pos − j < R), keys outside lo(pos)..pos masked; out = Σ p·v / l;
// gated = out · sigmoid(gate). D: the head size.
struct PfAttnP { uint heads, group, kvd, R, window, rows, pos0, cap, q, bias, sinks, gate, gated, kc, vc, kbase, vbase; float scale; };

#define AQ 32
#define AK 16

template <uint D>
static inline void attention_tile(constant PfAttnP &p, device float *A, device const kv_t *KV, uint2 tgp, uint tid,
                                  uint ntg, uint sgi, uint lane, threadgroup float *ks, threadgroup float *vs) {
    constexpr uint DP = D + 4, DT = D / 8;
    const bool gqa_tg = (ntg == 128u * p.group);
    const uint g = gqa_tg ? tgp.y : (tgp.y / p.group);
    const uint h = gqa_tg ? (g * p.group + (sgi >> 2)) : tgp.y;
    const uint sg4 = gqa_tg ? (sgi & 3u) : sgi;
    const uint t0 = tgp.x * AQ, r0 = t0 + sg4 * 8;
    const uint er = mrow(lane), ec = mcol(lane);
    const uint row = r0 + er;
    const bool row_ok = row < p.rows;
    const uint pos = p.pos0 + row;
    const uint lo = (p.window > 0 && pos + 1 > p.window) ? pos + 1 - p.window : 0;
    // The threadgroup's key range: the first row's lo to the last row.
    const uint last = min(t0 + AQ, p.rows) - 1;
    const uint pos_first = p.pos0 + t0, pos_last = p.pos0 + last;
    const uint lo_tg = (p.window > 0 && pos_first + 1 > p.window) ? pos_first + 1 - p.window : 0;
    // This simdgroup's rows (for skipping blocks it does not see).
    const uint sg_first = p.pos0 + r0, sg_last = p.pos0 + min(r0 + 7, last);
    const uint sg_lo = (p.window > 0 && sg_first + 1 > p.window) ? sg_first + 1 - p.window : 0;
    const bool sg_any = r0 < p.rows;

    // Rows past T (to the block's 32) are in the slot (it has a multiple of 32 rows) and never stored.
    float2 qm[DT], om[DT];
#pragma unroll
    for (uint i = 0; i < DT; ++i) {
        qm[i] = fload_dev(A + p.q + (r0 * p.heads + h) * D + 8 * i, p.heads * D);
        om[i] = float2(0.0f);
    }
    float m = row_ok ? A[p.sinks + row * p.heads + h] : 0.0f;
    float l = 1.0f;
    device const float *bias = A + p.bias + (min(row, p.rows - 1) * p.heads + h) * p.R;

    for (uint jb = lo_tg / AK * AK; jb <= pos_last; jb += AK) {
        // Stage 16 keys and values (D floats each) for the threadgroup.
        for (uint i = tid; i < AK * D / 4; i += ntg) {
            const uint kr = i / (D / 4), c = (i % (D / 4)) * 4;
            const uint j = jb + kr;
            float4 kv = float4(0.0f), vv = float4(0.0f);
            if (j >= lo_tg && j <= pos_last) {
                if (j >= p.pos0) {
                    const uint o = (j - p.pos0) * p.kvd + g * D + c;
                    kv = *(device const float4 *)(A + p.kc + o);
                    vv = *(device const float4 *)(A + p.vc + o);
                } else {
                    const uint o = (j % p.cap) * p.kvd + g * D + c;
                    kv = float4(*(device const kv4_t *)(KV + p.kbase + o));
                    vv = float4(*(device const kv4_t *)(KV + p.vbase + o));
                }
            }
            *(threadgroup float4 *)(ks + kr * DP + c) = kv;
            *(threadgroup float4 *)(vs + kr * DP + c) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_any && jb <= sg_last && jb + AK > sg_lo) {
            float2 s[2];
#pragma unroll
            for (uint jt = 0; jt < 2; ++jt) {
                s[jt] = float2(0.0f);
#pragma unroll
                for (uint i = 0; i < DT; ++i) fmma(s[jt], qm[i], fload(ks + 8 * jt * DP + 8 * i, DP, true));
            }
            float val[4];
            float mx = -INFINITY;
#pragma unroll
            for (uint jt = 0; jt < 2; ++jt) {
                const float2 sv = s[jt];
#pragma unroll
                for (uint e = 0; e < 2; ++e) {
                    const uint j = jb + 8 * jt + ec + e;
                    float v = -INFINITY;
                    if (row_ok && j <= pos && j >= lo) {
                        v = sv[e] * p.scale;
                        const uint dist = pos - j;
                        if (dist < p.R) v += bias[dist];
                    }
                    val[2 * jt + e] = v;
                    mx = max(mx, v);
                }
            }
            mx = max(mx, simd_shuffle_xor(mx, 1));
            mx = max(mx, simd_shuffle_xor(mx, 8));
            const float mn = max(m, mx);
            const float alpha = exp(m - mn);
            float sum = 0.0f;
#pragma unroll
            for (uint jt = 0; jt < 2; ++jt) {
#pragma unroll
                for (uint e = 0; e < 2; ++e) {
                    const float v = val[2 * jt + e];
                    const float pe = v == -INFINITY ? 0.0f : exp(v - mn);
                    s[jt][e] = pe;
                    sum += pe;
                }
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            l = l * alpha + sum;
            m = mn;
#pragma unroll
            for (uint i = 0; i < DT; ++i) {
                om[i] *= alpha;
#pragma unroll
                for (uint jt = 0; jt < 2; ++jt) fmma(om[i], s[jt], fload(vs + 8 * jt * DP + 8 * i, DP, false));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!row_ok) return;
    const uint base = (row * p.heads + h) * D;
    for (uint i = 0; i < DT; ++i) {
        const float2 ov = om[i];
        for (uint e = 0; e < 2; ++e) {
            const uint c = 8 * i + ec + e;
            const float out = ov[e] / l;
            A[p.gated + base + c] = out * sigmoid(A[p.gate + base + c]);
        }
    }
}

#define ATTN_KERNEL(D)                                                                                       \
kernel void pf_attention_##D(constant PfAttnP &p [[buffer(0)]], device float *A [[buffer(1)]],               \
                             device const kv_t *KV [[buffer(10)]], uint2 tgp [[threadgroup_position_in_grid]], \
                             uint tid [[thread_index_in_threadgroup]], uint2 ntg [[threads_per_threadgroup]], \
                             uint sgi [[simdgroup_index_in_threadgroup]],                                    \
                             uint lane [[thread_index_in_simdgroup]]) {                                      \
    threadgroup float ks[AK * (D + 4)];                                                                      \
    threadgroup float vs[AK * (D + 4)];                                                                      \
    attention_tile<D>(p, A, KV, tgp, tid, ntg.x, sgi, lane, ks, vs);                                         \
}
ATTN_KERNEL(128)
ATTN_KERNEL(16)

// ---------------------------------------------------------------------------------------------
// GEMM shapes under trial (`inkpot flops --gemm`): BM × BN tiles, WM × WN simdgroups, K in steps of
// BK; the next step's device loads are issued into registers before this step's products, so they
// are in flight while the simdgroups multiply. Every shape accumulates along k in the same order
// (8 at a time, increasing), so they all give the same bits.
template <uint BM, uint BN, uint BK, uint WM, uint WN, uint LOAD>
static inline void gemm_tile(constant PfGemmP &p, device float *A, device const ushort *W, uint2 tgp, uint tid, uint sgi,
                             uint lane, threadgroup float *xs, threadgroup float *ws) {
    constexpr uint NT = 32 * WM * WN, BKP = BK + 4, BNP = BN + 4;
    constexpr uint TM = BM / WM, TN = BN / WN, FM = TM / 8, FN = TN / 8;
    constexpr uint XN = BM * BK / 4, WN8 = BN * BK / 8;
    constexpr uint XV = (XN + NT - 1) / NT, WV = (WN8 + NT - 1) / NT;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint sm = (sgi / WN) * TM, sn = (sgi % WN) * TN;
    float2 acc[FM][FN];
    #pragma unroll
    for (uint i = 0; i < FM; ++i)
        #pragma unroll
        for (uint j = 0; j < FN; ++j) acc[i][j] = float2(0.0f);
    float4 xr[XV];
    uint4 wr[WV];
    #pragma unroll
    for (uint u = 0; u < XV; ++u) {
        const uint i = tid + u * NT, r = i / (BK / 4), c = (i % (BK / 4)) * 4;
        const uint m = m0 + r, k = c;
        xr[u] = (i < XN && m < p.M && k < p.K) ? *(device const float4 *)(A + p.x + ulong(m) * p.ldx + k) : float4(0.0f);
    }
    #pragma unroll
    for (uint u = 0; u < WV; ++u) {
        const uint i = tid + u * NT, r = i / (BK / 8), c = (i % (BK / 8)) * 8;
        const uint n = n0 + r, k = c;
        wr[u] = (i < WN8 && n < p.N && k < p.K) ? *(device const uint4 *)(W + ulong(n) * p.K + k) : uint4(0u);
    }
    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        #pragma unroll
        for (uint u = 0; u < XV ; ++u) {
            const uint i = tid + u * NT, r = i / (BK / 4), c = (i % (BK / 4)) * 4;
            if (i < XN) *(threadgroup float4 *)(xs + r * BKP + c) = xr[u];
        }
        #pragma unroll
        for (uint u = 0; u < WV ; ++u) {
            const uint i = tid + u * NT, r = i / (BK / 8), c = (i % (BK / 8)) * 8;
            if (i < WN8) {
                const float4 lo = bf16x4(wr[u].xy), hi = bf16x4(wr[u].zw);
                if (LOAD == 2) {
                    #pragma unroll
                    for (uint e = 0; e < 4; ++e) { ws[(c + e) * BNP + r] = lo[e]; ws[(c + 4 + e) * BNP + r] = hi[e]; }
                } else {
                    *(threadgroup float4 *)(ws + r * BKP + c) = lo;
                    *(threadgroup float4 *)(ws + r * BKP + c + 4) = hi;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k1 = k0 + BK;
        if (k1 < p.K ) {
            #pragma unroll
            for (uint u = 0; u < XV; ++u) {
                const uint i = tid + u * NT, r = i / (BK / 4), c = (i % (BK / 4)) * 4;
                const uint m = m0 + r, k = k1 + c;
                xr[u] = (i < XN && m < p.M && k < p.K) ? *(device const float4 *)(A + p.x + ulong(m) * p.ldx + k) : float4(0.0f);
            }
            #pragma unroll
            for (uint u = 0; u < WV; ++u) {
                const uint i = tid + u * NT, r = i / (BK / 8), c = (i % (BK / 8)) * 8;
                const uint n = n0 + r, k = k1 + c;
                wr[u] = (i < WN8 && n < p.N && k < p.K) ? *(device const uint4 *)(W + ulong(n) * p.K + k) : uint4(0u);
            }
        }
#pragma unroll
        for (uint kk = 0; kk < BK; kk += 8) {
            float2 a[FM], b[FN];
#pragma unroll
            for (uint i = 0; i < FM; ++i) a[i] = fload(xs + (sm + 8 * i) * BKP + kk, BKP, false);
#pragma unroll
            for (uint j = 0; j < FN; ++j) b[j] = LOAD == 2 ? fload(ws + kk * BNP + sn + 8 * j, BNP, false) : fload(ws + (sn + 8 * j) * BKP + kk, BKP, true);
#pragma unroll
            for (uint i = 0; i < FM; ++i)
#pragma unroll
                for (uint j = 0; j < FN; ++j) fmma(acc[i][j], a[i], b[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint er = mrow(lane), ec = mcol(lane);
    #pragma unroll
    for (uint i = 0; i < FM; ++i) {
        const uint m = m0 + sm + 8 * i + er;
        if (m >= p.M) continue;
        device float *y = A + p.y + ulong(m) * p.ldy;
        #pragma unroll
        for (uint j = 0; j < FN; ++j) {
            const uint n = n0 + sn + 8 * j + ec;
            const float2 v = acc[i][j];
            #pragma unroll
            for (uint e = 0; e < 2; ++e) {
                if (n + e < p.N) y[n + e] = p.cap > 0.0f ? safe_tanh_div(v[e], p.cap) * p.cap : v[e];
            }
        }
    }
}

#define GEMM_SHAPE(name, BM, BN, BK, WM, WN, LOAD)                                                          \
[[kernel, max_total_threads_per_threadgroup(32 * WM * WN)]] void name(constant PfGemmP &p [[buffer(0)]], device float *A [[buffer(1)]],                          \
                 device const ushort *W [[buffer(2)]], uint2 tgp [[threadgroup_position_in_grid]],          \
                 uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],     \
                 uint lane [[thread_index_in_simdgroup]]) {                                                 \
    threadgroup float xs[BM * (BK + 4)];                                                                    \
    threadgroup float ws[(BN + 4) * (BK + 4)];                                                              \
    gemm_tile<BM, BN, BK, WM, WN, LOAD>(p, A, W, tgp, tid, sgi, lane, xs, ws);                              \
}
GEMM_SHAPE(pf_gemm_bf16, 64, 64, 32, 2, 2, 2)
#ifdef INKPOT_PROBES
GEMM_SHAPE(pf_gemm_64x64k32_tr, 64, 64, 32, 2, 2, 0)
GEMM_SHAPE(pf_gemm_64x128k16, 64, 128, 16, 2, 4, 2)
GEMM_SHAPE(pf_gemm_32x64k32, 32, 64, 32, 1, 2, 2)
#endif
