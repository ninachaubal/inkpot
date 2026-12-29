// ---------------------------------------------------------------------------------------------
// Multi-row decode attention core probe: N rows of ONE stream (positions p .. p+N-1,
// one KV cache). Compiled after the engine's source (and Z1's probe, for its pure reads) in a library of the probe's
// own (gpu/z2.rs); never landed. Every row keeps the one-row kernel's grid, split, lane map and arithmetic for its
// own position, so its partials and output are R0's bits:
//   z2_gqa_body    attention_gqa's body (fused.metal, after Z1's E1), verbatim, with (g, sp) given;
//   z2p_one        that body at attention_gqa's grid: a copy of the one-row kernel (it must equal it, bits);
//   z2p_rows       ONE dispatch for the N rows: threadgroup (g, sp, n) is row n's own threadgroup (g, sp), with
//                  row n's AttnDP; the order of (g, sp, n) in the grid is ORDER (below);
//   z2p_merge_rows attention_merge's body (after Z1's E5), verbatim, for the N rows in one dispatch (h, n);
//   z2p_read_rows  a pure read of the rows' K and V (Z1's P5 w3: 8-B loads, a key's loads issued together), with
//                  z2p_rows's grid and order: the read alone, N times, sharing by cache or not.
//   z2p_r4_<N>     R4: ONE threadgroup for all N rows of a (g, sp) (attention_gqa's grid and threadgroup): each key's
//                  K and V loaded once into registers (E1's placement), the rows walked over it, each with its own
//                  q (threadgroup memory), sink, bias, mask, m, l and acc (registers), in the one-row kernel's
//                  expressions and order. Exact only where the rows share lo, nsplit and keys_per (the same
//                  key-to-lane map): the host uses it on such visits and R3b elsewhere. z2p_r4_<NR> with NR < N
//                  (round 3, "R4p"): the rows in groups of NR, a threadgroup a group, the groups as R3b's rows;
//                  z2p_r4q_<NR>: the same with each row's q in registers (as the one-row kernel), NR = 1 or 2.
// ORDER: 0 (R2) grid (g, sp + NS·n): all of row 0's threadgroups, then row 1's; 1 (R3a) grid (n + N·g, sp): the N
// rows of one (g, sp) adjacent along x; 2 (R3b) grid (g, n + N·sp): the N rows of one split adjacent along y, the KV
// heads along x; 3 (R3c) grid (sp, n + N·g): the N rows of a (g, sp) adjacent along y, the splits along x; 4 (R3d)
// a 1-D grid n + N·(g + hkv·sp): the N rows of a (g, sp) adjacent in a linear order; 6 grid (N, hkv·NS), n = x:
// the rows adjacent along x, the only thing along x; 7 grid (hkv·NS, N), n = y: the rows along y, NS·hkv apart in x;
// 8 + B grid (hkv, N·NS): blocks of B splits a row, a (g, sp)'s rows B apart along y (round 9).
struct Z2Rows { uint n, ns, order, hkv; AttnDP p[8]; };

static inline void z2_grid(constant Z2Rows &r, uint2 tg2, thread uint &g, thread uint &sp, thread uint &n) {
    if (r.order == 0) { g = tg2.x; sp = tg2.y % r.ns; n = tg2.y / r.ns; }
    else if (r.order == 1) { n = tg2.x % r.n; g = tg2.x / r.n; sp = tg2.y; }
    else if (r.order == 2) { g = tg2.x; n = tg2.y % r.n; sp = tg2.y / r.n; }
    else if (r.order == 3) { sp = tg2.x; n = tg2.y % r.n; g = tg2.y / r.n; }
    else if (r.order == 4) { n = tg2.x % r.n; const uint t = tg2.x / r.n; g = t % r.hkv; sp = t / r.hkv; }
    else if (r.order == 6) { n = tg2.x; g = tg2.y % r.hkv; sp = tg2.y / r.hkv; }
    else if (r.order == 7) { n = tg2.y; g = tg2.x % r.hkv; sp = tg2.x / r.hkv; }
    else {
        // order 8 + B: grid (hkv, N·NS), blocks of B splits a row: a (g, sp)'s rows B apart along y (B = 1: R3b).
        const uint B = r.order - 8, w = tg2.y % (B * r.n);
        g = tg2.x; n = w / B; sp = (tg2.y / (B * r.n)) * B + w % B;
    }
}

static inline void z2_gqa_body(constant AttnDP &p, device float *A, device const kv_t *KV, uint g, uint sp, uint sgx, uint lane,
                               threadgroup float *tm, threadgroup float *tl, threadgroup float *tacc) {
    const uint hh = sgx / AD_SG, sgi = sgx % AD_SG;
    const uint h = g * p.group + hh;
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

kernel void z2p_one(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]],
                    device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                    uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    z2_gqa_body(p, A, KV, tg2.x, tg2.y, sgx, lane, tm, tl, tacc);
}

kernel void z2p_rows(constant Z2Rows &r [[buffer(0)]], device float *A [[buffer(1)]],
                     device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                     uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    uint g, sp, n;
    z2_grid(r, tg2, g, sp, n);
    constant AttnDP &p = r.p[n];
    if (sp >= p.nsplit) return;
    z2_gqa_body(p, A, KV, g, sp, sgx, lane, tm, tl, tacc);
}

static inline void z2_merge_body(constant AttnDP &p, device float *A, uint h, uint lane) {
    device const float *pt = A + p.part + h * p.nsplit * (p.d + 2);
    float M = -INFINITY;
    for (uint s = 0; s < p.nsplit; ++s) M = max(M, pt[s * (p.d + 2)]);
    float L = 0.0f, o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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

// The rows' merges in one dispatch: threadgroup (h, n) is row n's attention_merge threadgroup h.
kernel void z2p_merge_rows(constant Z2Rows &r [[buffer(0)]], device float *A [[buffer(1)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constant AttnDP &p = r.p[tg.y];
    if (p.nsplit <= 1) return;
    z2_merge_body(p, A, tg.x, lane);
}

// A pure read of the rows' K and V with z2p_rows's grid and order (Z1's P5 w3 per threadgroup: P0's pattern, 8-B
// loads, a key's 8 loads issued together). The sum is stored only if it equals a value no sum takes.
kernel void z2p_read_rows(constant Z2Rows &r [[buffer(0)]], device float *A [[buffer(1)]],
                          device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                          uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint g, sp, n;
    z2_grid(r, tg2, g, sp, n);
    constant AttnDP &p = r.p[n];
    if (sp >= p.nsplit) return;
    const uint hh = sgx / AD_SG, sgi = sgx % AD_SG;
    const uint grp = lane >> 3, sub = lane & 7;
    const uint nf4 = p.d / 4;
    const uint j0 = p.lo + sp * p.keys_per, j1 = min(j0 + p.keys_per, p.pos + 1);
    const uint step = AD_SG * 4, stepm = step % p.cap;
    uint slot = (j0 + sgi * 4 + grp) % p.cap;
    float4 sum = float4(0.0f);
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
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) sum += float4(kr[i]) + float4(vr[i]);
        }
    }
    const float t = sum.x + sum.y + sum.z + sum.w;
    if (t == 1234567.0f) A[p.out + hh] = t;
}

// R4 (see the top): rows NR of one (g, sp) in one threadgroup of attention_gqa's shape, grid (hkv, nsplit). Every
// row's arithmetic is z2_gqa_body's for that row: the same lanes, keys, expressions and order; a row's update is
// skipped where its own loop would have ended; the reductions run row after row through the same threadgroup memory.
template <uint NR, bool QREG, bool SEL = false>
static inline void z2_r4_body(constant Z2Rows &r, device float *A, device const kv_t *KV, uint2 tg2, uint sgx, uint lane,
                              threadgroup float *tm, threadgroup float *tl, threadgroup float *tacc, threadgroup float *tq) {
    // Rows in groups of NR: threadgroup (g, gi + ng·sp) takes rows gi·NR .. gi·NR + NR − 1 (ng = r.n / NR groups; NR = N:
    // one group, grid (hkv, nsplit)). The groups of a (g, sp) are adjacent along y, as R3b's rows.
    const uint ng = r.n / NR, gi = tg2.y % ng;
    constant AttnDP *rp = r.p + gi * NR;
    constant AttnDP &p0 = rp[0];
    const uint hh = sgx / AD_SG, sgi = sgx % AD_SG;
    const uint g = tg2.x, sp = tg2.y / ng;
    const uint h = g * p0.group + hh;
    const uint grp = lane >> 3, sub = lane & 7;
    const uint nf4 = p0.d / 4;
    const uint tid = sgx * 32 + lane, ntg = AD_SG * 32 * p0.group;
    // QREG: each row's q in registers, as the one-row kernel holds it (groups of 1 or 2); else in threadgroup memory.
    float4 qr[QREG ? NR : 1][4];
    if (QREG) {
        for (uint n = 0; n < NR; ++n) {
            device const float4 *q4 = (device const float4 *)(A + rp[n].q + h * p0.d);
            for (uint i = 0; i < 4; ++i) {
                const uint idx = sub + 8 * i;
                qr[n][i] = idx < nf4 ? q4[idx] : float4(0.0f);
            }
        }
    } else {
        for (uint i = tid; i < NR * p0.group * p0.d; i += ntg) {
            const uint n = i / (p0.group * p0.d), k = i % (p0.group * p0.d);
            tq[n * GQA_MAX * 128 + k] = A[rp[n].q + g * p0.group * p0.d + k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool first = sp == 0 && sgi == 0 && grp == 0;
    float4 acc[NR][4];
    float m[NR], l[NR];
    uint j1[NR];
    const uint j0 = p0.lo + sp * p0.keys_per;
    uint jend = j0;
    for (uint n = 0; n < NR; ++n) {
        for (uint i = 0; i < 4; ++i) acc[n][i] = float4(0.0f);
        m[n] = first ? A[rp[n].sinks + h] : -INFINITY;
        l[n] = first ? 1.0f : 0.0f;
        j1[n] = min(j0 + rp[n].keys_per, rp[n].pos + 1);
        jend = max(jend, j1[n]);
    }
    const uint step = AD_SG * 4, stepm = step % p0.cap;
    uint slot = (j0 + sgi * 4 + grp) % p0.cap;
    for (uint j = j0 + sgi * 4 + grp; j < jend; j += step) {
        kv4_t kr[4], vr[4];
        device const kv4_t *k4 = (device const kv4_t *)(KV + p0.kbase + slot * p0.kvd + g * p0.d);
        device const kv4_t *v4 = (device const kv4_t *)(KV + p0.vbase + slot * p0.kvd + g * p0.d);
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) kr[i] = k4[idx];
        }
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) vr[i] = v4[idx];
        }
        slot += stepm;
        if (slot >= p0.cap) slot -= p0.cap;
        for (uint n = 0; n < NR; ++n) {
            // SEL: no branch; a row whose loop has ended computes and keeps its state by selects (the same bits).
            const bool on = j < j1[n];
            if (!SEL && !on) continue;
            constant AttnDP &p = rp[n];
            threadgroup const float4 *q4 = (threadgroup const float4 *)(tq + n * GQA_MAX * 128 + hh * p0.d);
            float s = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                const uint idx = sub + 8 * i;
                if (idx < nf4) s += dot(QREG ? qr[QREG ? n : 0][i] : q4[idx], float4(kr[i]));
            }
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 4);
            s = s * p.scale;
            const uint dist = p.pos - j;
            if (dist < p.R) s += A[p.bias + h * p.R + dist];
            const float mn = max(m[n], s);
            const float a = exp(m[n] - mn), b = exp(s - mn);
            if (SEL) {
                const float ln = l[n] * a + b;
                l[n] = on ? ln : l[n];
                for (uint i = 0; i < 4; ++i) {
                    const uint idx = sub + 8 * i;
                    if (idx < nf4) {
                        const float4 an = acc[n][i] * a + b * float4(vr[i]);
                        acc[n][i] = on ? an : acc[n][i];
                    }
                }
                m[n] = on ? mn : m[n];
            } else {
                l[n] = l[n] * a + b;
                for (uint i = 0; i < 4; ++i) {
                    const uint idx = sub + 8 * i;
                    if (idx < nf4) acc[n][i] = acc[n][i] * a + b * float4(vr[i]);
                }
                m[n] = mn;
            }
        }
    }
    for (uint n = 0; n < NR; ++n) {
        constant AttnDP &p = rp[n];
        float mm = m[n], ll = l[n];
        float4 aa[4];
        for (uint i = 0; i < 4; ++i) aa[i] = acc[n][i];
        for (uint off = 8; off <= 16; off <<= 1) {
            float4 oacc[4];
            for (uint i = 0; i < 4; ++i) oacc[i] = simd_shuffle_xor(aa[i], off);
            soft_merge(mm, ll, aa, simd_shuffle_xor(mm, off), simd_shuffle_xor(ll, off), oacc);
        }
        if (lane == 0) { tm[sgx] = mm; tl[sgx] = ll; }
        if (lane < 8) {
            for (uint i = 0; i < 4; ++i) {
                const uint idx = sub + 8 * i;
                if (idx < nf4) *(threadgroup float4 *)(tacc + sgx * 128 + 4 * idx) = aa[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0 && sp < p.nsplit) {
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
            } else {
                device float *pt = A + p.part + (h * p.nsplit + sp) * (p.d + 2);
                if (lane == 0) { pt[0] = M; pt[1] = L; }
                for (uint i = 0; i < 4; ++i) {
                    const uint c = lane + 32 * i;
                    if (c < p.d) pt[2 + c] = o[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint NR, bool QREG>
kernel void z2p_r4(constant Z2Rows &r [[buffer(0)]], device float *A [[buffer(1)]],
                   device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                   uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    threadgroup float tq[NR * GQA_MAX * 128];
    z2_r4_body<NR, QREG>(r, A, KV, tg2, sgx, lane, tm, tl, tacc, tq);
}

// Round 6: the same kernels compiled for at most 768 threads a threadgroup (the size they are dispatched at; the
// compiler otherwise budgets registers for 1024): whether register allocation is what costs R4 (and the rows).
template <uint NR, bool QREG>
[[max_total_threads_per_threadgroup(768)]] kernel void z2p_r4m(constant Z2Rows &r [[buffer(0)]], device float *A [[buffer(1)]],
                   device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                   uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    threadgroup float tq[NR * GQA_MAX * 128];
    z2_r4_body<NR, QREG>(r, A, KV, tg2, sgx, lane, tm, tl, tacc, tq);
}

template <uint NR, bool QREG>
kernel void z2p_r4s(constant Z2Rows &r [[buffer(0)]], device float *A [[buffer(1)]],
                    device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                    uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    threadgroup float tq[NR * GQA_MAX * 128];
    z2_r4_body<NR, QREG, true>(r, A, KV, tg2, sgx, lane, tm, tl, tacc, tq);
}

[[max_total_threads_per_threadgroup(768)]] kernel void z2p_rows_m(constant Z2Rows &r [[buffer(0)]], device float *A [[buffer(1)]],
                     device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                     uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    uint g, sp, n;
    z2_grid(r, tg2, g, sp, n);
    constant AttnDP &p = r.p[n];
    if (sp >= p.nsplit) return;
    z2_gqa_body(p, A, KV, g, sp, sgx, lane, tm, tl, tacc);
}

[[max_total_threads_per_threadgroup(768)]] kernel void z2p_one_m(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]],
                    device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                    uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    z2_gqa_body(p, A, KV, tg2.x, tg2.y, sgx, lane, tm, tl, tacc);
}

#define Z2_R4_ARGS constant Z2Rows &r [[buffer(0)]], device float *A [[buffer(1)]], device const kv_t *KV [[buffer(10)]], \
    uint2 tg2 [[threadgroup_position_in_grid]], uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template [[host_name("z2p_r4_2")]] kernel void z2p_r4<2, false>(Z2_R4_ARGS);
template [[host_name("z2p_r4_4")]] kernel void z2p_r4<4, false>(Z2_R4_ARGS);
template [[host_name("z2p_r4_8")]] kernel void z2p_r4<8, false>(Z2_R4_ARGS);
template [[host_name("z2p_r4_1")]] kernel void z2p_r4<1, false>(Z2_R4_ARGS);
template [[host_name("z2p_r4q_1")]] kernel void z2p_r4<1, true>(Z2_R4_ARGS);
template [[host_name("z2p_r4q_2")]] kernel void z2p_r4<2, true>(Z2_R4_ARGS);
template [[host_name("z2p_r4m_2")]] kernel void z2p_r4m<2, false>(Z2_R4_ARGS);
template [[host_name("z2p_r4m_4")]] kernel void z2p_r4m<4, false>(Z2_R4_ARGS);
template [[host_name("z2p_r4m_8")]] kernel void z2p_r4m<8, false>(Z2_R4_ARGS);
template [[host_name("z2p_r4mq_1")]] kernel void z2p_r4m<1, true>(Z2_R4_ARGS);
template [[host_name("z2p_r4mq_2")]] kernel void z2p_r4m<2, true>(Z2_R4_ARGS);
template [[host_name("z2p_r4s_4")]] kernel void z2p_r4s<4, false>(Z2_R4_ARGS);
template [[host_name("z2p_r4s_8")]] kernel void z2p_r4s<8, false>(Z2_R4_ARGS);
template [[host_name("z2p_r4sq_2")]] kernel void z2p_r4s<2, true>(Z2_R4_ARGS);

template <uint DROP>
static inline void z2_diag_body(constant AttnDP &p, device float *A, device const kv_t *KV, uint g, uint sp, uint sgx, uint lane,
                               threadgroup float *tm, threadgroup float *tl, threadgroup float *tacc) {
    const uint hh = sgx / AD_SG, sgi = sgx % AD_SG;
    const uint h = g * p.group + hh;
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
    const uint step = AD_SG * 4, stepm = step % p.cap;
    uint slot = (j0 + sgi * 4 + grp) % p.cap;
    for (uint j = j0 + sgi * 4 + grp; j < j1; j += step) {
        kv4_t kr[4], vr[4];
        device const kv4_t *k4 = (device const kv4_t *)(KV + p.kbase + slot * p.kvd + g * p.d);
        device const kv4_t *v4 = (device const kv4_t *)(KV + p.vbase + slot * p.kvd + g * p.d);
        if (DROP & 16) {
            for (uint i = 0; i < 4; ++i) {
                kr[i] = kv4_t(float4(float((j + i) & 7) * 0.01f));
                vr[i] = kv4_t(float4(float((j + 2 * i) & 7) * 0.01f));
            }
        } else {
            for (uint i = 0; i < 4; ++i) {
                const uint idx = sub + 8 * i;
                if (idx < nf4) kr[i] = k4[idx];
            }
            for (uint i = 0; i < 4; ++i) {
                const uint idx = sub + 8 * i;
                if (idx < nf4) vr[i] = v4[idx];
            }
        }
        slot += stepm;
        if (slot >= p.cap) slot -= p.cap;
        float s = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) s += dot(qv[i], float4(kr[i]));
        }
        if (!(DROP & 2)) {
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 4);
        }
        s = s * p.scale;
        const uint dist = p.pos - j;
        if (!(DROP & 8)) {
            if (dist < p.R) s += A[p.bias + h * p.R + dist];
        }
        const float mn = max(m, s);
        const float a = (DROP & 1) ? (m - mn) : exp(m - mn), b = (DROP & 1) ? (s - mn) : exp(s - mn);
        l = l * a + b;
        if (!(DROP & 4)) {
            for (uint i = 0; i < 4; ++i) {
                const uint idx = sub + 8 * i;
                if (idx < nf4) acc[i] = acc[i] * a + b * float4(vr[i]);
            }
        } else {
            for (uint i = 0; i < 4; ++i) acc[i] += float4(kr[i]) * 0.0f + float4(vr[i]) * 0.0f;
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

// Round 4 diagnostics (not exact): z2p_rows (R3b's order from the host) with one piece of each key's arithmetic
// dropped: DROP 1 the two exps (a = m − mn, b = s − mn), 2 the score's three shuffles, 4 the acc update (the K and V
// words still consumed), 8 the bias add, 16 the K and V loads (the words made from j instead). Where a rows form's
// time goes, one piece at a time.
template <uint DROP>
kernel void z2p_rows_drop(constant Z2Rows &r [[buffer(0)]], device float *A [[buffer(1)]],
                          device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                          uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    uint g, sp, n;
    z2_grid(r, tg2, g, sp, n);
    constant AttnDP &p = r.p[n];
    if (sp >= p.nsplit) return;
    z2_diag_body<DROP>(p, A, KV, g, sp, sgx, lane, tm, tl, tacc);
}
#define Z2_DROP_ARGS constant Z2Rows &r [[buffer(0)]], device float *A [[buffer(1)]], device const kv_t *KV [[buffer(10)]], \
    uint2 tg2 [[threadgroup_position_in_grid]], uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template [[host_name("z2p_rows_drop0")]] kernel void z2p_rows_drop<0>(Z2_DROP_ARGS);
template [[host_name("z2p_rows_drop1")]] kernel void z2p_rows_drop<1>(Z2_DROP_ARGS);
template [[host_name("z2p_rows_drop2")]] kernel void z2p_rows_drop<2>(Z2_DROP_ARGS);
template [[host_name("z2p_rows_drop4")]] kernel void z2p_rows_drop<4>(Z2_DROP_ARGS);
template [[host_name("z2p_rows_drop8")]] kernel void z2p_rows_drop<8>(Z2_DROP_ARGS);
template [[host_name("z2p_rows_drop15")]] kernel void z2p_rows_drop<15>(Z2_DROP_ARGS);
template [[host_name("z2p_rows_drop16")]] kernel void z2p_rows_drop<16>(Z2_DROP_ARGS);
template [[host_name("z2p_rows_drop31")]] kernel void z2p_rows_drop<31>(Z2_DROP_ARGS);

// Round 10: z2_gqa_body with the head size fixed at 128 (Z1's P7), one row and the rows (R3b's order from the host).
template <bool FIX>
static inline void z2_gqa_body_t(constant AttnDP &p, device float *A, device const kv_t *KV, uint g, uint sp, uint sgx, uint lane,
                               threadgroup float *tm, threadgroup float *tl, threadgroup float *tacc) {
    const uint hh = sgx / AD_SG, sgi = sgx % AD_SG;
    const uint h = g * p.group + hh;
    const uint grp = lane >> 3, sub = lane & 7;
    // FIX: the head size taken as 128 (Z1's P7), so every `idx < nf4` and `c < D` test is known true.
    const uint D = FIX ? 128u : p.d;
    const uint nf4 = D / 4;
    device const float4 *q4 = (device const float4 *)(A + p.q + h * D);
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
    const uint step = AD_SG * 4, stepm = step % p.cap;
    uint slot = (j0 + sgi * 4 + grp) % p.cap;
    for (uint j = j0 + sgi * 4 + grp; j < j1; j += step) {
        kv4_t kr[4], vr[4];
        device const kv4_t *k4 = (device const kv4_t *)(KV + p.kbase + slot * p.kvd + g * D);
        device const kv4_t *v4 = (device const kv4_t *)(KV + p.vbase + slot * p.kvd + g * D);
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
            if (c < D) o[i] += tacc[(b0 + s) * 128 + c] * w;
        }
    }
    if (p.nsplit == 1) {
        for (uint i = 0; i < 4; ++i) {
            const uint c = lane + 32 * i;
            if (c < D) {
                const float out = o[i] / L;
                A[p.out + h * D + c] = out;
                A[p.gated + h * D + c] = out * sigmoid(A[p.gate + h * D + c]);
            }
        }
        return;
    }
    device float *pt = A + p.part + (h * p.nsplit + sp) * (D + 2);
    if (lane == 0) { pt[0] = M; pt[1] = L; }
    for (uint i = 0; i < 4; ++i) {
        const uint c = lane + 32 * i;
        if (c < D) pt[2 + c] = o[i];
    }
}

kernel void z2p_one_d128(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]],
                         device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                         uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    z2_gqa_body_t<true>(p, A, KV, tg2.x, tg2.y, sgx, lane, tm, tl, tacc);
}

kernel void z2p_rows_d128(constant Z2Rows &r [[buffer(0)]], device float *A [[buffer(1)]],
                          device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]],
                          uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    uint g, sp, n;
    z2_grid(r, tg2, g, sp, n);
    constant AttnDP &p = r.p[n];
    if (sp >= p.nsplit) return;
    z2_gqa_body_t<true>(p, A, KV, g, sp, sgx, lane, tm, tl, tacc);
}
