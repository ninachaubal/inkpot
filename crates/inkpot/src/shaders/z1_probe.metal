// ---------------------------------------------------------------------------------------------
// Long-context decode attention core probe: variants of the decode attention core, each changing one thing
// against a copy of attention_gqa (fused.metal). Compiled after the engine's source in a library of the
// probe's own (gpu/z1.rs); never landed. Every variant keeps attention_gqa's grid (KV head × split, the
// group's 8 · group simdgroups) and its split, unless its comment says otherwise.
//   P0       attention_gqa, copied
//   P1<D>    the K/V loads of the lane group's next D keys issued before key j's arithmetic, key j's
//            arithmetic exactly as today; the ring slot carried incrementally instead of j % cap (D = 0:
//            the slot alone). Class A: the same bits.
//   P2<D>    P1<D> on a PERMUTED row (half only): chunk c of a head's 32 float4 chunks stored at
//            (c % 8) · 4 + c / 8, so lane sub's chunks sub, sub + 8, sub + 16, sub + 24 are 32 contiguous
//            bytes, two 16-B loads. The same arithmetic; the layout is the cost.
//   P3<B>    one max and one rescale of l and acc per block of B keys of a lane group (B scores, B exps, B
//            FMAs). Class B: f32 order changes.
//   P4       no rescale: the max fixed to the split's true max (P0's partials, buffer 11), no exp(m − mn).
//            A bound only; its output is not the kernel's.
//   P5<W>    a pure read of the visit's K and V, every lane summing what it loads into one float.
//            W = 0: P0's own pattern (each query head's simdgroups load the rows, as P0); W = 1: each row
//            once per threadgroup (the 8 · group simdgroups split the keys); W = 2: P0's pattern with two
//            16-B loads a lane instead of four 8-B ones.
//   P6<R>    a pure read with 4 lanes a key and 8 keys in flight a simdgroup (eight 8-B loads a lane for K,
//            the same for V); R = 0: each row once per threadgroup, R = 1: each query head's simdgroups.
// ---------------------------------------------------------------------------------------------

#define Z1_ATTN_ARGS constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]], \
    device const kv_t *KV [[buffer(10)]], uint2 tg2 [[threadgroup_position_in_grid]], \
    uint sgx [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// The part every variant but the pure reads shares after its key loop: attention_gqa's lines from the
// four-group shuffle merge to the end, unchanged.
static inline void z1_tail(constant AttnDP &p, device float *A, threadgroup float *tm, threadgroup float *tl,
                           threadgroup float *tacc, uint sgx, uint lane, uint hh, uint sgi, uint h, uint sp,
                           uint sub, uint nf4, float m, float l, thread float4 *acc) {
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

// P0: attention_gqa, copied (fused.metal), through z1_tail (its own lines).
kernel void z1p_p0(Z1_ATTN_ARGS) {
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
    z1_tail(p, A, tm, tl, tacc, sgx, lane, hh, sgi, h, sp, sub, nf4, m, l, acc);
}

// One lane's four chunks of key row `slot` (K at kbase, V at vbase), in today's layout (PERM false: chunk
// sub + 8i at float4 index sub + 8i) or P2's permuted one (PERM true, half only: at 4 · sub + i, read as
// two 16-B loads).
template <bool PERM>
static inline void z1_load(constant AttnDP &p, device const kv_t *KV, uint base, uint slot, uint g, uint sub, uint nf4,
                           thread kv4_t *o) {
    if (PERM) {
        device const uint4 *r = (device const uint4 *)(KV + base + slot * p.kvd + g * p.d) + 2 * sub;
        const uint4 x = r[0], y = r[1];
        o[0] = as_type<kv4_t>(x.xy);
        o[1] = as_type<kv4_t>(x.zw);
        o[2] = as_type<kv4_t>(y.xy);
        o[3] = as_type<kv4_t>(y.zw);
    } else {
        device const kv4_t *r = (device const kv4_t *)(KV + base + slot * p.kvd + g * p.d);
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) o[i] = r[idx];
        }
    }
}

// P1<D> (PERM false) and P2<D> (PERM true): D keys ahead in registers.
template <uint D, bool PERM>
kernel void z1p_p1(Z1_ATTN_ARGS) {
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
    const uint step = AD_SG * 4, jst = j0 + sgi * 4 + grp;
    const uint stepm = step % p.cap;
    // The next key to load and its ring slot, D keys ahead of the one being computed.
    uint lj = jst, ls = jst % p.cap;
    kv4_t kb[D + 1][4], vb[D + 1][4];
    for (uint t = 0; t < D; ++t) {
        if (lj < j1) {
            z1_load<PERM>(p, KV, p.kbase, ls, g, sub, nf4, kb[t]);
            z1_load<PERM>(p, KV, p.vbase, ls, g, sub, nf4, vb[t]);
        }
        lj += step;
        ls += stepm;
        if (ls >= p.cap) ls -= p.cap;
    }
    for (uint j = jst; j < j1; j += step) {
        if (lj < j1) {
            z1_load<PERM>(p, KV, p.kbase, ls, g, sub, nf4, kb[D]);
            z1_load<PERM>(p, KV, p.vbase, ls, g, sub, nf4, vb[D]);
        }
        lj += step;
        ls += stepm;
        if (ls >= p.cap) ls -= p.cap;
        float s = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) s += dot(qv[i], float4(kb[0][i]));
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
            if (idx < nf4) acc[i] = acc[i] * a + b * float4(vb[0][i]);
        }
        m = mn;
        for (uint t = 0; t < D; ++t) {
            for (uint i = 0; i < 4; ++i) {
                kb[t][i] = kb[t + 1][i];
                vb[t][i] = vb[t + 1][i];
            }
        }
    }
    z1_tail(p, A, tm, tl, tacc, sgx, lane, hh, sgi, h, sp, sub, nf4, m, l, acc);
}

template [[host_name("z1p_p1_d0")]] kernel void z1p_p1<0, false>(Z1_ATTN_ARGS);
template [[host_name("z1p_p1_d1")]] kernel void z1p_p1<1, false>(Z1_ATTN_ARGS);
template [[host_name("z1p_p1_d2")]] kernel void z1p_p1<2, false>(Z1_ATTN_ARGS);
template [[host_name("z1p_p1_d3")]] kernel void z1p_p1<3, false>(Z1_ATTN_ARGS);
#if INKPOT_KV_HALF
template [[host_name("z1p_p2_d0")]] kernel void z1p_p1<0, true>(Z1_ATTN_ARGS);
template [[host_name("z1p_p2_d1")]] kernel void z1p_p1<1, true>(Z1_ATTN_ARGS);
template [[host_name("z1p_p2_d2")]] kernel void z1p_p1<2, true>(Z1_ATTN_ARGS);
template [[host_name("z1p_p2_d3")]] kernel void z1p_p1<3, true>(Z1_ATTN_ARGS);
#endif

// P3<B>: a block of B keys of the lane group (keys j, j + 32, …, j + 32 (B − 1)), one max and one rescale.
template <uint B>
kernel void z1p_p3(Z1_ATTN_ARGS) {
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
    const uint step = AD_SG * 4, jst = j0 + sgi * 4 + grp;
    const uint stepm = step % p.cap;
    uint ls = jst % p.cap;
    for (uint jb = jst; jb < j1; jb += B * step) {
        uint slot[B];
        kv4_t kb[B][4];
        for (uint t = 0; t < B; ++t) {
            slot[t] = ls;
            if (jb + t * step < j1) z1_load<false>(p, KV, p.kbase, ls, g, sub, nf4, kb[t]);
            ls += stepm;
            if (ls >= p.cap) ls -= p.cap;
        }
        float s[B];
        float mn = m;
        for (uint t = 0; t < B; ++t) {
            const uint j = jb + t * step;
            float x = 0.0f;
            if (j < j1) {
                for (uint i = 0; i < 4; ++i) {
                    const uint idx = sub + 8 * i;
                    if (idx < nf4) x += dot(qv[i], float4(kb[t][i]));
                }
            }
            x += simd_shuffle_xor(x, 1);
            x += simd_shuffle_xor(x, 2);
            x += simd_shuffle_xor(x, 4);
            x = x * p.scale;
            const uint dist = p.pos - j;
            if (dist < p.R) x += A[p.bias + h * p.R + dist];
            s[t] = j < j1 ? x : -INFINITY;
            mn = max(mn, s[t]);
        }
        const float a = exp(m - mn);
        float bs = 0.0f;
        float b[B];
        for (uint t = 0; t < B; ++t) {
            b[t] = exp(s[t] - mn);
            bs += b[t];
        }
        l = l * a + bs;
        for (uint i = 0; i < 4; ++i) acc[i] = acc[i] * a;
        for (uint t = 0; t < B; ++t) {
            if (jb + t * step < j1) {
                kv4_t vv[4];
                z1_load<false>(p, KV, p.vbase, slot[t], g, sub, nf4, vv);
                for (uint i = 0; i < 4; ++i) {
                    const uint idx = sub + 8 * i;
                    if (idx < nf4) acc[i] += b[t] * float4(vv[i]);
                }
            }
        }
        m = mn;
    }
    z1_tail(p, A, tm, tl, tacc, sgx, lane, hh, sgi, h, sp, sub, nf4, m, l, acc);
}

template [[host_name("z1p_p3_b4")]] kernel void z1p_p3<4>(Z1_ATTN_ARGS);
template [[host_name("z1p_p3_b8")]] kernel void z1p_p3<8>(Z1_ATTN_ARGS);

// P4: P0 with m fixed to the split's true max PM[h · nsplit + sp] (P0's partial, bound at the visit's offset;
// the sink's term added to l up front), no running max and no rescale.
template <bool MOD>
kernel void z1p_p4(Z1_ATTN_ARGS, device const float *PM [[buffer(11)]]) {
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
    const float mf = PM[h * p.nsplit + sp];
    float m = mf;
    float l = first ? exp(A[p.sinks + h] - mf) : 0.0f;
    const uint j0 = p.lo + sp * p.keys_per, j1 = min(j0 + p.keys_per, p.pos + 1);
    const uint stepm = (AD_SG * 4) % p.cap;
    uint cs = (j0 + sgi * 4 + grp) % p.cap;
    for (uint j = j0 + sgi * 4 + grp; j < j1; j += AD_SG * 4) {
        const uint slot = MOD ? j % p.cap : cs;
        cs += stepm;
        if (cs >= p.cap) cs -= p.cap;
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
        const float b = exp(s - mf);
        l += b;
        for (uint i = 0; i < 4; ++i) {
            const uint idx = sub + 8 * i;
            if (idx < nf4) acc[i] += b * float4(v4[idx]);
        }
    }
    z1_tail(p, A, tm, tl, tacc, sgx, lane, hh, sgi, h, sp, sub, nf4, m, l, acc);
}

template [[host_name("z1p_p4")]] kernel void z1p_p4<true>(Z1_ATTN_ARGS, device const float *PM [[buffer(11)]]);
template [[host_name("z1p_p4_nomod")]] kernel void z1p_p4<false>(Z1_ATTN_ARGS, device const float *PM [[buffer(11)]]);

// P5<W>: the pure reads (see the top). The sum is stored only if it equals a value no sum takes, so the
// compiler keeps every load.
template <uint W, bool MOD>
kernel void z1p_p5(Z1_ATTN_ARGS) {
    const uint hh = sgx / AD_SG, sgi = sgx % AD_SG;
    const uint sp = tg2.y, g = tg2.x;
    const uint grp = lane >> 3, sub = lane & 7;
    const uint nf4 = p.d / 4;
    const uint j0 = p.lo + sp * p.keys_per, j1 = min(j0 + p.keys_per, p.pos + 1);
    const uint nsg = AD_SG * p.group;
    const uint jst = W == 1 ? j0 + sgx * 4 + grp : j0 + sgi * 4 + grp;
    const uint step = W == 1 ? nsg * 4 : AD_SG * 4;
    float4 sum = float4(0.0f);
    const uint stepm = step % p.cap;
    uint cs = jst % p.cap;
    for (uint j = jst; j < j1; j += step) {
        const uint slot = MOD ? j % p.cap : cs;
        cs += stepm;
        if (cs >= p.cap) cs -= p.cap;
        if (W == 2) {
            device const uint4 *k = (device const uint4 *)(KV + p.kbase + slot * p.kvd + g * p.d) + 2 * sub;
            device const uint4 *v = (device const uint4 *)(KV + p.vbase + slot * p.kvd + g * p.d) + 2 * sub;
            const uint4 a = k[0], b = k[1], c = v[0], e = v[1];
            sum += float4(as_type<kv4_t>(a.xy)) + float4(as_type<kv4_t>(a.zw)) + float4(as_type<kv4_t>(b.xy)) + float4(as_type<kv4_t>(b.zw));
            sum += float4(as_type<kv4_t>(c.xy)) + float4(as_type<kv4_t>(c.zw)) + float4(as_type<kv4_t>(e.xy)) + float4(as_type<kv4_t>(e.zw));
        } else {
            device const kv4_t *k4 = (device const kv4_t *)(KV + p.kbase + slot * p.kvd + g * p.d);
            device const kv4_t *v4 = (device const kv4_t *)(KV + p.vbase + slot * p.kvd + g * p.d);
            for (uint i = 0; i < 4; ++i) {
                const uint idx = sub + 8 * i;
                if (idx < nf4) sum += float4(k4[idx]) + float4(v4[idx]);
            }
        }
    }
    const float t = sum.x + sum.y + sum.z + sum.w;
    if (t == 1234567.0f) A[p.out + hh] = t;
}

template [[host_name("z1p_p5_w0")]] kernel void z1p_p5<0, true>(Z1_ATTN_ARGS);
template [[host_name("z1p_p5_w1")]] kernel void z1p_p5<1, true>(Z1_ATTN_ARGS);
template [[host_name("z1p_p5_w2")]] kernel void z1p_p5<2, true>(Z1_ATTN_ARGS);
template [[host_name("z1p_p5_w0_nomod")]] kernel void z1p_p5<0, false>(Z1_ATTN_ARGS);
template [[host_name("z1p_p5_w1_nomod")]] kernel void z1p_p5<1, false>(Z1_ATTN_ARGS);
template [[host_name("z1p_p5_w2_nomod")]] kernel void z1p_p5<2, false>(Z1_ATTN_ARGS);

// P6<R>: 4 lanes a key (lane q of group k: the key's float4 chunks q, q + 4, …, q + 28), 8 keys a simdgroup a step.
template <uint R, bool MOD>
kernel void z1p_p6(Z1_ATTN_ARGS) {
    const uint sgi = sgx % AD_SG;
    const uint sp = tg2.y, g = tg2.x;
    const uint kg = lane >> 2, q = lane & 3;
    const uint nf4 = p.d / 4;
    const uint j0 = p.lo + sp * p.keys_per, j1 = min(j0 + p.keys_per, p.pos + 1);
    const uint nsg = AD_SG * p.group;
    const uint jst = R == 0 ? j0 + sgx * 8 + kg : j0 + sgi * 8 + kg;
    const uint step = R == 0 ? nsg * 8 : AD_SG * 8;
    float4 sum = float4(0.0f);
    const uint stepm = step % p.cap;
    uint cs = jst % p.cap;
    for (uint j = jst; j < j1; j += step) {
        const uint slot = MOD ? j % p.cap : cs;
        cs += stepm;
        if (cs >= p.cap) cs -= p.cap;
        device const kv4_t *k4 = (device const kv4_t *)(KV + p.kbase + slot * p.kvd + g * p.d);
        device const kv4_t *v4 = (device const kv4_t *)(KV + p.vbase + slot * p.kvd + g * p.d);
        for (uint i = 0; i < 8; ++i) {
            const uint idx = q + 4 * i;
            if (idx < nf4) sum += float4(k4[idx]) + float4(v4[idx]);
        }
    }
    const float t = sum.x + sum.y + sum.z + sum.w;
    if (t == 1234567.0f) A[p.out + sgx] = t;
}

template [[host_name("z1p_p6_r0")]] kernel void z1p_p6<0, true>(Z1_ATTN_ARGS);
template [[host_name("z1p_p6_r1")]] kernel void z1p_p6<1, true>(Z1_ATTN_ARGS);
template [[host_name("z1p_p6_r0_nomod")]] kernel void z1p_p6<0, false>(Z1_ATTN_ARGS);
template [[host_name("z1p_p6_r1_nomod")]] kernel void z1p_p6<1, false>(Z1_ATTN_ARGS);

// P7 (round 2): P1 D0 (= E1, attention_gqa today) with the head size fixed at 128: nf4 = 32 at compile time, so
// no idx < nf4 test a chunk. The same expressions; class A if it pays.
kernel void z1p_p7(Z1_ATTN_ARGS) {
    threadgroup float tm[GQA_MAX * AD_SG], tl[GQA_MAX * AD_SG];
    threadgroup float tacc[GQA_MAX * AD_SG * 128];
    const uint hh = sgx / AD_SG, sgi = sgx % AD_SG;
    const uint h = tg2.x * p.group + hh, sp = tg2.y, g = tg2.x;
    const uint grp = lane >> 3, sub = lane & 7;
    const uint nf4 = 32;
    device const float4 *q4 = (device const float4 *)(A + p.q + h * 128);
    float4 qv[4], acc[4];
    for (uint i = 0; i < 4; ++i) {
        qv[i] = q4[sub + 8 * i];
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
        device const kv4_t *k4 = (device const kv4_t *)(KV + p.kbase + slot * p.kvd + g * 128);
        device const kv4_t *v4 = (device const kv4_t *)(KV + p.vbase + slot * p.kvd + g * 128);
        for (uint i = 0; i < 4; ++i) kr[i] = k4[sub + 8 * i];
        for (uint i = 0; i < 4; ++i) vr[i] = v4[sub + 8 * i];
        slot += stepm;
        if (slot >= p.cap) slot -= p.cap;
        float s = 0.0f;
        for (uint i = 0; i < 4; ++i) s += dot(qv[i], float4(kr[i]));
        s += simd_shuffle_xor(s, 1);
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 4);
        s = s * p.scale;
        const uint dist = p.pos - j;
        if (dist < p.R) s += A[p.bias + h * p.R + dist];
        const float mn = max(m, s);
        const float a = exp(m - mn), b = exp(s - mn);
        l = l * a + b;
        for (uint i = 0; i < 4; ++i) acc[i] = acc[i] * a + b * float4(vr[i]);
        m = mn;
    }
    z1_tail(p, A, tm, tl, tacc, sgx, lane, hh, sgi, h, sp, sub, nf4, m, l, acc);
}

// ---------------------------------------------------------------------------------------------
// Round 3: what E1's gain is (P8, P9), and attention_merge with its loads issued before its arithmetic (M1, M2<D>).
// P8: P0 with the ring slot carried (no j % cap), the loads inline as P0's (each inside its `if`, used at once).
// P9: P0 with j % cap kept a key, a key's 8 loads issued into registers before its arithmetic (as E1).
kernel void z1p_p8(Z1_ATTN_ARGS) {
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
    const uint stepm = (AD_SG * 4) % p.cap;
    uint slot = (j0 + sgi * 4 + grp) % p.cap;
    for (uint j = j0 + sgi * 4 + grp; j < j1; j += AD_SG * 4) {
        device const kv4_t *k4 = (device const kv4_t *)(KV + p.kbase + slot * p.kvd + g * p.d);
        device const kv4_t *v4 = (device const kv4_t *)(KV + p.vbase + slot * p.kvd + g * p.d);
        slot += stepm;
        if (slot >= p.cap) slot -= p.cap;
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
    z1_tail(p, A, tm, tl, tacc, sgx, lane, hh, sgi, h, sp, sub, nf4, m, l, acc);
}

kernel void z1p_p9(Z1_ATTN_ARGS) {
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
    z1_tail(p, A, tm, tl, tacc, sgx, lane, hh, sgi, h, sp, sub, nf4, m, l, acc);
}

// M2<D>: attention_merge (fused.metal) with split s's m, l and four values loaded into registers D splits ahead of
// its arithmetic (D = 0: just before it, M1); the same expressions in the same order, so the same bits.
template <uint D>
kernel void z1p_m2(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]],
                   uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float *pt = A + p.part + h * p.nsplit * (p.d + 2);
    float M = -INFINITY;
    for (uint s = 0; s < p.nsplit; ++s) M = max(M, pt[s * (p.d + 2)]);
    float L = 0.0f, o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float xm[D + 1], xl[D + 1], xo[D + 1][4];
    uint ls = 0;
    for (uint t = 0; t < D; ++t) {
        if (ls < p.nsplit) {
            device const float *ps = pt + ls * (p.d + 2);
            xm[t] = ps[0];
            xl[t] = ps[1];
            for (uint i = 0; i < 4; ++i) {
                const uint c = lane + 32 * i;
                if (c < p.d) xo[t][i] = ps[2 + c];
            }
        }
        ++ls;
    }
    for (uint s = 0; s < p.nsplit; ++s) {
        if (ls < p.nsplit) {
            device const float *ps = pt + ls * (p.d + 2);
            xm[D] = ps[0];
            xl[D] = ps[1];
            for (uint i = 0; i < 4; ++i) {
                const uint c = lane + 32 * i;
                if (c < p.d) xo[D][i] = ps[2 + c];
            }
        }
        ++ls;
        const float ms = xm[0];
        const float w = ms == -INFINITY ? 0.0f : exp(ms - M);
        L += xl[0] * w;
        for (uint i = 0; i < 4; ++i) {
            const uint c = lane + 32 * i;
            if (c < p.d) o[i] += xo[0][i] * w;
        }
        for (uint t = 0; t < D; ++t) {
            xm[t] = xm[t + 1];
            xl[t] = xl[t + 1];
            for (uint i = 0; i < 4; ++i) xo[t][i] = xo[t + 1][i];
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

template [[host_name("z1p_m1")]] kernel void z1p_m2<0>(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]], uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]);
template [[host_name("z1p_m2_d1")]] kernel void z1p_m2<1>(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]], uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]);
template [[host_name("z1p_m2_d2")]] kernel void z1p_m2<2>(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]], uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]);
template [[host_name("z1p_m2_d4")]] kernel void z1p_m2<4>(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]], uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]);

// ---------------------------------------------------------------------------------------------
// Round 4. M3: today's attention_merge (E5) with M, the max of the splits' m, taken across the lanes (lane t the
// splits t, t + 32, …, then simd_max) instead of one split after another, each waiting on its load. max is exact
// in any order; only the sign of a zero M could differ, and M is used only in exp(m_s − M), where a zero's sign
// changes no bit (m_s − (±0) = m_s, exp(±0) = 1). So the same bits.
kernel void z1p_m3(constant AttnDP &p [[buffer(0)]], device float *A [[buffer(1)]],
                   uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float *pt = A + p.part + h * p.nsplit * (p.d + 2);
    float M = -INFINITY;
    for (uint s = lane; s < p.nsplit; s += 32) M = max(M, pt[s * (p.d + 2)]);
    M = simd_max(M);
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

// ---------------------------------------------------------------------------------------------
// Round 5. P5 w3: a pure read with P0's pattern and 8-B loads, a key's 8 loads issued together into registers
// (as E1) before they are summed: the fair 8-B floor that round 1's P5 w0 (each load inside its `if`) was not.
kernel void z1p_p5_w3(Z1_ATTN_ARGS) {
    const uint hh = sgx / AD_SG, sgi = sgx % AD_SG;
    const uint sp = tg2.y, g = tg2.x;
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

// ---------------------------------------------------------------------------------------------
// Round 6: the pure reads of rounds 1-2 other than w2 were written with each load inside its `if` (P0's defect).
// The fair forms, a key's loads issued together into registers, then summed:
// P5F<1>: once a threadgroup (the 8 · group simdgroups split the keys), 8 lanes a key, 8-B loads.
// P6F<R>: 4 lanes a key, 8 keys a simdgroup a step (eight 8-B loads a lane a row); R = 0 once a threadgroup, 1 each
// query head's simdgroups (P0's sharing by cache).
kernel void z1p_p5f_w1(Z1_ATTN_ARGS) {
    const uint hh = sgx / AD_SG;
    const uint sp = tg2.y, g = tg2.x;
    const uint grp = lane >> 3, sub = lane & 7;
    const uint nf4 = p.d / 4;
    const uint j0 = p.lo + sp * p.keys_per, j1 = min(j0 + p.keys_per, p.pos + 1);
    const uint step = AD_SG * p.group * 4, stepm = step % p.cap;
    uint slot = (j0 + sgx * 4 + grp) % p.cap;
    float4 sum = float4(0.0f);
    for (uint j = j0 + sgx * 4 + grp; j < j1; j += step) {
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

template <uint R>
kernel void z1p_p6f(Z1_ATTN_ARGS) {
    const uint sgi = sgx % AD_SG;
    const uint sp = tg2.y, g = tg2.x;
    const uint kg = lane >> 2, q = lane & 3;
    const uint nf4 = p.d / 4;
    const uint j0 = p.lo + sp * p.keys_per, j1 = min(j0 + p.keys_per, p.pos + 1);
    const uint nsg = AD_SG * p.group;
    const uint jst = R == 0 ? j0 + sgx * 8 + kg : j0 + sgi * 8 + kg;
    const uint step = R == 0 ? nsg * 8 : AD_SG * 8;
    const uint stepm = step % p.cap;
    uint slot = jst % p.cap;
    float4 sum = float4(0.0f);
    for (uint j = jst; j < j1; j += step) {
        kv4_t kr[8], vr[8];
        device const kv4_t *k4 = (device const kv4_t *)(KV + p.kbase + slot * p.kvd + g * p.d);
        device const kv4_t *v4 = (device const kv4_t *)(KV + p.vbase + slot * p.kvd + g * p.d);
        for (uint i = 0; i < 8; ++i) {
            const uint idx = q + 4 * i;
            if (idx < nf4) kr[i] = k4[idx];
        }
        for (uint i = 0; i < 8; ++i) {
            const uint idx = q + 4 * i;
            if (idx < nf4) vr[i] = v4[idx];
        }
        slot += stepm;
        if (slot >= p.cap) slot -= p.cap;
        for (uint i = 0; i < 8; ++i) {
            const uint idx = q + 4 * i;
            if (idx < nf4) sum += float4(kr[i]) + float4(vr[i]);
        }
    }
    const float t = sum.x + sum.y + sum.z + sum.w;
    if (t == 1234567.0f) A[p.out + sgx] = t;
}

template [[host_name("z1p_p6f_r0")]] kernel void z1p_p6f<0>(Z1_ATTN_ARGS);
template [[host_name("z1p_p6f_r1")]] kernel void z1p_p6f<1>(Z1_ATTN_ARGS);
