// ---------------------------------------------------------------------------------------------
// Probe-only variants of the grouped w13 NVFP4 kernel (rows.metal's w13_nvfp4_rowsq_t),
// rows.metal's w13_nvfp4_rowsq_t), compiled only by examples/c2_probe after the engine's source. Never landed.
// Each takes W13RowsP at 0 and the probe's words at 6: pm[0] the run cap (≤ NR), pm[1] a runtime 0 the
// compiler cannot fold (so "one x" keeps one load per holder).
//   MODE 0: attempt 2 with a runtime run cap (NR = 8 at cap 4 against NR = 4: the registers' cost alone);
//   MODE 1: "one x": every holder reads holder 0's x (the same instructions and registers, 1/R of the lines);
//   MODE 2: "no x": each holder's x is one float4 held in registers (the ALU, the weights and the registers);
//   MODE 3: E1e, register-light: each uint4 component decoded and used for every holder in turn, each holder's
//           t still ((d0 + d1) + d2) + d3 (exact only if the compiler contracts it as it does the one expression).

// expert_run with the run cut at `cap` (≤ NR) holders.
template <uint NR>
static inline uint c2p_run(device const uint *I, constant uint *ibase, uint ids, uint nr, uint k, uint me, uint lane, uint cap,
                           thread uint (&run)[NR]) {
    const uint n = nr * k;
    const uint e = I[ibase[me / k] + ids + me % k];
    const uint q0 = lane, q1 = lane + 32u;
    const bool h0 = q0 < n && I[ibase[q0 / k] + ids + q0 % k] == e;
    const bool h1 = q1 < n && I[ibase[q1 / k] + ids + q1 % k] == e;
    uint m0 = uint(simd_vote::vote_t(simd_ballot(h0))), m1 = uint(simd_vote::vote_t(simd_ballot(h1)));
    const uint below = me < 32u ? popcount(m0 & ((1u << me) - 1u)) : popcount(m0) + popcount(m1 & ((1u << (me - 32u)) - 1u));
    if (below % cap != 0u) return 0u;
    if (me < 32u) {
        m0 &= ~((1u << me) - 1u);
    } else {
        m0 = 0u;
        m1 &= ~((1u << (me - 32u)) - 1u);
    }
    uint len = 0u;
    for (uint j = 0; j < NR; ++j) {
        if (j >= cap) break;
        if (m0 != 0u) {
            run[j] = ctz(m0);
            m0 &= m0 - 1u;
            len = j + 1u;
        } else if (m1 != 0u) {
            run[j] = 32u + ctz(m1);
            m1 &= m1 - 1u;
            len = j + 1u;
        }
    }
    return len;
}

template <uint NR, uint MODE>
static inline void c2p_w13_t(constant W13RowsP &p, constant uint *pm, device float *A, device const uchar *codes, device const uchar *scales,
                             device const float *gs, device const uint *I, uint tg, uint nsg, uint sgi, uint lane) {
    const uint half_inter = p.inter / 2, pairs = half_inter / 2, per_row = p.k * pairs;
    const uint all = tg * nsg + sgi;
    if (all >= p.nr * per_row) return;
    const uint row = all / per_row, qp = all % per_row;
    const uint slot = qp / pairs, q = 2 * (qp % pairs);
    uint run[NR];
    const uint len = c2p_run<NR>(I, p.ibase, p.ids, p.nr, p.k, row * p.k + slot, lane, min(pm[0], NR), run);
    if (len == 0u) return;
    const uint e = I[p.ibase[row] + p.ids + slot];
    const float g = gs[e];
    const uint n32 = p.cols / 32, m = 4 * n32;
    const ulong r0 = ulong(e) * p.rows + 4 * q;
    device const uint4 *c4 = (device const uint4 *)(codes + r0 * (p.cols / 2));
    device const ushort *sc2 = (device const ushort *)(scales + r0 * (p.cols / 16));
    device const float4 *xs[NR];
    for (uint j = 0; j < NR; ++j) {
        const uint h = MODE == 1 ? run[pm[1] != 0u && j < len ? j : 0u] : run[j < len ? j : 0u];
        xs[j] = (device const float4 *)(A + p.base[h / p.k] + p.x);
    }
    float4 xr[NR];
    if (MODE == 2) {
        for (uint j = 0; j < NR; ++j) xr[j] = xs[j][lane];
    }
    float a0[NR], a1[NR], a2[NR], a3[NR], b0[NR], b1[NR], b2[NR], b3[NR];
    for (uint j = 0; j < NR; ++j) {
        a0[j] = 0.0f;
        a1[j] = 0.0f;
        a2[j] = 0.0f;
        a3[j] = 0.0f;
        b0[j] = 0.0f;
        b1[j] = 0.0f;
        b2[j] = 0.0f;
        b3[j] = 0.0f;
    }
    for (uint f = lane; f < m; f += 32) {
        const uint rw = f / n32, c = f % n32;
        const uint4 v = c4[f], u = c4[f + m];
        const uint s2 = uint(sc2[f]), z2 = uint(sc2[f + m]);
        const float s0 = e4m3(s2 & 255u) * g, s1 = e4m3(s2 >> 8) * g;
        const float z0 = e4m3(z2 & 255u) * g, z1 = e4m3(z2 >> 8) * g;
        if (MODE == 3) {
            float t[NR], tu[NR];
            {
                float4 wa, wb, ua, ub;
                nv_dec8_hf(v.x, s0, wa, wb);
                nv_dec8_hf(u.x, z0, ua, ub);
                for (uint j = 0; j < NR; ++j) {
                    if (j < len) {
                        const float4 x0 = xs[j][8 * c], x1 = xs[j][8 * c + 1];
                        t[j] = nv_dot8_dec(wa, wb, x0, x1);
                        tu[j] = nv_dot8_dec(ua, ub, x0, x1);
                    }
                }
            }
            {
                float4 wa, wb, ua, ub;
                nv_dec8_hf(v.y, s0, wa, wb);
                nv_dec8_hf(u.y, z0, ua, ub);
                for (uint j = 0; j < NR; ++j) {
                    if (j < len) {
                        const float4 x2 = xs[j][8 * c + 2], x3 = xs[j][8 * c + 3];
                        t[j] = t[j] + nv_dot8_dec(wa, wb, x2, x3);
                        tu[j] = tu[j] + nv_dot8_dec(ua, ub, x2, x3);
                    }
                }
            }
            {
                float4 wa, wb, ua, ub;
                nv_dec8_hf(v.z, s1, wa, wb);
                nv_dec8_hf(u.z, z1, ua, ub);
                for (uint j = 0; j < NR; ++j) {
                    if (j < len) {
                        const float4 x4 = xs[j][8 * c + 4], x5 = xs[j][8 * c + 5];
                        t[j] = t[j] + nv_dot8_dec(wa, wb, x4, x5);
                        tu[j] = tu[j] + nv_dot8_dec(ua, ub, x4, x5);
                    }
                }
            }
            {
                float4 wa, wb, ua, ub;
                nv_dec8_hf(v.w, s1, wa, wb);
                nv_dec8_hf(u.w, z1, ua, ub);
                for (uint j = 0; j < NR; ++j) {
                    if (j < len) {
                        const float4 x6 = xs[j][8 * c + 6], x7 = xs[j][8 * c + 7];
                        t[j] = t[j] + nv_dot8_dec(wa, wb, x6, x7);
                        tu[j] = tu[j] + nv_dot8_dec(ua, ub, x6, x7);
                    }
                }
            }
            for (uint j = 0; j < NR; ++j) {
                if (j < len) {
                    a0[j] += rw == 0 ? t[j] : 0.0f;
                    a1[j] += rw == 1 ? t[j] : 0.0f;
                    a2[j] += rw == 2 ? t[j] : 0.0f;
                    a3[j] += rw == 3 ? t[j] : 0.0f;
                    b0[j] += rw == 0 ? tu[j] : 0.0f;
                    b1[j] += rw == 1 ? tu[j] : 0.0f;
                    b2[j] += rw == 2 ? tu[j] : 0.0f;
                    b3[j] += rw == 3 ? tu[j] : 0.0f;
                }
            }
        } else {
            float4 wa0, wb0, wa1, wb1, wa2, wb2, wa3, wb3, ua0, ub0, ua1, ub1, ua2, ub2, ua3, ub3;
            nv_dec8_hf(v.x, s0, wa0, wb0);
            nv_dec8_hf(v.y, s0, wa1, wb1);
            nv_dec8_hf(v.z, s1, wa2, wb2);
            nv_dec8_hf(v.w, s1, wa3, wb3);
            nv_dec8_hf(u.x, z0, ua0, ub0);
            nv_dec8_hf(u.y, z0, ua1, ub1);
            nv_dec8_hf(u.z, z1, ua2, ub2);
            nv_dec8_hf(u.w, z1, ua3, ub3);
            for (uint j = 0; j < NR; ++j) {
                if (j < len) {
                    float4 x0, x1, x2, x3, x4, x5, x6, x7;
                    if (MODE == 2) {
                        x0 = xr[j];
                        x1 = xr[j];
                        x2 = xr[j];
                        x3 = xr[j];
                        x4 = xr[j];
                        x5 = xr[j];
                        x6 = xr[j];
                        x7 = xr[j];
                    } else {
                        device const float4 *x = xs[j];
                        x0 = x[8 * c];
                        x1 = x[8 * c + 1];
                        x2 = x[8 * c + 2];
                        x3 = x[8 * c + 3];
                        x4 = x[8 * c + 4];
                        x5 = x[8 * c + 5];
                        x6 = x[8 * c + 6];
                        x7 = x[8 * c + 7];
                    }
                    const float t = nv_dot8_dec(wa0, wb0, x0, x1) + nv_dot8_dec(wa1, wb1, x2, x3) + nv_dot8_dec(wa2, wb2, x4, x5) +
                                    nv_dot8_dec(wa3, wb3, x6, x7);
                    const float tu = nv_dot8_dec(ua0, ub0, x0, x1) + nv_dot8_dec(ua1, ub1, x2, x3) + nv_dot8_dec(ua2, ub2, x4, x5) +
                                     nv_dot8_dec(ua3, ub3, x6, x7);
                    a0[j] += rw == 0 ? t : 0.0f;
                    a1[j] += rw == 1 ? t : 0.0f;
                    a2[j] += rw == 2 ? t : 0.0f;
                    a3[j] += rw == 3 ? t : 0.0f;
                    b0[j] += rw == 0 ? tu : 0.0f;
                    b1[j] += rw == 1 ? tu : 0.0f;
                    b2[j] += rw == 2 ? tu : 0.0f;
                    b3[j] += rw == 3 ? tu : 0.0f;
                }
            }
        }
    }
    for (uint j = 0; j < NR; ++j) {
        if (j >= len) break;
        const float h0 = simd_sum(a0[j]), h1 = simd_sum(a1[j]), h2 = simd_sum(a2[j]), h3 = simd_sum(a3[j]);
        const float k0 = simd_sum(b0[j]), k1 = simd_sum(b1[j]), k2 = simd_sum(b2[j]), k3 = simd_sum(b3[j]);
        if (lane == 0) {
            const uint rk = run[j] / p.k, sk = run[j] % p.k;
            device float *gu = A + p.base[rk] + p.gu + sk * p.rows + 4 * q;
            gu[0] = h0;
            gu[1] = h1;
            gu[2] = h2;
            gu[3] = h3;
            gu[4] = k0;
            gu[5] = k1;
            gu[6] = k2;
            gu[7] = k3;
            device float *act = A + p.base[rk] + p.act + sk * p.inter + 2 * q;
            act[0] = swiglu(h0, h1, p.gc, p.uc);
            act[1] = swiglu(h2, h3, p.gc, p.uc);
            act[2] = swiglu(k0, k1, p.gc, p.uc);
            act[3] = swiglu(k2, k3, p.gc, p.uc);
        }
    }
}

#define C2P_W13(NR, MODE)                                                                                         \
kernel void c2p_w13_m##MODE##_r##NR(constant W13RowsP &p [[buffer(0)]], device float *A [[buffer(1)]],          \
                                    device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
                                    device const float *gs [[buffer(4)]], constant uint *pm [[buffer(6)]],        \
                                    device const uint *I [[buffer(8)]], TG_IDS) {                                 \
    c2p_w13_t<NR, MODE>(p, pm, A, codes, scales, gs, I, tg, nsg, sgi, lane);                                      \
}
C2P_W13(2, 0)
C2P_W13(4, 0)
C2P_W13(8, 0)
C2P_W13(2, 1)
C2P_W13(4, 1)
C2P_W13(8, 1)
C2P_W13(2, 2)
C2P_W13(4, 2)
C2P_W13(8, 2)
C2P_W13(2, 3)
C2P_W13(4, 3)
C2P_W13(8, 3)
