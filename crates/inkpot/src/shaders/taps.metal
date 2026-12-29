
// ---------------------------------------------------------------------------------------------
// S1c: the draft's taps (reference/taps.rs), copied into the session's taps ring (gpu/engine.rs `TapsRing`):
// job j copies `rows` rows of `d` floats from A[src[j] + r · stride] into ring row (pos0 + r) % ring, slot
// slot[j]. Grid (jobs, rows), a threadgroup per (job, row). It only reads the arena.
struct TapsP { uint d, jobs, ring, pos0, stride; uint src[4]; uint slot[4]; };

kernel void taps_copy(constant TapsP &p [[buffer(0)]], device const float *A [[buffer(1)]],
                      device float *R [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint2 ntg2 [[threads_per_threadgroup]]) {
    // (Grid attributes are vectors of one size, as prefill.metal's TG2_IDS.)
    const uint j = tg.x, r = tg.y, ntg = ntg2.x;
    device const float *s = A + p.src[j] + ulong(r) * p.stride;
    device float *o = R + (ulong((p.pos0 + r) % p.ring) * 4 + p.slot[j]) * p.d;
    for (uint c = tid; c < p.d; c += ntg) o[c] = s[c];
}
