// One warp per document. Lane i takes the maximum for query token i.
// Keep the host's sequential query sum, including across 32-token groups.
// With indirect rows the table contains one score per (center, query)
// and the token IDs supply row addresses. The direct path compiles out
// that load, its bounds check and the pruning sentinel.
template<bool indirect>
__device__ __forceinline__ void segmented_maxsim(
    const float *scores, const unsigned *offsets, float *out,
    unsigned rows, unsigned queries, unsigned docs,
    const unsigned *ids, unsigned centers
) {
    const unsigned doc = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (doc >= docs) return;
    const unsigned lane = threadIdx.x % 32;
    const unsigned start = offsets[doc], end = offsets[doc + 1];
    if (start >= end || end > rows) {
        if (lane == 0) out[doc] = start == end && end <= rows ? 0.f : __int_as_float(0x7fc00000);
        return;
    }

    bool invalid = false;
    float total = 0.f;
    for (unsigned base = 0; base < queries; base += 32) {
        const unsigned q = base + lane;
        float best = -__int_as_float(0x7f800000);
        if (q < queries) {
            for (unsigned t = start; t < end; ++t) {
                const unsigned row = indirect ? ids[t] : t;
                if (indirect && row >= centers) {
                    invalid = true;
                    continue;
                }
                const float s = scores[row * queries + q];
                // Only the indirect table can contain masked rows. Its
                // unmasked inputs were validated before masking.
                if (indirect && s == -__int_as_float(0x7f800000)) continue;
                // Even a non-winning infinity or NaN must fail the call.
                invalid |= !isfinite(s);
                if (s > best) best = s;
            }
        }
        const unsigned width = min(32u, queries - base);
        for (unsigned i = 0; i < width; ++i) {
            const float x = __shfl_sync(0xffffffffu, best, i);
            total = __fadd_rn(total, x);
        }
    }
    const bool bad = __any_sync(0xffffffffu, invalid);
    if (lane == 0) out[doc] = bad ? __int_as_float(0x7fc00000) : total;
}

extern "C" __global__ void maxsim_f32(
    const float *scores, const unsigned *offsets, float *out,
    unsigned rows, unsigned queries, unsigned docs
) {
    segmented_maxsim<false>(scores, offsets, out, rows, queries, docs,
                            nullptr, 0);
}

extern "C" __global__ void centroid_maxsim_f32(
    const float *scores, const unsigned *offsets, float *out,
    unsigned rows, unsigned queries, unsigned docs,
    const unsigned *ids, unsigned centers
) {
    segmented_maxsim<true>(scores, offsets, out, rows, queries, docs,
                           ids, centers);
}
