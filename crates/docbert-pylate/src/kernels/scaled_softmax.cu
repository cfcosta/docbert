// ModernBERT eager attention, one warp per (batch, head, query).
// Preserve Candle 0.11.1's F32 affine, broadcast addition, expf,
// column visitation and XOR reductions. Only the memory traffic changes.
template<unsigned slots>
__device__ __forceinline__ void scaled_masked_softmax(
    const float *scores, const float *mask, float *output, float scale,
    unsigned rows, unsigned heads, unsigned queries, unsigned keys
) {
    const unsigned row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x;
    const unsigned batch = row / (heads * queries);
    const unsigned mask_row = batch * queries + row % queries;
    const unsigned base = row * keys;
    const unsigned mask_base = mask_row * keys;
    float values[slots];
    float largest = -__int_as_float(0x7f800000);
    #pragma unroll
    for (unsigned i = 0; i < slots; ++i) {
        const unsigned col = lane + 32 * i;
        if (col < keys) {
            // Round the scaled dot before adding the mask. In particular,
            // fully blocked expansion rows still use the finite minimum.
            const float scaled = __fmaf_rn(scores[base + col], scale, 0.f);
            values[i] = __fadd_rn(scaled, mask[mask_base + col]);
            largest = fmaxf(largest, values[i]);
        }
    }
    #pragma unroll
    for (unsigned d = 16; d != 0; d >>= 1) {
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, d));
    }

    float total = 0.f;
    #pragma unroll
    for (unsigned i = 0; i < slots; ++i) {
        if (lane + 32 * i < keys) {
            values[i] = expf(values[i] - largest);
            total = __fadd_rn(total, values[i]);
        }
    }
    #pragma unroll
    for (unsigned d = 16; d != 0; d >>= 1) {
        total = __fadd_rn(total, __shfl_xor_sync(0xffffffff, total, d));
    }
    const float inv = static_cast<float>(1.0 / static_cast<double>(total));
    #pragma unroll
    for (unsigned i = 0; i < slots; ++i) {
        const unsigned col = lane + 32 * i;
        if (col < keys) output[base + col] = __fmul_rn(values[i], inv);
    }
}

#define SOFTMAX(slots) \
extern "C" __global__ void scaled_softmax_##slots( \
    const float *scores, const float *mask, float *output, float scale, \
    unsigned rows, unsigned heads, unsigned queries, unsigned keys \
) { \
    scaled_masked_softmax<slots>(scores, mask, output, scale, rows, heads, queries, keys); \
}

SOFTMAX(2)
SOFTMAX(4)
SOFTMAX(8)
SOFTMAX(16)
