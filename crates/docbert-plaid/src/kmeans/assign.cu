// One warp owns one point. Keep the score and original column together
// throughout the reduction so equal scores always prefer the first center.
extern "C" __global__ void assign_l2_f32(
    const float *dots, const float *norms, unsigned *output, unsigned rows, unsigned k
) {
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % 32;
    float best = __int_as_float(0x7f800000);
    unsigned index = 0;
    for (unsigned col = lane; col < k; col += 32) {
        // Match Candle's affine(-2, 0) followed by a separate F32 add.
        const float scaled = __fmaf_rn(dots[row * k + col], -2.f, 0.f);
        const float score = __fadd_rn(scaled, norms[col]);
        if (score < best) {
            best = score;
            index = col;
        }
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        const float other = __shfl_down_sync(0xffffffff, best, delta);
        const unsigned col = __shfl_down_sync(0xffffffff, index, delta);
        if (other < best || (other == best && col < index)) {
            best = other;
            index = col;
        }
    }
    if (lane == 0) output[row] = index;
}
