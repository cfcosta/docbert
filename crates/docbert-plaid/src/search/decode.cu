// Reconstruct one F32 channel per thread directly from the stored byte.
// All 256 byte values are valid, including 0xff. The last partial byte
// never contributes padding to the norm or the score.
extern "C" __global__ void decode_residuals_f32(
    const float *centers, const unsigned *ids, const unsigned char *packed,
    const float *weights, float *out, unsigned count, unsigned dim,
    unsigned stride, unsigned slots, unsigned k
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned row = i / dim;
    const unsigned col = i % dim;
    const unsigned id = ids[row];
    if (id >= k) {
        out[i] = __int_as_float(0x7fc00000);
        return;
    }
    const unsigned byte = packed[row * stride + col / slots];
    const float residual = weights[byte * slots + col % slots];
    out[i] = __fadd_rn(centers[static_cast<size_t>(id) * dim + col], residual);
}
