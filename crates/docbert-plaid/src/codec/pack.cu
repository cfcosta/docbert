// One thread produces a complete output byte. A width-128 two-bit
// token occupies exactly one warp. The low code comes first on disk.
template <unsigned Bits>
__device__ __forceinline__ unsigned bucket(float x, const float *cutoffs) {
    if constexpr (Bits == 1) return x >= cutoffs[0];
    if constexpr (Bits == 2) {
        return (x >= cutoffs[0]) + (x >= cutoffs[1]) + (x >= cutoffs[2]);
    }
    // Upper bound in an ordered table of (2^Bits - 1) entries.
    // Equality advances over every copy of a repeated cutoff.
    unsigned n = 0;
#pragma unroll
    for (unsigned step = 1u << (Bits - 1); step; step >>= 1) {
        if (x >= cutoffs[n + step - 1]) n += step;
    }
    return n;
}

template <unsigned Bits>
__device__ __forceinline__ unsigned char pack_byte(
    const float *token, const float *center, const float *cutoffs,
    unsigned byte, unsigned dim
) {
    constexpr unsigned slots = 8 / Bits;
    unsigned value = 0;
#pragma unroll
    for (unsigned i = 0; i < slots; ++i) {
        const unsigned col = byte * slots + i;
        if (col < dim) {
            const float x = __fsub_rn(token[col], center[col]);
            value |= bucket<Bits>(x, cutoffs) << (i * Bits);
        }
    }
    return static_cast<unsigned char>(value);
}

extern "C" __global__ void pack_residuals_f32(
    const float *tokens, const float *centers, const unsigned *ids,
    const float *cutoffs, unsigned char *out, unsigned count, unsigned dim,
    unsigned stride, unsigned k, unsigned bits
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned row = i / stride;
    const unsigned id = ids[row];
    // The host rejects invalid IDs after copying the assignments.
    if (id >= k) {
        out[i] = 0;
        return;
    }
    const float *token = tokens + row * dim;
    const float *center = centers + static_cast<size_t>(id) * dim;
    const unsigned byte = i % stride;
    switch (bits) {
        case 1: out[i] = pack_byte<1>(token, center, cutoffs, byte, dim); break;
        case 2: out[i] = pack_byte<2>(token, center, cutoffs, byte, dim); break;
        case 4: out[i] = pack_byte<4>(token, center, cutoffs, byte, dim); break;
        case 8: out[i] = pack_byte<8>(token, center, cutoffs, byte, dim); break;
    }
}
