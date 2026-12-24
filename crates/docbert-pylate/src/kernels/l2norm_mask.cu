// Fused L2 normalization + optional U32 mask broadcast multiply.
//
// Preserves Candle 0.11.1's exact bit-for-bit results for:
//   cast_bf16_f32 (when BF16 input) ->
//   usqr_f32 -> fast_sum_f32 / fast_sum_small_f32 -> usqrt_f32 ->
//   affine_f32(1.0, eps) -> urecip_f32 -> bmul_f32 ->
//   [cast_u32_f32 -> bmul_f32 (when mask != nullptr)].
#include <stdint.h>

__device__ __forceinline__ float load_elem(const float *x, size_t idx) {
    return x[idx];
}

__device__ __forceinline__ float decode_bf16(unsigned short bits) {
    return __uint_as_float(static_cast<unsigned int>(bits) << 16);
}

__device__ __forceinline__ float load_elem(const unsigned short *x, size_t idx) {
    return decode_bf16(x[idx]);
}

__device__ __forceinline__ float compute_inv_norm(float sum_sq, float eps) {
    const float norm = __fsqrt_rn(sum_sq);
    const float denom = __fmaf_rn(norm, 1.0f, eps);
    return static_cast<float>(1.0 / static_cast<double>(denom));
}

template <typename T>
__device__ __forceinline__ void load_4_aligned(
    const T *__restrict__ x,
    size_t row_base,
    unsigned int lane,
    float &x0,
    float &x1,
    float &x2,
    float &x3
);

template <>
__device__ __forceinline__ void load_4_aligned<float>(
    const float *__restrict__ x,
    size_t row_base,
    unsigned int lane,
    float &x0,
    float &x1,
    float &x2,
    float &x3
) {
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        const float4 v = reinterpret_cast<const float4 *>(x + row_base)[lane];
        x0 = v.x;
        x1 = v.y;
        x2 = v.z;
        x3 = v.w;
    } else {
        const size_t base = row_base + static_cast<size_t>(lane) * 4u;
        x0 = x[base + 0u];
        x1 = x[base + 1u];
        x2 = x[base + 2u];
        x3 = x[base + 3u];
    }
}

template <>
__device__ __forceinline__ void load_4_aligned<unsigned short>(
    const unsigned short *__restrict__ x,
    size_t row_base,
    unsigned int lane,
    float &x0,
    float &x1,
    float &x2,
    float &x3
) {
    if ((reinterpret_cast<uintptr_t>(x) & 7u) == 0u) {
        const uint2 raw = reinterpret_cast<const uint2 *>(x + row_base)[lane];
        x0 = decode_bf16(static_cast<unsigned short>(raw.x & 0xffffu));
        x1 = decode_bf16(static_cast<unsigned short>(raw.x >> 16));
        x2 = decode_bf16(static_cast<unsigned short>(raw.y & 0xffffu));
        x3 = decode_bf16(static_cast<unsigned short>(raw.y >> 16));
    } else {
        const size_t base = row_base + static_cast<size_t>(lane) * 4u;
        x0 = decode_bf16(x[base + 0u]);
        x1 = decode_bf16(x[base + 1u]);
        x2 = decode_bf16(x[base + 2u]);
        x3 = decode_bf16(x[base + 3u]);
    }
}

// Specialized D == 128 kernel: one warp (32 threads) per row, no shared memory,
// no __syncthreads(). Compatible with any blockDim.x that is a multiple of 32.
template <typename T>
__device__ __forceinline__ void l2norm_mask_128_impl(
    const T *__restrict__ x,
    const uint32_t *__restrict__ mask,
    float *__restrict__ out,
    unsigned int rows,
    float eps
) {
    const unsigned int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows) return;
    const unsigned int lane = threadIdx.x & 31u;
    const size_t row_base = static_cast<size_t>(row) * 128u;

    float x0, x1, x2, x3;
    load_4_aligned(x, row_base, lane, x0, x1, x2, x3);

    const float s0 = __fmul_rn(x0, x0);
    const float s1 = __fmul_rn(x1, x1);
    const float s2 = __fmul_rn(x2, x2);
    const float s3 = __fmul_rn(x3, x3);
    float local_sum = __fadd_rn(0.0f, __fadd_rn(__fadd_rn(__fadd_rn(s0, s1), s2), s3));

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum = __fadd_rn(local_sum, __shfl_xor_sync(0xffffffffu, local_sum, offset));
    }

    float inv_norm = 0.0f;
    if (lane == 0u) {
        inv_norm = compute_inv_norm(local_sum, eps);
    }
    inv_norm = __shfl_sync(0xffffffffu, inv_norm, 0);

    float y0 = __fmul_rn(x0, inv_norm);
    float y1 = __fmul_rn(x1, inv_norm);
    float y2 = __fmul_rn(x2, inv_norm);
    float y3 = __fmul_rn(x3, inv_norm);

    if (mask != nullptr) {
        const float m = static_cast<float>(mask[row]);
        y0 = __fmul_rn(y0, m);
        y1 = __fmul_rn(y1, m);
        y2 = __fmul_rn(y2, m);
        y3 = __fmul_rn(y3, m);
    }

    if ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        reinterpret_cast<float4 *>(out + row_base)[lane] = make_float4(y0, y1, y2, y3);
    } else {
        const size_t base = row_base + static_cast<size_t>(lane) * 4u;
        out[base + 0u] = y0;
        out[base + 1u] = y1;
        out[base + 2u] = y2;
        out[base + 3u] = y3;
    }
}

// Small-width kernel (1 <= cols <= 32): one thread per row, matching Candle's
// fast_sum_small_f32 sequential left-to-right reduction.
template <typename T>
__device__ __forceinline__ void l2norm_mask_small_impl(
    const T *__restrict__ x,
    const uint32_t *__restrict__ mask,
    float *__restrict__ out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    const unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const size_t start = static_cast<size_t>(row) * static_cast<size_t>(cols);

    float sum = 0.0f;
    for (unsigned int i = 0u; i < cols; ++i) {
        const float xi = load_elem(x, start + i);
        sum = __fadd_rn(sum, __fmul_rn(xi, xi));
    }

    const float inv_norm = compute_inv_norm(sum, eps);
    const bool has_mask = (mask != nullptr);
    const float m = has_mask ? static_cast<float>(mask[row]) : 1.0f;
    for (unsigned int i = 0u; i < cols; ++i) {
        const float xi = load_elem(x, start + i);
        float yi = __fmul_rn(xi, inv_norm);
        if (has_mask) {
            yi = __fmul_rn(yi, m);
        }
        out[start + i] = yi;
    }
}

// General kernel (cols > 32): one block per row, launched with
// blockDim.x = min(1024, next_power_of_two(cols)), matching Candle's fast_sum_f32
// exact scalar-head / float4-body / scalar-tail reduction order.
template <typename T>
__device__ __forceinline__ void l2norm_mask_general_impl(
    const T *__restrict__ x,
    const uint32_t *__restrict__ mask,
    float *__restrict__ out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) return;
    const size_t tid = threadIdx.x;
    const size_t start_idx = static_cast<size_t>(row) * static_cast<size_t>(cols);
    const size_t stop_idx = start_idx + static_cast<size_t>(cols);
    const size_t vec_start = (start_idx + 3u) / 4u;
    const size_t vec_stop = stop_idx / 4u;
    const size_t head_end = (vec_start * 4u < stop_idx) ? (vec_start * 4u) : stop_idx;

    float local_sum = 0.0f;
    for (size_t i = start_idx + tid; i < head_end; i += blockDim.x) {
        const float xi = load_elem(x, i);
        local_sum = __fadd_rn(local_sum, __fmul_rn(xi, xi));
    }
    for (size_t vi = vec_start + tid; vi < vec_stop; vi += blockDim.x) {
        const size_t base = vi * 4u;
        const float x0 = load_elem(x, base + 0u);
        const float x1 = load_elem(x, base + 1u);
        const float x2 = load_elem(x, base + 2u);
        const float x3 = load_elem(x, base + 3u);
        const float s0 = __fmul_rn(x0, x0);
        const float s1 = __fmul_rn(x1, x1);
        const float s2 = __fmul_rn(x2, x2);
        const float s3 = __fmul_rn(x3, x3);
        local_sum = __fadd_rn(local_sum, __fadd_rn(__fadd_rn(__fadd_rn(s0, s1), s2), s3));
    }
    const size_t tail_start = vec_stop * 4u;
    for (size_t i = tail_start + tid; i < stop_idx; i += blockDim.x) {
        const float xi = load_elem(x, i);
        local_sum = __fadd_rn(local_sum, __fmul_rn(xi, xi));
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum = __fadd_rn(local_sum, __shfl_xor_sync(0xffffffffu, local_sum, offset));
    }

    __shared__ float shr[32];
    __shared__ float s_inv_norm;
    const int warp_id = static_cast<int>(tid >> 5);
    const int lane_id = static_cast<int>(tid & 31u);
    if (lane_id == 0) shr[warp_id] = local_sum;
    __syncthreads();

    const int num_warps = static_cast<int>(blockDim.x >> 5);
    if (tid < 32u) {
        local_sum = (static_cast<int>(tid) < num_warps) ? shr[tid] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_sum = __fadd_rn(local_sum, __shfl_xor_sync(0xffffffffu, local_sum, offset));
        }
        if (tid == 0u) {
            s_inv_norm = compute_inv_norm(local_sum, eps);
        }
    }
    __syncthreads();

    const float inv_norm = s_inv_norm;
    const bool has_mask = (mask != nullptr);
    const float m = has_mask ? static_cast<float>(mask[row]) : 1.0f;
    for (size_t i = start_idx + tid; i < stop_idx; i += blockDim.x) {
        const float xi = load_elem(x, i);
        float yi = __fmul_rn(xi, inv_norm);
        if (has_mask) {
            yi = __fmul_rn(yi, m);
        }
        out[i] = yi;
    }
}

extern "C" __global__ void l2norm_mask_f32_128(
    const float *__restrict__ x,
    const uint32_t *__restrict__ mask,
    float *__restrict__ out,
    unsigned int rows,
    float eps
) {
    l2norm_mask_128_impl(x, mask, out, rows, eps);
}

extern "C" __global__ void l2norm_mask_bf16_128(
    const unsigned short *__restrict__ x,
    const uint32_t *__restrict__ mask,
    float *__restrict__ out,
    unsigned int rows,
    float eps
) {
    l2norm_mask_128_impl(x, mask, out, rows, eps);
}

extern "C" __global__ void l2norm_mask_small_f32(
    const float *__restrict__ x,
    const uint32_t *__restrict__ mask,
    float *__restrict__ out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    l2norm_mask_small_impl(x, mask, out, rows, cols, eps);
}

extern "C" __global__ void l2norm_mask_small_bf16(
    const unsigned short *__restrict__ x,
    const uint32_t *__restrict__ mask,
    float *__restrict__ out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    l2norm_mask_small_impl(x, mask, out, rows, cols, eps);
}

extern "C" __global__ void l2norm_mask_general_f32(
    const float *__restrict__ x,
    const uint32_t *__restrict__ mask,
    float *__restrict__ out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    l2norm_mask_general_impl(x, mask, out, rows, cols, eps);
}

extern "C" __global__ void l2norm_mask_general_bf16(
    const unsigned short *__restrict__ x,
    const uint32_t *__restrict__ mask,
    float *__restrict__ out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    l2norm_mask_general_impl(x, mask, out, rows, cols, eps);
}
