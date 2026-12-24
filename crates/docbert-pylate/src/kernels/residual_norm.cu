// Preserve Candle's BF16 add rounding and LayerNorm reduction order.
#include <math.h>
__device__ __forceinline__ unsigned short add_bf16(unsigned short a, unsigned short b) {
    unsigned short r;
    asm("{ .reg .b16 one; mov.b16 one, 0x3f80; fma.rn.bf16 %0,%1,one,%2; }"
        : "=h"(r) : "h"(a), "h"(b));
    return r;
}
__device__ __forceinline__ float decode_bf16(unsigned short a) {
    return __uint_as_float(static_cast<unsigned int>(a) << 16);
}

// Specialized width-768 path: 8 warps (256 threads) per row load x, y, weight
// and write both outputs in parallel (3 elements per thread), while warp 0
// executes the exact 32-lane sequential reduction and XOR shuffle order.
extern "C" __global__ void add_and_normalize_bf16_768(
    const unsigned short *__restrict__ x,
    const unsigned short *__restrict__ y,
    const unsigned short *__restrict__ weight,
    unsigned short *__restrict__ out,
    unsigned int count, int ncols, float eps
) {
    __shared__ float smem[24][32];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    const unsigned int start = blockIdx.x * 768u;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    unsigned short vx[3];
    unsigned short vy[3];
    unsigned short vw[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int j = warp * 3 + k;
        const unsigned int col = lane + 32 * j;
        vx[k] = x[start + col];
        vy[k] = y[start + col];
        vw[k] = __ldg(&weight[col]);
    }

    float vals[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int j = warp * 3 + k;
        const unsigned int at = start + lane + 32 * j;
        const unsigned short sum = add_bf16(vx[k], vy[k]);
        out[at] = sum;
        const float xi = decode_bf16(sum);
        vals[k] = xi;
        smem[j][lane] = xi;
    }
    __syncthreads();

    if (warp == 0) {
        float2 mean_var = make_float2(0.f, 0.f);
#pragma unroll
        for (int j = 0; j < 24; ++j) {
            const float xi = smem[j][lane];
            mean_var.x += xi;
            mean_var.y += xi * xi;
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            mean_var.x += __shfl_xor_sync(0xffffffff, mean_var.x, mask, 32);
            mean_var.y += __shfl_xor_sync(0xffffffff, mean_var.y, mask, 32);
        }
        if (lane == 0) {
            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            s_mean = mean;
            s_inv_std = rsqrtf(var + eps);
        }
    }
    __syncthreads();

    const float mean = s_mean;
    const float inv_std = s_inv_std;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int j = warp * 3 + k;
        const int col = lane + 32 * j;
        const float lhs = (vals[k] - mean) * inv_std;
        // The trunk LayerNorm has a persistent +0 bias. Preserve its FMA.
        const float value = __fmaf_rn(lhs, decode_bf16(vw[k]), 0.f);
        unsigned short result;
        asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(result) : "f"(value));
        out[count + start + col] = result;
    }
}

extern "C" __global__ void add_and_normalize_bf16(
    const unsigned short *__restrict__ x,
    const unsigned short *__restrict__ y,
    const unsigned short *__restrict__ weight,
    unsigned short *__restrict__ out,
    unsigned int count, int ncols, float eps
) {
    const unsigned int start = blockIdx.x * ncols;
    const int tid = threadIdx.x;
    float2 mean_var = make_float2(0.f, 0.f);
    for (int col = tid; col < ncols; col += blockDim.x) {
        const unsigned short sum = add_bf16(x[start + col], y[start + col]);
        out[start + col] = sum;
        const float xi = decode_bf16(sum);
        mean_var.x += xi;
        mean_var.y += xi * xi;
    }
    // Same lane traversal and XOR shuffle order as candle-kernels/reduce.cu.
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        mean_var.x += __shfl_xor_sync(0xffffffff, mean_var.x, mask, 32);
        mean_var.y += __shfl_xor_sync(0xffffffff, mean_var.y, mask, 32);
    }
    if (blockDim.x > 32) {
        __shared__ float2 sums[32];
        const int warp = tid / 32, lane = tid % 32;
        if (lane == 0) sums[warp] = mean_var;
        __syncthreads();
        mean_var = sums[lane];
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            mean_var.x += __shfl_xor_sync(0xffffffff, mean_var.x, mask, 32);
            mean_var.y += __shfl_xor_sync(0xffffffff, mean_var.y, mask, 32);
        }
    }
    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);
    for (int col = tid; col < ncols; col += blockDim.x) {
        const float lhs = (decode_bf16(out[start + col]) - mean) * inv_std;
        // The trunk LayerNorm has a persistent +0 bias. Preserve its FMA.
        const float value = __fmaf_rn(lhs, decode_bf16(weight[col]), 0.f);
        unsigned short result;
        asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(result) : "f"(value));
        out[count + start + col] = result;
    }
}
