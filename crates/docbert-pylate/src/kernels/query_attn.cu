// Singleton query bidirectional attention kernel for ModernBERT / ColBERT:
//   B = 1, H = 12, Q = 48, K <= 48, D = 64, BF16, unmasked bidirectional.
// Reads valid_k = seqlens_k[1] from device memory so it works unchanged inside
// a captured CUDA graph across varying valid query lengths (0..=48).
//
// Preserves candle-flash-attn 0.11.1's flash_fwd_hdim64_bf16_sm80 rounding
// and reduction order bit-for-bit (sm_80+), independent of --use_fast_math.

#include <stdint.h>

namespace {

__device__ __forceinline__ float fa2_fma(float a, float b, float c) {
    float d;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}

__device__ __forceinline__ float fa2_mul(float a, float b) {
    float d;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float fa2_add(float a, float b) {
    float d;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float fa2_max(float a, float b) {
    float d;
    asm("max.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float fa2_exp2(float x) {
    float d;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(x));
    return d;
}

__device__ __forceinline__ float fa2_rcp(float x) {
    float d;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(x));
    return d;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t res;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(res) : "f"(a), "f"(b));
    return res;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3,
    uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3,
    uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void *gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_cg_16_zero(uint32_t smem_addr, const void *gmem_ptr, int pred) {
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// Bank-conflict-free XOR swizzle for 64-bf16 (128-byte = 8 x 16-byte chunks) rows.
__device__ __forceinline__ int swizzle64_elems(int row, int chunk) {
    return row * 64 + ((chunk ^ (row & 7)) << 3);
}

template <int KSteps>
__device__ __forceinline__ void run_ksteps(
    const unsigned short *__restrict__ Q,
    const unsigned short *__restrict__ K,
    const unsigned short *__restrict__ V,
    unsigned short *__restrict__ O,
    unsigned short *sQ,
    uint32_t sQ_base,
    uint32_t sK_base,
    uint32_t sV_base,
    const int q_row_base,
    const int head_off,
    const uint32_t q_row_stride,
    const uint32_t k_row_stride,
    const uint32_t v_row_stride,
    const uint32_t o_row_stride,
    const int valid_k,
    const float scale_log2,
    const int tid,
    const int warp_id,
    const int lane
) {
    constexpr int NTiles = KSteps * 2;
    const float neg_inf = __int_as_float(0xff800000);
    const int r16 = tid >> 3;  // 0..15 (128 threads load 16 rows x 64 bf16 in 1 instruction)
    const int c8 = tid & 7;    // 0..7  (8 chunks of 16 bytes = 128 bytes/row)

    // Stage 0: Q[q_row_base..+15] + K[0..15]
    {
        uint32_t dst = sQ_base + (swizzle64_elems(r16, c8) << 1);
        const void *src = Q + (size_t)(q_row_base + r16) * q_row_stride + head_off + (c8 << 3);
        cp_async_cg_16(dst, src);
    }
    {
        uint32_t dst = sK_base + (swizzle64_elems(r16, c8) << 1);
        const void *src = K + (size_t)(r16 < valid_k ? r16 : 0) * k_row_stride + head_off + (c8 << 3);
        cp_async_cg_16_zero(dst, src, r16 < valid_k);
    }
    cp_async_commit();

    // Stage 1 (when KSteps > 1): K[16..KSteps*16-1]
    if constexpr (KSteps > 1) {
        #pragma unroll
        for (int step = 1; step < KSteps; ++step) {
            int row = (step << 4) + r16;
            uint32_t dst = sK_base + (swizzle64_elems(row, c8) << 1);
            const void *src = K + (size_t)(row < valid_k ? row : 0) * k_row_stride + head_off + (c8 << 3);
            cp_async_cg_16_zero(dst, src, row < valid_k);
        }
        cp_async_commit();
    }

    // Final stage: V[0..KSteps*16-1] (zero-padded for rows >= valid_k)
    #pragma unroll
    for (int step = 0; step < KSteps; ++step) {
        int row = (step << 4) + r16;
        uint32_t dst = sV_base + (swizzle64_elems(row, c8) << 1);
        const void *src = V + (size_t)(row < valid_k ? row : 0) * v_row_stride + head_off + (c8 << 3);
        cp_async_cg_16_zero(dst, src, row < valid_k);
    }
    cp_async_commit();

    // Wait for Stage 0 (Q + K[0..15]) while K[16..] and V continue arriving in background.
    constexpr int wait_stage0 = (KSteps > 1) ? 2 : 1;
    cp_async_wait<wait_stage0>();
    __syncthreads();

    // Load Q (16x64) into A-fragment registers across all 4 SM sub-partitions simultaneously.
    uint32_t q_reg[4][4];
    const int q_ldm_row = lane & 15;
    const int q_ldm_c_off = lane >> 4;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int chunk = (ks << 1) + q_ldm_c_off;
        uint32_t addr = sQ_base + (swizzle64_elems(q_ldm_row, chunk) << 1);
        ldmatrix_x4(q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], addr);
    }

    // S = Q @ K^T (exact m16n8k16 accumulation order: ks = 0, 1, 2, 3)
    float acc_s[NTiles][4];
    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        acc_s[nt][0] = 0.0f;
        acc_s[nt][1] = 0.0f;
        acc_s[nt][2] = 0.0f;
        acc_s[nt][3] = 0.0f;
    }

    const int k_ldm_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int k_ldm_c_off = (lane >> 3) & 1;

    #pragma unroll
    for (int step = 0; step < KSteps; ++step) {
        if constexpr (KSteps > 1) {
            if (step == 1) {
                cp_async_wait<1>();
                __syncthreads();
            }
        }
        const int k_row_base = step << 4;
        const int nt0 = step << 1;
        const int nt1 = nt0 + 1;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int row = k_row_base + k_ldm_row_off;
            int chunk = (ks << 1) + k_ldm_c_off;
            uint32_t addr = sK_base + (swizzle64_elems(row, chunk) << 1);
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, addr);
            mma_m16n8k16_bf16(
                acc_s[nt0][0], acc_s[nt0][1], acc_s[nt0][2], acc_s[nt0][3],
                q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                b0, b1,
                acc_s[nt0][0], acc_s[nt0][1], acc_s[nt0][2], acc_s[nt0][3]
            );
            mma_m16n8k16_bf16(
                acc_s[nt1][0], acc_s[nt1][1], acc_s[nt1][2], acc_s[nt1][3],
                q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                b2, b3,
                acc_s[nt1][0], acc_s[nt1][1], acc_s[nt1][2], acc_s[nt1][3]
            );
        }
    }

    // Mask out columns >= valid_k (only possible in the final KStep)
    const int col_lane = (lane & 3) << 1;
    #pragma unroll
    for (int nt = (KSteps - 1) * 2; nt < NTiles; ++nt) {
        int c0 = (nt << 3) + col_lane;
        int c1 = c0 + 1;
        if (c0 >= valid_k) {
            acc_s[nt][0] = neg_inf;
            acc_s[nt][2] = neg_inf;
        }
        if (c1 >= valid_k) {
            acc_s[nt][1] = neg_inf;
            acc_s[nt][3] = neg_inf;
        }
    }

    // Row max matching FlashAttention2 reduction order
    float rmax0 = fa2_max(acc_s[0][0], acc_s[0][1]);
    float rmax1 = fa2_max(acc_s[0][2], acc_s[0][3]);
    #pragma unroll
    for (int nt = 1; nt < NTiles; ++nt) {
        rmax0 = fa2_max(rmax0, acc_s[nt][0]);
        rmax0 = fa2_max(rmax0, acc_s[nt][1]);
        rmax1 = fa2_max(rmax1, acc_s[nt][2]);
        rmax1 = fa2_max(rmax1, acc_s[nt][3]);
    }
    rmax0 = fa2_max(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
    rmax0 = fa2_max(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
    rmax1 = fa2_max(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
    rmax1 = fa2_max(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));

    const float max_scaled0 = (rmax0 == neg_inf) ? 0.0f : fa2_mul(rmax0, scale_log2);
    const float max_scaled1 = (rmax1 == neg_inf) ? 0.0f : fa2_mul(rmax1, scale_log2);

    // exp2 + left-to-right thread sum + BF16 pack into P A-fragment registers
    float rsum0 = 0.0f;
    float rsum1 = 0.0f;
    uint32_t p_reg[KSteps][4];
    #pragma unroll
    for (int step = 0; step < KSteps; ++step) {
        const int nt0 = step << 1;
        const int nt1 = nt0 + 1;

        float e00 = fa2_exp2(fa2_fma(acc_s[nt0][0], scale_log2, -max_scaled0));
        float e01 = fa2_exp2(fa2_fma(acc_s[nt0][1], scale_log2, -max_scaled0));
        float e10 = fa2_exp2(fa2_fma(acc_s[nt0][2], scale_log2, -max_scaled1));
        float e11 = fa2_exp2(fa2_fma(acc_s[nt0][3], scale_log2, -max_scaled1));

        if (step == 0) {
            rsum0 = fa2_add(e00, e01);
            rsum1 = fa2_add(e10, e11);
        } else {
            rsum0 = fa2_add(fa2_add(rsum0, e00), e01);
            rsum1 = fa2_add(fa2_add(rsum1, e10), e11);
        }

        p_reg[step][0] = pack_bf16x2(e00, e01);
        p_reg[step][1] = pack_bf16x2(e10, e11);

        float f00 = fa2_exp2(fa2_fma(acc_s[nt1][0], scale_log2, -max_scaled0));
        float f01 = fa2_exp2(fa2_fma(acc_s[nt1][1], scale_log2, -max_scaled0));
        float f10 = fa2_exp2(fa2_fma(acc_s[nt1][2], scale_log2, -max_scaled1));
        float f11 = fa2_exp2(fa2_fma(acc_s[nt1][3], scale_log2, -max_scaled1));

        rsum0 = fa2_add(fa2_add(rsum0, f00), f01);
        rsum1 = fa2_add(fa2_add(rsum1, f10), f11);

        p_reg[step][2] = pack_bf16x2(f00, f01);
        p_reg[step][3] = pack_bf16x2(f10, f11);
    }

    // Quad-allreduce row_sum in exact FA2 order (xor 2 then xor 1)
    rsum0 = fa2_add(rsum0, __shfl_xor_sync(0xffffffffu, rsum0, 2));
    rsum0 = fa2_add(rsum0, __shfl_xor_sync(0xffffffffu, rsum0, 1));
    rsum1 = fa2_add(rsum1, __shfl_xor_sync(0xffffffffu, rsum1, 2));
    rsum1 = fa2_add(rsum1, __shfl_xor_sync(0xffffffffu, rsum1, 1));

    // Wait for V
    cp_async_wait<0>();
    __syncthreads();

    // O = P @ V: Split-D4 across the 4 warps (each warp owns 16 D-columns = 2 d-tiles)
    float acc_o[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const int v_ldm_row_off = lane & 15;
    const int v_ldm_c_off = lane >> 4;
    const int d_chunk_base = warp_id << 1;

    #pragma unroll
    for (int step = 0; step < KSteps; ++step) {
        int v_row = (step << 4) + v_ldm_row_off;
        int chunk = d_chunk_base + v_ldm_c_off;
        uint32_t addr = sV_base + (swizzle64_elems(v_row, chunk) << 1);
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_trans(b0, b1, b2, b3, addr);
        mma_m16n8k16_bf16(
            acc_o[0][0], acc_o[0][1], acc_o[0][2], acc_o[0][3],
            p_reg[step][0], p_reg[step][1], p_reg[step][2], p_reg[step][3],
            b0, b1,
            acc_o[0][0], acc_o[0][1], acc_o[0][2], acc_o[0][3]
        );
        mma_m16n8k16_bf16(
            acc_o[1][0], acc_o[1][1], acc_o[1][2], acc_o[1][3],
            p_reg[step][0], p_reg[step][1], p_reg[step][2], p_reg[step][3],
            b2, b3,
            acc_o[1][0], acc_o[1][1], acc_o[1][2], acc_o[1][3]
        );
    }

    // Normalize + BF16 pack into sQ (dead after __syncthreads()) -> coalesced 128B/row uint4 store
    const float inv_sum0 = (rsum0 == 0.0f || rsum0 != rsum0) ? 1.0f : fa2_rcp(rsum0);
    const float inv_sum1 = (rsum1 == 0.0f || rsum1 != rsum1) ? 1.0f : fa2_rcp(rsum1);
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int sw0 = r0 & 7;
    const int sw1 = r1 & 7;

    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        int chunk = d_chunk_base + dt;
        int c0 = ((chunk ^ sw0) << 3) + col_lane;
        int c1 = ((chunk ^ sw1) << 3) + col_lane;
        *reinterpret_cast<uint32_t *>(sQ + r0 * 64 + c0) = pack_bf16x2(fa2_mul(acc_o[dt][0], inv_sum0), fa2_mul(acc_o[dt][1], inv_sum0));
        *reinterpret_cast<uint32_t *>(sQ + r1 * 64 + c1) = pack_bf16x2(fa2_mul(acc_o[dt][2], inv_sum1), fa2_mul(acc_o[dt][3], inv_sum1));
    }
    __syncthreads();

    uint4 val = *reinterpret_cast<const uint4 *>(sQ + swizzle64_elems(r16, c8));
    *reinterpret_cast<uint4 *>(
        O + (size_t)(q_row_base + r16) * o_row_stride + head_off + (c8 << 3)
    ) = val;
}

} // namespace

extern "C" __global__ __launch_bounds__(128)
void singleton_query_attn_bf16(
    const unsigned short *__restrict__ Q,
    const unsigned short *__restrict__ K,
    const unsigned short *__restrict__ V,
    unsigned short *__restrict__ O,
    const uint32_t *__restrict__ seqlens_k,
    const uint32_t q_row_stride,
    const uint32_t k_row_stride,
    const uint32_t v_row_stride,
    const uint32_t o_row_stride,
    const float scale_log2
) {
    const int q_block = blockIdx.x;   // 0, 1, 2
    const int head = blockIdx.y;      // 0..11
    const int tid = threadIdx.x;      // 0..127
    const int warp_id = tid >> 5;     // 0..3
    const int lane = tid & 31;        // 0..31

    int valid_k = static_cast<int>(seqlens_k[1]);
    if (valid_k > 48) valid_k = 48;
    const int q_row_base = q_block * 16;
    const int head_off = head * 64;

    if (valid_k <= 0) {
        const int r = tid >> 3;
        const int c = (tid & 7) << 3;
        *reinterpret_cast<uint4 *>(
            O + (size_t)(q_row_base + r) * o_row_stride + head_off + c
        ) = make_uint4(0, 0, 0, 0);
        return;
    }

    __shared__ __align__(16) unsigned short smem[112 * 64]; // 14,336 bytes
    unsigned short *sQ = smem;
    unsigned short *sK = smem + 16 * 64;
    unsigned short *sV = smem + 64 * 64;
    const uint32_t sQ_base = static_cast<uint32_t>(__cvta_generic_to_shared(sQ));
    const uint32_t sK_base = static_cast<uint32_t>(__cvta_generic_to_shared(sK));
    const uint32_t sV_base = static_cast<uint32_t>(__cvta_generic_to_shared(sV));

    if (valid_k <= 16) {
        run_ksteps<1>(
            Q, K, V, O, sQ, sQ_base, sK_base, sV_base,
            q_row_base, head_off, q_row_stride, k_row_stride, v_row_stride, o_row_stride,
            valid_k, scale_log2, tid, warp_id, lane
        );
    } else if (valid_k <= 32) {
        run_ksteps<2>(
            Q, K, V, O, sQ, sQ_base, sK_base, sV_base,
            q_row_base, head_off, q_row_stride, k_row_stride, v_row_stride, o_row_stride,
            valid_k, scale_log2, tid, warp_id, lane
        );
    } else {
        run_ksteps<3>(
            Q, K, V, O, sQ, sQ_base, sK_base, sV_base,
            q_row_base, head_off, q_row_stride, k_row_stride, v_row_stride, o_row_stride,
            valid_k, scale_log2, tid, warp_id, lane
        );
    }
}
