// Bit-exact M=48, K=768 BF16 GEMM kernels matching cuBLAS algoId=31
// (2-way sliced-K, K_STEP=64: acc0 over k0+0..31, acc1 over k0+32..63 via
// mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, then acc0 + acc1,
// then cvt.rn.bf16.f32) and fused rounded GeGLU matching geglu.cu.
//
// Launch configuration (for M=48, K=768):
//   fused_wi_geglu_bf16_m48_k768:
//     grid  = (inter / 16, 1, 1)  [72 CTAs for inter = 1152]
//     block = (384, 1, 1)         [12 warps: 3 M-warps x 2 N-warps x 2 K-warps]
//     smem  = 0 dynamic bytes     [40,960 bytes static shared memory, <= 48 KB]
//     requires: inter % 16 == 0, 16-byte aligned input/weight, 4-byte aligned output
//
//   gemm_bf16_m48_k768:
//     grid  = (n_out / 32, 1, 1)  [72 CTAs for n_out = 2304 (Wqkv)]
//     block = (384, 1, 1)         [12 warps: 3 M-warps x 2 N-warps x 2 K-warps]
//     smem  = 0 dynamic bytes     [40,960 bytes static shared memory, <= 48 KB]
//     requires: n_out % 32 == 0, 16-byte aligned input/weight, 4-byte aligned output

#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ unsigned short round_bf16(float x) {
    unsigned short result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(x));
    return result;
}

__device__ __forceinline__ unsigned int mul_bf16_pair(unsigned int a, unsigned int b) {
    unsigned int result;
    // The negative-zero addend matches Ampere __hmul, including signed zero.
    asm("{ .reg .b32 z; mov.b32 z, 0x80008000; fma.rn.bf16x2 %0, %1, %2, z; }"
        : "=r"(result) : "r"(a), "r"(b));
    return result;
}

__device__ __forceinline__ unsigned int geglu_pair_from_f32(
    float act0_f, float act1_f, float gate0_f, float gate1_f
) {
    const unsigned short a0 = round_bf16(act0_f);
    const unsigned short a1 = round_bf16(act1_f);
    const unsigned short g0 = round_bf16(gate0_f);
    const unsigned short g1 = round_bf16(gate1_f);
    const unsigned int act_pair = static_cast<unsigned int>(a0) | (static_cast<unsigned int>(a1) << 16);
    const unsigned int gate_pair = static_cast<unsigned int>(g0) | (static_cast<unsigned int>(g1) << 16);
    const unsigned int cdf0 = round_bf16(normcdff(__uint_as_float(static_cast<unsigned int>(a0) << 16)));
    const unsigned int cdf1 = round_bf16(normcdff(__uint_as_float(static_cast<unsigned int>(a1) << 16)));
    const unsigned int gelu = mul_bf16_pair(act_pair, cdf0 | (cdf1 << 16));
    return mul_bf16_pair(gelu, gate_pair);
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ uint64_t make_evict_last_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ void cp_async_cg_16_hint(
    uint32_t smem_addr, const void *gmem_ptr, uint64_t policy
) {
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

template <bool IS_GEGLU>
__device__ __forceinline__ void gemm_m48_k768_core(
    const unsigned short *__restrict__ A,
    const unsigned short *__restrict__ B,
    unsigned short *__restrict__ C,
    unsigned int out_cols
) {
    constexpr int K = 768;
    constexpr int K_STEP = 64;
    constexpr int K_TILES = K / K_STEP; // 12
    constexpr int STAGES = 4;
    constexpr int N_OUT = IS_GEGLU ? 16 : 32;
    constexpr int STAGE_A_BYTES = 48 * 128; // 6,144 bytes (48 rows x 64 bf16)
    constexpr int STAGE_B_BYTES = 32 * 128; // 4,096 bytes (32 rows x 64 bf16)
    constexpr int STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES; // 10,240 bytes

    // 4 * 10,240 = 40,960 bytes (<= 48 KB static shared memory limit).
    __shared__ __align__(16) unsigned char smem_raw[STAGES * STAGE_BYTES];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = threadIdx.x;       // 0..383 (12 warps -> 3 warps/scheduler on SM 8.x)
    const int warp = tid >> 5;         // 0..11
    const int lane = tid & 31;         // 0..31
    const int mw = warp >> 2;          // 0..2  (M tile: 3 x 16 = 48)
    const int nw = (warp >> 1) & 1;    // 0..1  (N tile: 2 x 16 B-rows = 32)
    const int kw = warp & 1;           // 0..1  (K slice: 0 -> k0+0..31, 1 -> k0+32..63)
    const int group = lane >> 2;       // 0..7
    const int tid4 = lane & 3;         // 0..3
    const int m0 = mw * 16;
    const unsigned int n0 = blockIdx.x * N_OUT;

    const uint64_t pol_B = make_evict_first_policy();
    const uint64_t pol_A = make_evict_last_policy();

    // A: 48 rows x 8 uint4s = 384 uint4s -> 1 cp.async per thread, 8-chunk XOR swizzle.
    const int a_r = tid >> 3;
    const int a_c = tid & 7;
    const uint32_t sA_off = static_cast<uint32_t>(((a_r << 3) | (a_c ^ (a_r & 7))) << 4);
    const unsigned short *gA = A + static_cast<size_t>(a_r) * K + (a_c << 3);

    // B: 32 rows x 8 uint4s = 256 uint4s -> warps 0..7 (tid < 256) issue 1 cp.async each.
    // For GeGLU: rows 0..15 hold contiguous act weights [n0..n0+15],
    //            rows 16..31 hold contiguous gate weights [out_cols+n0..out_cols+n0+15].
    const int b_r = tid >> 3;
    const int b_c = tid & 7;
    const uint32_t sB_off = static_cast<uint32_t>(STAGE_A_BYTES + (((b_r << 3) | (b_c ^ (b_r & 7))) << 4));
    unsigned int b_gr = 0;
    if (tid < 256) {
        if constexpr (IS_GEGLU) {
            b_gr = (b_r < 16)
                ? (n0 + static_cast<unsigned int>(b_r))
                : (out_cols + n0 + static_cast<unsigned int>(b_r - 16));
        } else {
            b_gr = n0 + static_cast<unsigned int>(b_r);
        }
    }
    const unsigned short *gB = B + static_cast<size_t>(b_gr) * K + (b_c << 3);

    auto issue_load = [&](int stage, int kt) {
        const uint32_t st_base = smem_base + static_cast<uint32_t>(stage * STAGE_BYTES);
        const int k0 = kt * K_STEP;
        if (tid < 256) {
            cp_async_cg_16_hint(st_base + sB_off, gB + k0, pol_B);
        }
        cp_async_cg_16_hint(st_base + sA_off, gA + k0, pol_A);
        cp_async_commit();
    };

    // Bank-conflict-free ldmatrix.x4 offsets within a stage for each warp's 32-wide K-slice.
    const int k_chunk_base = kw * 4;
    const int ldA_row = m0 + (lane & 15);
    const uint32_t ldA_off0 = static_cast<uint32_t>(
        ((ldA_row << 3) | ((k_chunk_base + (lane >> 4)) ^ (ldA_row & 7))) << 4
    );
    const uint32_t ldA_off1 = static_cast<uint32_t>(
        ((ldA_row << 3) | ((k_chunk_base + 2 + (lane >> 4)) ^ (ldA_row & 7))) << 4
    );

    const int ldB_row = IS_GEGLU
        ? (((lane >> 4) << 4) + nw * 8 + (lane & 7))
        : (nw * 16 + ((lane >> 4) << 3) + (lane & 7));
    const uint32_t ldB_off0 = static_cast<uint32_t>(
        STAGE_A_BYTES + (((ldB_row << 3) | ((k_chunk_base + ((lane >> 3) & 1)) ^ (ldB_row & 7))) << 4)
    );
    const uint32_t ldB_off1 = static_cast<uint32_t>(
        STAGE_A_BYTES + (((ldB_row << 3) | ((k_chunk_base + 2 + ((lane >> 3) & 1)) ^ (ldB_row & 7))) << 4)
    );

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    auto compute_stage = [&](int stage) {
        const uint32_t st_base = smem_base + static_cast<uint32_t>(stage * STAGE_BYTES);
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        uint32_t a0n, a1n, a2n, a3n, b0n, b1n, b2n, b3n;
        ldmatrix_x4(a0, a1, a2, a3, st_base + ldA_off0);
        ldmatrix_x4(b0, b1, b2, b3, st_base + ldB_off0);
        ldmatrix_x4(a0n, a1n, a2n, a3n, st_base + ldA_off1);
        ldmatrix_x4(b0n, b1n, b2n, b3n, st_base + ldB_off1);
        mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
        mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
        mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0n, a1n, a2n, a3n, b0n, b1n);
        mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0n, a1n, a2n, a3n, b2n, b3n);
    };

    // Prime pipeline with STAGES - 1 = 3 async groups (kt = 0, 1, 2).
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue_load(s, s);
    }

    // Main pipelined loop: kt = 0..8 (issues kt = 3..11).
    #pragma unroll
    for (int kt = 0; kt < K_TILES - (STAGES - 1); ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        issue_load((kt + STAGES - 1) % STAGES, kt + STAGES - 1);
        compute_stage(kt % STAGES);
    }

    // Drain tail: kt = 9 (stage 1), kt = 10 (stage 2), kt = 11 (stage 3).
    cp_async_wait<2>(); __syncthreads(); compute_stage(1);
    cp_async_wait<1>(); __syncthreads(); compute_stage(2);
    cp_async_wait<0>(); __syncthreads(); compute_stage(3);

    // Stage 0 (smem_raw[0..10239]) was last read at kt = 8, followed by 3 __syncthreads().
    // Reuse stage 0 directly for the 6,144-byte float4 K-slice exchange (zero extra barrier).
    float4 *sred = reinterpret_cast<float4 *>(smem_raw);
    const int my_slot = (((mw * 2 + nw) * 2 + kw) << 5) + lane;
    const int peer_slot = (((mw * 2 + nw) * 2 + (kw ^ 1)) << 5) + lane;

    // kw = 0 owns top 8 rows (d0, d1); kw = 1 owns bottom 8 rows (d2, d3).
    // All 12 warps participate in the final add, GeGLU, and store in parallel.
    sred[my_slot] = (kw == 0)
        ? make_float4(acc[0][2], acc[0][3], acc[1][2], acc[1][3])
        : make_float4(acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
    __syncthreads();

    const float4 peer = sred[peer_slot];
    float t0_0, t0_1, t1_0, t1_1;
    int row;
    if (kw == 0) {
        t0_0 = acc[0][0] + peer.x;
        t0_1 = acc[0][1] + peer.y;
        t1_0 = acc[1][0] + peer.z;
        t1_1 = acc[1][1] + peer.w;
        row = m0 + group;
    } else {
        t0_0 = peer.x + acc[0][2];
        t0_1 = peer.y + acc[0][3];
        t1_0 = peer.z + acc[1][2];
        t1_1 = peer.w + acc[1][3];
        row = m0 + group + 8;
    }

    if constexpr (IS_GEGLU) {
        const unsigned int col = n0 + static_cast<unsigned int>(nw * 8 + 2 * tid4);
        *reinterpret_cast<unsigned int *>(C + static_cast<size_t>(row) * out_cols + col) =
            geglu_pair_from_f32(t0_0, t0_1, t1_0, t1_1);
    } else {
        const unsigned int col0 = n0 + static_cast<unsigned int>(nw * 16 + 2 * tid4);
        const unsigned int col1 = col0 + 8;
        *reinterpret_cast<unsigned int *>(C + static_cast<size_t>(row) * out_cols + col0) =
            static_cast<unsigned int>(round_bf16(t0_0)) |
            (static_cast<unsigned int>(round_bf16(t0_1)) << 16);
        *reinterpret_cast<unsigned int *>(C + static_cast<size_t>(row) * out_cols + col1) =
            static_cast<unsigned int>(round_bf16(t1_0)) |
            (static_cast<unsigned int>(round_bf16(t1_1)) << 16);
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(384, 1) void fused_wi_geglu_bf16_m48_k768(
    const unsigned short *__restrict__ input,
    const unsigned short *__restrict__ weight,
    unsigned short *__restrict__ output,
    unsigned int inter
) {
    gemm_m48_k768_core<true>(input, weight, output, inter);
}

extern "C" __global__ __launch_bounds__(384, 1) void gemm_bf16_m48_k768(
    const unsigned short *__restrict__ input,
    const unsigned short *__restrict__ weight,
    unsigned short *__restrict__ output,
    unsigned int n_out
) {
    gemm_m48_k768_core<false>(input, weight, output, n_out);
}
