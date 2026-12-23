#include "s4_mma_kernels.h"
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// ---------------------------------------------------------------------------
// Low-level PTX helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int64_t cvt_s64_s32(int32_t v) {
    int64_t out;
    asm("cvt.s64.s32 %0, %1;" : "=l"(out) : "r"(v));
    return out;
}

__device__ __forceinline__ int swizzle64_chunk(int row, int chunk16) {
    return chunk16 ^ ((row >> 1) & 3);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
__device__ __forceinline__ void ldmatrix_x1(uint32_t& r0, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.x1.m8n8.shared.b16 {%0}, [%1];\n"
                 : "=r"(r0) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m8n8k32_s4(
    int32_t& c0, int32_t& c1, uint32_t a0, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(c0), "=r"(c1)
        : "r"(a0), "r"(b0), "r"(c0), "r"(c1));
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ int swizzle32_chunk(int row, int chunk16) {
    return chunk16 ^ ((row >> 2) & 1);
}

__device__ __forceinline__ void cp_async_cg_16_fast(uint32_t dst_smem, const void* src_gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(dst_smem), "l"(src_gmem));
}

__device__ __forceinline__ void cp_async_cg_16_pred(uint32_t dst_smem, const void* src_gmem, bool pred) {
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst_smem), "l"(src_gmem), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void mma_m16n8k64_s4(
    int32_t c[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

__device__ __forceinline__ void mma_sp_m16n8k128_s4(
    int32_t c[4], const uint32_t a[4], const uint32_t b[4], uint32_t e) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, "
        "{%12, %13, %14, %15}, %16, 0x0;\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]),
          "r"(e));
}
#endif

__device__ __forceinline__ void swizzle_cta_mn(
    int linear_id, int grid_m, int grid_n, int& pid_m, int& pid_n) {
    constexpr int GROUP_M = 8;
    int num_pid_in_group = GROUP_M * grid_n;
    int group_id = linear_id / num_pid_in_group;
    int first_pid_m = group_id * GROUP_M;
    int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    int rem = linear_id - group_id * num_pid_in_group;
    pid_m = first_pid_m + (rem % group_size_m);
    pid_n = rem / group_size_m;
}

__device__ __forceinline__ int64_t apply_s4_epilogue(
    int64_t val, int64_t mul_q16, int out_rshift, int64_t res) {
    if (mul_q16 > 0) {
        int64_t rnd = (out_rshift > 0) ? (1LL << (out_rshift - 1)) : 0LL;
        val = (val * mul_q16 + rnd) >> out_rshift;
    }
    return val + res;
}

// ---------------------------------------------------------------------------
// 1. sm_86 DENSE s4.s4 -> .s32 -> .s64 (or .s32) GEMM (m16n8k64)
//    2 CTAs/SM, 0 spills, single-loop hot-plane fusion, static stage offsets
// ---------------------------------------------------------------------------
template <int BM, int BN, int WARPS_M, int WARPS_N, bool OUT_I64>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, 2)
s4_gemm_dense_sm86_kernel(
    const uint8_t* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X1_hot,
    const uint8_t* __restrict__ W_hot,
    int64_t* __restrict__ out_i64,
    int32_t* __restrict__ out_i32,
    int M, int N, int K, int K_hot,
    int grid_m, int grid_n,
    int split_k,
    int64_t mul_q16,
    int out_rshift,
    const int64_t* __restrict__ residual_i64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BK = 128;
    constexpr int BK_B = BK / 2;
    constexpr int STAGES = 3;
    constexpr int NUM_WARPS = WARPS_M * WARPS_N;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int WM_TILE = BM / WARPS_M;
    constexpr int WN_TILE = BN / WARPS_N;
    constexpr int MMA_M = WM_TILE / 16;
    constexpr int MMA_N = WN_TILE / 8;

    __shared__ __align__(128) uint8_t sA[STAGES][BM * BK_B];
    __shared__ __align__(128) uint8_t sB[STAGES][BN * BK_B];

    int pid_m, pid_n;
    swizzle_cta_mn(blockIdx.x, grid_m, grid_n, pid_m, pid_n);
    int split_idx = blockIdx.y;

    int block_m = pid_m * BM;
    int block_n = pid_n * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = (warp_id / WARPS_N) * WM_TILE;
    int warp_n = (warp_id % WARPS_N) * WN_TILE;

    int32_t acc[MMA_M][MMA_N][4];
    #pragma unroll
    for (int wm = 0; wm < MMA_M; ++wm)
        #pragma unroll
        for (int wn = 0; wn < MMA_N; ++wn)
            acc[wm][wn][0] = acc[wm][wn][1] = acc[wm][wn][2] = acc[wm][wn][3] = 0;

    bool do_hot = (X1_hot != nullptr) && (K_hot > 0) && (split_idx == 0);
    int start_phase = do_hot ? 0 : 1;

    for (int phase = start_phase; phase < 2; ++phase) {
        const uint8_t* X_ptr = (phase == 0) ? X1_hot : X;
        const uint8_t* W_ptr = (phase == 0) ? W_hot : W;
        int K_dim = (phase == 0) ? K_hot : K;
        int K_bytes = K_dim >> 1;

        int total_k_tiles = (K_dim + BK - 1) / BK;
        int t_start, num_tiles;
        if (phase == 0) {
            t_start = 0;
            num_tiles = total_k_tiles;
        } else {
            int tiles_per_split = (total_k_tiles + split_k - 1) / split_k;
            t_start = split_idx * tiles_per_split;
            int t_end = min(total_k_tiles, t_start + tiles_per_split);
            num_tiles = t_end - t_start;
        }
        if (num_tiles <= 0) continue;

        bool interior = (block_m + BM <= M) && (block_n + BN <= N) && ((K_dim & 127) == 0);

        auto issue_tile_pred = [&](int stage, int k_tile) {
            int k_byte_base = k_tile * BK_B;
            #pragma unroll
            for (int idx = tid; idx < BM * 4; idx += NUM_THREADS) {
                int r = idx >> 2, c = idx & 3;
                int gm = block_m + r, gk_b = k_byte_base + (c << 4);
                bool valid = (gm < M) && (gk_b < K_bytes);
                uint32_t dst = smem_u32(&sA[stage][(r * 4 + swizzle64_chunk(r, c)) << 4]);
                cp_async_cg_16_pred(dst, valid ? (X_ptr + (size_t)gm * K_bytes + gk_b) : X_ptr, valid);
            }
            #pragma unroll
            for (int idx = tid; idx < BN * 4; idx += NUM_THREADS) {
                int r = idx >> 2, c = idx & 3;
                int gn = block_n + r, gk_b = k_byte_base + (c << 4);
                bool valid = (gn < N) && (gk_b < K_bytes);
                uint32_t dst = smem_u32(&sB[stage][(r * 4 + swizzle64_chunk(r, c)) << 4]);
                cp_async_cg_16_pred(dst, valid ? (W_ptr + (size_t)gn * K_bytes + gk_b) : W_ptr, valid);
            }
        };

        auto issue_tile_fast = [&](int stage, int k_tile) {
            int k_byte_base = k_tile * BK_B;
            #pragma unroll
            for (int idx = tid; idx < BM * 4; idx += NUM_THREADS) {
                int r = idx >> 2, c = idx & 3;
                uint32_t dst = smem_u32(&sA[stage][(r * 4 + swizzle64_chunk(r, c)) << 4]);
                cp_async_cg_16_fast(dst, X_ptr + (size_t)(block_m + r) * K_bytes + k_byte_base + (c << 4));
            }
            #pragma unroll
            for (int idx = tid; idx < BN * 4; idx += NUM_THREADS) {
                int r = idx >> 2, c = idx & 3;
                uint32_t dst = smem_u32(&sB[stage][(r * 4 + swizzle64_chunk(r, c)) << 4]);
                cp_async_cg_16_fast(dst, W_ptr + (size_t)(block_n + r) * K_bytes + k_byte_base + (c << 4));
            }
        };

        auto compute_stage = [&](int cur) {
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t fragA[MMA_M][4];
                uint32_t fragB[MMA_N][2];

                #pragma unroll
                for (int wm = 0; wm < MMA_M; ++wm) {
                    int a_r = warp_m + wm * 16 + (lane & 15);
                    int a_c = kk * 2 + (lane >> 4);
                    uint32_t addr = smem_u32(&sA[cur][(a_r * 4 + swizzle64_chunk(a_r, a_c)) << 4]);
                    ldmatrix_x4(fragA[wm][0], fragA[wm][1], fragA[wm][2], fragA[wm][3], addr);
                }
                #pragma unroll
                for (int wn = 0; wn < MMA_N; wn += 2) {
                    int b_r = warp_n + wn * 8 + ((lane >> 4) << 3) + (lane & 7);
                    int b_c = kk * 2 + ((lane >> 3) & 1);
                    uint32_t addr = smem_u32(&sB[cur][(b_r * 4 + swizzle64_chunk(b_r, b_c)) << 4]);
                    ldmatrix_x4(fragB[wn][0], fragB[wn][1], fragB[wn + 1][0], fragB[wn + 1][1], addr);
                }
                #pragma unroll
                for (int wm = 0; wm < MMA_M; ++wm)
                    #pragma unroll
                    for (int wn = 0; wn < MMA_N; ++wn)
                        mma_m16n8k64_s4(acc[wm][wn], fragA[wm], fragB[wn]);
            }
        };

        if (interior) {
            issue_tile_fast(0, t_start + 0);
            cp_async_commit();
            if (num_tiles > 1) issue_tile_fast(1, t_start + 1);
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();

            int cur = 0, nxt = 2;
            for (int t = 0; t < num_tiles; ++t) {
                if (t + 2 < num_tiles) issue_tile_fast(nxt, t_start + t + 2);
                cp_async_commit();
                compute_stage(cur);
                cp_async_wait<1>();
                __syncthreads();
                cur = (cur == 2) ? 0 : (cur + 1);
                nxt = (nxt == 2) ? 0 : (nxt + 1);
            }
        } else {
            issue_tile_pred(0, t_start + 0);
            cp_async_commit();
            if (num_tiles > 1) issue_tile_pred(1, t_start + 1);
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();

            int cur = 0, nxt = 2;
            for (int t = 0; t < num_tiles; ++t) {
                if (t + 2 < num_tiles) issue_tile_pred(nxt, t_start + t + 2);
                cp_async_commit();
                compute_stage(cur);
                cp_async_wait<1>();
                __syncthreads();
                cur = (cur == 2) ? 0 : (cur + 1);
                nxt = (nxt == 2) ? 0 : (nxt + 1);
            }
        }

        cp_async_wait<0>();
        __syncthreads();

        if (phase == 0) {
            #pragma unroll
            for (int wm = 0; wm < MMA_M; ++wm)
                #pragma unroll
                for (int wn = 0; wn < MMA_N; ++wn)
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                        acc[wm][wn][k] <<= 4;
        }
    }

    int group_id = lane >> 2;
    int tid4 = lane & 3;
    const bool has_epi = (mul_q16 > 0) || (residual_i64 != nullptr);

    if constexpr (OUT_I64) {
        int64_t* dst_base = out_i64 + (size_t)split_idx * M * N;
        #pragma unroll
        for (int wm = 0; wm < MMA_M; ++wm) {
            int r0 = block_m + warp_m + wm * 16 + group_id;
            int r1 = r0 + 8;
            #pragma unroll
            for (int wn = 0; wn < MMA_N; ++wn) {
                int c0 = block_n + warp_n + wn * 8 + (tid4 << 1);
                if (c0 + 1 < N) {
                    if (r0 < M) {
                        size_t off = (size_t)r0 * N + c0;
                        int64_t v0 = cvt_s64_s32(acc[wm][wn][0]);
                        int64_t v1 = cvt_s64_s32(acc[wm][wn][1]);
                        if (has_epi) {
                            longlong2 rv = residual_i64 ? *reinterpret_cast<const longlong2*>(residual_i64 + off) : make_longlong2(0LL, 0LL);
                            v0 = apply_s4_epilogue(v0, mul_q16, out_rshift, rv.x);
                            v1 = apply_s4_epilogue(v1, mul_q16, out_rshift, rv.y);
                        }
                        *reinterpret_cast<longlong2*>(dst_base + off) = make_longlong2(v0, v1);
                    }
                    if (r1 < M) {
                        size_t off = (size_t)r1 * N + c0;
                        int64_t v2 = cvt_s64_s32(acc[wm][wn][2]);
                        int64_t v3 = cvt_s64_s32(acc[wm][wn][3]);
                        if (has_epi) {
                            longlong2 rv = residual_i64 ? *reinterpret_cast<const longlong2*>(residual_i64 + off) : make_longlong2(0LL, 0LL);
                            v2 = apply_s4_epilogue(v2, mul_q16, out_rshift, rv.x);
                            v3 = apply_s4_epilogue(v3, mul_q16, out_rshift, rv.y);
                        }
                        *reinterpret_cast<longlong2*>(dst_base + off) = make_longlong2(v2, v3);
                    }
                } else if (c0 < N) {
                    if (r0 < M) {
                        size_t off = (size_t)r0 * N + c0;
                        int64_t v0 = cvt_s64_s32(acc[wm][wn][0]);
                        dst_base[off] = has_epi ? apply_s4_epilogue(v0, mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v0;
                    }
                    if (r1 < M) {
                        size_t off = (size_t)r1 * N + c0;
                        int64_t v2 = cvt_s64_s32(acc[wm][wn][2]);
                        dst_base[off] = has_epi ? apply_s4_epilogue(v2, mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v2;
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int wm = 0; wm < MMA_M; ++wm) {
            int r0 = block_m + warp_m + wm * 16 + group_id;
            int r1 = r0 + 8;
            #pragma unroll
            for (int wn = 0; wn < MMA_N; ++wn) {
                int c0 = block_n + warp_n + wn * 8 + (tid4 << 1);
                if (c0 + 1 < N) {
                    if (r0 < M) {
                        size_t off = (size_t)r0 * N + c0;
                        int32_t v0 = acc[wm][wn][0], v1 = acc[wm][wn][1];
                        if (has_epi) {
                            longlong2 rv = residual_i64 ? *reinterpret_cast<const longlong2*>(residual_i64 + off) : make_longlong2(0LL, 0LL);
                            v0 = (int32_t)apply_s4_epilogue(cvt_s64_s32(v0), mul_q16, out_rshift, rv.x);
                            v1 = (int32_t)apply_s4_epilogue(cvt_s64_s32(v1), mul_q16, out_rshift, rv.y);
                        }
                        *reinterpret_cast<int2*>(out_i32 + off) = make_int2(v0, v1);
                    }
                    if (r1 < M) {
                        size_t off = (size_t)r1 * N + c0;
                        int32_t v2 = acc[wm][wn][2], v3 = acc[wm][wn][3];
                        if (has_epi) {
                            longlong2 rv = residual_i64 ? *reinterpret_cast<const longlong2*>(residual_i64 + off) : make_longlong2(0LL, 0LL);
                            v2 = (int32_t)apply_s4_epilogue(cvt_s64_s32(v2), mul_q16, out_rshift, rv.x);
                            v3 = (int32_t)apply_s4_epilogue(cvt_s64_s32(v3), mul_q16, out_rshift, rv.y);
                        }
                        *reinterpret_cast<int2*>(out_i32 + off) = make_int2(v2, v3);
                    }
                } else if (c0 < N) {
                    if (r0 < M) {
                        size_t off = (size_t)r0 * N + c0;
                        int32_t v0 = acc[wm][wn][0];
                        out_i32[off] = has_epi ? (int32_t)apply_s4_epilogue(cvt_s64_s32(v0), mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v0;
                    }
                    if (r1 < M) {
                        size_t off = (size_t)r1 * N + c0;
                        int32_t v2 = acc[wm][wn][2];
                        out_i32[off] = has_epi ? (int32_t)apply_s4_epilogue(cvt_s64_s32(v2), mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v2;
                    }
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 2. sm_86 2:4 (pair-wise 4:8) SPARSE s4.s4 -> .s32 -> .s64 (or .s32) GEMM
//    Uses mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.s32.s4.s4.s32
//    2 CTAs/SM (128x128x128, 39KB SMEM, 0 spills), single-loop hot-plane fusion
// ---------------------------------------------------------------------------
template <int BN, int BM, int WARPS_N, int WARPS_M, bool OUT_I64>
__global__ void __launch_bounds__(WARPS_N * WARPS_M * 32, 2)
s4_gemm_sparse_sm86_kernel(
    const uint8_t* __restrict__ X,
    const uint8_t* __restrict__ W_comp,
    const uint32_t* __restrict__ E_meta,
    const uint8_t* __restrict__ X1_hot,
    const uint8_t* __restrict__ W_hot_comp,
    const uint32_t* __restrict__ E_hot_meta,
    int64_t* __restrict__ out_i64,
    int32_t* __restrict__ out_i32,
    int M, int N, int K, int K_hot,
    int grid_m, int grid_n,
    int split_k,
    int64_t mul_q16,
    int out_rshift,
    const int64_t* __restrict__ residual_i64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BK = 128;
    constexpr int W_BK_B = BK / 4;
    constexpr int X_BK_B = BK / 2;
    constexpr int E_TILES = BN / 16;
    constexpr int STAGES = 3;
    constexpr int NUM_WARPS = WARPS_N * WARPS_M;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int WN_TILE = BN / WARPS_N;
    constexpr int WM_TILE = BM / WARPS_M;
    constexpr int MMA_N = WN_TILE / 16;
    constexpr int MMA_M = WM_TILE / 8;

    __shared__ __align__(128) uint8_t sW[STAGES][BN * W_BK_B];
    __shared__ __align__(128) uint8_t sX[STAGES][BM * X_BK_B];
    __shared__ __align__(128) uint32_t sE[STAGES][E_TILES * 32];

    int pid_m, pid_n;
    swizzle_cta_mn(blockIdx.x, grid_m, grid_n, pid_m, pid_n);
    int split_idx = blockIdx.y;

    int block_m = pid_m * BM;
    int block_n = pid_n * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_n = (warp_id / WARPS_M) * WN_TILE;
    int warp_m = (warp_id % WARPS_M) * WM_TILE;
    int N_tiles16 = N >> 4;

    int32_t acc[MMA_N][MMA_M][4];
    #pragma unroll
    for (int wn = 0; wn < MMA_N; ++wn)
        #pragma unroll
        for (int wm = 0; wm < MMA_M; ++wm)
            acc[wn][wm][0] = acc[wn][wm][1] = acc[wn][wm][2] = acc[wn][wm][3] = 0;

    bool do_hot = (X1_hot != nullptr) && (K_hot > 0) && (split_idx == 0);
    int start_phase = do_hot ? 0 : 1;

    for (int phase = start_phase; phase < 2; ++phase) {
        const uint8_t* X_ptr = (phase == 0) ? X1_hot : X;
        const uint8_t* W_ptr = (phase == 0) ? W_hot_comp : W_comp;
        const uint32_t* E_ptr = (phase == 0) ? E_hot_meta : E_meta;
        int K_dim = (phase == 0) ? K_hot : K;

        int W_row_bytes = K_dim >> 2;
        int X_row_bytes = K_dim >> 1;
        int total_kt = K_dim >> 7;
        int t_start, num_tiles;
        if (phase == 0) {
            t_start = 0;
            num_tiles = total_kt;
        } else {
            int tiles_per_split = (total_kt + split_k - 1) / split_k;
            t_start = split_idx * tiles_per_split;
            int t_end = min(total_kt, t_start + tiles_per_split);
            num_tiles = t_end - t_start;
        }
        if (num_tiles <= 0) continue;

        bool interior = (block_m + BM <= M) && (block_n + BN <= N);

        auto issue_fast = [&](int stage, int k_tile) {
            int w_k_byte = k_tile * W_BK_B;
            int x_k_byte = k_tile * X_BK_B;
            constexpr int E_CHUNKS = E_TILES * 8;
            #pragma unroll
            for (int idx = tid; idx < BN * 2; idx += NUM_THREADS) {
                int r = idx >> 1, c = idx & 1;
                uint32_t dst = smem_u32(&sW[stage][(r * 2 + swizzle32_chunk(r, c)) << 4]);
                cp_async_cg_16_fast(dst, W_ptr + (size_t)(block_n + r) * W_row_bytes + w_k_byte + (c << 4));
            }
            #pragma unroll
            for (int idx = tid; idx < BM * 4; idx += NUM_THREADS) {
                int r = idx >> 2, c = idx & 3;
                uint32_t dst = smem_u32(&sX[stage][(r * 4 + swizzle64_chunk(r, c)) << 4]);
                cp_async_cg_16_fast(dst, X_ptr + (size_t)(block_m + r) * X_row_bytes + x_k_byte + (c << 4));
            }
            #pragma unroll
            for (int idx = tid; idx < E_CHUNKS; idx += NUM_THREADS) {
                int bn16 = idx >> 3, v4 = idx & 7;
                int gn16 = (block_n >> 4) + bn16;
                uint32_t dst = smem_u32(&sE[stage][bn16 * 32 + (v4 << 2)]);
                cp_async_cg_16_fast(dst, E_ptr + ((size_t)gn16 * total_kt + k_tile) * 32 + (v4 << 2));
            }
        };

        auto issue_pred = [&](int stage, int k_tile) {
            int w_k_byte = k_tile * W_BK_B;
            int x_k_byte = k_tile * X_BK_B;
            constexpr int E_CHUNKS = E_TILES * 8;
            #pragma unroll
            for (int idx = tid; idx < BN * 2; idx += NUM_THREADS) {
                int r = idx >> 1, c = idx & 1;
                int gn = block_n + r;
                bool valid = (gn < N);
                uint32_t dst = smem_u32(&sW[stage][(r * 2 + swizzle32_chunk(r, c)) << 4]);
                cp_async_cg_16_pred(dst, valid ? (W_ptr + (size_t)gn * W_row_bytes + w_k_byte + (c << 4)) : W_ptr, valid);
            }
            #pragma unroll
            for (int idx = tid; idx < BM * 4; idx += NUM_THREADS) {
                int r = idx >> 2, c = idx & 3;
                int gm = block_m + r;
                bool valid = (gm < M);
                uint32_t dst = smem_u32(&sX[stage][(r * 4 + swizzle64_chunk(r, c)) << 4]);
                cp_async_cg_16_pred(dst, valid ? (X_ptr + (size_t)gm * X_row_bytes + x_k_byte + (c << 4)) : X_ptr, valid);
            }
            #pragma unroll
            for (int idx = tid; idx < E_CHUNKS; idx += NUM_THREADS) {
                int bn16 = idx >> 3, v4 = idx & 7;
                int gn16 = (block_n >> 4) + bn16;
                bool valid = (gn16 < N_tiles16);
                uint32_t dst = smem_u32(&sE[stage][bn16 * 32 + (v4 << 2)]);
                cp_async_cg_16_pred(dst, valid ? (E_ptr + ((size_t)gn16 * total_kt + k_tile) * 32 + (v4 << 2)) : E_ptr, valid);
            }
        };

        auto compute_stage = [&](int cur) {
            uint32_t fragA[MMA_N][4];
            uint32_t fragE[MMA_N];
            uint32_t fragB[MMA_M][4];

            #pragma unroll
            for (int wn = 0; wn < MMA_N; ++wn) {
                int a_r = warp_n + wn * 16 + (lane & 15);
                int a_c = lane >> 4;
                uint32_t addr = smem_u32(&sW[cur][(a_r * 2 + swizzle32_chunk(a_r, a_c)) << 4]);
                ldmatrix_x4(fragA[wn][0], fragA[wn][1], fragA[wn][2], fragA[wn][3], addr);
                fragE[wn] = sE[cur][((warp_n >> 4) + wn) * 32 + lane];
            }
            #pragma unroll
            for (int wm = 0; wm < MMA_M; ++wm) {
                int b_r = warp_m + wm * 8 + (lane & 7);
                int b_c = lane >> 3;
                uint32_t addr = smem_u32(&sX[cur][(b_r * 4 + swizzle64_chunk(b_r, b_c)) << 4]);
                ldmatrix_x4(fragB[wm][0], fragB[wm][1], fragB[wm][2], fragB[wm][3], addr);
            }
            #pragma unroll
            for (int wn = 0; wn < MMA_N; ++wn)
                #pragma unroll
                for (int wm = 0; wm < MMA_M; ++wm)
                    mma_sp_m16n8k128_s4(acc[wn][wm], fragA[wn], fragB[wm], fragE[wn]);
        };

        if (interior) {
            issue_fast(0, t_start + 0);
            cp_async_commit();
            if (num_tiles > 1) issue_fast(1, t_start + 1);
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();

            int cur = 0, nxt = 2;
            for (int t = 0; t < num_tiles; ++t) {
                if (t + 2 < num_tiles) issue_fast(nxt, t_start + t + 2);
                cp_async_commit();
                compute_stage(cur);
                cp_async_wait<1>();
                __syncthreads();
                cur = (cur == 2) ? 0 : (cur + 1);
                nxt = (nxt == 2) ? 0 : (nxt + 1);
            }
        } else {
            issue_pred(0, t_start + 0);
            cp_async_commit();
            if (num_tiles > 1) issue_pred(1, t_start + 1);
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();

            int cur = 0, nxt = 2;
            for (int t = 0; t < num_tiles; ++t) {
                if (t + 2 < num_tiles) issue_pred(nxt, t_start + t + 2);
                cp_async_commit();
                compute_stage(cur);
                cp_async_wait<1>();
                __syncthreads();
                cur = (cur == 2) ? 0 : (cur + 1);
                nxt = (nxt == 2) ? 0 : (nxt + 1);
            }
        }

        cp_async_wait<0>();
        __syncthreads();

        if (phase == 0) {
            #pragma unroll
            for (int wn = 0; wn < MMA_N; ++wn)
                #pragma unroll
                for (int wm = 0; wm < MMA_M; ++wm)
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                        acc[wn][wm][k] <<= 4;
        }
    }

    int group_id = lane >> 2;
    int tid4 = lane & 3;
    const bool has_epi = (mul_q16 > 0) || (residual_i64 != nullptr);

    if constexpr (OUT_I64) {
        int64_t* dst_base = out_i64 + (size_t)split_idx * M * N;
        #pragma unroll
        for (int wm = 0; wm < MMA_M; ++wm) {
            int gm0 = block_m + warp_m + wm * 8 + (tid4 << 1);
            int gm1 = gm0 + 1;
            bool v_m0 = (gm0 < M);
            bool v_m1 = (gm1 < M);
            #pragma unroll
            for (int wn = 0; wn < MMA_N; ++wn) {
                int gn0 = block_n + warp_n + wn * 16 + group_id;
                int gn1 = gn0 + 8;
                if (gn0 < N) {
                    if (v_m0) {
                        size_t off = (size_t)gm0 * N + gn0;
                        int64_t v = cvt_s64_s32(acc[wn][wm][0]);
                        dst_base[off] = has_epi ? apply_s4_epilogue(v, mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v;
                    }
                    if (v_m1) {
                        size_t off = (size_t)gm1 * N + gn0;
                        int64_t v = cvt_s64_s32(acc[wn][wm][1]);
                        dst_base[off] = has_epi ? apply_s4_epilogue(v, mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v;
                    }
                }
                if (gn1 < N) {
                    if (v_m0) {
                        size_t off = (size_t)gm0 * N + gn1;
                        int64_t v = cvt_s64_s32(acc[wn][wm][2]);
                        dst_base[off] = has_epi ? apply_s4_epilogue(v, mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v;
                    }
                    if (v_m1) {
                        size_t off = (size_t)gm1 * N + gn1;
                        int64_t v = cvt_s64_s32(acc[wn][wm][3]);
                        dst_base[off] = has_epi ? apply_s4_epilogue(v, mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v;
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int wm = 0; wm < MMA_M; ++wm) {
            int gm0 = block_m + warp_m + wm * 8 + (tid4 << 1);
            int gm1 = gm0 + 1;
            bool v_m0 = (gm0 < M);
            bool v_m1 = (gm1 < M);
            #pragma unroll
            for (int wn = 0; wn < MMA_N; ++wn) {
                int gn0 = block_n + warp_n + wn * 16 + group_id;
                int gn1 = gn0 + 8;
                if (gn0 < N) {
                    if (v_m0) {
                        size_t off = (size_t)gm0 * N + gn0;
                        int32_t v = acc[wn][wm][0];
                        out_i32[off] = has_epi ? (int32_t)apply_s4_epilogue(cvt_s64_s32(v), mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v;
                    }
                    if (v_m1) {
                        size_t off = (size_t)gm1 * N + gn0;
                        int32_t v = acc[wn][wm][1];
                        out_i32[off] = has_epi ? (int32_t)apply_s4_epilogue(cvt_s64_s32(v), mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v;
                    }
                }
                if (gn1 < N) {
                    if (v_m0) {
                        size_t off = (size_t)gm0 * N + gn1;
                        int32_t v = acc[wn][wm][2];
                        out_i32[off] = has_epi ? (int32_t)apply_s4_epilogue(cvt_s64_s32(v), mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v;
                    }
                    if (v_m1) {
                        size_t off = (size_t)gm1 * N + gn1;
                        int32_t v = acc[wn][wm][3];
                        out_i32[off] = has_epi ? (int32_t)apply_s4_epilogue(cvt_s64_s32(v), mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v;
                    }
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 3. sm_75 DENSE s4.s4 -> .s32 -> .s64 (or .s32) GEMM (m8n8k32)
//    BK=128 (4 x k32 per barrier, 32KB SMEM, 0 spills, single-loop hot fusion)
// ---------------------------------------------------------------------------
template <int BM, int BN, int WARPS_M, int WARPS_N, bool OUT_I64>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, 2)
s4_gemm_dense_sm75_kernel(
    const uint8_t* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X1_hot,
    const uint8_t* __restrict__ W_hot,
    int64_t* __restrict__ out_i64,
    int32_t* __restrict__ out_i32,
    int M, int N, int K, int K_hot,
    int grid_m, int grid_n,
    int split_k,
    int64_t mul_q16,
    int out_rshift,
    const int64_t* __restrict__ residual_i64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BK = 128;
    constexpr int BK_B = BK / 2;
    constexpr int STAGES = 2;
    constexpr int NUM_WARPS = WARPS_M * WARPS_N;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int WM_TILE = BM / WARPS_M;
    constexpr int WN_TILE = BN / WARPS_N;
    constexpr int MMA_M = WM_TILE / 8;
    constexpr int MMA_N = WN_TILE / 8;

    constexpr int A_CHUNKS = BM * 4;
    constexpr int B_CHUNKS = BN * 4;
    constexpr int A_ITERS = (A_CHUNKS + NUM_THREADS - 1) / NUM_THREADS;
    constexpr int B_ITERS = (B_CHUNKS + NUM_THREADS - 1) / NUM_THREADS;

    __shared__ __align__(128) uint8_t sA[STAGES][BM * BK_B];
    __shared__ __align__(128) uint8_t sB[STAGES][BN * BK_B];

    int pid_m, pid_n;
    swizzle_cta_mn(blockIdx.x, grid_m, grid_n, pid_m, pid_n);
    int split_idx = blockIdx.y;

    int block_m = pid_m * BM;
    int block_n = pid_n * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = (warp_id / WARPS_N) * WM_TILE;
    int warp_n = (warp_id % WARPS_N) * WN_TILE;

    int32_t acc[MMA_M][MMA_N][2];
    #pragma unroll
    for (int wm = 0; wm < MMA_M; ++wm)
        #pragma unroll
        for (int wn = 0; wn < MMA_N; ++wn)
            acc[wm][wn][0] = acc[wm][wn][1] = 0;

    bool do_hot = (X1_hot != nullptr) && (K_hot > 0) && (split_idx == 0);
    int start_phase = do_hot ? 0 : 1;

    for (int phase = start_phase; phase < 2; ++phase) {
        const uint8_t* X_ptr = (phase == 0) ? X1_hot : X;
        const uint8_t* W_ptr = (phase == 0) ? W_hot : W;
        int K_dim = (phase == 0) ? K_hot : K;
        int K_bytes = K_dim >> 1;

        int total_k_tiles = (K_dim + BK - 1) / BK;
        int t_start, num_tiles;
        if (phase == 0) {
            t_start = 0;
            num_tiles = total_k_tiles;
        } else {
            int tiles_per_split = (total_k_tiles + split_k - 1) / split_k;
            t_start = split_idx * tiles_per_split;
            int t_end = min(total_k_tiles, t_start + tiles_per_split);
            num_tiles = t_end - t_start;
        }
        if (num_tiles <= 0) continue;

        bool interior = (block_m + BM <= M) && (block_n + BN <= N) && ((K_dim & 127) == 0);
        uint4 regA[A_ITERS];
        uint4 regB[B_ITERS];

        auto load_gmem = [&](int k_tile, bool fast) {
            int k_byte_base = k_tile * BK_B;
            if (fast) {
                #pragma unroll
                for (int i = 0; i < A_ITERS; ++i) {
                    int idx = tid + i * NUM_THREADS;
                    if (idx < A_CHUNKS) {
                        int r = idx >> 2, c = idx & 3;
                        regA[i] = *reinterpret_cast<const uint4*>(
                            X_ptr + (size_t)(block_m + r) * K_bytes + k_byte_base + (c << 4));
                    }
                }
                #pragma unroll
                for (int i = 0; i < B_ITERS; ++i) {
                    int idx = tid + i * NUM_THREADS;
                    if (idx < B_CHUNKS) {
                        int r = idx >> 2, c = idx & 3;
                        regB[i] = *reinterpret_cast<const uint4*>(
                            W_ptr + (size_t)(block_n + r) * K_bytes + k_byte_base + (c << 4));
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < A_ITERS; ++i) {
                    int idx = tid + i * NUM_THREADS;
                    if (idx < A_CHUNKS) {
                        int r = idx >> 2, c = idx & 3;
                        int gm = block_m + r, gk_b = k_byte_base + (c << 4);
                        regA[i] = (gm < M && gk_b < K_bytes)
                            ? *reinterpret_cast<const uint4*>(X_ptr + (size_t)gm * K_bytes + gk_b)
                            : make_uint4(0, 0, 0, 0);
                    }
                }
                #pragma unroll
                for (int i = 0; i < B_ITERS; ++i) {
                    int idx = tid + i * NUM_THREADS;
                    if (idx < B_CHUNKS) {
                        int r = idx >> 2, c = idx & 3;
                        int gn = block_n + r, gk_b = k_byte_base + (c << 4);
                        regB[i] = (gn < N && gk_b < K_bytes)
                            ? *reinterpret_cast<const uint4*>(W_ptr + (size_t)gn * K_bytes + gk_b)
                            : make_uint4(0, 0, 0, 0);
                    }
                }
            }
        };

        auto store_smem = [&](int stage) {
            #pragma unroll
            for (int i = 0; i < A_ITERS; ++i) {
                int idx = tid + i * NUM_THREADS;
                if (idx < A_CHUNKS) {
                    int r = idx >> 2, c = idx & 3;
                    *reinterpret_cast<uint4*>(&sA[stage][(r * 4 + swizzle64_chunk(r, c)) << 4]) = regA[i];
                }
            }
            #pragma unroll
            for (int i = 0; i < B_ITERS; ++i) {
                int idx = tid + i * NUM_THREADS;
                if (idx < B_CHUNKS) {
                    int r = idx >> 2, c = idx & 3;
                    *reinterpret_cast<uint4*>(&sB[stage][(r * 4 + swizzle64_chunk(r, c)) << 4]) = regB[i];
                }
            }
        };

        load_gmem(t_start, interior);
        store_smem(0);
        __syncthreads();

        for (int t = 0; t < num_tiles; ++t) {
            int cur = t & 1;
            int nxt = cur ^ 1;
            if (t + 1 < num_tiles) load_gmem(t_start + t + 1, interior);

            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t fragA[MMA_M];
                uint32_t fragB[MMA_N];

                if constexpr (MMA_M >= 4 && (MMA_M % 4 == 0)) {
                    #pragma unroll
                    for (int wm = 0; wm < MMA_M; wm += 4) {
                        int a_r = warp_m + wm * 8 + lane;
                        uint32_t addr = smem_u32(&sA[cur][(a_r * 4 + swizzle64_chunk(a_r, kk)) << 4]);
                        ldmatrix_x4(fragA[wm], fragA[wm + 1], fragA[wm + 2], fragA[wm + 3], addr);
                    }
                } else if constexpr (MMA_M == 2) {
                    int a_r = warp_m + (lane & 15);
                    uint32_t addr = smem_u32(&sA[cur][(a_r * 4 + swizzle64_chunk(a_r, kk)) << 4]);
                    ldmatrix_x2(fragA[0], fragA[1], addr);
                } else {
                    int a_r = warp_m + (lane & 7);
                    uint32_t addr = smem_u32(&sA[cur][(a_r * 4 + swizzle64_chunk(a_r, kk)) << 4]);
                    ldmatrix_x1(fragA[0], addr);
                }

                if constexpr (MMA_N >= 4 && (MMA_N % 4 == 0)) {
                    #pragma unroll
                    for (int wn = 0; wn < MMA_N; wn += 4) {
                        int b_r = warp_n + wn * 8 + lane;
                        uint32_t addr = smem_u32(&sB[cur][(b_r * 4 + swizzle64_chunk(b_r, kk)) << 4]);
                        ldmatrix_x4(fragB[wn], fragB[wn + 1], fragB[wn + 2], fragB[wn + 3], addr);
                    }
                } else {
                    #pragma unroll
                    for (int wn = 0; wn < MMA_N; wn += 2) {
                        int b_r = warp_n + wn * 8 + (lane & 15);
                        uint32_t addr = smem_u32(&sB[cur][(b_r * 4 + swizzle64_chunk(b_r, kk)) << 4]);
                        ldmatrix_x2(fragB[wn], fragB[wn + 1], addr);
                    }
                }

                #pragma unroll
                for (int wm = 0; wm < MMA_M; ++wm)
                    #pragma unroll
                    for (int wn = 0; wn < MMA_N; ++wn)
                        mma_m8n8k32_s4(acc[wm][wn][0], acc[wm][wn][1], fragA[wm], fragB[wn]);
            }

            if (t + 1 < num_tiles) {
                store_smem(nxt);
                __syncthreads();
            }
        }
        __syncthreads();

        if (phase == 0) {
            #pragma unroll
            for (int wm = 0; wm < MMA_M; ++wm)
                #pragma unroll
                for (int wn = 0; wn < MMA_N; ++wn) {
                    acc[wm][wn][0] <<= 4;
                    acc[wm][wn][1] <<= 4;
                }
        }
    }

    int group_id = lane >> 2;
    int tid4 = lane & 3;
    const bool has_epi = (mul_q16 > 0) || (residual_i64 != nullptr);

    if constexpr (OUT_I64) {
        int64_t* dst_base = out_i64 + (size_t)split_idx * M * N;
        #pragma unroll
        for (int wm = 0; wm < MMA_M; ++wm) {
            int r = block_m + warp_m + wm * 8 + group_id;
            if (r < M) {
                #pragma unroll
                for (int wn = 0; wn < MMA_N; ++wn) {
                    int c0 = block_n + warp_n + wn * 8 + (tid4 << 1);
                    if (c0 + 1 < N) {
                        size_t off = (size_t)r * N + c0;
                        int64_t v0 = cvt_s64_s32(acc[wm][wn][0]);
                        int64_t v1 = cvt_s64_s32(acc[wm][wn][1]);
                        if (has_epi) {
                            longlong2 rv = residual_i64 ? *reinterpret_cast<const longlong2*>(residual_i64 + off) : make_longlong2(0LL, 0LL);
                            v0 = apply_s4_epilogue(v0, mul_q16, out_rshift, rv.x);
                            v1 = apply_s4_epilogue(v1, mul_q16, out_rshift, rv.y);
                        }
                        *reinterpret_cast<longlong2*>(dst_base + off) = make_longlong2(v0, v1);
                    } else if (c0 < N) {
                        size_t off = (size_t)r * N + c0;
                        int64_t v0 = cvt_s64_s32(acc[wm][wn][0]);
                        dst_base[off] = has_epi ? apply_s4_epilogue(v0, mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v0;
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int wm = 0; wm < MMA_M; ++wm) {
            int r = block_m + warp_m + wm * 8 + group_id;
            if (r < M) {
                #pragma unroll
                for (int wn = 0; wn < MMA_N; ++wn) {
                    int c0 = block_n + warp_n + wn * 8 + (tid4 << 1);
                    if (c0 + 1 < N) {
                        size_t off = (size_t)r * N + c0;
                        int32_t v0 = acc[wm][wn][0], v1 = acc[wm][wn][1];
                        if (has_epi) {
                            longlong2 rv = residual_i64 ? *reinterpret_cast<const longlong2*>(residual_i64 + off) : make_longlong2(0LL, 0LL);
                            v0 = (int32_t)apply_s4_epilogue(cvt_s64_s32(v0), mul_q16, out_rshift, rv.x);
                            v1 = (int32_t)apply_s4_epilogue(cvt_s64_s32(v1), mul_q16, out_rshift, rv.y);
                        }
                        *reinterpret_cast<int2*>(out_i32 + off) = make_int2(v0, v1);
                    } else if (c0 < N) {
                        size_t off = (size_t)r * N + c0;
                        int32_t v0 = acc[wm][wn][0];
                        out_i32[off] = has_epi ? (int32_t)apply_s4_epilogue(cvt_s64_s32(v0), mul_q16, out_rshift, residual_i64 ? residual_i64[off] : 0LL) : v0;
                    }
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 4. Deterministic exact int64 Split-K reduction (+ fused Q16 epilogue!) & Radix-16 plane adder
// ---------------------------------------------------------------------------
__global__ void reduce_splitk_i64_kernel(
    const int64_t* __restrict__ partials,
    int64_t* __restrict__ out_i64,
    int32_t* __restrict__ out_i32,
    int64_t MN,
    int split_k,
    int64_t mul_q16,
    int out_rshift,
    const int64_t* __restrict__ residual_i64) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= MN) return;
    int64_t sum = 0;
    for (int s = 0; s < split_k; ++s) {
        sum += partials[(size_t)s * MN + idx];
    }
    if (mul_q16 > 0 || residual_i64 != nullptr) {
        sum = apply_s4_epilogue(sum, mul_q16, out_rshift, residual_i64 ? residual_i64[idx] : 0LL);
    }
    if (out_i32 != nullptr) {
        out_i32[idx] = (int32_t)sum;
    } else {
        out_i64[idx] = sum;
    }
}

__global__ void add_shifted_i64_kernel(
    const int64_t* __restrict__ base,
    const int64_t* __restrict__ delta,
    int64_t* __restrict__ out,
    int64_t numel,
    int shift_left,
    int sign) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    int64_t d = delta[idx] << shift_left;
    out[idx] = (sign >= 0) ? (base[idx] + d) : (base[idx] - d);
}

template <typename KernelT>
inline void set_carveout_once(KernelT fn, int device_id) {
    static bool configured[16] = {};
    if (device_id >= 0 && device_id < 16 && !configured[device_id]) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        configured[device_id] = true;
    }
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// Host C-ABI Launchers
// ---------------------------------------------------------------------------

template <bool OUT_I64>
static void dispatch_dense_sm86(
    const uint8_t* X, const uint8_t* W,
    const uint8_t* X1_hot, const uint8_t* W_hot,
    int64_t* target_i64, int32_t* target_i32,
    int M, int N, int K, int K_hot,
    int eff_split_k,
    int64_t mul_q16, int out_rshift, const int64_t* residual_i64,
    int device_id, cudaStream_t stream) {
    if (M <= 16) {
        constexpr int BM = 16, BN = 64, WM = 1, WN = 4;
        int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
        s4_gemm_dense_sm86_kernel<BM, BN, WM, WN, OUT_I64><<<dim3(gm * gn, eff_split_k), WM * WN * 32, 0, stream>>>(
            X, W, X1_hot, W_hot, target_i64, target_i32, M, N, K, K_hot, gm, gn, eff_split_k, mul_q16, out_rshift, residual_i64);
    } else if (M <= 64) {
        constexpr int BM = 32, BN = 64, WM = 2, WN = 2;
        int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
        s4_gemm_dense_sm86_kernel<BM, BN, WM, WN, OUT_I64><<<dim3(gm * gn, eff_split_k), WM * WN * 32, 0, stream>>>(
            X, W, X1_hot, W_hot, target_i64, target_i32, M, N, K, K_hot, gm, gn, eff_split_k, mul_q16, out_rshift, residual_i64);
    } else {
        constexpr int BM = 128, BN = 128, WM = 2, WN = 4;
        auto fn = s4_gemm_dense_sm86_kernel<BM, BN, WM, WN, OUT_I64>;
        set_carveout_once(fn, device_id);
        int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
        fn<<<dim3(gm * gn, eff_split_k), WM * WN * 32, 0, stream>>>(
            X, W, X1_hot, W_hot, target_i64, target_i32, M, N, K, K_hot, gm, gn, eff_split_k, mul_q16, out_rshift, residual_i64);
    }
}

extern "C" int launch_s4_gemm_dense_sm86(
    const uint8_t* X_packed,
    const uint8_t* W_packed,
    const uint8_t* X1_hot_packed,
    const uint8_t* W_hot_packed,
    int64_t* Y_out_i64,
    int32_t* Y_out_i32,
    int64_t* partials,
    int M, int N, int K, int K_hot,
    int split_k,
    int64_t mul_q16,
    int out_rshift,
    const int64_t* residual_i64,
    int device_id,
    cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;

    int total_k_tiles = (K + 127) / 128;
    int eff_split_k = (split_k < 1) ? 1 : (split_k > total_k_tiles ? total_k_tiles : split_k);

    if (Y_out_i32 != nullptr && eff_split_k == 1) {
        dispatch_dense_sm86<false>(X_packed, W_packed, X1_hot_packed, W_hot_packed,
                                   nullptr, Y_out_i32, M, N, K, K_hot, 1,
                                   mul_q16, out_rshift, residual_i64, device_id, stream);
    } else if (eff_split_k == 1) {
        dispatch_dense_sm86<true>(X_packed, W_packed, X1_hot_packed, W_hot_packed,
                                  Y_out_i64, nullptr, M, N, K, K_hot, 1,
                                  mul_q16, out_rshift, residual_i64, device_id, stream);
    } else {
        dispatch_dense_sm86<true>(X_packed, W_packed, X1_hot_packed, W_hot_packed,
                                  partials, nullptr, M, N, K, K_hot, eff_split_k,
                                  0LL, 0, nullptr, device_id, stream);
        int64_t MN = (int64_t)M * N;
        reduce_splitk_i64_kernel<<<(int)((MN + 255) / 256), 256, 0, stream>>>(
            partials, Y_out_i64, Y_out_i32, MN, eff_split_k, mul_q16, out_rshift, residual_i64);
    }
    return (int)cudaGetLastError();
}

template <bool OUT_I64>
static void dispatch_sparse_sm86(
    const uint8_t* X, const uint8_t* W_comp, const uint32_t* E_meta,
    const uint8_t* X1_hot, const uint8_t* W_hot_comp, const uint32_t* E_hot_meta,
    int64_t* target_i64, int32_t* target_i32,
    int M, int N, int K, int K_hot,
    int eff_split_k,
    int64_t mul_q16, int out_rshift, const int64_t* residual_i64,
    int device_id, cudaStream_t stream) {
    if (M <= 8) {
        constexpr int BN = 64, BM = 8, WN = 4, WM = 1;
        int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
        s4_gemm_sparse_sm86_kernel<BN, BM, WN, WM, OUT_I64><<<dim3(gm * gn, eff_split_k), WN * WM * 32, 0, stream>>>(
            X, W_comp, E_meta, X1_hot, W_hot_comp, E_hot_meta,
            target_i64, target_i32, M, N, K, K_hot, gm, gn, eff_split_k, mul_q16, out_rshift, residual_i64);
    } else if (M <= 16) {
        constexpr int BN = 64, BM = 16, WN = 2, WM = 2;
        int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
        s4_gemm_sparse_sm86_kernel<BN, BM, WN, WM, OUT_I64><<<dim3(gm * gn, eff_split_k), WN * WM * 32, 0, stream>>>(
            X, W_comp, E_meta, X1_hot, W_hot_comp, E_hot_meta,
            target_i64, target_i32, M, N, K, K_hot, gm, gn, eff_split_k, mul_q16, out_rshift, residual_i64);
    } else if (M <= 64) {
        constexpr int BN = 64, BM = 32, WN = 2, WM = 2;
        int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
        s4_gemm_sparse_sm86_kernel<BN, BM, WN, WM, OUT_I64><<<dim3(gm * gn, eff_split_k), WN * WM * 32, 0, stream>>>(
            X, W_comp, E_meta, X1_hot, W_hot_comp, E_hot_meta,
            target_i64, target_i32, M, N, K, K_hot, gm, gn, eff_split_k, mul_q16, out_rshift, residual_i64);
    } else {
        constexpr int BN = 128, BM = 128, WN = 2, WM = 4;
        auto fn = s4_gemm_sparse_sm86_kernel<BN, BM, WN, WM, OUT_I64>;
        set_carveout_once(fn, device_id);
        int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
        fn<<<dim3(gm * gn, eff_split_k), WN * WM * 32, 0, stream>>>(
            X, W_comp, E_meta, X1_hot, W_hot_comp, E_hot_meta,
            target_i64, target_i32, M, N, K, K_hot, gm, gn, eff_split_k, mul_q16, out_rshift, residual_i64);
    }
}

extern "C" int launch_s4_gemm_sparse_sm86(
    const uint8_t* X_packed,
    const uint8_t* W_comp,
    const uint32_t* E_meta,
    const uint8_t* X1_hot_packed,
    const uint8_t* W_hot_comp,
    const uint32_t* E_hot_meta,
    int64_t* Y_out_i64,
    int32_t* Y_out_i32,
    int64_t* partials,
    int M, int N, int K, int K_hot,
    int split_k,
    int64_t mul_q16,
    int out_rshift,
    const int64_t* residual_i64,
    int device_id,
    cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;

    int total_k_tiles = K / 128;
    int eff_split_k = (split_k < 1) ? 1 : (split_k > total_k_tiles ? total_k_tiles : split_k);

    if (Y_out_i32 != nullptr && eff_split_k == 1) {
        dispatch_sparse_sm86<false>(X_packed, W_comp, E_meta, X1_hot_packed, W_hot_comp, E_hot_meta,
                                    nullptr, Y_out_i32, M, N, K, K_hot, 1,
                                    mul_q16, out_rshift, residual_i64, device_id, stream);
    } else if (eff_split_k == 1) {
        dispatch_sparse_sm86<true>(X_packed, W_comp, E_meta, X1_hot_packed, W_hot_comp, E_hot_meta,
                                   Y_out_i64, nullptr, M, N, K, K_hot, 1,
                                   mul_q16, out_rshift, residual_i64, device_id, stream);
    } else {
        dispatch_sparse_sm86<true>(X_packed, W_comp, E_meta, X1_hot_packed, W_hot_comp, E_hot_meta,
                                   partials, nullptr, M, N, K, K_hot, eff_split_k,
                                   0LL, 0, nullptr, device_id, stream);
        int64_t MN = (int64_t)M * N;
        reduce_splitk_i64_kernel<<<(int)((MN + 255) / 256), 256, 0, stream>>>(
            partials, Y_out_i64, Y_out_i32, MN, eff_split_k, mul_q16, out_rshift, residual_i64);
    }
    return (int)cudaGetLastError();
}

template <bool OUT_I64>
static void dispatch_dense_sm75(
    const uint8_t* X, const uint8_t* W,
    const uint8_t* X1_hot, const uint8_t* W_hot,
    int64_t* target_i64, int32_t* target_i32,
    int M, int N, int K, int K_hot,
    int eff_split_k,
    int64_t mul_q16, int out_rshift, const int64_t* residual_i64,
    int device_id, cudaStream_t stream) {
    if (M <= 8) {
        constexpr int BM = 8, BN = 64, WM = 1, WN = 4;
        int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
        s4_gemm_dense_sm75_kernel<BM, BN, WM, WN, OUT_I64><<<dim3(gm * gn, eff_split_k), WM * WN * 32, 0, stream>>>(
            X, W, X1_hot, W_hot, target_i64, target_i32, M, N, K, K_hot, gm, gn, eff_split_k, mul_q16, out_rshift, residual_i64);
    } else if (M <= 16) {
        constexpr int BM = 16, BN = 64, WM = 1, WN = 4;
        int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
        s4_gemm_dense_sm75_kernel<BM, BN, WM, WN, OUT_I64><<<dim3(gm * gn, eff_split_k), WM * WN * 32, 0, stream>>>(
            X, W, X1_hot, W_hot, target_i64, target_i32, M, N, K, K_hot, gm, gn, eff_split_k, mul_q16, out_rshift, residual_i64);
    } else if (M <= 64) {
        constexpr int BM = 32, BN = 64, WM = 1, WN = 4;
        int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
        s4_gemm_dense_sm75_kernel<BM, BN, WM, WN, OUT_I64><<<dim3(gm * gn, eff_split_k), WM * WN * 32, 0, stream>>>(
            X, W, X1_hot, W_hot, target_i64, target_i32, M, N, K, K_hot, gm, gn, eff_split_k, mul_q16, out_rshift, residual_i64);
    } else {
        constexpr int BM = 128, BN = 128, WM = 2, WN = 4;
        auto fn = s4_gemm_dense_sm75_kernel<BM, BN, WM, WN, OUT_I64>;
        set_carveout_once(fn, device_id);
        int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
        fn<<<dim3(gm * gn, eff_split_k), WM * WN * 32, 0, stream>>>(
            X, W, X1_hot, W_hot, target_i64, target_i32, M, N, K, K_hot, gm, gn, eff_split_k, mul_q16, out_rshift, residual_i64);
    }
}

extern "C" int launch_s4_gemm_dense_sm75(
    const uint8_t* X_packed,
    const uint8_t* W_packed,
    const uint8_t* X1_hot_packed,
    const uint8_t* W_hot_packed,
    int64_t* Y_out_i64,
    int32_t* Y_out_i32,
    int64_t* partials,
    int M, int N, int K, int K_hot,
    int split_k,
    int64_t mul_q16,
    int out_rshift,
    const int64_t* residual_i64,
    int device_id,
    cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;

    int total_k_tiles = (K + 127) / 128;
    int eff_split_k = (split_k < 1) ? 1 : (split_k > total_k_tiles ? total_k_tiles : split_k);

    if (Y_out_i32 != nullptr && eff_split_k == 1) {
        dispatch_dense_sm75<false>(X_packed, W_packed, X1_hot_packed, W_hot_packed,
                                   nullptr, Y_out_i32, M, N, K, K_hot, 1,
                                   mul_q16, out_rshift, residual_i64, device_id, stream);
    } else if (eff_split_k == 1) {
        dispatch_dense_sm75<true>(X_packed, W_packed, X1_hot_packed, W_hot_packed,
                                  Y_out_i64, nullptr, M, N, K, K_hot, 1,
                                  mul_q16, out_rshift, residual_i64, device_id, stream);
    } else {
        dispatch_dense_sm75<true>(X_packed, W_packed, X1_hot_packed, W_hot_packed,
                                  partials, nullptr, M, N, K, K_hot, eff_split_k,
                                  0LL, 0, nullptr, device_id, stream);
        int64_t MN = (int64_t)M * N;
        reduce_splitk_i64_kernel<<<(int)((MN + 255) / 256), 256, 0, stream>>>(
            partials, Y_out_i64, Y_out_i32, MN, eff_split_k, mul_q16, out_rshift, residual_i64);
    }
    return (int)cudaGetLastError();
}

extern "C" int launch_add_shifted_i64(
    const int64_t* base,
    const int64_t* delta,
    int64_t* out,
    int64_t numel,
    int shift_left,
    int sign,
    int device_id,
    cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    add_shifted_i64_kernel<<<(int)((numel + 255) / 256), 256, 0, stream>>>(
        base, delta, out, numel, shift_left, sign);
    return (int)cudaGetLastError();
}
