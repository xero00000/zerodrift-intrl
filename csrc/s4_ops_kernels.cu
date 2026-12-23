#include "s4_mma_kernels.h"
#include "s4_luts.cuh"
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ int clamp_i32(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ int clz64_u(uint64_t x) {
    return __clzll(static_cast<long long>(x));
}

__device__ __forceinline__ uint64_t exact_isqrt64(uint64_t n) {
    if (n == 0ULL) return 0ULL;
    int shift = (63 - clz64_u(n)) >> 1;
    uint64_t x = 1ULL << (shift + 1);
    while (true) {
        uint64_t y = (x + n / x) >> 1;
        if (y >= x) return x;
        x = y;
    }
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// ---------------------------------------------------------------------------
// 1. Dense s4 pack / unpack
// ---------------------------------------------------------------------------

__global__ void pack_s4_dense_kernel(
    const int8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int64_t num_bytes) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bytes) return;
    int8_t v0 = src[idx * 2 + 0];
    int8_t v1 = src[idx * 2 + 1];
    dst[idx] = (static_cast<uint8_t>(v0) & 0x0Fu) | ((static_cast<uint8_t>(v1) & 0x0Fu) << 4);
}

__global__ void unpack_s4_dense_kernel(
    const uint8_t* __restrict__ src,
    int8_t* __restrict__ dst,
    int64_t num_bytes) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bytes) return;
    uint8_t b = src[idx];
    dst[idx * 2 + 0] = static_cast<int8_t>(b << 4) >> 4;
    dst[idx * 2 + 1] = static_cast<int8_t>(b) >> 4;
}

// ---------------------------------------------------------------------------
// 2. Empirical Law 1 Radix-16 Hot-Mask Bit-Plane Slicer & Group Gather
// ---------------------------------------------------------------------------

__global__ void slice_radix16_base_kernel(
    const int32_t* __restrict__ X_i32,
    const uint8_t* __restrict__ is_hot_group,
    uint8_t* __restrict__ X0_packed,
    int M, int K) {
    int K_bytes = K >> 1;
    int64_t total_bytes = (int64_t)M * K_bytes;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_bytes) return;

    int m = (int)(idx / K_bytes);
    int kb = (int)(idx % K_bytes);
    int k0 = kb << 1;
    bool hot = (is_hot_group[k0 >> 3] != 0);

    int32_t a = X_i32[(size_t)m * K + k0];
    int32_t b = X_i32[(size_t)m * K + k0 + 1];

    int x0_a, x0_b;
    if (hot) {
        int a_c = clamp_i32(a, -128, 119);
        int b_c = clamp_i32(b, -128, 119);
        int x1_a = clamp_i32((a_c + 8) >> 4, -8, 7);
        int x1_b = clamp_i32((b_c + 8) >> 4, -8, 7);
        x0_a = a_c - (x1_a << 4);
        x0_b = b_c - (x1_b << 4);
    } else {
        x0_a = clamp_i32(a, -8, 7);
        x0_b = clamp_i32(b, -8, 7);
    }
    X0_packed[idx] = (uint8_t)((x0_a & 0x0F) | ((x0_b & 0x0F) << 4));
}

__global__ void slice_radix16_hot_kernel(
    const int32_t* __restrict__ X_i32,
    const int32_t* __restrict__ hot_group_idx,
    uint8_t* __restrict__ X1_hot_packed,
    int M, int K, int K_hot) {
    int Kh_bytes = K_hot >> 1;
    int64_t total_bytes = (int64_t)M * Kh_bytes;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_bytes) return;

    int m = (int)(idx / Kh_bytes);
    int hb = (int)(idx % Kh_bytes);
    int orig_g = hot_group_idx[hb >> 2];
    int k0 = (orig_g << 3) + ((hb & 3) << 1);

    int32_t a = clamp_i32(X_i32[(size_t)m * K + k0], -128, 119);
    int32_t b = clamp_i32(X_i32[(size_t)m * K + k0 + 1], -128, 119);
    int x1_a = clamp_i32((a + 8) >> 4, -8, 7);
    int x1_b = clamp_i32((b + 8) >> 4, -8, 7);
    X1_hot_packed[idx] = (uint8_t)((x1_a & 0x0F) | ((x1_b & 0x0F) << 4));
}

__global__ void gather_s4_groups_kernel(
    const uint8_t* __restrict__ W_packed,
    const int32_t* __restrict__ hot_group_idx,
    uint8_t* __restrict__ W_hot_packed,
    int N, int K, int K_hot) {
    int K_bytes = K >> 1;
    int Kh_bytes = K_hot >> 1;
    int num_hg = K_hot >> 3;
    int64_t total_groups = (int64_t)N * num_hg;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_groups) return;

    int n = (int)(idx / num_hg);
    int hg = (int)(idx % num_hg);
    int orig_g = hot_group_idx[hg];

    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(W_packed + (size_t)n * K_bytes + (orig_g << 2));
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(W_hot_packed + (size_t)n * Kh_bytes + (hg << 2));
    *dst_u32 = *src_u32;
}

// ---------------------------------------------------------------------------
// 3. Exact NVIDIA PTX sm_86 Pair-Wise 4:8 Sparse Compressor
// ---------------------------------------------------------------------------

__global__ void pack_s4_sparse_24_kernel(
    const int8_t* __restrict__ W_i8,
    uint8_t* __restrict__ W_comp,
    uint32_t* __restrict__ E_meta,
    uint8_t* __restrict__ W_dense_pruned,
    int N, int K) {
    int num_k64 = K >> 6;
    int64_t total_blocks = (int64_t)N * num_k64;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    int n = (int)(idx / num_k64);
    int bk64 = (int)(idx % num_k64);
    int k_base = bk64 << 6;

    const int8_t* row_in = W_i8 + (size_t)n * K + k_base;
    uint8_t* comp_out = W_comp + (size_t)n * (K >> 2) + (bk64 << 4);
    uint8_t* dense_out = W_dense_pruned + (size_t)n * (K >> 1) + (bk64 << 5);

    uint32_t e_word = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int8_t v[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            v[t] = static_cast<int8_t>(clamp_i32((int)row_in[j * 8 + t], -8, 7));
        }
        int score[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int a = (int)v[2 * p], b = (int)v[2 * p + 1];
            score[p] = (a < 0 ? -a : a) + (b < 0 ? -b : b);
        }

        int best0 = 0;
        for (int p = 1; p < 4; ++p) if (score[p] > score[best0]) best0 = p;
        int best1 = (best0 == 0) ? 1 : 0;
        for (int p = 0; p < 4; ++p) if (p != best0 && score[p] > score[best1]) best1 = p;
        int p0 = (best0 < best1) ? best0 : best1;
        int p1 = (best0 < best1) ? best1 : best0;

        uint8_t byte_p0 = (uint8_t)((v[2 * p0] & 0x0F) | ((v[2 * p0 + 1] & 0x0F) << 4));
        uint8_t byte_p1 = (uint8_t)((v[2 * p1] & 0x0F) | ((v[2 * p1 + 1] & 0x0F) << 4));

        comp_out[j * 2 + 0] = byte_p0;
        comp_out[j * 2 + 1] = byte_p1;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            dense_out[j * 4 + p] = (p == p0) ? byte_p0 : ((p == p1) ? byte_p1 : 0u);
        }
        e_word |= (static_cast<uint32_t>((p1 << 2) | p0) << (j * 4));
    }

    int n16 = n >> 4;
    int r16 = n & 15;
    int lane = ((r16 & 7) << 2) | ((bk64 & 1) << 1) | (r16 >> 3);
    E_meta[((size_t)n16 * (K >> 7) + (bk64 >> 1)) * 32 + lane] = e_word;
}

// ---------------------------------------------------------------------------
// 4. BitPlane-QES Deterministic Sub-LSB 16^-1 Perturbation Generator
// ---------------------------------------------------------------------------

__global__ void qes_generate_perturbation_s4_kernel(
    uint64_t seed,
    uint64_t step,
    int max_mag,
    const uint32_t* __restrict__ E_meta_optional,
    uint8_t* __restrict__ E_dense_packed,
    uint8_t* __restrict__ E_comp_optional,
    int N, int K) {
    int num_k64 = K >> 6;
    int64_t total_blocks = (int64_t)N * num_k64;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    int n = (int)(idx / num_k64);
    int bk64 = (int)(idx % num_k64);
    uint8_t* dense_out = E_dense_packed + (size_t)n * (K >> 1) + (bk64 << 5);
    uint8_t* comp_out = E_comp_optional ? (E_comp_optional + (size_t)n * (K >> 2) + (bk64 << 4)) : nullptr;

    uint32_t e_word = 0u;
    if (E_meta_optional != nullptr) {
        int n16 = n >> 4;
        int r16 = n & 15;
        int lane = ((r16 & 7) << 2) | ((bk64 & 1) << 1) | (r16 >> 3);
        e_word = E_meta_optional[((size_t)n16 * (K >> 7) + (bk64 >> 1)) * 32 + lane];
    }

    int span = 2 * max_mag + 1;
    uint64_t base_key = seed ^ (step * 0x517cc1b727220a95ULL) ^ ((uint64_t)n << 32) ^ ((uint64_t)bk64 << 8);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint64_t h = splitmix64(base_key + (uint64_t)j);
        int8_t vals[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            uint32_t r = (uint32_t)((h >> (t * 8)) & 0xFFu);
            vals[t] = (max_mag == 1)
                ? ((r & 1u) ? (int8_t)1 : (int8_t)(-1))
                : (int8_t)((int)(r % (uint32_t)span) - max_mag);
        }

        if (E_meta_optional != nullptr) {
            uint32_t meta4 = (e_word >> (j * 4)) & 0xFu;
            int p0 = (int)(meta4 & 3u);
            int p1 = (int)((meta4 >> 2) & 3u);
            uint8_t bp0 = (uint8_t)((vals[2 * p0] & 0x0F) | ((vals[2 * p0 + 1] & 0x0F) << 4));
            uint8_t bp1 = (uint8_t)((vals[2 * p1] & 0x0F) | ((vals[2 * p1 + 1] & 0x0F) << 4));
            if (comp_out != nullptr) {
                comp_out[j * 2 + 0] = bp0;
                comp_out[j * 2 + 1] = bp1;
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                dense_out[j * 4 + p] = (p == p0) ? bp0 : ((p == p1) ? bp1 : 0u);
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                dense_out[j * 4 + p] = (uint8_t)((vals[2 * p] & 0x0F) | ((vals[2 * p + 1] & 0x0F) << 4));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. 100% Deterministic Pure-Integer RMSNorm (ZERO Float SFUs!)
//    Single-pass register-cached fast path for D <= 4096 (3x less DRAM traffic!)
//    100% bit-exact identical to multi-pass general D path!
// ---------------------------------------------------------------------------

template <typename InT>
__global__ void int_rmsnorm_regcache_kernel(
    const InT* __restrict__ x_in,
    const int32_t* __restrict__ gamma_q12,
    int32_t* __restrict__ out_i32,
    int M, int D,
    uint64_t eps_int,
    int out_rshift) {
    int m = blockIdx.x;
    if (m >= M) return;

    const InT* row_in = x_in + (size_t)m * D;
    int32_t* row_out = out_i32 + (size_t)m * D;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    constexpr int NUM_WARPS = 8;

    __shared__ uint64_t s_red[NUM_WARPS];
    __shared__ int s_x_shift;
    __shared__ int s_pre_shift;
    __shared__ int s_post_shift_m12;
    __shared__ uint64_t s_inv_rms_q28;

    // Single coalesced DRAM read into registers (up to 16 elements/thread for D <= 4096)
    int64_t regs[16];
    int count = 0;
    uint64_t local_max = 0ULL;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int d = tid + i * 256;
        if (d < D) {
            int64_t v = (int64_t)row_in[d];
            regs[i] = v;
            count = i + 1;
            uint64_t av = (v < 0) ? (uint64_t)(-(v + 1)) + 1ULL : (uint64_t)v;
            if (av > local_max) local_max = av;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t o = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
        if (o > local_max) local_max = o;
    }
    if (lane == 0) s_red[wid] = local_max;
    __syncthreads();
    if (tid == 0) {
        uint64_t rmax = 0ULL;
        for (int w = 0; w < NUM_WARPS; ++w) if (s_red[w] > rmax) rmax = s_red[w];
        int msb = (rmax == 0ULL) ? 0 : (63 - clz64_u(rmax));
        s_x_shift = (msb > 20) ? (msb - 20) : 0;
    }
    __syncthreads();
    int x_shift = s_x_shift;

    // Pass 2 purely in registers: exact uint64 sum of squares
    uint64_t local_sum_sq = 0ULL;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < count) {
            int64_t vs = regs[i] >> x_shift;
            uint64_t av = (vs < 0) ? (uint64_t)(-vs) : (uint64_t)vs;
            local_sum_sq += av * av;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum_sq += __shfl_down_sync(0xFFFFFFFFu, local_sum_sq, off);
    }
    if (lane == 0) s_red[wid] = local_sum_sq;
    __syncthreads();

    if (tid == 0) {
        uint64_t sum_sq = 0ULL;
        for (int w = 0; w < NUM_WARPS; ++w) sum_sq += s_red[w];

        uint64_t mean_sq = sum_sq / (uint64_t)D + (eps_int > 0ULL ? eps_int : 1ULL);
        int msb = 63 - clz64_u(mean_sq);
        int diff = msb - 28;
        int k = (diff >= 0) ? (diff >> 1) : -((-diff + 1) >> 1);
        uint64_t norm_msq = (k >= 0) ? (mean_sq >> (2 * k)) : (mean_sq << (-2 * k));
        if (norm_msq == 0ULL) norm_msq = 1ULL;
        uint64_t rms_norm = exact_isqrt64(norm_msq);
        if (rms_norm == 0ULL) rms_norm = 1ULL;
        uint64_t inv_rms_q28 = (1ULL << 28) / rms_norm;

        int pre_shift = (k > 8) ? (k - 8) : 0;
        int post_shift_m12 = (28 + k - pre_shift) - 12;
        s_pre_shift = pre_shift;
        s_post_shift_m12 = post_shift_m12;
        s_inv_rms_q28 = inv_rms_q28;
    }
    __syncthreads();

    int pre_shift = s_pre_shift;
    int post_shift_m12 = s_post_shift_m12;
    int64_t inv_rms_q28 = (int64_t)s_inv_rms_q28;
    int64_t round_bias = (out_rshift > 0) ? (1LL << (out_rshift - 1)) : 0LL;

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int d = tid + i * 256;
        if (d < D) {
            int64_t xs = regs[i] >> x_shift;
            int64_t x_pre = xs >> pre_shift;
            int64_t norm_q12 = (x_pre * inv_rms_q28) >> post_shift_m12;
            int64_t prod_q24 = norm_q12 * (int64_t)gamma_q12[d];
            int64_t y = (out_rshift > 0) ? ((prod_q24 + round_bias) >> out_rshift) : prod_q24;
            row_out[d] = (int32_t)clamp_i64(y, -2147483647LL, 2147483647LL);
        }
    }
}

template <typename InT>
__global__ void int_rmsnorm_general_kernel(
    const InT* __restrict__ x_in,
    const int32_t* __restrict__ gamma_q12,
    int32_t* __restrict__ out_i32,
    int M, int D,
    uint64_t eps_int,
    int out_rshift) {
    int m = blockIdx.x;
    if (m >= M) return;

    const InT* row_in = x_in + (size_t)m * D;
    int32_t* row_out = out_i32 + (size_t)m * D;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    constexpr int NUM_WARPS = 8;

    __shared__ uint64_t s_red[NUM_WARPS];
    __shared__ int s_x_shift;
    __shared__ int s_pre_shift;
    __shared__ int s_post_shift_m12;
    __shared__ uint64_t s_inv_rms_q28;

    uint64_t local_max = 0ULL;
    for (int d = tid; d < D; d += 256) {
        int64_t v = (int64_t)row_in[d];
        uint64_t av = (v < 0) ? (uint64_t)(-(v + 1)) + 1ULL : (uint64_t)v;
        if (av > local_max) local_max = av;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t o = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
        if (o > local_max) local_max = o;
    }
    if (lane == 0) s_red[wid] = local_max;
    __syncthreads();
    if (tid == 0) {
        uint64_t rmax = 0ULL;
        for (int w = 0; w < NUM_WARPS; ++w) if (s_red[w] > rmax) rmax = s_red[w];
        int msb = (rmax == 0ULL) ? 0 : (63 - clz64_u(rmax));
        s_x_shift = (msb > 20) ? (msb - 20) : 0;
    }
    __syncthreads();
    int x_shift = s_x_shift;

    uint64_t local_sum_sq = 0ULL;
    for (int d = tid; d < D; d += 256) {
        int64_t vs = (int64_t)row_in[d] >> x_shift;
        uint64_t av = (vs < 0) ? (uint64_t)(-vs) : (uint64_t)vs;
        local_sum_sq += av * av;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum_sq += __shfl_down_sync(0xFFFFFFFFu, local_sum_sq, off);
    }
    if (lane == 0) s_red[wid] = local_sum_sq;
    __syncthreads();

    if (tid == 0) {
        uint64_t sum_sq = 0ULL;
        for (int w = 0; w < NUM_WARPS; ++w) sum_sq += s_red[w];
        uint64_t mean_sq = sum_sq / (uint64_t)D + (eps_int > 0ULL ? eps_int : 1ULL);
        int msb = 63 - clz64_u(mean_sq);
        int diff = msb - 28;
        int k = (diff >= 0) ? (diff >> 1) : -((-diff + 1) >> 1);
        uint64_t norm_msq = (k >= 0) ? (mean_sq >> (2 * k)) : (mean_sq << (-2 * k));
        if (norm_msq == 0ULL) norm_msq = 1ULL;
        uint64_t rms_norm = exact_isqrt64(norm_msq);
        if (rms_norm == 0ULL) rms_norm = 1ULL;
        uint64_t inv_rms_q28 = (1ULL << 28) / rms_norm;
        int pre_shift = (k > 8) ? (k - 8) : 0;
        int post_shift_m12 = (28 + k - pre_shift) - 12;
        s_pre_shift = pre_shift;
        s_post_shift_m12 = post_shift_m12;
        s_inv_rms_q28 = inv_rms_q28;
    }
    __syncthreads();

    int pre_shift = s_pre_shift;
    int post_shift_m12 = s_post_shift_m12;
    int64_t inv_rms_q28 = (int64_t)s_inv_rms_q28;
    int64_t round_bias = (out_rshift > 0) ? (1LL << (out_rshift - 1)) : 0LL;

    for (int d = tid; d < D; d += 256) {
        int64_t xs = (int64_t)row_in[d] >> x_shift;
        int64_t x_pre = xs >> pre_shift;
        int64_t norm_q12 = (x_pre * inv_rms_q28) >> post_shift_m12;
        int64_t prod_q24 = norm_q12 * (int64_t)gamma_q12[d];
        int64_t y = (out_rshift > 0) ? ((prod_q24 + round_bias) >> out_rshift) : prod_q24;
        row_out[d] = (int32_t)clamp_i64(y, -2147483647LL, 2147483647LL);
    }
}

// Fused Deterministic RMSNorm + Radix-16 Hot-Plane Slicer (D <= 4096, D % 8 == 0):
// Zero intermediate [M, D] int32 DRAM write/read! Bit-for-bit identical to
// slice_radix16_hot_planes(int_rmsnorm(x, gamma, eps_int, out_rshift), hot_idx, is_hot).
template <typename InT>
__global__ void int_rmsnorm_slice_radix16_kernel(
    const InT* __restrict__ x_in,
    const int32_t* __restrict__ gamma_q12,
    const int32_t* __restrict__ hot_group_idx,
    const uint8_t* __restrict__ is_hot_group,
    uint8_t* __restrict__ X0_packed,
    uint8_t* __restrict__ X1_hot_packed,
    int M, int D, int K_hot,
    uint64_t eps_int,
    int out_rshift) {
    int m = blockIdx.x;
    if (m >= M) return;

    const InT* row_in = x_in + (size_t)m * D;
    int D_bytes = D >> 1;
    int Kh_bytes = K_hot >> 1;
    uint8_t* row_x0 = X0_packed + (size_t)m * D_bytes;
    uint8_t* row_x1 = X1_hot_packed + (size_t)m * Kh_bytes;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    constexpr int NUM_WARPS = 8;

    __shared__ uint64_t s_red[NUM_WARPS];
    __shared__ int s_x_shift;
    __shared__ int s_pre_shift;
    __shared__ int s_post_shift_m12;
    __shared__ uint64_t s_inv_rms_q28;
    __shared__ uint8_t s_x1_bytes[2048]; // supports D <= 4096

    int64_t r0[8], r1[8];
    int p_count = 0;
    uint64_t local_max = 0ULL;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int b_idx = tid + p * 256;
        int d0 = b_idx << 1;
        if (d0 + 1 < D) {
            int64_t v0 = (int64_t)row_in[d0];
            int64_t v1 = (int64_t)row_in[d0 + 1];
            r0[p] = v0;
            r1[p] = v1;
            p_count = p + 1;
            uint64_t a0 = (v0 < 0) ? (uint64_t)(-(v0 + 1)) + 1ULL : (uint64_t)v0;
            uint64_t a1 = (v1 < 0) ? (uint64_t)(-(v1 + 1)) + 1ULL : (uint64_t)v1;
            if (a0 > local_max) local_max = a0;
            if (a1 > local_max) local_max = a1;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t o = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
        if (o > local_max) local_max = o;
    }
    if (lane == 0) s_red[wid] = local_max;
    __syncthreads();
    if (tid == 0) {
        uint64_t rmax = 0ULL;
        for (int w = 0; w < NUM_WARPS; ++w) if (s_red[w] > rmax) rmax = s_red[w];
        int msb = (rmax == 0ULL) ? 0 : (63 - clz64_u(rmax));
        s_x_shift = (msb > 20) ? (msb - 20) : 0;
    }
    __syncthreads();
    int x_shift = s_x_shift;

    uint64_t local_sum_sq = 0ULL;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        if (p < p_count) {
            int64_t vs0 = r0[p] >> x_shift;
            int64_t vs1 = r1[p] >> x_shift;
            uint64_t a0 = (vs0 < 0) ? (uint64_t)(-vs0) : (uint64_t)vs0;
            uint64_t a1 = (vs1 < 0) ? (uint64_t)(-vs1) : (uint64_t)vs1;
            local_sum_sq += a0 * a0 + a1 * a1;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum_sq += __shfl_down_sync(0xFFFFFFFFu, local_sum_sq, off);
    }
    if (lane == 0) s_red[wid] = local_sum_sq;
    __syncthreads();

    if (tid == 0) {
        uint64_t sum_sq = 0ULL;
        for (int w = 0; w < NUM_WARPS; ++w) sum_sq += s_red[w];
        uint64_t mean_sq = sum_sq / (uint64_t)D + (eps_int > 0ULL ? eps_int : 1ULL);
        int msb = 63 - clz64_u(mean_sq);
        int diff = msb - 28;
        int k = (diff >= 0) ? (diff >> 1) : -((-diff + 1) >> 1);
        uint64_t norm_msq = (k >= 0) ? (mean_sq >> (2 * k)) : (mean_sq << (-2 * k));
        if (norm_msq == 0ULL) norm_msq = 1ULL;
        uint64_t rms_norm = exact_isqrt64(norm_msq);
        if (rms_norm == 0ULL) rms_norm = 1ULL;
        uint64_t inv_rms_q28 = (1ULL << 28) / rms_norm;
        int pre_shift = (k > 8) ? (k - 8) : 0;
        int post_shift_m12 = (28 + k - pre_shift) - 12;
        s_pre_shift = pre_shift;
        s_post_shift_m12 = post_shift_m12;
        s_inv_rms_q28 = inv_rms_q28;
    }
    __syncthreads();

    int pre_shift = s_pre_shift;
    int post_shift_m12 = s_post_shift_m12;
    int64_t inv_rms_q28 = (int64_t)s_inv_rms_q28;
    int64_t round_bias = (out_rshift > 0) ? (1LL << (out_rshift - 1)) : 0LL;

    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int b_idx = tid + p * 256;
        int d0 = b_idx << 1;
        if (d0 + 1 < D) {
            int64_t xs0 = r0[p] >> x_shift;
            int64_t xs1 = r1[p] >> x_shift;
            int64_t n0 = ((xs0 >> pre_shift) * inv_rms_q28) >> post_shift_m12;
            int64_t n1 = ((xs1 >> pre_shift) * inv_rms_q28) >> post_shift_m12;
            int64_t p0 = n0 * (int64_t)gamma_q12[d0];
            int64_t p1 = n1 * (int64_t)gamma_q12[d0 + 1];
            int32_t a = (int32_t)clamp_i64((out_rshift > 0) ? ((p0 + round_bias) >> out_rshift) : p0, -2147483647LL, 2147483647LL);
            int32_t b = (int32_t)clamp_i64((out_rshift > 0) ? ((p1 + round_bias) >> out_rshift) : p1, -2147483647LL, 2147483647LL);
            bool hot = (is_hot_group[d0 >> 3] != 0);
            int x0_a, x0_b;
            if (hot) {
                int a_c = clamp_i32(a, -128, 119);
                int b_c = clamp_i32(b, -128, 119);
                int x1_a = clamp_i32((a_c + 8) >> 4, -8, 7);
                int x1_b = clamp_i32((b_c + 8) >> 4, -8, 7);
                x0_a = a_c - (x1_a << 4);
                x0_b = b_c - (x1_b << 4);
                s_x1_bytes[b_idx] = (uint8_t)((x1_a & 0x0F) | ((x1_b & 0x0F) << 4));
            } else {
                x0_a = clamp_i32(a, -8, 7);
                x0_b = clamp_i32(b, -8, 7);
            }
            row_x0[b_idx] = (uint8_t)((x0_a & 0x0F) | ((x0_b & 0x0F) << 4));
        }
    }
    if (Kh_bytes > 0) {
        __syncthreads();
        for (int hb = tid; hb < Kh_bytes; hb += 256) {
            int orig_g = hot_group_idx[hb >> 2];
            int orig_b = (orig_g << 2) + (hb & 3);
            row_x1[hb] = s_x1_bytes[orig_b];
        }
    }
}

// ---------------------------------------------------------------------------
// 6. 100% Deterministic Pure-Integer SiLU & SwiGLU (Shared-Memory LUT + int4!)
//    Eliminates 32-way __constant__ serialization!
// ---------------------------------------------------------------------------

__device__ __forceinline__ int32_t deterministic_silu_q10_smem(
    int32_t x_q10, const uint16_t* __restrict__ s_sig) {
    int32_t sig_q15;
    if (x_q10 <= -8192) {
        sig_q15 = 0;
    } else if (x_q10 >= 8192) {
        sig_q15 = 32768;
    } else {
        int32_t shifted = x_q10 + 8192;
        int32_t idx = shifted >> 6;
        int32_t frac = shifted & 63;
        int32_t s0 = (int32_t)s_sig[idx];
        int32_t s1 = (int32_t)s_sig[idx + 1];
        sig_q15 = s0 + (((s1 - s0) * frac) >> 6);
    }
    return (int32_t)(((int64_t)x_q10 * (int64_t)sig_q15 + (1LL << 14)) >> 15);
}

__global__ void int_silu_vec4_kernel(
    const int32_t* __restrict__ x_q10,
    int32_t* __restrict__ out_q10,
    int64_t numel) {
    __shared__ uint16_t s_sig[257];
    if (threadIdx.x < 256) s_sig[threadIdx.x] = kLutSigmoidQ15[threadIdx.x];
    if (threadIdx.x == 0) s_sig[256] = kLutSigmoidQ15[256];
    __syncthreads();

    int64_t vec_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = vec_idx << 2;
    if (base + 3 < numel) {
        int4 v = *reinterpret_cast<const int4*>(x_q10 + base);
        int4 o;
        o.x = deterministic_silu_q10_smem(v.x, s_sig);
        o.y = deterministic_silu_q10_smem(v.y, s_sig);
        o.z = deterministic_silu_q10_smem(v.z, s_sig);
        o.w = deterministic_silu_q10_smem(v.w, s_sig);
        *reinterpret_cast<int4*>(out_q10 + base) = o;
    } else {
        for (int64_t i = base; i < numel && i < base + 4; ++i) {
            out_q10[i] = deterministic_silu_q10_smem(x_q10[i], s_sig);
        }
    }
}

__global__ void int_swiglu_smem_kernel(
    const int64_t* __restrict__ gate_i64,
    const int64_t* __restrict__ up_i64,
    int32_t* __restrict__ out_i32,
    int64_t numel,
    int in_rshift,
    int out_rshift) {
    __shared__ uint16_t s_sig[257];
    if (threadIdx.x < 256) s_sig[threadIdx.x] = kLutSigmoidQ15[threadIdx.x];
    if (threadIdx.x == 0) s_sig[256] = kLutSigmoidQ15[256];
    __syncthreads();

    int64_t vec_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = vec_idx << 1;
    int64_t round_bias = (out_rshift > 0) ? (1LL << (out_rshift - 1)) : 0LL;

    if (base + 1 < numel) {
        longlong2 gv = *reinterpret_cast<const longlong2*>(gate_i64 + base);
        longlong2 uv = *reinterpret_cast<const longlong2*>(up_i64 + base);
        int32_t g0 = (int32_t)clamp_i64(gv.x >> in_rshift, -1048576LL, 1048576LL);
        int32_t u0 = (int32_t)clamp_i64(uv.x >> in_rshift, -1048576LL, 1048576LL);
        int32_t g1 = (int32_t)clamp_i64(gv.y >> in_rshift, -1048576LL, 1048576LL);
        int32_t u1 = (int32_t)clamp_i64(uv.y >> in_rshift, -1048576LL, 1048576LL);
        int64_t p0 = (int64_t)deterministic_silu_q10_smem(g0, s_sig) * (int64_t)u0;
        int64_t p1 = (int64_t)deterministic_silu_q10_smem(g1, s_sig) * (int64_t)u1;
        int64_t y0 = (out_rshift > 0) ? ((p0 + round_bias) >> out_rshift) : p0;
        int64_t y1 = (out_rshift > 0) ? ((p1 + round_bias) >> out_rshift) : p1;
        int2 o = make_int2((int32_t)clamp_i64(y0, -2147483647LL, 2147483647LL),
                           (int32_t)clamp_i64(y1, -2147483647LL, 2147483647LL));
        *reinterpret_cast<int2*>(out_i32 + base) = o;
    } else if (base < numel) {
        int32_t g0 = (int32_t)clamp_i64(gate_i64[base] >> in_rshift, -1048576LL, 1048576LL);
        int32_t u0 = (int32_t)clamp_i64(up_i64[base] >> in_rshift, -1048576LL, 1048576LL);
        int64_t p0 = (int64_t)deterministic_silu_q10_smem(g0, s_sig) * (int64_t)u0;
        int64_t y0 = (out_rshift > 0) ? ((p0 + round_bias) >> out_rshift) : p0;
        out_i32[base] = (int32_t)clamp_i64(y0, -2147483647LL, 2147483647LL);
    }
}

__global__ void int_swiglu_i32_smem_kernel(
    const int32_t* __restrict__ gate_i32,
    const int32_t* __restrict__ up_i32,
    int32_t* __restrict__ out_i32,
    int64_t numel,
    int in_rshift,
    int out_rshift) {
    __shared__ uint16_t s_sig[257];
    if (threadIdx.x < 256) s_sig[threadIdx.x] = kLutSigmoidQ15[threadIdx.x];
    if (threadIdx.x == 0) s_sig[256] = kLutSigmoidQ15[256];
    __syncthreads();

    int64_t vec_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = vec_idx << 2;
    int64_t round_bias = (out_rshift > 0) ? (1LL << (out_rshift - 1)) : 0LL;

    if (base + 3 < numel) {
        int4 gv = *reinterpret_cast<const int4*>(gate_i32 + base);
        int4 uv = *reinterpret_cast<const int4*>(up_i32 + base);
        int32_t gs[4] = {gv.x, gv.y, gv.z, gv.w};
        int32_t us[4] = {uv.x, uv.y, uv.z, uv.w};
        int32_t os[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int32_t g = clamp_i32(gs[k] >> in_rshift, -1048576, 1048576);
            int32_t u = clamp_i32(us[k] >> in_rshift, -1048576, 1048576);
            int64_t p = (int64_t)deterministic_silu_q10_smem(g, s_sig) * (int64_t)u;
            int64_t y = (out_rshift > 0) ? ((p + round_bias) >> out_rshift) : p;
            os[k] = (int32_t)clamp_i64(y, -2147483647LL, 2147483647LL);
        }
        *reinterpret_cast<int4*>(out_i32 + base) = make_int4(os[0], os[1], os[2], os[3]);
    } else {
        for (int64_t i = base; i < numel && i < base + 4; ++i) {
            int32_t g = clamp_i32(gate_i32[i] >> in_rshift, -1048576, 1048576);
            int32_t u = clamp_i32(up_i32[i] >> in_rshift, -1048576, 1048576);
            int64_t p = (int64_t)deterministic_silu_q10_smem(g, s_sig) * (int64_t)u;
            int64_t y = (out_rshift > 0) ? ((p + round_bias) >> out_rshift) : p;
            out_i32[i] = (int32_t)clamp_i64(y, -2147483647LL, 2147483647LL);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. 100% Deterministic Pure-Integer LogSoftmax (Shared-Memory LUT + RegCache!)
//    Single-pass DRAM read for V <= 4096 (3x less DRAM traffic!) + zero const serialization!
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t deterministic_exp_neg_q10_smem(
    int64_t d_q10, const uint32_t* __restrict__ s_exp) {
    if (d_q10 <= -16384LL) return 0u;
    uint64_t u_q10 = (uint64_t)(-d_q10);
    uint64_t t_q16 = (u_q10 * 94548ULL) >> 10;
    uint32_t k = (uint32_t)(t_q16 >> 16);
    if (k >= 24u) return 0u;
    uint32_t f = (uint32_t)(t_q16 & 0xFFFFu);
    uint32_t idx = f >> 8;
    uint32_t rem = f & 0xFFu;
    uint32_t e0 = s_exp[idx];
    uint32_t e1 = s_exp[idx + 1];
    uint32_t mant_q24 = e0 - (uint32_t)(((uint64_t)(e0 - e1) * rem) >> 8);
    return mant_q24 >> k;
}

__global__ void int_logsoftmax_regcache_kernel(
    const int64_t* __restrict__ logits_i64,
    int32_t* __restrict__ logprobs_q16,
    int M, int V,
    int in_rshift) {
    int m = blockIdx.x;
    if (m >= M) return;

    const int64_t* row_in = logits_i64 + (size_t)m * V;
    int32_t* row_out = logprobs_q16 + (size_t)m * V;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    constexpr int NUM_WARPS = 8;

    __shared__ uint32_t s_exp[257];
    __shared__ int64_t s_max[NUM_WARPS];
    __shared__ uint64_t s_sum[NUM_WARPS];
    __shared__ int64_t s_row_max;
    __shared__ int64_t s_lse_q16;

    s_exp[tid] = kLutExp2NegQ24[tid];
    if (tid == 0) s_exp[256] = kLutExp2NegQ24[256];

    // Single coalesced DRAM read into int32 registers (clamped to [-1e9, 1e9] fits int32!)
    int32_t z_regs[16];
    int count = 0;
    int64_t lmax = INT64_MIN;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int v = tid + i * 256;
        if (v < V) {
            int64_t z = clamp_i64(row_in[v] >> in_rshift, -1000000000LL, 1000000000LL);
            z_regs[i] = (int32_t)z;
            count = i + 1;
            if (z > lmax) lmax = z;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int64_t o = __shfl_down_sync(0xFFFFFFFFu, lmax, off);
        if (o > lmax) lmax = o;
    }
    if (lane == 0) s_max[wid] = lmax;
    __syncthreads();
    if (tid == 0) {
        int64_t rmax = INT64_MIN;
        for (int w = 0; w < NUM_WARPS; ++w) if (s_max[w] > rmax) rmax = s_max[w];
        s_row_max = rmax;
    }
    __syncthreads();
    int64_t row_max = s_row_max;

    uint64_t lsum = 0ULL;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < count) {
            lsum += (uint64_t)deterministic_exp_neg_q10_smem((int64_t)z_regs[i] - row_max, s_exp);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    }
    if (lane == 0) s_sum[wid] = lsum;
    __syncthreads();

    if (tid == 0) {
        uint64_t sum_exp = 0ULL;
        for (int w = 0; w < NUM_WARPS; ++w) sum_exp += s_sum[w];
        if (sum_exp < (1ULL << 24)) sum_exp = (1ULL << 24);
        int b = 63 - clz64_u(sum_exp);
        uint32_t frac16 = (uint32_t)((sum_exp << (63 - b)) >> 47) & 0xFFFFu;
        uint32_t idx = frac16 >> 8;
        uint32_t rem = frac16 & 0xFFu;
        uint32_t l0 = kLutLog2OnePlusQ16[idx];
        uint32_t l1 = kLutLog2OnePlusQ16[idx + 1];
        uint64_t log2_frac_q16 = (uint64_t)l0 + (((uint64_t)(l1 - l0) * rem) >> 8);
        uint64_t log2_sum_q16 = ((uint64_t)(b - 24) << 16) + log2_frac_q16;
        s_lse_q16 = (int64_t)((log2_sum_q16 * 45426ULL + (1ULL << 15)) >> 16);
    }
    __syncthreads();
    int64_t lse_q16 = s_lse_q16;

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int v = tid + i * 256;
        if (v < V) {
            int64_t lp = (((int64_t)z_regs[i] - row_max) << 6) - lse_q16;
            row_out[v] = (int32_t)clamp_i64(lp, -2147483647LL, 0LL);
        }
    }
}

__global__ void int_logsoftmax_general_kernel(
    const int64_t* __restrict__ logits_i64,
    int32_t* __restrict__ logprobs_q16,
    int M, int V,
    int in_rshift) {
    int m = blockIdx.x;
    if (m >= M) return;

    const int64_t* row_in = logits_i64 + (size_t)m * V;
    int32_t* row_out = logprobs_q16 + (size_t)m * V;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    constexpr int NUM_WARPS = 8;

    __shared__ uint32_t s_exp[257];
    __shared__ int64_t s_max[NUM_WARPS];
    __shared__ uint64_t s_sum[NUM_WARPS];
    __shared__ int64_t s_row_max;
    __shared__ int64_t s_lse_q16;

    s_exp[tid] = kLutExp2NegQ24[tid];
    if (tid == 0) s_exp[256] = kLutExp2NegQ24[256];

    int64_t lmax = INT64_MIN;
    for (int v = tid; v < V; v += 256) {
        int64_t z = clamp_i64(row_in[v] >> in_rshift, -1000000000LL, 1000000000LL);
        if (z > lmax) lmax = z;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int64_t o = __shfl_down_sync(0xFFFFFFFFu, lmax, off);
        if (o > lmax) lmax = o;
    }
    if (lane == 0) s_max[wid] = lmax;
    __syncthreads();
    if (tid == 0) {
        int64_t rmax = INT64_MIN;
        for (int w = 0; w < NUM_WARPS; ++w) if (s_max[w] > rmax) rmax = s_max[w];
        s_row_max = rmax;
    }
    __syncthreads();
    int64_t row_max = s_row_max;

    uint64_t lsum = 0ULL;
    for (int v = tid; v < V; v += 256) {
        int64_t z = clamp_i64(row_in[v] >> in_rshift, -1000000000LL, 1000000000LL);
        lsum += (uint64_t)deterministic_exp_neg_q10_smem(z - row_max, s_exp);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    }
    if (lane == 0) s_sum[wid] = lsum;
    __syncthreads();

    if (tid == 0) {
        uint64_t sum_exp = 0ULL;
        for (int w = 0; w < NUM_WARPS; ++w) sum_exp += s_sum[w];
        if (sum_exp < (1ULL << 24)) sum_exp = (1ULL << 24);
        int b = 63 - clz64_u(sum_exp);
        uint32_t frac16 = (uint32_t)((sum_exp << (63 - b)) >> 47) & 0xFFFFu;
        uint32_t idx = frac16 >> 8;
        uint32_t rem = frac16 & 0xFFu;
        uint32_t l0 = kLutLog2OnePlusQ16[idx];
        uint32_t l1 = kLutLog2OnePlusQ16[idx + 1];
        uint64_t log2_frac_q16 = (uint64_t)l0 + (((uint64_t)(l1 - l0) * rem) >> 8);
        uint64_t log2_sum_q16 = ((uint64_t)(b - 24) << 16) + log2_frac_q16;
        s_lse_q16 = (int64_t)((log2_sum_q16 * 45426ULL + (1ULL << 15)) >> 16);
    }
    __syncthreads();
    int64_t lse_q16 = s_lse_q16;

    for (int v = tid; v < V; v += 256) {
        int64_t z = clamp_i64(row_in[v] >> in_rshift, -1000000000LL, 1000000000LL);
        int64_t lp = ((z - row_max) << 6) - lse_q16;
        row_out[v] = (int32_t)clamp_i64(lp, -2147483647LL, 0LL);
    }
}

// ---------------------------------------------------------------------------
// 8. 100% Deterministic Zero-SFU Fused Integer Causal Self-Attention (D_h=64)
//    Zero [B,H,T,T,64] intermediate DRAM! Exact Q10->Q15->Q12, supports KV-cache!
// ---------------------------------------------------------------------------

__global__ void int_causal_attention_q10_q12_kernel(
    const int64_t* __restrict__ Q_q10,
    const int64_t* __restrict__ K_q10,
    const int64_t* __restrict__ V_q12,
    int64_t* __restrict__ out_q12,
    int T_q, int T_kv, int q_offset) {
    constexpr int kMaxT = 1024;
    int bh = blockIdx.x / T_q;
    int tq = blockIdx.x % T_q;
    int max_k = q_offset + tq;
    if (max_k >= T_kv) max_k = T_kv - 1;

    const int64_t* q_row = Q_q10 + ((size_t)bh * T_q + tq) * 64;
    const int64_t* K_bh  = K_q10 + (size_t)bh * T_kv * 64;
    const int64_t* V_bh  = V_q12 + (size_t)bh * T_kv * 64;
    int64_t* out_row     = out_q12 + ((size_t)bh * T_q + tq) * 64;

    int tid = threadIdx.x; // 0..127 (4 warps)
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ uint32_t s_exp[257];
    __shared__ int64_t  s_q[64];
    __shared__ int32_t  s_scores[kMaxT];
    __shared__ uint16_t s_p15[kMaxT];
    __shared__ int64_t  s_wmax[4];
    __shared__ uint64_t s_wsum[4];
    __shared__ int64_t  s_row_max;
    __shared__ uint64_t s_sum_exp;
    __shared__ int64_t  s_acc[64];

    s_exp[tid] = kLutExp2NegQ24[tid];
    s_exp[tid + 128] = kLutExp2NegQ24[tid + 128];
    if (tid == 0) s_exp[256] = kLutExp2NegQ24[256];
    if (tid < 64) s_q[tid] = q_row[tid];
    __syncthreads();

    int64_t q0 = s_q[lane];
    int64_t q1 = s_q[lane + 32];
    int64_t w_max = INT64_MIN;

    for (int s = wid; s <= max_k; s += 4) {
        const int64_t* k_row = K_bh + (size_t)s * 64;
        int64_t dot = q0 * k_row[lane] + q1 * k_row[lane + 32];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane == 0) {
            int64_t sc = clamp_i64((dot + 4096LL) >> 13, -1000000000LL, 1000000000LL);
            s_scores[s] = (int32_t)sc;
            if (sc > w_max) w_max = sc;
        }
    }
    if (lane == 0) s_wmax[wid] = w_max;
    __syncthreads();

    if (tid == 0) {
        int64_t rmax = INT64_MIN;
        for (int w = 0; w < 4; ++w) {
            if (s_wmax[w] > rmax) rmax = s_wmax[w];
        }
        s_row_max = rmax;
    }
    __syncthreads();
    int64_t row_max = s_row_max;

    uint64_t lsum = 0ULL;
    for (int s = tid; s <= max_k; s += 128) {
        uint32_t e24 = deterministic_exp_neg_q10_smem((int64_t)s_scores[s] - row_max, s_exp);
        s_scores[s] = (int32_t)e24;
        lsum += (uint64_t)e24;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    }
    if (lane == 0) s_wsum[wid] = lsum;
    __syncthreads();

    if (tid == 0) {
        uint64_t tot = 0ULL;
        for (int w = 0; w < 4; ++w) tot += s_wsum[w];
        if (tot < (1ULL << 24)) tot = (1ULL << 24);
        s_sum_exp = tot;
    }
    __syncthreads();
    uint64_t sum_exp = s_sum_exp;

    for (int s = tid; s <= max_k; s += 128) {
        uint64_t e24 = (uint64_t)(uint32_t)s_scores[s];
        s_p15[s] = (uint16_t)((e24 << 15) / sum_exp);
    }
    __syncthreads();

    int d = tid & 63;
    int half = tid >> 6;
    int64_t acc = 0;
    for (int s = half; s <= max_k; s += 2) {
        acc += (int64_t)s_p15[s] * V_bh[(size_t)s * 64 + d];
    }
    if (half == 1) s_acc[d] = acc;
    __syncthreads();
    if (half == 0) {
        out_row[d] = (acc + s_acc[d]) >> 15;
    }
}

// Direct [B, T, H, 64] Zero-Copy Deterministic Causal Attention (ZERO transposes!):
// Supports both int32 (2x less DRAM!) and int64; accumulates exact int64 dots & sums!
template <typename T>
__global__ void int_causal_attention_bthd_kernel(
    const T* __restrict__ Q_q10,
    const T* __restrict__ K_q10,
    const T* __restrict__ V_q12,
    T* __restrict__ out_q12,
    int T_q, int T_kv, int H, int q_offset) {
    constexpr int kMaxT = 1024;
    int bh = blockIdx.x / T_q;
    int tq = blockIdx.x % T_q;
    int b  = bh / H;
    int h  = bh % H;
    int max_k = q_offset + tq;
    if (max_k >= T_kv) max_k = T_kv - 1;

    size_t kv_stride = (size_t)H * 64;
    const T* q_row = Q_q10 + (((size_t)b * T_q + tq) * H + h) * 64;
    const T* K_bh  = K_q10 + ((size_t)b * T_kv * H + h) * 64;
    const T* V_bh  = V_q12 + ((size_t)b * T_kv * H + h) * 64;
    T* out_row     = out_q12 + (((size_t)b * T_q + tq) * H + h) * 64;

    int tid = threadIdx.x; // 0..127 (4 warps)
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ uint32_t s_exp[257];
    __shared__ int64_t  s_q[64];
    __shared__ int32_t  s_scores[kMaxT];
    __shared__ uint16_t s_p15[kMaxT];
    __shared__ int64_t  s_wmax[4];
    __shared__ uint64_t s_wsum[4];
    __shared__ int64_t  s_row_max;
    __shared__ uint64_t s_sum_exp;
    __shared__ int64_t  s_acc[64];

    s_exp[tid] = kLutExp2NegQ24[tid];
    s_exp[tid + 128] = kLutExp2NegQ24[tid + 128];
    if (tid == 0) s_exp[256] = kLutExp2NegQ24[256];
    if (tid < 64) s_q[tid] = (int64_t)q_row[tid];
    __syncthreads();

    int64_t q0 = s_q[lane];
    int64_t q1 = s_q[lane + 32];
    int64_t w_max = INT64_MIN;

    for (int s = wid; s <= max_k; s += 4) {
        const T* k_row = K_bh + (size_t)s * kv_stride;
        int64_t dot = q0 * (int64_t)k_row[lane] + q1 * (int64_t)k_row[lane + 32];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane == 0) {
            int64_t sc = clamp_i64((dot + 4096LL) >> 13, -1000000000LL, 1000000000LL);
            s_scores[s] = (int32_t)sc;
            if (sc > w_max) w_max = sc;
        }
    }
    if (lane == 0) s_wmax[wid] = w_max;
    __syncthreads();

    if (tid == 0) {
        int64_t rmax = INT64_MIN;
        for (int w = 0; w < 4; ++w) {
            if (s_wmax[w] > rmax) rmax = s_wmax[w];
        }
        s_row_max = rmax;
    }
    __syncthreads();
    int64_t row_max = s_row_max;

    uint64_t lsum = 0ULL;
    for (int s = tid; s <= max_k; s += 128) {
        uint32_t e24 = deterministic_exp_neg_q10_smem((int64_t)s_scores[s] - row_max, s_exp);
        s_scores[s] = (int32_t)e24;
        lsum += (uint64_t)e24;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    }
    if (lane == 0) s_wsum[wid] = lsum;
    __syncthreads();

    if (tid == 0) {
        uint64_t tot = 0ULL;
        for (int w = 0; w < 4; ++w) tot += s_wsum[w];
        if (tot < (1ULL << 24)) tot = (1ULL << 24);
        s_sum_exp = tot;
    }
    __syncthreads();
    uint64_t sum_exp = s_sum_exp;

    for (int s = tid; s <= max_k; s += 128) {
        uint64_t e24 = (uint64_t)(uint32_t)s_scores[s];
        s_p15[s] = (uint16_t)((e24 << 15) / sum_exp);
    }
    __syncthreads();

    int d = tid & 63;
    int half = tid >> 6;
    int64_t acc = 0;
    for (int s = half; s <= max_k; s += 2) {
        acc += (int64_t)s_p15[s] * (int64_t)V_bh[(size_t)s * kv_stride + d];
    }
    if (half == 1) s_acc[d] = acc;
    __syncthreads();
    if (half == 0) {
        out_row[d] = (T)((acc + s_acc[d]) >> 15);
    }
}

// ---------------------------------------------------------------------------
// 9. BitPlane-QES v2: Pure-Integer Low-Rank Sub-LSB Perturbation Kernels
//    Exact int64 Y_out = (Y_base << shift_base) + sign * (X0 @ B) @ A^T
// ---------------------------------------------------------------------------

__global__ void qes_generate_lowrank_rademacher_kernel(
    uint64_t seed,
    uint64_t step,
    int8_t* __restrict__ out_i8,
    int rows, int rank) {
    int64_t total = (int64_t)rows * rank;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = (int)(idx / rank);
    int c = (int)(idx % rank);
    uint64_t h = splitmix64(seed ^ (step * 0x517cc1b727220a95ULL) ^ ((uint64_t)r << 16) ^ (uint64_t)c);
    out_i8[idx] = (h & 1ULL) ? (int8_t)1 : (int8_t)(-1);
}

__global__ void qes_lowrank_z_kernel(
    const uint8_t* __restrict__ X0_packed,
    const int8_t* __restrict__ B_i8,
    int64_t* __restrict__ Z_i64,
    int M, int K, int rank) {
    int m = blockIdx.x;
    int r = blockIdx.y;
    if (m >= M || r >= rank) return;

    int K_bytes = K >> 1;
    const uint8_t* x_row = X0_packed + (size_t)m * K_bytes;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    __shared__ int64_t s_sum[8];

    int64_t acc = 0;
    for (int kb = tid; kb < K_bytes; kb += 256) {
        uint8_t b = x_row[kb];
        int8_t v0 = static_cast<int8_t>(b << 4) >> 4;
        int8_t v1 = static_cast<int8_t>(b) >> 4;
        int k0 = kb << 1;
        acc += (int64_t)v0 * (int64_t)B_i8[(size_t)k0 * rank + r];
        acc += (int64_t)v1 * (int64_t)B_i8[(size_t)(k0 + 1) * rank + r];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) s_sum[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        int64_t tot = 0;
        for (int w = 0; w < 8; ++w) tot += s_sum[w];
        Z_i64[(size_t)m * rank + r] = tot;
    }
}

__global__ void qes_lowrank_fuse_kernel(
    const int64_t* __restrict__ Z_i64,
    const int8_t* __restrict__ A_i8,
    const int64_t* __restrict__ Y_base_i64,
    int64_t* __restrict__ Y_out_i64,
    int M, int N, int rank,
    int shift_base, int sign) {
    int64_t total = (int64_t)M * N;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = (int)(idx / N);
    int n = (int)(idx % N);
    const int64_t* z_row = Z_i64 + (size_t)m * rank;
    const int8_t*  a_row = A_i8  + (size_t)n * rank;
    int64_t eps = 0;
    for (int r = 0; r < rank; ++r) {
        eps += z_row[r] * (int64_t)a_row[r];
    }
    int64_t base = Y_base_i64[idx] << shift_base;
    Y_out_i64[idx] = (sign >= 0) ? (base + eps) : (base - eps);
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// Host C-ABI Launchers
// ---------------------------------------------------------------------------

extern "C" int launch_pack_s4_dense(
    const int8_t* src, uint8_t* dst, int R, int C,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int64_t num_bytes = (int64_t)R * (C >> 1);
    pack_s4_dense_kernel<<<(int)((num_bytes + 255) / 256), 256, 0, stream>>>(src, dst, num_bytes);
    return (int)cudaGetLastError();
}

extern "C" int launch_unpack_s4_dense(
    const uint8_t* src, int8_t* dst, int R, int C,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int64_t num_bytes = (int64_t)R * (C >> 1);
    unpack_s4_dense_kernel<<<(int)((num_bytes + 255) / 256), 256, 0, stream>>>(src, dst, num_bytes);
    return (int)cudaGetLastError();
}

extern "C" int launch_slice_radix16_hot_planes(
    const int32_t* X_i32,
    const int32_t* hot_group_idx,
    const uint8_t* is_hot_group,
    uint8_t* X0_packed,
    uint8_t* X1_hot_packed,
    int M, int K, int K_hot,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int64_t base_bytes = (int64_t)M * (K >> 1);
    slice_radix16_base_kernel<<<(int)((base_bytes + 255) / 256), 256, 0, stream>>>(
        X_i32, is_hot_group, X0_packed, M, K);
    if (K_hot > 0) {
        int64_t hot_bytes = (int64_t)M * (K_hot >> 1);
        slice_radix16_hot_kernel<<<(int)((hot_bytes + 255) / 256), 256, 0, stream>>>(
            X_i32, hot_group_idx, X1_hot_packed, M, K, K_hot);
    }
    return (int)cudaGetLastError();
}

extern "C" int launch_gather_s4_groups(
    const uint8_t* W_packed,
    const int32_t* hot_group_idx,
    uint8_t* W_hot_packed,
    int N, int K, int K_hot,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int64_t total_groups = (int64_t)N * (K_hot >> 3);
    gather_s4_groups_kernel<<<(int)((total_groups + 255) / 256), 256, 0, stream>>>(
        W_packed, hot_group_idx, W_hot_packed, N, K, K_hot);
    return (int)cudaGetLastError();
}

extern "C" int launch_pack_s4_sparse_24(
    const int8_t* W_i8,
    uint8_t* W_comp,
    uint32_t* E_meta,
    uint8_t* W_dense_pruned,
    int N, int K,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int64_t total_blocks = (int64_t)N * (K >> 6);
    pack_s4_sparse_24_kernel<<<(int)((total_blocks + 255) / 256), 256, 0, stream>>>(
        W_i8, W_comp, E_meta, W_dense_pruned, N, K);
    return (int)cudaGetLastError();
}

extern "C" int launch_qes_generate_perturbation_s4(
    uint64_t seed,
    uint64_t step,
    int max_mag,
    const uint32_t* E_meta_optional,
    uint8_t* E_dense_packed,
    uint8_t* E_comp_optional,
    int N, int K,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int64_t total_blocks = (int64_t)N * (K >> 6);
    qes_generate_perturbation_s4_kernel<<<(int)((total_blocks + 255) / 256), 256, 0, stream>>>(
        seed, step, max_mag, E_meta_optional, E_dense_packed, E_comp_optional, N, K);
    return (int)cudaGetLastError();
}

extern "C" int launch_int_rmsnorm(
    const int64_t* x_i64,
    const int32_t* gamma_q12,
    int32_t* out_i32,
    int M, int D,
    uint64_t eps_int,
    int out_rshift,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    if (D <= 4096) {
        int_rmsnorm_regcache_kernel<int64_t><<<M, 256, 0, stream>>>(
            x_i64, gamma_q12, out_i32, M, D, eps_int, out_rshift);
    } else {
        int_rmsnorm_general_kernel<int64_t><<<M, 256, 0, stream>>>(
            x_i64, gamma_q12, out_i32, M, D, eps_int, out_rshift);
    }
    return (int)cudaGetLastError();
}

extern "C" int launch_int_rmsnorm_i32(
    const int32_t* x_i32,
    const int32_t* gamma_q12,
    int32_t* out_i32,
    int M, int D,
    uint64_t eps_int,
    int out_rshift,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    if (D <= 4096) {
        int_rmsnorm_regcache_kernel<int32_t><<<M, 256, 0, stream>>>(
            x_i32, gamma_q12, out_i32, M, D, eps_int, out_rshift);
    } else {
        int_rmsnorm_general_kernel<int32_t><<<M, 256, 0, stream>>>(
            x_i32, gamma_q12, out_i32, M, D, eps_int, out_rshift);
    }
    return (int)cudaGetLastError();
}

extern "C" int launch_int_rmsnorm_slice_radix16_i64(
    const int64_t* x_i64,
    const int32_t* gamma_q12,
    const int32_t* hot_group_idx,
    const uint8_t* is_hot_group,
    uint8_t* X0_packed,
    uint8_t* X1_hot_packed,
    int M, int D, int K_hot,
    uint64_t eps_int,
    int out_rshift,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int_rmsnorm_slice_radix16_kernel<int64_t><<<M, 256, 0, stream>>>(
        x_i64, gamma_q12, hot_group_idx, is_hot_group, X0_packed, X1_hot_packed,
        M, D, K_hot, eps_int, out_rshift);
    return (int)cudaGetLastError();
}

extern "C" int launch_int_rmsnorm_slice_radix16_i32(
    const int32_t* x_i32,
    const int32_t* gamma_q12,
    const int32_t* hot_group_idx,
    const uint8_t* is_hot_group,
    uint8_t* X0_packed,
    uint8_t* X1_hot_packed,
    int M, int D, int K_hot,
    uint64_t eps_int,
    int out_rshift,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int_rmsnorm_slice_radix16_kernel<int32_t><<<M, 256, 0, stream>>>(
        x_i32, gamma_q12, hot_group_idx, is_hot_group, X0_packed, X1_hot_packed,
        M, D, K_hot, eps_int, out_rshift);
    return (int)cudaGetLastError();
}

extern "C" int launch_int_silu(
    const int32_t* x_q10, int32_t* out_q10, int64_t numel,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int64_t num_vec4 = (numel + 3) >> 2;
    int_silu_vec4_kernel<<<(int)((num_vec4 + 255) / 256), 256, 0, stream>>>(x_q10, out_q10, numel);
    return (int)cudaGetLastError();
}

extern "C" int launch_int_swiglu(
    const int64_t* gate_i64,
    const int64_t* up_i64,
    int32_t* out_i32,
    int64_t numel,
    int in_rshift,
    int out_rshift,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int64_t num_vec2 = (numel + 1) >> 1;
    int_swiglu_smem_kernel<<<(int)((num_vec2 + 255) / 256), 256, 0, stream>>>(
        gate_i64, up_i64, out_i32, numel, in_rshift, out_rshift);
    return (int)cudaGetLastError();
}

extern "C" int launch_int_swiglu_i32(
    const int32_t* gate_i32,
    const int32_t* up_i32,
    int32_t* out_i32,
    int64_t numel,
    int in_rshift,
    int out_rshift,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int64_t num_vec4 = (numel + 3) >> 2;
    int_swiglu_i32_smem_kernel<<<(int)((num_vec4 + 255) / 256), 256, 0, stream>>>(
        gate_i32, up_i32, out_i32, numel, in_rshift, out_rshift);
    return (int)cudaGetLastError();
}

extern "C" int launch_int_logsoftmax(
    const int64_t* logits_i64,
    int32_t* logprobs_q16,
    int M, int V,
    int in_rshift,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    if (V <= 4096) {
        int_logsoftmax_regcache_kernel<<<M, 256, 0, stream>>>(
            logits_i64, logprobs_q16, M, V, in_rshift);
    } else {
        int_logsoftmax_general_kernel<<<M, 256, 0, stream>>>(
            logits_i64, logprobs_q16, M, V, in_rshift);
    }
    return (int)cudaGetLastError();
}

extern "C" int launch_int_causal_attention(
    const int64_t* Q_q10,
    const int64_t* K_q10,
    const int64_t* V_q12,
    int64_t* out_q12,
    int B, int H, int T_q, int T_kv,
    int q_offset,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int num_blocks = B * H * T_q;
    int_causal_attention_q10_q12_kernel<<<num_blocks, 128, 0, stream>>>(
        Q_q10, K_q10, V_q12, out_q12, T_q, T_kv, q_offset);
    return (int)cudaGetLastError();
}

extern "C" int launch_int_causal_attention_bthd_i32(
    const int32_t* Q_q10,
    const int32_t* K_q10,
    const int32_t* V_q12,
    int32_t* out_q12,
    int B, int T_q, int T_kv, int H,
    int q_offset,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int num_blocks = B * H * T_q;
    int_causal_attention_bthd_kernel<int32_t><<<num_blocks, 128, 0, stream>>>(
        Q_q10, K_q10, V_q12, out_q12, T_q, T_kv, H, q_offset);
    return (int)cudaGetLastError();
}

extern "C" int launch_int_causal_attention_bthd_i64(
    const int64_t* Q_q10,
    const int64_t* K_q10,
    const int64_t* V_q12,
    int64_t* out_q12,
    int B, int T_q, int T_kv, int H,
    int q_offset,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int num_blocks = B * H * T_q;
    int_causal_attention_bthd_kernel<int64_t><<<num_blocks, 128, 0, stream>>>(
        Q_q10, K_q10, V_q12, out_q12, T_q, T_kv, H, q_offset);
    return (int)cudaGetLastError();
}

extern "C" int launch_qes_generate_lowrank_rademacher(
    uint64_t seed,
    uint64_t step,
    int8_t* out_i8,
    int rows, int rank,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int64_t total = (int64_t)rows * rank;
    qes_generate_lowrank_rademacher_kernel<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        seed, step, out_i8, rows, rank);
    return (int)cudaGetLastError();
}

extern "C" int launch_qes_lowrank_apply_i64(
    const uint8_t* X0_packed,
    const int8_t* B_i8,
    const int8_t* A_i8,
    const int64_t* Y_base_i64,
    int64_t* Z_scratch_i64,
    int64_t* Y_out_i64,
    int M, int N, int K, int rank,
    int shift_base,
    int sign,
    int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    dim3 grid_z(M, rank);
    qes_lowrank_z_kernel<<<grid_z, 256, 0, stream>>>(X0_packed, B_i8, Z_scratch_i64, M, K, rank);
    int64_t total = (int64_t)M * N;
    qes_lowrank_fuse_kernel<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        Z_scratch_i64, A_i8, Y_base_i64, Y_out_i64, M, N, rank, shift_base, sign);
    return (int)cudaGetLastError();
}
