#pragma once
#include <stdint.h>
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Native s4.s4 -> .s32 -> .s64 (or exact .s32) Tensor Core MMA GEMM launchers
// Compute Y[M, N] = X0[M, K] @ W0[N, K]^T + 16 * X1_hot[M, K_hot] @ W0_hot[N, K_hot]^T
// When Y_out_i32 != nullptr (and Y_out_i64 == nullptr, split_k == 1), writes exact
// int32 (matching torch._int_mm output width; exact with >4000x headroom for K <= 16M).
// Otherwise writes exact int64 (.s64 superaccumulation via cvt.s64.s32).
// ---------------------------------------------------------------------------

int launch_s4_gemm_dense_sm86(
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
    cudaStream_t stream);

int launch_s4_gemm_sparse_sm86(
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
    cudaStream_t stream);

int launch_s4_gemm_dense_sm75(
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
    cudaStream_t stream);

int launch_add_shifted_i64(
    const int64_t* base,
    const int64_t* delta,
    int64_t* out,
    int64_t numel,
    int shift_left,
    int sign,
    int device_id,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// Packing, Radix-16 Bit-Plane Slicing, 2:4 Sparse Compression, BitPlane-QES
// ---------------------------------------------------------------------------

int launch_pack_s4_dense(
    const int8_t* src,
    uint8_t* dst,
    int R, int C,
    int device_id,
    cudaStream_t stream);

int launch_unpack_s4_dense(
    const uint8_t* src,
    int8_t* dst,
    int R, int C,
    int device_id,
    cudaStream_t stream);

int launch_slice_radix16_hot_planes(
    const int32_t* X_i32,
    const int32_t* hot_group_idx,
    const uint8_t* is_hot_group,
    uint8_t* X0_packed,
    uint8_t* X1_hot_packed,
    int M, int K, int K_hot,
    int device_id,
    cudaStream_t stream);

int launch_gather_s4_groups(
    const uint8_t* W_packed,
    const int32_t* hot_group_idx,
    uint8_t* W_hot_packed,
    int N, int K, int K_hot,
    int device_id,
    cudaStream_t stream);

int launch_pack_s4_sparse_24(
    const int8_t* W_i8,
    uint8_t* W_comp,
    uint32_t* E_meta,
    uint8_t* W_dense_pruned,
    int N, int K,
    int device_id,
    cudaStream_t stream);

int launch_qes_generate_perturbation_s4(
    uint64_t seed,
    uint64_t step,
    int max_mag,
    const uint32_t* E_meta_optional,
    uint8_t* E_dense_packed,
    uint8_t* E_comp_optional,
    int N, int K,
    int device_id,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// 100% Deterministic Integer / Fixed-Point Nonlinearities (ZERO Float SFUs!)
// ---------------------------------------------------------------------------

int launch_int_rmsnorm(
    const int64_t* x_i64,
    const int32_t* gamma_q12,
    int32_t* out_i32,
    int M, int D,
    uint64_t eps_int,
    int out_rshift,
    int device_id,
    cudaStream_t stream);

int launch_int_rmsnorm_i32(
    const int32_t* x_i32,
    const int32_t* gamma_q12,
    int32_t* out_i32,
    int M, int D,
    uint64_t eps_int,
    int out_rshift,
    int device_id,
    cudaStream_t stream);

int launch_int_rmsnorm_slice_radix16_i64(
    const int64_t* x_i64,
    const int32_t* gamma_q12,
    const int32_t* hot_group_idx,
    const uint8_t* is_hot_group,
    uint8_t* X0_packed,
    uint8_t* X1_hot_packed,
    int M, int D, int K_hot,
    uint64_t eps_int,
    int out_rshift,
    int device_id,
    cudaStream_t stream);

int launch_int_rmsnorm_slice_radix16_i32(
    const int32_t* x_i32,
    const int32_t* gamma_q12,
    const int32_t* hot_group_idx,
    const uint8_t* is_hot_group,
    uint8_t* X0_packed,
    uint8_t* X1_hot_packed,
    int M, int D, int K_hot,
    uint64_t eps_int,
    int out_rshift,
    int device_id,
    cudaStream_t stream);

int launch_int_silu(
    const int32_t* x_q10,
    int32_t* out_q10,
    int64_t numel,
    int device_id,
    cudaStream_t stream);

int launch_int_swiglu(
    const int64_t* gate_i64,
    const int64_t* up_i64,
    int32_t* out_i32,
    int64_t numel,
    int in_rshift,
    int out_rshift,
    int device_id,
    cudaStream_t stream);

int launch_int_swiglu_i32(
    const int32_t* gate_i32,
    const int32_t* up_i32,
    int32_t* out_i32,
    int64_t numel,
    int in_rshift,
    int out_rshift,
    int device_id,
    cudaStream_t stream);

int launch_int_logsoftmax(
    const int64_t* logits_i64,
    int32_t* logprobs_q16,
    int M, int V,
    int in_rshift,
    int device_id,
    cudaStream_t stream);

int launch_int_causal_attention(
    const int64_t* Q_q10,
    const int64_t* K_q10,
    const int64_t* V_q12,
    int64_t* out_q12,
    int B, int H, int T_q, int T_kv,
    int q_offset,
    int device_id,
    cudaStream_t stream);

int launch_int_causal_attention_bthd_i32(
    const int32_t* Q_q10,
    const int32_t* K_q10,
    const int32_t* V_q12,
    int32_t* out_q12,
    int B, int T_q, int T_kv, int H,
    int q_offset,
    int device_id,
    cudaStream_t stream);

int launch_int_causal_attention_bthd_i64(
    const int64_t* Q_q10,
    const int64_t* K_q10,
    const int64_t* V_q12,
    int64_t* out_q12,
    int B, int T_q, int T_kv, int H,
    int q_offset,
    int device_id,
    cudaStream_t stream);

int launch_qes_generate_lowrank_rademacher(
    uint64_t seed,
    uint64_t step,
    int8_t* out_i8,
    int rows, int rank,
    int device_id,
    cudaStream_t stream);

int launch_qes_lowrank_apply_i64(
    const uint8_t* X0_packed,
    const int8_t* B_i8,
    const int8_t* A_i8,
    const int64_t* Y_base_i64,
    int64_t* Z_scratch_i64,
    int64_t* Y_out_i64,
    int M, int N, int K, int rank,
    int shift_base,
    int sign,
    int device_id,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif
