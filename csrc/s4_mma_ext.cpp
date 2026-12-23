#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "s4_mma_kernels.h"

namespace {

inline void check_cuda_err(int err, const char* name) {
    TORCH_CHECK(err == 0, name, " failed with CUDA error code ", err,
                " (", cudaGetErrorString(static_cast<cudaError_t>(err)), ")");
}

inline void check_cuda_2d(const torch::Tensor& t, torch::ScalarType dtype, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.dim() == 2, name, " must be 2D");
    TORCH_CHECK(t.scalar_type() == dtype, name, " has unexpected dtype");
}

} // namespace

torch::Tensor s4_gemm_dense_sm86(
    torch::Tensor X_packed,
    torch::Tensor W_packed,
    int64_t split_k,
    c10::optional<torch::Tensor> X1_hot_opt,
    c10::optional<torch::Tensor> W_hot_opt,
    bool out_int32,
    int64_t mul_q16,
    int64_t out_rshift,
    c10::optional<torch::Tensor> residual_opt) {
    check_cuda_2d(X_packed, torch::kUInt8, "X_packed");
    check_cuda_2d(W_packed, torch::kUInt8, "W_packed");
    TORCH_CHECK(X_packed.device() == W_packed.device(), "Device mismatch");

    int M = (int)X_packed.size(0);
    int K_bytes = (int)X_packed.size(1);
    int N = (int)W_packed.size(0);
    TORCH_CHECK((int)W_packed.size(1) == K_bytes, "K dimension mismatch");
    int K = K_bytes * 2;
    TORCH_CHECK(K % 32 == 0, "K must be a multiple of 32 for dense s4 MMA");

    const uint8_t* x1_ptr = nullptr;
    const uint8_t* wh_ptr = nullptr;
    int K_hot = 0;
    if (X1_hot_opt.has_value() && W_hot_opt.has_value()) {
        const auto& X1 = X1_hot_opt.value();
        const auto& Wh = W_hot_opt.value();
        check_cuda_2d(X1, torch::kUInt8, "X1_hot_packed");
        check_cuda_2d(Wh, torch::kUInt8, "W_hot_packed");
        TORCH_CHECK((int)X1.size(0) == M && (int)Wh.size(0) == N && X1.size(1) == Wh.size(1),
                    "Hot-plane shape mismatch");
        K_hot = (int)X1.size(1) * 2;
        if (K_hot > 0) {
            TORCH_CHECK(K_hot % 32 == 0, "K_hot must be multiple of 32");
            x1_ptr = X1.data_ptr<uint8_t>();
            wh_ptr = Wh.data_ptr<uint8_t>();
        }
    }

    const int64_t* res_ptr = nullptr;
    if (residual_opt.has_value()) {
        const auto& R = residual_opt.value();
        TORCH_CHECK(R.is_cuda() && R.is_contiguous() && R.scalar_type() == torch::kInt64 && R.numel() == (int64_t)M * N,
                    "residual must be contiguous int64 CUDA tensor of size M*N");
        res_ptr = R.data_ptr<int64_t>();
    }

    c10::cuda::CUDAGuard guard(X_packed.device());
    int dev = X_packed.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(X_packed.device());
    int total_k_tiles = (K + 127) / 128;
    int eff_split_k = std::max<int>(1, std::min<int>((int)split_k, total_k_tiles));

    torch::Tensor partials;
    int64_t* partials_ptr = nullptr;
    if (eff_split_k > 1) {
        partials = torch::empty({eff_split_k, M, N}, i64_opts);
        partials_ptr = partials.data_ptr<int64_t>();
    }

    if (out_int32) {
        torch::Tensor Y = torch::empty({M, N},
            torch::TensorOptions().dtype(torch::kInt32).device(X_packed.device()));
        int err = launch_s4_gemm_dense_sm86(
            X_packed.data_ptr<uint8_t>(), W_packed.data_ptr<uint8_t>(),
            x1_ptr, wh_ptr, nullptr, Y.data_ptr<int32_t>(), partials_ptr,
            M, N, K, K_hot, eff_split_k, mul_q16, (int)out_rshift, res_ptr, dev, stream);
        check_cuda_err(err, "launch_s4_gemm_dense_sm86");
        return Y;
    }

    torch::Tensor Y = torch::empty({M, N}, i64_opts);
    int err = launch_s4_gemm_dense_sm86(
        X_packed.data_ptr<uint8_t>(),
        W_packed.data_ptr<uint8_t>(),
        x1_ptr, wh_ptr,
        Y.data_ptr<int64_t>(),
        nullptr,
        partials_ptr,
        M, N, K, K_hot, eff_split_k, mul_q16, (int)out_rshift, res_ptr, dev, stream);
    check_cuda_err(err, "launch_s4_gemm_dense_sm86");
    return Y;
}

torch::Tensor s4_gemm_sparse_sm86(
    torch::Tensor X_packed,
    torch::Tensor W_comp,
    torch::Tensor E_meta,
    int64_t split_k,
    c10::optional<torch::Tensor> X1_hot_opt,
    c10::optional<torch::Tensor> W_hot_comp_opt,
    c10::optional<torch::Tensor> E_hot_meta_opt,
    bool out_int32,
    int64_t mul_q16,
    int64_t out_rshift,
    c10::optional<torch::Tensor> residual_opt) {
    check_cuda_2d(X_packed, torch::kUInt8, "X_packed");
    check_cuda_2d(W_comp, torch::kUInt8, "W_comp");
    TORCH_CHECK(E_meta.is_cuda() && E_meta.is_contiguous(), "E_meta must be contiguous CUDA tensor");
    TORCH_CHECK(E_meta.scalar_type() == torch::kInt32, "E_meta must be int32 container");
    TORCH_CHECK(X_packed.device() == W_comp.device() && X_packed.device() == E_meta.device(),
                "Device mismatch");

    int M = (int)X_packed.size(0);
    int K = (int)X_packed.size(1) * 2;
    int N = (int)W_comp.size(0);
    TORCH_CHECK(K % 128 == 0, "K must be a multiple of 128 for sm_86 2:4 sparse s4 MMA");
    TORCH_CHECK(N % 16 == 0, "N must be a multiple of 16 for sm_86 2:4 sparse s4 MMA");
    TORCH_CHECK((int)W_comp.size(1) == K / 4, "W_comp must have shape [N, K/4]");
    TORCH_CHECK(E_meta.numel() == (int64_t)(N / 16) * (K / 128) * 32,
                "E_meta must have shape [N/16, K/128, 32]");

    const uint8_t* x1_ptr = nullptr;
    const uint8_t* wh_ptr = nullptr;
    const uint32_t* eh_ptr = nullptr;
    int K_hot = 0;
    if (X1_hot_opt.has_value() && W_hot_comp_opt.has_value() && E_hot_meta_opt.has_value()) {
        const auto& X1 = X1_hot_opt.value();
        const auto& Wh = W_hot_comp_opt.value();
        const auto& Eh = E_hot_meta_opt.value();
        check_cuda_2d(X1, torch::kUInt8, "X1_hot_packed");
        check_cuda_2d(Wh, torch::kUInt8, "W_hot_comp");
        TORCH_CHECK(Eh.is_cuda() && Eh.is_contiguous() && Eh.scalar_type() == torch::kInt32,
                    "E_hot_meta must be contiguous int32 CUDA");
        K_hot = (int)X1.size(1) * 2;
        if (K_hot > 0) {
            TORCH_CHECK((int)X1.size(0) == M && (int)Wh.size(0) == N &&
                        K_hot % 128 == 0 && (int)Wh.size(1) == K_hot / 4,
                        "Hot sparse shape mismatch");
            x1_ptr = X1.data_ptr<uint8_t>();
            wh_ptr = Wh.data_ptr<uint8_t>();
            eh_ptr = reinterpret_cast<const uint32_t*>(Eh.data_ptr<int32_t>());
        }
    }

    const int64_t* res_ptr = nullptr;
    if (residual_opt.has_value()) {
        const auto& R = residual_opt.value();
        TORCH_CHECK(R.is_cuda() && R.is_contiguous() && R.scalar_type() == torch::kInt64 && R.numel() == (int64_t)M * N,
                    "residual must be contiguous int64 CUDA tensor of size M*N");
        res_ptr = R.data_ptr<int64_t>();
    }

    c10::cuda::CUDAGuard guard(X_packed.device());
    int dev = X_packed.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(X_packed.device());
    int total_k_tiles = K / 128;
    int eff_split_k = std::max<int>(1, std::min<int>((int)split_k, total_k_tiles));

    torch::Tensor partials;
    int64_t* partials_ptr = nullptr;
    if (eff_split_k > 1) {
        partials = torch::empty({eff_split_k, M, N}, i64_opts);
        partials_ptr = partials.data_ptr<int64_t>();
    }

    if (out_int32) {
        torch::Tensor Y = torch::empty({M, N},
            torch::TensorOptions().dtype(torch::kInt32).device(X_packed.device()));
        int err = launch_s4_gemm_sparse_sm86(
            X_packed.data_ptr<uint8_t>(), W_comp.data_ptr<uint8_t>(),
            reinterpret_cast<const uint32_t*>(E_meta.data_ptr<int32_t>()),
            x1_ptr, wh_ptr, eh_ptr, nullptr, Y.data_ptr<int32_t>(), partials_ptr,
            M, N, K, K_hot, eff_split_k, mul_q16, (int)out_rshift, res_ptr, dev, stream);
        check_cuda_err(err, "launch_s4_gemm_sparse_sm86");
        return Y;
    }

    torch::Tensor Y = torch::empty({M, N}, i64_opts);
    int err = launch_s4_gemm_sparse_sm86(
        X_packed.data_ptr<uint8_t>(),
        W_comp.data_ptr<uint8_t>(),
        reinterpret_cast<const uint32_t*>(E_meta.data_ptr<int32_t>()),
        x1_ptr, wh_ptr, eh_ptr,
        Y.data_ptr<int64_t>(),
        nullptr,
        partials_ptr,
        M, N, K, K_hot, eff_split_k, mul_q16, (int)out_rshift, res_ptr, dev, stream);
    check_cuda_err(err, "launch_s4_gemm_sparse_sm86");
    return Y;
}

torch::Tensor s4_gemm_dense_sm75(
    torch::Tensor X_packed,
    torch::Tensor W_packed,
    int64_t split_k,
    c10::optional<torch::Tensor> X1_hot_opt,
    c10::optional<torch::Tensor> W_hot_opt,
    bool out_int32,
    int64_t mul_q16,
    int64_t out_rshift,
    c10::optional<torch::Tensor> residual_opt) {
    check_cuda_2d(X_packed, torch::kUInt8, "X_packed");
    check_cuda_2d(W_packed, torch::kUInt8, "W_packed");
    TORCH_CHECK(X_packed.device() == W_packed.device(), "Device mismatch");

    int M = (int)X_packed.size(0);
    int K_bytes = (int)X_packed.size(1);
    int N = (int)W_packed.size(0);
    TORCH_CHECK((int)W_packed.size(1) == K_bytes, "K dimension mismatch");
    int K = K_bytes * 2;
    TORCH_CHECK(K % 32 == 0, "K must be a multiple of 32 for sm_75 dense s4 MMA");

    const uint8_t* x1_ptr = nullptr;
    const uint8_t* wh_ptr = nullptr;
    int K_hot = 0;
    if (X1_hot_opt.has_value() && W_hot_opt.has_value()) {
        const auto& X1 = X1_hot_opt.value();
        const auto& Wh = W_hot_opt.value();
        check_cuda_2d(X1, torch::kUInt8, "X1_hot_packed");
        check_cuda_2d(Wh, torch::kUInt8, "W_hot_packed");
        TORCH_CHECK((int)X1.size(0) == M && (int)Wh.size(0) == N && X1.size(1) == Wh.size(1),
                    "Hot-plane shape mismatch");
        K_hot = (int)X1.size(1) * 2;
        if (K_hot > 0) {
            TORCH_CHECK(K_hot % 32 == 0, "K_hot must be multiple of 32");
            x1_ptr = X1.data_ptr<uint8_t>();
            wh_ptr = Wh.data_ptr<uint8_t>();
        }
    }

    const int64_t* res_ptr = nullptr;
    if (residual_opt.has_value()) {
        const auto& R = residual_opt.value();
        TORCH_CHECK(R.is_cuda() && R.is_contiguous() && R.scalar_type() == torch::kInt64 && R.numel() == (int64_t)M * N,
                    "residual must be contiguous int64 CUDA tensor of size M*N");
        res_ptr = R.data_ptr<int64_t>();
    }

    c10::cuda::CUDAGuard guard(X_packed.device());
    int dev = X_packed.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(X_packed.device());
    int total_k_tiles = (K + 127) / 128;
    int eff_split_k = std::max<int>(1, std::min<int>((int)split_k, total_k_tiles));

    torch::Tensor partials;
    int64_t* partials_ptr = nullptr;
    if (eff_split_k > 1) {
        partials = torch::empty({eff_split_k, M, N}, i64_opts);
        partials_ptr = partials.data_ptr<int64_t>();
    }

    if (out_int32) {
        torch::Tensor Y = torch::empty({M, N},
            torch::TensorOptions().dtype(torch::kInt32).device(X_packed.device()));
        int err = launch_s4_gemm_dense_sm75(
            X_packed.data_ptr<uint8_t>(), W_packed.data_ptr<uint8_t>(),
            x1_ptr, wh_ptr, nullptr, Y.data_ptr<int32_t>(), partials_ptr,
            M, N, K, K_hot, eff_split_k, mul_q16, (int)out_rshift, res_ptr, dev, stream);
        check_cuda_err(err, "launch_s4_gemm_dense_sm75");
        return Y;
    }

    torch::Tensor Y = torch::empty({M, N}, i64_opts);
    int err = launch_s4_gemm_dense_sm75(
        X_packed.data_ptr<uint8_t>(),
        W_packed.data_ptr<uint8_t>(),
        x1_ptr, wh_ptr,
        Y.data_ptr<int64_t>(),
        nullptr,
        partials_ptr,
        M, N, K, K_hot, eff_split_k, mul_q16, (int)out_rshift, res_ptr, dev, stream);
    check_cuda_err(err, "launch_s4_gemm_dense_sm75");
    return Y;
}

torch::Tensor add_shifted_i64(
    torch::Tensor base,
    torch::Tensor delta,
    int64_t shift_left,
    int64_t sign) {
    TORCH_CHECK(base.is_cuda() && base.is_contiguous() && base.scalar_type() == torch::kInt64,
                "base must be contiguous int64 CUDA tensor");
    TORCH_CHECK(delta.is_cuda() && delta.is_contiguous() && delta.scalar_type() == torch::kInt64,
                "delta must be contiguous int64 CUDA tensor");
    TORCH_CHECK(base.sizes() == delta.sizes(), "Shape mismatch");

    c10::cuda::CUDAGuard guard(base.device());
    int dev = base.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    torch::Tensor out = torch::empty_like(base);
    int err = launch_add_shifted_i64(
        base.data_ptr<int64_t>(),
        delta.data_ptr<int64_t>(),
        out.data_ptr<int64_t>(),
        base.numel(), (int)shift_left, (int)sign, dev, stream);
    check_cuda_err(err, "launch_add_shifted_i64");
    return out;
}

torch::Tensor pack_s4_dense(torch::Tensor src_i8) {
    check_cuda_2d(src_i8, torch::kInt8, "src_i8");
    int R = (int)src_i8.size(0);
    int C = (int)src_i8.size(1);
    TORCH_CHECK(C % 2 == 0, "Column dim must be even");

    c10::cuda::CUDAGuard guard(src_i8.device());
    int dev = src_i8.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    torch::Tensor dst = torch::empty({R, C / 2},
        torch::TensorOptions().dtype(torch::kUInt8).device(src_i8.device()));
    int err = launch_pack_s4_dense(
        src_i8.data_ptr<int8_t>(), dst.data_ptr<uint8_t>(), R, C, dev, stream);
    check_cuda_err(err, "launch_pack_s4_dense");
    return dst;
}

torch::Tensor unpack_s4_dense(torch::Tensor src_u8) {
    check_cuda_2d(src_u8, torch::kUInt8, "src_u8");
    int R = (int)src_u8.size(0);
    int C = (int)src_u8.size(1) * 2;

    c10::cuda::CUDAGuard guard(src_u8.device());
    int dev = src_u8.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    torch::Tensor dst = torch::empty({R, C},
        torch::TensorOptions().dtype(torch::kInt8).device(src_u8.device()));
    int err = launch_unpack_s4_dense(
        src_u8.data_ptr<uint8_t>(), dst.data_ptr<int8_t>(), R, C, dev, stream);
    check_cuda_err(err, "launch_unpack_s4_dense");
    return dst;
}

std::tuple<torch::Tensor, torch::Tensor> slice_radix16_hot_planes(
    torch::Tensor X_i32,
    torch::Tensor hot_group_idx,
    torch::Tensor is_hot_group) {
    check_cuda_2d(X_i32, torch::kInt32, "X_i32");
    TORCH_CHECK(hot_group_idx.is_cuda() && hot_group_idx.is_contiguous() &&
                hot_group_idx.scalar_type() == torch::kInt32, "hot_group_idx must be int32 CUDA");
    TORCH_CHECK(is_hot_group.is_cuda() && is_hot_group.is_contiguous() &&
                is_hot_group.scalar_type() == torch::kUInt8, "is_hot_group must be uint8 CUDA");

    int M = (int)X_i32.size(0);
    int K = (int)X_i32.size(1);
    int K_hot = (int)hot_group_idx.numel() * 8;
    TORCH_CHECK(K % 8 == 0 && (int)is_hot_group.numel() == K / 8,
                "is_hot_group must have K/8 entries");

    c10::cuda::CUDAGuard guard(X_i32.device());
    int dev = X_i32.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(X_i32.device());
    torch::Tensor X0 = torch::empty({M, K / 2}, u8_opts);
    torch::Tensor X1_hot = torch::empty({M, K_hot / 2}, u8_opts);

    int err = launch_slice_radix16_hot_planes(
        X_i32.data_ptr<int32_t>(),
        hot_group_idx.data_ptr<int32_t>(),
        is_hot_group.data_ptr<uint8_t>(),
        X0.data_ptr<uint8_t>(),
        X1_hot.data_ptr<uint8_t>(),
        M, K, K_hot, dev, stream);
    check_cuda_err(err, "launch_slice_radix16_hot_planes");
    return std::make_tuple(X0, X1_hot);
}

torch::Tensor gather_s4_groups(
    torch::Tensor W_packed,
    torch::Tensor hot_group_idx) {
    check_cuda_2d(W_packed, torch::kUInt8, "W_packed");
    TORCH_CHECK(hot_group_idx.is_cuda() && hot_group_idx.is_contiguous() &&
                hot_group_idx.scalar_type() == torch::kInt32, "hot_group_idx must be int32 CUDA");

    int N = (int)W_packed.size(0);
    int K = (int)W_packed.size(1) * 2;
    int K_hot = (int)hot_group_idx.numel() * 8;
    TORCH_CHECK(K % 8 == 0, "K must be multiple of 8");

    c10::cuda::CUDAGuard guard(W_packed.device());
    int dev = W_packed.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    torch::Tensor W_hot = torch::empty({N, K_hot / 2},
        torch::TensorOptions().dtype(torch::kUInt8).device(W_packed.device()));
    int err = launch_gather_s4_groups(
        W_packed.data_ptr<uint8_t>(),
        hot_group_idx.data_ptr<int32_t>(),
        W_hot.data_ptr<uint8_t>(),
        N, K, K_hot, dev, stream);
    check_cuda_err(err, "launch_gather_s4_groups");
    return W_hot;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> pack_s4_sparse_24(
    torch::Tensor W_i8) {
    check_cuda_2d(W_i8, torch::kInt8, "W_i8");
    int N = (int)W_i8.size(0);
    int K = (int)W_i8.size(1);
    TORCH_CHECK(N % 16 == 0, "N must be a multiple of 16");
    TORCH_CHECK(K % 128 == 0, "K must be a multiple of 128");

    c10::cuda::CUDAGuard guard(W_i8.device());
    int dev = W_i8.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(W_i8.device());
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(W_i8.device());

    torch::Tensor W_comp = torch::empty({N, K / 4}, u8_opts);
    torch::Tensor E_meta = torch::empty({N / 16, K / 128, 32}, i32_opts);
    torch::Tensor W_dense_pruned = torch::empty({N, K / 2}, u8_opts);

    int err = launch_pack_s4_sparse_24(
        W_i8.data_ptr<int8_t>(),
        W_comp.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t*>(E_meta.data_ptr<int32_t>()),
        W_dense_pruned.data_ptr<uint8_t>(),
        N, K, dev, stream);
    check_cuda_err(err, "launch_pack_s4_sparse_24");
    return std::make_tuple(W_comp, E_meta, W_dense_pruned);
}

std::tuple<torch::Tensor, torch::Tensor> qes_generate_perturbation_s4(
    int64_t N, int64_t K,
    uint64_t seed, uint64_t step,
    int64_t max_mag,
    int64_t device_idx,
    c10::optional<torch::Tensor> E_meta_opt) {
    TORCH_CHECK(K % 128 == 0 && N % 16 == 0, "N % 16 == 0 and K % 128 == 0 required");
    TORCH_CHECK(max_mag >= 1 && max_mag <= 7, "max_mag must be in [1, 7]");

    torch::Device device(torch::kCUDA, (int)device_idx);
    c10::cuda::CUDAGuard guard(device);
    int dev = (int)device_idx;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(device);
    torch::Tensor E_dense = torch::empty({N, K / 2}, u8_opts);
    torch::Tensor E_comp;
    const uint32_t* meta_ptr = nullptr;
    uint8_t* comp_ptr = nullptr;

    if (E_meta_opt.has_value()) {
        torch::Tensor E_meta = E_meta_opt.value();
        TORCH_CHECK(E_meta.is_cuda() && E_meta.is_contiguous() && E_meta.scalar_type() == torch::kInt32,
                    "E_meta must be contiguous int32 CUDA tensor");
        meta_ptr = reinterpret_cast<const uint32_t*>(E_meta.data_ptr<int32_t>());
        E_comp = torch::empty({N, K / 4}, u8_opts);
        comp_ptr = E_comp.data_ptr<uint8_t>();
    } else {
        E_comp = torch::empty({0}, u8_opts);
    }

    int err = launch_qes_generate_perturbation_s4(
        seed, step, (int)max_mag, meta_ptr,
        E_dense.data_ptr<uint8_t>(), comp_ptr,
        (int)N, (int)K, dev, stream);
    check_cuda_err(err, "launch_qes_generate_perturbation_s4");
    return std::make_tuple(E_dense, E_comp);
}

torch::Tensor int_rmsnorm(
    torch::Tensor x_in,
    torch::Tensor gamma_q12,
    int64_t eps_int,
    int64_t out_rshift) {
    TORCH_CHECK(x_in.is_cuda() && x_in.is_contiguous() && x_in.dim() == 2 &&
                (x_in.scalar_type() == torch::kInt64 || x_in.scalar_type() == torch::kInt32),
                "x_in must be 2D contiguous int64 or int32 CUDA tensor");
    TORCH_CHECK(gamma_q12.is_cuda() && gamma_q12.is_contiguous() &&
                gamma_q12.scalar_type() == torch::kInt32 && gamma_q12.dim() == 1,
                "gamma_q12 must be 1D contiguous int32 CUDA tensor");
    int M = (int)x_in.size(0);
    int D = (int)x_in.size(1);
    TORCH_CHECK((int)gamma_q12.size(0) == D, "gamma_q12 size mismatch");

    c10::cuda::CUDAGuard guard(x_in.device());
    int dev = x_in.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    torch::Tensor out = torch::empty({M, D},
        torch::TensorOptions().dtype(torch::kInt32).device(x_in.device()));
    int err = (x_in.scalar_type() == torch::kInt64)
        ? launch_int_rmsnorm(
            x_in.data_ptr<int64_t>(), gamma_q12.data_ptr<int32_t>(),
            out.data_ptr<int32_t>(), M, D, (uint64_t)std::max<int64_t>(1, eps_int), (int)out_rshift, dev, stream)
        : launch_int_rmsnorm_i32(
            x_in.data_ptr<int32_t>(), gamma_q12.data_ptr<int32_t>(),
            out.data_ptr<int32_t>(), M, D, (uint64_t)std::max<int64_t>(1, eps_int), (int)out_rshift, dev, stream);
    check_cuda_err(err, "launch_int_rmsnorm");
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> int_rmsnorm_slice_radix16(
    torch::Tensor x_in,
    torch::Tensor gamma_q12,
    torch::Tensor hot_group_idx,
    torch::Tensor is_hot_group,
    int64_t eps_int,
    int64_t out_rshift) {
    TORCH_CHECK(x_in.is_cuda() && x_in.is_contiguous() && x_in.dim() == 2 &&
                (x_in.scalar_type() == torch::kInt64 || x_in.scalar_type() == torch::kInt32),
                "x_in must be 2D contiguous int64 or int32 CUDA tensor");
    TORCH_CHECK(gamma_q12.is_cuda() && gamma_q12.is_contiguous() &&
                gamma_q12.scalar_type() == torch::kInt32 && gamma_q12.dim() == 1,
                "gamma_q12 must be 1D contiguous int32 CUDA tensor");
    TORCH_CHECK(hot_group_idx.is_cuda() && hot_group_idx.is_contiguous() &&
                hot_group_idx.scalar_type() == torch::kInt32, "hot_group_idx must be int32 CUDA");
    TORCH_CHECK(is_hot_group.is_cuda() && is_hot_group.is_contiguous() &&
                is_hot_group.scalar_type() == torch::kUInt8, "is_hot_group must be uint8 CUDA");
    int M = (int)x_in.size(0);
    int D = (int)x_in.size(1);
    int K_hot = (int)hot_group_idx.numel() * 8;
    TORCH_CHECK((int)gamma_q12.size(0) == D && D % 8 == 0 && (int)is_hot_group.numel() == D / 8,
                "int_rmsnorm_slice_radix16 shape mismatch");

    if (D > 4096) {
        torch::Tensor xn = int_rmsnorm(x_in, gamma_q12, eps_int, out_rshift);
        return slice_radix16_hot_planes(xn, hot_group_idx, is_hot_group);
    }

    c10::cuda::CUDAGuard guard(x_in.device());
    int dev = x_in.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(x_in.device());
    torch::Tensor X0 = torch::empty({M, D / 2}, u8_opts);
    torch::Tensor X1_hot = torch::empty({M, K_hot / 2}, u8_opts);

    int err = (x_in.scalar_type() == torch::kInt64)
        ? launch_int_rmsnorm_slice_radix16_i64(
            x_in.data_ptr<int64_t>(), gamma_q12.data_ptr<int32_t>(),
            hot_group_idx.data_ptr<int32_t>(), is_hot_group.data_ptr<uint8_t>(),
            X0.data_ptr<uint8_t>(), X1_hot.data_ptr<uint8_t>(),
            M, D, K_hot, (uint64_t)std::max<int64_t>(1, eps_int), (int)out_rshift, dev, stream)
        : launch_int_rmsnorm_slice_radix16_i32(
            x_in.data_ptr<int32_t>(), gamma_q12.data_ptr<int32_t>(),
            hot_group_idx.data_ptr<int32_t>(), is_hot_group.data_ptr<uint8_t>(),
            X0.data_ptr<uint8_t>(), X1_hot.data_ptr<uint8_t>(),
            M, D, K_hot, (uint64_t)std::max<int64_t>(1, eps_int), (int)out_rshift, dev, stream);
    check_cuda_err(err, "launch_int_rmsnorm_slice_radix16");
    return std::make_tuple(X0, X1_hot);
}

torch::Tensor int_silu(torch::Tensor x_q10) {
    TORCH_CHECK(x_q10.is_cuda() && x_q10.is_contiguous() && x_q10.scalar_type() == torch::kInt32,
                "x_q10 must be contiguous int32 CUDA tensor");
    c10::cuda::CUDAGuard guard(x_q10.device());
    int dev = x_q10.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    torch::Tensor out = torch::empty_like(x_q10);
    int err = launch_int_silu(
        x_q10.data_ptr<int32_t>(), out.data_ptr<int32_t>(), x_q10.numel(), dev, stream);
    check_cuda_err(err, "launch_int_silu");
    return out;
}

torch::Tensor int_swiglu(
    torch::Tensor gate_in,
    torch::Tensor up_in,
    int64_t in_rshift,
    int64_t out_rshift) {
    TORCH_CHECK(gate_in.is_cuda() && gate_in.is_contiguous() &&
                (gate_in.scalar_type() == torch::kInt64 || gate_in.scalar_type() == torch::kInt32),
                "gate_in must be contiguous int64 or int32 CUDA tensor");
    TORCH_CHECK(up_in.is_cuda() && up_in.is_contiguous() && up_in.scalar_type() == gate_in.scalar_type(),
                "up_in must match gate_in dtype");
    TORCH_CHECK(gate_in.sizes() == up_in.sizes(), "Shape mismatch");

    c10::cuda::CUDAGuard guard(gate_in.device());
    int dev = gate_in.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    torch::Tensor out = torch::empty(gate_in.sizes(),
        torch::TensorOptions().dtype(torch::kInt32).device(gate_in.device()));
    int err = (gate_in.scalar_type() == torch::kInt64)
        ? launch_int_swiglu(
            gate_in.data_ptr<int64_t>(), up_in.data_ptr<int64_t>(),
            out.data_ptr<int32_t>(), gate_in.numel(), (int)in_rshift, (int)out_rshift, dev, stream)
        : launch_int_swiglu_i32(
            gate_in.data_ptr<int32_t>(), up_in.data_ptr<int32_t>(),
            out.data_ptr<int32_t>(), gate_in.numel(), (int)in_rshift, (int)out_rshift, dev, stream);
    check_cuda_err(err, "launch_int_swiglu");
    return out;
}

torch::Tensor int_logsoftmax(
    torch::Tensor logits_i64,
    int64_t in_rshift) {
    check_cuda_2d(logits_i64, torch::kInt64, "logits_i64");
    int M = (int)logits_i64.size(0);
    int V = (int)logits_i64.size(1);

    c10::cuda::CUDAGuard guard(logits_i64.device());
    int dev = logits_i64.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    torch::Tensor out = torch::empty({M, V},
        torch::TensorOptions().dtype(torch::kInt32).device(logits_i64.device()));
    int err = launch_int_logsoftmax(
        logits_i64.data_ptr<int64_t>(),
        out.data_ptr<int32_t>(),
        M, V, (int)in_rshift, dev, stream);
    check_cuda_err(err, "launch_int_logsoftmax");
    return out;
}

torch::Tensor int_causal_attention(
    torch::Tensor Q_q10,
    torch::Tensor K_q10,
    torch::Tensor V_q12,
    int64_t q_offset) {
    TORCH_CHECK(Q_q10.is_cuda() && Q_q10.is_contiguous() && Q_q10.scalar_type() == torch::kInt64 && Q_q10.dim() == 4,
                "Q_q10 must be 4D contiguous int64 CUDA tensor [B, H, T_q, 64]");
    TORCH_CHECK(K_q10.is_cuda() && K_q10.is_contiguous() && K_q10.scalar_type() == torch::kInt64 && K_q10.dim() == 4,
                "K_q10 must be 4D contiguous int64 CUDA tensor [B, H, T_kv, 64]");
    TORCH_CHECK(V_q12.is_cuda() && V_q12.is_contiguous() && V_q12.scalar_type() == torch::kInt64 && V_q12.dim() == 4,
                "V_q12 must be 4D contiguous int64 CUDA tensor [B, H, T_kv, 64]");
    int B = (int)Q_q10.size(0);
    int H = (int)Q_q10.size(1);
    int T_q = (int)Q_q10.size(2);
    int D_h = (int)Q_q10.size(3);
    int T_kv = (int)K_q10.size(2);
    TORCH_CHECK(D_h == 64 && K_q10.size(3) == 64 && V_q12.size(3) == 64, "head_dim must be 64");
    TORCH_CHECK((int)K_q10.size(0) == B && (int)K_q10.size(1) == H &&
                (int)V_q12.size(0) == B && (int)V_q12.size(1) == H && (int)V_q12.size(2) == T_kv,
                "Q/K/V shape mismatch");
    TORCH_CHECK(T_kv <= 1024, "int_causal_attention supports T_kv <= 1024");

    c10::cuda::CUDAGuard guard(Q_q10.device());
    int dev = Q_q10.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    torch::Tensor out = torch::empty({B, H, T_q, 64},
        torch::TensorOptions().dtype(torch::kInt64).device(Q_q10.device()));
    int err = launch_int_causal_attention(
        Q_q10.data_ptr<int64_t>(),
        K_q10.data_ptr<int64_t>(),
        V_q12.data_ptr<int64_t>(),
        out.data_ptr<int64_t>(),
        B, H, T_q, T_kv, (int)q_offset, dev, stream);
    check_cuda_err(err, "launch_int_causal_attention");
    return out;
}

torch::Tensor int_causal_attention_bthd(
    torch::Tensor Q_q10,
    torch::Tensor K_q10,
    torch::Tensor V_q12,
    int64_t q_offset) {
    TORCH_CHECK(Q_q10.is_cuda() && Q_q10.is_contiguous() && Q_q10.dim() == 4 &&
                (Q_q10.scalar_type() == torch::kInt32 || Q_q10.scalar_type() == torch::kInt64),
                "Q_q10 must be 4D contiguous int32/int64 CUDA tensor [B, T_q, H, 64]");
    TORCH_CHECK(K_q10.is_cuda() && K_q10.is_contiguous() && K_q10.dim() == 4 && K_q10.scalar_type() == Q_q10.scalar_type(),
                "K_q10 must match Q_q10 dtype and be [B, T_kv, H, 64]");
    TORCH_CHECK(V_q12.is_cuda() && V_q12.is_contiguous() && V_q12.dim() == 4 && V_q12.scalar_type() == Q_q10.scalar_type(),
                "V_q12 must match Q_q10 dtype and be [B, T_kv, H, 64]");
    int B = (int)Q_q10.size(0);
    int T_q = (int)Q_q10.size(1);
    int H = (int)Q_q10.size(2);
    int D_h = (int)Q_q10.size(3);
    int T_kv = (int)K_q10.size(1);
    TORCH_CHECK(D_h == 64 && K_q10.size(3) == 64 && V_q12.size(3) == 64, "head_dim must be 64");
    TORCH_CHECK((int)K_q10.size(0) == B && (int)K_q10.size(2) == H &&
                (int)V_q12.size(0) == B && (int)V_q12.size(1) == T_kv && (int)V_q12.size(2) == H,
                "Q/K/V BTHD shape mismatch");
    TORCH_CHECK(T_kv <= 1024, "int_causal_attention_bthd supports T_kv <= 1024");

    c10::cuda::CUDAGuard guard(Q_q10.device());
    int dev = Q_q10.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    torch::Tensor out = torch::empty({B, T_q, H, 64},
        torch::TensorOptions().dtype(Q_q10.scalar_type()).device(Q_q10.device()));
    int err = (Q_q10.scalar_type() == torch::kInt32)
        ? launch_int_causal_attention_bthd_i32(
            Q_q10.data_ptr<int32_t>(), K_q10.data_ptr<int32_t>(), V_q12.data_ptr<int32_t>(),
            out.data_ptr<int32_t>(), B, T_q, T_kv, H, (int)q_offset, dev, stream)
        : launch_int_causal_attention_bthd_i64(
            Q_q10.data_ptr<int64_t>(), K_q10.data_ptr<int64_t>(), V_q12.data_ptr<int64_t>(),
            out.data_ptr<int64_t>(), B, T_q, T_kv, H, (int)q_offset, dev, stream);
    check_cuda_err(err, "launch_int_causal_attention_bthd");
    return out;
}

torch::Tensor qes_generate_lowrank_rademacher(
    int64_t rows, int64_t rank,
    uint64_t seed, uint64_t step,
    int64_t device_idx) {
    TORCH_CHECK(rows > 0 && rank > 0 && rank <= 64, "Invalid rows/rank");
    torch::Device device(torch::kCUDA, (int)device_idx);
    c10::cuda::CUDAGuard guard(device);
    int dev = (int)device_idx;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    torch::Tensor out = torch::empty({rows, rank},
        torch::TensorOptions().dtype(torch::kInt8).device(device));
    int err = launch_qes_generate_lowrank_rademacher(
        seed, step, out.data_ptr<int8_t>(), (int)rows, (int)rank, dev, stream);
    check_cuda_err(err, "launch_qes_generate_lowrank_rademacher");
    return out;
}

torch::Tensor qes_lowrank_apply_i64(
    torch::Tensor X0_packed,
    torch::Tensor B_i8,
    torch::Tensor A_i8,
    torch::Tensor Y_base_i64,
    int64_t shift_base,
    int64_t sign) {
    check_cuda_2d(X0_packed, torch::kUInt8, "X0_packed");
    check_cuda_2d(B_i8, torch::kInt8, "B_i8");
    check_cuda_2d(A_i8, torch::kInt8, "A_i8");
    check_cuda_2d(Y_base_i64, torch::kInt64, "Y_base_i64");
    int M = (int)X0_packed.size(0);
    int K = (int)X0_packed.size(1) * 2;
    int N = (int)Y_base_i64.size(1);
    int rank = (int)B_i8.size(1);
    TORCH_CHECK((int)B_i8.size(0) == K && (int)A_i8.size(0) == N && (int)A_i8.size(1) == rank &&
                (int)Y_base_i64.size(0) == M, "Low-rank QES shape mismatch");

    c10::cuda::CUDAGuard guard(X0_packed.device());
    int dev = X0_packed.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(X0_packed.device());
    torch::Tensor Z = torch::empty({M, rank}, i64_opts);
    torch::Tensor Y_out = torch::empty({M, N}, i64_opts);
    int err = launch_qes_lowrank_apply_i64(
        X0_packed.data_ptr<uint8_t>(),
        B_i8.data_ptr<int8_t>(),
        A_i8.data_ptr<int8_t>(),
        Y_base_i64.data_ptr<int64_t>(),
        Z.data_ptr<int64_t>(),
        Y_out.data_ptr<int64_t>(),
        M, N, K, rank, (int)shift_base, (int)sign, dev, stream);
    check_cuda_err(err, "launch_qes_lowrank_apply_i64");
    return Y_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Native sm_75 + sm_86 s4.s4->s32->s64 Tensor Core MMA & deterministic integer ops";
    m.def("s4_gemm_dense_sm86", &s4_gemm_dense_sm86,
          "sm_86 native dense mma.sync.m16n8k64.s32.s4.s4.s32 -> int64/int32 (with optional fused hot plane + Q16/residual epilogue)",
          py::arg("X_packed"), py::arg("W_packed"), py::arg("split_k") = 1,
          py::arg("X1_hot") = py::none(), py::arg("W_hot") = py::none(), py::arg("out_int32") = false,
          py::arg("mul_q16") = 0, py::arg("out_rshift") = 16, py::arg("residual") = py::none());
    m.def("s4_gemm_sparse_sm86", &s4_gemm_sparse_sm86,
          "sm_86 native 2:4 sparse mma.sp.m16n8k128.s32.s4.s4.s32 -> int64/int32 (with optional fused hot plane + Q16/residual epilogue)",
          py::arg("X_packed"), py::arg("W_comp"), py::arg("E_meta"), py::arg("split_k") = 1,
          py::arg("X1_hot") = py::none(), py::arg("W_hot_comp") = py::none(), py::arg("E_hot_meta") = py::none(),
          py::arg("out_int32") = false,
          py::arg("mul_q16") = 0, py::arg("out_rshift") = 16, py::arg("residual") = py::none());
    m.def("s4_gemm_dense_sm75", &s4_gemm_dense_sm75,
          "sm_75 native dense mma.sync.m8n8k32.s32.s4.s4.s32 -> int64/int32 (with optional fused hot plane + Q16/residual epilogue)",
          py::arg("X_packed"), py::arg("W_packed"), py::arg("split_k") = 1,
          py::arg("X1_hot") = py::none(), py::arg("W_hot") = py::none(), py::arg("out_int32") = false,
          py::arg("mul_q16") = 0, py::arg("out_rshift") = 16, py::arg("residual") = py::none());
    m.def("add_shifted_i64", &add_shifted_i64,
          "Exact int64 base +/- (delta << shift_left)",
          py::arg("base"), py::arg("delta"), py::arg("shift_left") = 4, py::arg("sign") = 1);
    m.def("pack_s4_dense", &pack_s4_dense, "Pack int8 [-8,7] -> uint8 packed s4");
    m.def("unpack_s4_dense", &unpack_s4_dense, "Unpack uint8 packed s4 -> int8 [-8,7]");
    m.def("slice_radix16_hot_planes", &slice_radix16_hot_planes,
          "Empirical Law 1 Radix-16 hot-mask bit-plane slicer");
    m.def("gather_s4_groups", &gather_s4_groups,
          "Gather 8-channel groups from packed s4 weights");
    m.def("pack_s4_sparse_24", &pack_s4_sparse_24,
          "Compress int8 weights to exact PTX sm_86 4:8 sparse format + pre-swizzled E_meta");
    m.def("qes_generate_perturbation_s4", &qes_generate_perturbation_s4,
          "BitPlane-QES pure-integer SplitMix64 deterministic sub-LSB s4 perturbation generator",
          py::arg("N"), py::arg("K"), py::arg("seed"), py::arg("step"),
          py::arg("max_mag") = 1, py::arg("device_idx") = 0, py::arg("E_meta") = py::none());
    m.def("int_rmsnorm", &int_rmsnorm,
          "100% deterministic pure-integer RMSNorm (zero float SFUs, supports int64/int32 input)",
          py::arg("x_in"), py::arg("gamma_q12"), py::arg("eps_int") = 1, py::arg("out_rshift") = 18);
    m.def("int_rmsnorm_slice_radix16", &int_rmsnorm_slice_radix16,
          "Fused deterministic RMSNorm + Radix-16 hot-plane slicer (zero intermediate int32 DRAM!)",
          py::arg("x_in"), py::arg("gamma_q12"), py::arg("hot_group_idx"), py::arg("is_hot_group"),
          py::arg("eps_int") = 1, py::arg("out_rshift") = 18);
    m.def("int_silu", &int_silu,
          "100% deterministic pure-integer piecewise-linear LUT SiLU (Q10 -> Q10)");
    m.def("int_swiglu", &int_swiglu,
          "100% deterministic pure-integer SwiGLU (zero float SFUs, supports int64/int32 input)",
          py::arg("gate_in"), py::arg("up_in"), py::arg("in_rshift") = 0, py::arg("out_rshift") = 10);
    m.def("int_logsoftmax", &int_logsoftmax,
          "100% deterministic pure-integer LogSoftmax (Q10 logits -> Q16 logprobs)",
          py::arg("logits_i64"), py::arg("in_rshift") = 0);
    m.def("int_causal_attention", &int_causal_attention,
          "100% deterministic zero-SFU fused integer causal attention [B,H,T,64] (supports KV-cache q_offset)",
          py::arg("Q_q10"), py::arg("K_q10"), py::arg("V_q12"), py::arg("q_offset") = 0);
    m.def("int_causal_attention_bthd", &int_causal_attention_bthd,
          "Direct [B,T,H,64] zero-transpose deterministic integer causal attention (int32/int64, exact int64 accum)",
          py::arg("Q_q10"), py::arg("K_q10"), py::arg("V_q12"), py::arg("q_offset") = 0);
    m.def("qes_generate_lowrank_rademacher", &qes_generate_lowrank_rademacher,
          "BitPlane-QES v2 deterministic SplitMix64 low-rank Rademacher {-1,+1} factor generator",
          py::arg("rows"), py::arg("rank"), py::arg("seed"), py::arg("step"), py::arg("device_idx") = 0);
    m.def("qes_lowrank_apply_i64", &qes_lowrank_apply_i64,
          "BitPlane-QES v2 exact int64 fused low-rank sub-LSB update (Y_base << shift) +/- (X0 @ B) @ A^T",
          py::arg("X0_packed"), py::arg("B_i8"), py::arg("A_i8"), py::arg("Y_base_i64"),
          py::arg("shift_base") = 5, py::arg("sign") = 1);
}
