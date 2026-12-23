#!/usr/bin/env python3
"""
Day-1 Realized TOPS & Nonlinearity Overhead Benchmark across ALL 3 GPUs:
  - cuda:0: RTX 3060 Ti (sm_86, 259 TOPS dense / 518 TOPS 2:4 sparse s4)
  - cuda:1: RTX 2080 SUPER (sm_75, 357 TOPS dense s4)
  - cuda:2: RTX 3080 (sm_86, 476 TOPS dense / 952 TOPS 2:4 sparse s4)

Benchmarks M in {1, 8, 32, 4096}, K = N = 4096 comparing:
  1. FP16 (FP32-acc) torch.mm
  2. INT8 torch._int_mm (where M >= 16 or padded to M=16 for _int_mm constraint)
  3. Native Dense s4.s4 (1-plane & 1-plane + 4% hot-mask 2nd plane, K_hot=128)
  4. Native 2:4 Sparse s4.s4 (1-plane & 1-plane + 4% hot-mask 2nd plane, on sm_86)
  5. Deterministic Integer Nonlinearities (RMSNorm + SiLU + LogSoftmax) vs FP16 wall-clock overhead!
"""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s4_mma_ext
from s4_ops import S4LinearWeight, get_device_sm, s4_linear_i64, select_ema_hot_groups


def bench_ms(fn, warmup: int = 15, iters: int = 50, device: torch.device = None) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize(device)
    return start.elapsed_time(end) / iters


def benchmark_gpu(dev_idx: int):
    device = torch.device(f"cuda:{dev_idx}")
    torch.cuda.set_device(device)
    name = torch.cuda.get_device_name(dev_idx)
    cap = get_device_sm(device)
    is_sm86 = cap >= (8, 0)

    print("\n" + "=" * 96)
    print(f"GPU cuda:{dev_idx}: {name} (sm_{cap[0]}{cap[1]})")
    print("=" * 96)

    K = 4096
    N = 4096
    K_hot = 128  # 3.125% (Empirical Law 1: 3-5% hot outlier channels, exact 128-aligned)

    # Ensure FP16 matmul uses FP32 accumulation (standard RL/LLM training baseline!)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    g = torch.Generator(device="cpu").manual_seed(1234 + dev_idx)
    W_i8 = torch.randint(-8, 8, (N, K), generator=g, dtype=torch.int8)
    W_fp16 = torch.randn((N, K), device=device, dtype=torch.float16).t()  # col-major [K, N] (optimal cuBLAS TN!)
    W_int8_t = W_i8.to(device).t()  # col-major [K, N] (optimal cuBLASLT INT8 TN!)

    ema = torch.arange(K // 8, dtype=torch.int64)
    hot_idx, is_hot = select_ema_hot_groups(ema, K_hot)
    W_s4 = S4LinearWeight.from_int8(W_i8, device, sparse_24=True)
    W_s4.bind_hot_groups(hot_idx)

    header = (
        f"{'M':>5s} | {'FP16(FP32acc)':>14s} | {'INT8(_int_mm)':>14s} | "
        f"{'s4 Dense 1P':>13s} | {'s4 Dense+4%':>13s} | "
        f"{'s4 Sp2:4 1P':>13s} | {'s4 Sp2:4+4%':>13s}"
    )
    print(header)
    print("-" * len(header))

    results = {}
    for M in [1, 8, 32, 4096]:
        ops = 2.0 * M * N * K
        iters = 30 if M == 4096 else 100
        warmup = 10 if M == 4096 else 25

        # Auto split-K for small M to saturate all SMs on bandwidth-bound decode
        sk_small = 4 if M <= 32 else 1

        X_fp16 = torch.randn((M, K), device=device, dtype=torch.float16)
        X_i8_cpu = torch.randint(-8, 8, (M, K), generator=g, dtype=torch.int8)
        X0_packed = s4_mma_ext.pack_s4_dense(X_i8_cpu.to(device))
        X1_hot_packed = s4_mma_ext.pack_s4_dense(
            torch.randint(-8, 8, (M, K_hot), generator=g, dtype=torch.int8).to(device)
        )

        # 1. FP16 (FP32-acc)
        ms_fp16 = bench_ms(lambda: torch.mm(X_fp16, W_fp16), warmup=warmup, iters=iters, device=device)
        tops_fp16 = ops / (ms_fp16 * 1e-3) / 1e12

        # 2. INT8 torch._int_mm (requires M > 16 on some PyTorch versions; pad to 32 only if M < 32? check try/except)
        X_int8 = X_i8_cpu.to(device)
        try:
            _ = torch._int_mm(X_int8, W_int8_t)
            ms_int8 = bench_ms(lambda: torch._int_mm(X_int8, W_int8_t), warmup=warmup, iters=iters, device=device)
            tops_int8 = ops / (ms_int8 * 1e-3) / 1e12
            int8_str = f"{tops_int8:6.1f}T({ms_int8:.2f})"
        except Exception:
            ms_int8 = float("nan")
            tops_int8 = float("nan")
            int8_str = "   N/A (M<17)"

        # 3. Native Dense s4 (1-plane)
        dense_mode = "sm86_dense" if is_sm86 else "sm75_dense"
        ms_d1 = bench_ms(
            lambda: s4_linear_i64(X0_packed, W_s4, X1_hot_packed=None, mode=dense_mode, split_k=sk_small),
            warmup=warmup, iters=iters, device=device,
        )
        tops_d1 = ops / (ms_d1 * 1e-3) / 1e12

        # 4. Native Dense s4 (1-plane + 4% hot-mask 2nd plane)
        ms_d2 = bench_ms(
            lambda: s4_linear_i64(X0_packed, W_s4, X1_hot_packed=X1_hot_packed, mode=dense_mode, split_k=sk_small),
            warmup=warmup, iters=iters, device=device,
        )
        tops_d2 = ops / (ms_d2 * 1e-3) / 1e12

        # 5 & 6. Native 2:4 Sparse s4 (on sm_86 only)
        if is_sm86:
            ms_s1 = bench_ms(
                lambda: s4_linear_i64(X0_packed, W_s4, X1_hot_packed=None, mode="sm86_sparse", split_k=sk_small),
                warmup=warmup, iters=iters, device=device,
            )
            tops_s1 = ops / (ms_s1 * 1e-3) / 1e12
            ms_s2 = bench_ms(
                lambda: s4_linear_i64(X0_packed, W_s4, X1_hot_packed=X1_hot_packed, mode="sm86_sparse", split_k=sk_small),
                warmup=warmup, iters=iters, device=device,
            )
            tops_s2 = ops / (ms_s2 * 1e-3) / 1e12
            s1_str = f"{tops_s1:6.1f}T({ms_s1:.2f})"
            s2_str = f"{tops_s2:6.1f}T({ms_s2:.2f})"
        else:
            ms_s1 = ms_s2 = tops_s1 = tops_s2 = float("nan")
            s1_str = "   N/A (sm75)"
            s2_str = "   N/A (sm75)"

        print(
            f"{M:5d} | {tops_fp16:6.1f}T({ms_fp16:.2f}) | {int8_str:>14s} | "
            f"{tops_d1:6.1f}T({ms_d1:.2f}) | {tops_d2:6.1f}T({ms_d2:.2f}) | "
            f"{s1_str:>13s} | {s2_str:>13s}"
        )
        results[M] = {
            "fp16_tops": tops_fp16, "fp16_ms": ms_fp16,
            "int8_tops": tops_int8, "int8_ms": ms_int8,
            "d1_tops": tops_d1, "d1_ms": ms_d1,
            "d2_tops": tops_d2, "d2_ms": ms_d2,
            "s1_tops": tops_s1, "s1_ms": ms_s1,
            "s2_tops": tops_s2, "s2_ms": ms_s2,
        }

    # Print M=4096 exact int32 output (apples-to-apples width with torch._int_mm) AND realistic MLP K=12288 (int64)
    dense_mode = "sm86_dense" if is_sm86 else "sm75_dense"
    ops4k = 2.0 * 4096 * 4096 * 4096
    X0_4k = s4_mma_ext.pack_s4_dense(torch.randint(-8, 8, (4096, 4096), generator=g, dtype=torch.int8).to(device))
    X1h_4k = s4_mma_ext.pack_s4_dense(torch.randint(-8, 8, (4096, K_hot), generator=g, dtype=torch.int8).to(device))

    ms_d1_i32 = bench_ms(lambda: s4_linear_i64(X0_4k, W_s4, None, mode=dense_mode, out_int32=True), warmup=10, iters=30, device=device)
    ms_d2_i32 = bench_ms(lambda: s4_linear_i64(X0_4k, W_s4, X1h_4k, mode=dense_mode, out_int32=True), warmup=10, iters=30, device=device)
    tops_d1_i32 = ops4k / (ms_d1_i32 * 1e-3) / 1e12
    tops_d2_i32 = ops4k / (ms_d2_i32 * 1e-3) / 1e12

    if is_sm86:
        ms_s1_i32 = bench_ms(lambda: s4_linear_i64(X0_4k, W_s4, None, mode="sm86_sparse", out_int32=True), warmup=10, iters=30, device=device)
        ms_s2_i32 = bench_ms(lambda: s4_linear_i64(X0_4k, W_s4, X1h_4k, mode="sm86_sparse", out_int32=True), warmup=10, iters=30, device=device)
        tops_s1_i32 = ops4k / (ms_s1_i32 * 1e-3) / 1e12
        tops_s2_i32 = ops4k / (ms_s2_i32 * 1e-3) / 1e12
    else:
        tops_s1_i32 = tops_s2_i32 = float("nan")

    # Realistic 8B MLP down_proj shape: M=4096, N=4096, K=12288 with full 8-byte int64 superaccumulation!
    K_mlp, Kh_mlp = 12288, 512  # 4.17% hot channels
    ops_mlp = 2.0 * 4096 * 4096 * K_mlp
    X_mlp_fp16 = torch.randn((4096, K_mlp), device=device, dtype=torch.float16)
    W_mlp_fp16 = torch.randn((4096, K_mlp), device=device, dtype=torch.float16).t()
    X_mlp_i8 = torch.randint(-8, 8, (4096, K_mlp), generator=g, dtype=torch.int8).to(device)
    W_mlp_i8_cpu = torch.randint(-8, 8, (4096, K_mlp), generator=g, dtype=torch.int8)
    W_mlp_i8_t = W_mlp_i8_cpu.to(device).t()
    W_mlp_s4 = S4LinearWeight.from_int8(W_mlp_i8_cpu, device, sparse_24=True)
    ema_m = torch.arange(K_mlp // 8, dtype=torch.int64)
    hm_idx, _ = select_ema_hot_groups(ema_m, Kh_mlp)
    W_mlp_s4.bind_hot_groups(hm_idx)
    X0_mlp = s4_mma_ext.pack_s4_dense(X_mlp_i8)
    X1h_mlp = s4_mma_ext.pack_s4_dense(torch.randint(-8, 8, (4096, Kh_mlp), generator=g, dtype=torch.int8).to(device))

    ms_mlp_fp16 = bench_ms(lambda: torch.mm(X_mlp_fp16, W_mlp_fp16), warmup=8, iters=20, device=device)
    ms_mlp_int8 = bench_ms(lambda: torch._int_mm(X_mlp_i8, W_mlp_i8_t), warmup=8, iters=20, device=device)
    ms_mlp_d2 = bench_ms(lambda: s4_linear_i64(X0_mlp, W_mlp_s4, X1h_mlp, mode=dense_mode), warmup=8, iters=20, device=device)
    tops_mlp_fp16 = ops_mlp / (ms_mlp_fp16 * 1e-3) / 1e12
    tops_mlp_int8 = ops_mlp / (ms_mlp_int8 * 1e-3) / 1e12
    tops_mlp_d2 = ops_mlp / (ms_mlp_d2 * 1e-3) / 1e12
    if is_sm86:
        ms_mlp_s2 = bench_ms(lambda: s4_linear_i64(X0_mlp, W_mlp_s4, X1h_mlp, mode="sm86_sparse"), warmup=8, iters=20, device=device)
        tops_mlp_s2 = ops_mlp / (ms_mlp_s2 * 1e-3) / 1e12
    else:
        tops_mlp_s2 = float("nan")
        ms_mlp_s2 = float("nan")

    # Print M=4096 speedup summary against Day-1 kill criteria!
    r4k = results[4096]
    r4k["d1_i32_tops"] = tops_d1_i32
    r4k["d2_i32_tops"] = tops_d2_i32
    r4k["s1_i32_tops"] = tops_s1_i32
    r4k["s2_i32_tops"] = tops_s2_i32
    r4k["mlp_fp16_tops"] = tops_mlp_fp16
    r4k["mlp_int8_tops"] = tops_mlp_int8
    r4k["mlp_d2_tops"] = tops_mlp_d2
    r4k["mlp_s2_tops"] = tops_mlp_s2

    print("\n  [M=4096, K=N=4096 Speedup Summary — Full int64 (134MB out) vs Apples-to-Apples int32 (67MB out)]")
    print(f"    s4 Dense 1P  (int64 / int32): {r4k['d1_tops']:5.1f}T ({r4k['d1_tops']/r4k['fp16_tops']:.2f}x FP16) / {tops_d1_i32:5.1f}T ({tops_d1_i32/r4k['fp16_tops']:.2f}x FP16, {tops_d1_i32/r4k['int8_tops']:.2f}x INT8)")
    print(f"    s4 Dense+4%  (int64 / int32): {r4k['d2_tops']:5.1f}T ({r4k['d2_tops']/r4k['fp16_tops']:.2f}x FP16) / {tops_d2_i32:5.1f}T ({tops_d2_i32/r4k['fp16_tops']:.2f}x FP16, {tops_d2_i32/r4k['int8_tops']:.2f}x INT8)")
    if is_sm86:
        print(f"    s4 Sp2:4 1P  (int64 / int32): {r4k['s1_tops']:5.1f}T ({r4k['s1_tops']/r4k['fp16_tops']:.2f}x FP16, {r4k['s1_tops']/r4k['int8_tops']:.2f}x INT8) / {tops_s1_i32:5.1f}T ({tops_s1_i32/r4k['fp16_tops']:.2f}x FP16, {tops_s1_i32/r4k['int8_tops']:.2f}x INT8)")
        print(f"    s4 Sp2:4+4%  (int64 / int32): {r4k['s2_tops']:5.1f}T ({r4k['s2_tops']/r4k['fp16_tops']:.2f}x FP16, {r4k['s2_tops']/r4k['int8_tops']:.2f}x INT8) / {tops_s2_i32:5.1f}T ({tops_s2_i32/r4k['fp16_tops']:.2f}x FP16, {tops_s2_i32/r4k['int8_tops']:.2f}x INT8)")
    print(f"\n  [MLP down_proj M=4096, N=4096, K=12288 — FULL int64 Superaccumulation]")
    print(f"    FP16(FP32-acc): {tops_mlp_fp16:5.1f}T ({ms_mlp_fp16:.2f}ms) | INT8: {tops_mlp_int8:5.1f}T ({ms_mlp_int8:.2f}ms)")
    print(f"    s4 Dense+4% (int64): {tops_mlp_d2:5.1f}T ({ms_mlp_d2:.2f}ms) -> {tops_mlp_d2/tops_mlp_fp16:.2f}x FP16, {tops_mlp_d2/tops_mlp_int8:.2f}x INT8")
    if is_sm86:
        print(f"    s4 Sp2:4+4% (int64): {tops_mlp_s2:5.1f}T ({ms_mlp_s2:.2f}ms) -> {tops_mlp_s2/tops_mlp_fp16:.2f}x FP16, {tops_mlp_s2/tops_mlp_int8:.2f}x INT8")

    # Benchmark Deterministic Integer Nonlinearities vs FP16 (at M=4096, D=4096)
    print("\n  [Deterministic Integer Nonlinearities vs FP16 at M=4096, D=4096]")
    M_nl, D_nl = 4096, 4096
    x_fp16 = torch.randn((M_nl, D_nl), device=device, dtype=torch.float16)
    g_fp16 = torch.ones((D_nl,), device=device, dtype=torch.float16)
    x_i64 = torch.randint(-50000, 50000, (M_nl, D_nl), device=device, dtype=torch.int64)
    g_q12 = torch.full((D_nl,), 4096, device=device, dtype=torch.int32)
    x_q10 = torch.randint(-8000, 8000, (M_nl, D_nl), device=device, dtype=torch.int32)

    def fp16_rmsnorm():
        return (x_fp16 * torch.rsqrt(x_fp16.float().pow(2).mean(-1, keepdim=True) + 1e-6).half()) * g_fp16

    ms_rms_fp16 = bench_ms(fp16_rmsnorm, warmup=15, iters=50, device=device)
    ms_rms_int = bench_ms(lambda: s4_mma_ext.int_rmsnorm(x_i64, g_q12, 1, 18), warmup=15, iters=50, device=device)

    ms_silu_fp16 = bench_ms(lambda: F.silu(x_fp16), warmup=15, iters=50, device=device)
    ms_silu_int = bench_ms(lambda: s4_mma_ext.int_silu(x_q10), warmup=15, iters=50, device=device)

    ms_ls_fp16 = bench_ms(lambda: F.log_softmax(x_fp16, dim=-1), warmup=15, iters=50, device=device)
    ms_ls_int = bench_ms(lambda: s4_mma_ext.int_logsoftmax(x_i64, 4), warmup=15, iters=50, device=device)

    # Also compare nonlinearities against a Transformer layer's 7 GEMMs (4x attn + 3x MLP at 4096x4096)
    gemm_best_ms = r4k["s2_ms"] if is_sm86 else r4k["d2_ms"]
    layer_gemms_ms = 7.0 * gemm_best_ms
    layer_nl_int_ms = 2.0 * ms_rms_int + ms_silu_int
    layer_nl_fp16_ms = 2.0 * ms_rms_fp16 + ms_silu_fp16

    print(f"    RMSNorm:    FP16={ms_rms_fp16:.3f} ms | Int-Det={ms_rms_int:.3f} ms (ratio {ms_rms_int/ms_rms_fp16:.2f}x)")
    print(f"    SiLU:       FP16={ms_silu_fp16:.3f} ms | Int-Det={ms_silu_int:.3f} ms (ratio {ms_silu_int/ms_silu_fp16:.2f}x)")
    print(f"    LogSoftmax: FP16={ms_ls_fp16:.3f} ms | Int-Det={ms_ls_int:.3f} ms (ratio {ms_ls_int/ms_ls_fp16:.2f}x)")
    print(f"    Layer Nonlin Share (2xRMSNorm+SiLU vs 7x s4-GEMMs): Int-Det={layer_nl_int_ms:.3f} ms / {layer_gemms_ms:.3f} ms = {100.0 * layer_nl_int_ms / layer_gemms_ms:.1f}%  (FP16 NL={layer_nl_fp16_ms:.3f} ms)")
    return results


def main():
    n = torch.cuda.device_count()
    print(f"Benchmarking s4.s4 Tensor Core TOPS across {n} GPUs (M in {{1, 8, 32, 4096}}, K=N=4096)")
    all_res = {}
    for i in range(n):
        all_res[i] = benchmark_gpu(i)

    print("\n" + "=" * 96)
    print("AGGREGATE 3-GPU REALIZED TOPS SUMMARY (M=K=N=4096)")
    print("=" * 96)
    tot_fp16 = sum(r[4096]["fp16_tops"] for r in all_res.values())
    tot_int8 = sum(r[4096]["int8_tops"] for r in all_res.values())
    tot_dense1 = sum(r[4096]["d1_tops"] for r in all_res.values())
    tot_dense2 = sum(r[4096]["d2_tops"] for r in all_res.values())
    tot_mixed1 = sum(
        (r[4096]["s1_tops"] if not torch.isnan(torch.tensor(r[4096]["s1_tops"])) else r[4096]["d1_tops"])
        for r in all_res.values()
    )
    tot_mixed2 = sum(
        (r[4096]["s2_tops"] if not torch.isnan(torch.tensor(r[4096]["s2_tops"])) else r[4096]["d2_tops"])
        for r in all_res.values()
    )
    tot_mixed2_i32 = sum(
        (r[4096]["s2_i32_tops"] if not torch.isnan(torch.tensor(r[4096]["s2_i32_tops"])) else r[4096]["d2_i32_tops"])
        for r in all_res.values()
    )
    tot_mlp_fp16 = sum(r[4096]["mlp_fp16_tops"] for r in all_res.values())
    tot_mlp_int8 = sum(r[4096]["mlp_int8_tops"] for r in all_res.values())
    tot_mlp_mixed2 = sum(
        (r[4096]["mlp_s2_tops"] if not torch.isnan(torch.tensor(r[4096]["mlp_s2_tops"])) else r[4096]["mlp_d2_tops"])
        for r in all_res.values()
    )
    print(f"  3-GPU FP16 (FP32-acc):                       {tot_fp16:7.1f} TFLOPS")
    print(f"  3-GPU INT8 (torch._int_mm, int32 out):       {tot_int8:7.1f} TOPS")
    print(f"  3-GPU Native s4 Dense 1P (int64 out):        {tot_dense1:7.1f} TOPS  ({tot_dense1/tot_fp16:.2f}x FP16, {tot_dense1/tot_int8:.2f}x INT8)")
    print(f"  3-GPU Native s4 Dense +4% (int64 out):       {tot_dense2:7.1f} TOPS  ({tot_dense2/tot_fp16:.2f}x FP16, {tot_dense2/tot_int8:.2f}x INT8)")
    print(f"  3-GPU Native s4 Mixed-Sp2:4 1P (int64 out):  {tot_mixed1:7.1f} TOPS  ({tot_mixed1/tot_fp16:.2f}x FP16, {tot_mixed1/tot_int8:.2f}x INT8)")
    print(f"  3-GPU Native s4 Mixed-Sp2:4 +4% (int64 out): {tot_mixed2:7.1f} TOPS  ({tot_mixed2/tot_fp16:.2f}x FP16, {tot_mixed2/tot_int8:.2f}x INT8)")
    print(f"  3-GPU Native s4 Mixed-Sp2:4 +4% (int32 out): {tot_mixed2_i32:7.1f} TOPS  ({tot_mixed2_i32/tot_fp16:.2f}x FP16, {tot_mixed2_i32/tot_int8:.2f}x INT8)")
    print(f"  3-GPU MLP down_proj K=12288 Sp2:4+4% (i64):  {tot_mlp_mixed2:7.1f} TOPS  ({tot_mlp_mixed2/tot_mlp_fp16:.2f}x FP16, {tot_mlp_mixed2/tot_mlp_int8:.2f}x INT8)")


if __name__ == "__main__":
    main()
