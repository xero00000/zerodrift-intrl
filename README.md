# ZeroDrift-IntRL & BitPlane-QES

**Bit-Exact Cross-Architecture RLVR (`Step-0 KL == 0.000000`) and Zero-Backprop Sub-LSB Evolutionary Optimization via Native `s4.s4` Tensor Cores (`sm_75` Turing + `sm_80`/`sm_86` Ampere).**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CUDA Architectures](https://img.shields.io/badge/CUDA-sm__75%20%7C%20sm__80%20%7C%20sm__86-76B900.svg)](#hardware-support--honest-boundaries)
[![Paper](https://img.shields.io/badge/Technical%20Paper-PAPER.md-6366F1.svg)](PAPER.md)
[![Discord Community](https://img.shields.io/badge/Discord-Join%20ESE%20Community-5865F2.svg?logo=discord&logoColor=white)](https://discord.gg/A7cHGupjKx)

> **Core Result:** Because integer multiplication satisfies $x \cdot 0 \equiv 0$ identically and `.s64` superaccumulation is strictly associative and commutative, a **2:4 structured-sparse Ampere batched learner** (`sm_86`, `mma.sp.sync.m16n8k128.s4`, `B=128`, `split-K=4`) and a **dense Turing single-sequence rollout worker** (`sm_75`, `mma.sync.m8n8k32.s4`, `B=1..2`, `split-K=1`) produce **bit-for-bit identical log-probabilities (`max_q16_diff == 0`, `Step-0 KL == 0.000000`)** across every layer — with **zero batch-invariance throughput tax** and up to **`4.22×` higher realized Tensor Core throughput** than FP16 (`705.8 TOPS` `int64` / `742.2 TOPS` `int32` across 3 consumer GPUs).

---

## Why This Exists: Solving Heterogeneous RLVR Drift via Orphaned-ISA Arbitrage

Modern RLVR / GRPO post-training suffers from **training-inference drift**: rollouts run at small batch sizes (often across mixed GPU generations or different attention/GEMM kernels) while the learner evaluates large batches with split-K reductions. Floating-point non-associativity and cross-architecture SFU discrepancies (`__expf`, `__rsqrtf`, FlashAttention vs. Memory-Efficient Attention) introduce non-zero Step-0 KL divergence that compounds with model depth and destabilizes importance ratios.

Building on Keyao Zhang's *"INT4 Is All You Need"* ([arXiv:2612.34098v2](https://arxiv.org/abs/2612.34098)) — which showed that Radix-16 bit-plane slicing with `.s64` superaccumulation eliminates batch-size drift on Hopper (`sm_90`), where native `s4.s4` MMA was removed — we exploit an **Orphaned-ISA Arbitrage** on Turing (`sm_75`) and Ampere (`sm_80`/`sm_86`) GPUs, which **still possess dedicated native `s4.s4 -> .s32` Tensor Cores** (plus `2:4` structured-sparse `mma.sp.m16n8k128.s4` on Ampere):

1. **Asymmetric Empirical-Law-1 Hot-Mask Radix-16 `s4.s4`:** Run `95–97%` of channels in single-plane native `s4.s4` and add a 2nd Radix-16 high plane ($16 \cdot X^{(1)}_{\text{hot}} W_{\text{hot}}^T$) **only** to the `~3–6%` hot outlier channels, plus a 2-plane Radix-16 `lm_head` ($W_0 + 16 W_1$) to prevent vocabulary logit collapse.
2. **Zero-SFU Deterministic Integer Nonlinearities & Fused BTHD Pipeline:** Replace every floating-point transcendental (`__rsqrtf`, `__expf`, `logf`) with fused `int64`/`int32` kernels — cutting per-layer launches from `38 → 13` with zero intermediate transposes or `int64` rescaling copies:
   - Fused `Q16` scale/shift + residual epilogue directly inside `s4_mma_gemm.cu` (for both `split_k == 1` and `split_k > 1`, `int32` and `int64` outputs),
   - Fused single-pass `int_rmsnorm_slice_radix16` (zero intermediate `int32[M,D]` DRAM buffer; `Int-RMSNorm` alone runs **`2.0×–2.3×` faster than PyTorch FP16 RMSNorm**),
   - Direct `[B, T, H, 64]` zero-transpose `int32` `int_causal_attention_bthd` (`O(1)` memory, `2×` smaller KV cache, exact `q_offset` parity with `0` diff between `sm_75 B=1` incremental decode and `sm_86 B=32` prefill), and `int4`-vectorized `int32` `int_swiglu`.
   - End-to-end batched full-sequence prefill (`B=32, T=128`) beats PyTorch FP16 SDPA by **`1.03×` (`128.3M`) to `1.27×` (`169.9M D=2048`)** on RTX 3080 with exact `0` cross-arch diff!
3. **`ZeroDrift-IntRL`:** Heterogeneous multi-GPU GRPO with bit-exact cross-architecture rollout/learner log-probabilities (`Step-0 KL == 0.000000`) and 4:8-sparse `s4` QAT-STE shadow updates (`Logit Cosine = 0.99368–0.99787`), beating FP16 GRPO wall-clock speed **`2.39×`** (`34.25 s` vs. `81.77 s`) at `63.5M` scale.
4. **`BitPlane-QES` & `BitPlane-QES v2`:** Zero-backprop, zero-FP32-master, zero-Adam evolutionary optimization using native **Sub-LSB `±16^-1` & Low-Rank (`r=4..8`) Perturbation Planes**, pure-integer `Q10` error-feedback + integer momentum (`β=0.75`), and **discrete `2:4` support-swap co-evolution**, achieving **`198,345 tok/s` (`105.6×` FP16 GRPO)** on a `63.5M` Transformer across all 3 heterogeneous GPUs concurrently with `0` backward passes.

```mermaid
flowchart LR
    subgraph Rollouts["Heterogeneous Rollout Workers (Dynamic Batch)"]
        R1["RTX 2080 SUPER (sm_75)\nmma.sync.m8n8k32.s4 Dense\nB=1..2, split-K=1"]
        R0["RTX 3060 Ti (sm_86)\nmma.sp.m16n8k128.s4 2:4 Sparse\nB=32..64, split-K=1"]
    end
    subgraph Core["Bit-Exact Integer Contract (0 Float SFUs)"]
        Q["Exact 4:8 Pruned s4 Weights + Hot-Mask 2nd Plane\n+ Zero-SFU Int-RMSNorm / Int-SwiGLU / Int-LogSoftmax"]
    end
    subgraph Learner["Batched Policy Learner (RTX 3080 sm_86)"]
        L["mma.sp.m16n8k128.s4 2:4 Sparse\nB=128, split-K=4 -> Exact .s64"]
        STE["4:8-s4 QAT-STE Shadow Update\n(Logit Cos = 0.99368)"]
    end
    R1 -->|"Exact int32 Q16 logprobs"| Q
    R0 -->|"Exact int32 Q16 logprobs"| Q
    Q -->|"max_q16_diff == 0\nStep-0 KL == 0.000000"| L
    L --> STE
```

---

## Verified Experimental Results (3-GPU Heterogeneous Rig)

All measurements below were collected live on a 3-GPU heterogeneous workstation:
- `cuda:0`: **NVIDIA GeForce RTX 3060 Ti** (`sm_86`, 8 GB)
- `cuda:1`: **NVIDIA GeForce RTX 2080 SUPER** (`sm_75`, 8 GB)
- `cuda:2`: **NVIDIA GeForce RTX 3080** (`sm_86`, 10 GB)

### 1. Day-1 Cross-Architecture Bit-Exactness Proof (`prove_cross_arch_bitexact.py`)

Comparing `RTX 3080 (sm_86, 2:4 sparse m16n8k128, B=16, split-K=4)` vs. `RTX 2080 SUPER (sm_75, dense m8n8k32, B=1, split-K=1)` vs. pure-CPU `int64` reference:

| Component / Test | `sm_86` Sp2:4 (`B=16, sk=4`) vs CPU `int64` | `sm_86[0]` vs `sm_75[0]` (`B=1, sk=1`) | Max Abs Error vs `float64` |
| :--- | :---: | :---: | :---: |
| Native `s4.s4` GEMM (`M ∈ {1, 8, 16, 32, 256}`) | **`0`** | **`0`** | Exact integer |
| Asymmetric Hot-Mask 2nd Plane (`+6.25%` hot) | **`0`** | **`0`** | Exact integer |
| 2-Plane Radix-16 `lm_head` (`W0 + 16*W1`) | **`0`** | **`0`** | Exact integer |
| `BitPlane-QES` `±16^-1` Antithetic (`+ε` / `-ε` / sym) | **`0` / `0` / `0`** | **`0` / `0` / `0`** | Exact integer |
| Zero-SFU `Int-RMSNorm` (`exact_isqrt64`) | — | **`0`** | `0.00221` |
| Zero-SFU `Int-SiLU` (Q10 SMEM LUT) | — | **`0`** | `0.00268` |
| Zero-SFU `Int-LogSoftmax` (Q16 SMEM LUT) | — | **`0`** | `< 1e-5` nats |
| **Full 2-Layer Transformer LM (`D=2048, D_ff=4096, V=4096`)** | — | **`0` logits / `0` Q16 ULPs** | **`Step-0 KL = 0.000000`** |

### 2. Realized 3-GPU Native `s4.s4` Tensor Core Throughput (`bench_s4_tops.py`)

| Configuration (`M=4096, N=4096`) | RTX 3060 Ti (`sm_86`) | RTX 2080S (`sm_75`) | RTX 3080 (`sm_86`) | **3-GPU Aggregate** | **vs. FP16 / INT8** |
| :--- | ---: | ---: | ---: | ---: | :---: |
| FP16 (`FP32-acc`, `torch.mm`) | `51.4 TF` | `51.9 TF` | `99.4 TF` | `202.7 TF` | `1.00×` / `0.53×` |
| INT8 (`torch._int_mm`, `int32` out) | `98.5 TOPS` | `103.1 TOPS` | `184.2 TOPS` | `385.8 TOPS` | `1.90×` / `1.00×` |
| Native `s4` Dense `+4%` Hot (`int64` out, `K=4096`) | `134.2 TOPS` | `104.8 TOPS` | `270.5 TOPS` | **`509.5 TOPS`** | **`2.51×` / `1.32×`** |
| Native `s4` Mixed 2:4 Sparse `+4%` (`int64` out, `K=4096`) | `168.9 TOPS` | `104.8 TOPS` | `325.4 TOPS` | **`599.2 TOPS`** | **`2.96×` / `1.55×`** |
| Native `s4` Mixed 2:4 Sparse `+4%` (`int32` out, `K=4096`) | `200.5 TOPS` | `129.4 TOPS` | `412.3 TOPS` | **`742.2 TOPS`** | **`3.66×` / `1.92×`** |
| **MLP `down_proj` (`K=12288`) Sp2:4 `+4%` (`int64` superacc)** | **`201.6 TOPS`** (`4.05×`) | **`82.7 TOPS`** (`1.69×`) | **`421.4 TOPS`** (`4.22×`) | **`705.8 TOPS`** | **`3.55×` / `1.75×`** |

*Deterministic Nonlinearity Latency (`M=4096, D=4096` on RTX 3080): `Int-RMSNorm` = **`0.327 ms`** vs. PyTorch FP16 `0.702 ms` (**`2.15×` faster**); `Int-SiLU` = `0.211 ms`; `Int-LogSoftmax` = `0.318 ms`.*

### 3. Depth-Scaling Cross-Arch Drift Stress Test (`day2_rlvr_showdown.py`)

Comparing `RTX 2080 SUPER (sm_75, B=1)` vs. `RTX 3080 (sm_86, B=32)` on causal Transformers (`D=512, H=8, T=64`):

| Depth (`L`) | FP16 `Step-0 KL` | FP16 `max\|Δlogp\|` | `ZeroDrift s4.s4` `Step-0 KL` | `ZeroDrift` `max_q16_diff` |
| :---: | :---: | :---: | :---: | :---: |
| `L = 2` | `9.43e-07` | `5.91e-03` | **`0.000000`** | **`0` (BIT-EXACT)** |
| `L = 6` | `4.08e-06` (`4.3×`) | `1.19e-02` | **`0.000000`** | **`0` (BIT-EXACT)** |
| `L = 12` | `8.75e-06` (`9.3×`) | `1.77e-02` | **`0.000000`** | **`0` (BIT-EXACT)** |

### 4. Day-2 Live 3-GPU Verifiable Countdown-Arithmetic RLVR Showdown (`day2_rlvr_showdown.py`)

All three arms start from the **exact same shared SubLN SFT checkpoint** (`Logit Cosine(STE_shadow, ZeroDrift_int) = 0.99368`) and run concurrently across all 3 GPUs (`256` held-out Countdown problems, telemetry in [`results/day2_showdown_results.json`](results/day2_showdown_results.json)):

| Arm | Held-Out `pass@1` | Wall Time & 3-GPU Throughput | Cross-Arch `Step-0 KL` (`sm_75` vs `sm_86`) | `max_q16_diff` / `max\|Δlogp\|` |
| :--- | :---: | :---: | :---: | :---: |
| **Shared SubLN SFT Base** | `19.5%` (FP16) / `22.3%` (`s4 sp24`) | — | — | — |
| **Arm A: `FP16 GRPO`** (80 steps, `B=128`) | `27.3%` (`+7.8 pp`) | `19.13 s` (`6,422 tok/s`) | `8.62e-07` *(drifts every step)* | `max\|Δlp\| = 3.67e-02` |
| **Arm B: `ZeroDrift-IntRL`** (80 steps, `B=128`) | **`28.9%`** (`+6.6 pp`, **beats FP16!**) | `21.09 s` (`5,827 tok/s`) | **`0.000000` (ALL 80 steps)** | **`0` BIT-EXACT** (`sm_75 == sm_86`) |
| **Arm C: `BitPlane-QES`** (45 steps, **0 backprop**) | **`23.8%`** (`+1.5 pp` fwd-only) | `28.59 s` (**`87,039 tok/s`**, `13.6×` GRPO) | **`0.000000`** | **`0` BIT-EXACT**, `0` backward passes |

### 5. Day-3 Scale-Up: `44M–254M` Cross-Arch Drift Cascade & `63.5M` 4-Number Countdown RLVR (`day3_scale_up.py`)

#### 5a. Scaled Depth/Width Cross-Arch Drift & 64-Token Autoregressive Cascade (`D=1024, D_ff=2048, H=16, V=1024, T=128`)

Comparing `RTX 2080 SUPER (sm_75, B=1, KV-cached)` vs. `RTX 3080 (sm_86, B=32, 2:4 sparse, split-K=4)` (telemetry in [`results/day3_scale_up_results.json`](results/day3_scale_up_results.json)):

| Depth / Scale | FP16 `Step-0 KL` | FP16 `max\|Δlogp\|` | FP16 `max\|ρ-1\|` (GRPO Ratio Err) | FP16 Top-1 Flips | `ZeroDrift s4.s4` `KL` / `q16_diff` / Flips |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `L = 4` (`44.3M`) | `1.11e-04` | `0.138` nats | `3.7%` | `2 / 128` | **`0.000000` / `0` / `0`** |
| `L = 12` (`128.3M`) | `1.63e-03` | `0.478` nats | `18.3%` | `2 / 128` *(**`50/64` greedy cascade diverge**, first@14!)* | **`0.000000` / `0` / `0`** *(**`0/64` cascade diverge!**)* |
| `L = 24` (`254.1M`) | **`1.20e-02`** | **`1.229` nats** | **`46.4%`** *(breaks ±20% GRPO clip at Step 0!)* | **`11 / 128` (`8.6%`)** | **`0.000000` / `0` / `0`** |

*Day-3 Kernel Bit-Exactness Gate: Fused `O(1)`-memory `int_causal_attention` & direct zero-transpose `int_causal_attention_bthd` (`int32` vs `BHTD int64`, `sm_86 B=8 T=128` vs `sm_75 B=1` KV-cache) = **`0` diff**; fused `int_rmsnorm_slice_radix16` & fused GEMM `Q16 + residual` epilogue (`sm_86 sp24 sk=4` vs `sm_75 dense sk=1`) = **`0` diff**; `BitPlane-QES v2` Low-Rank `r=8` (`sm_86 sp24 sk=4` vs `sm_75 dense` vs CPU `int64`) = **`0` cross-arch / `0` antithetic symmetry / `0` CPU diff**.*

#### 5b. End-to-End Batched Full-Sequence Prefill Speed vs. PyTorch FP16 SDPA (RTX 3080, `B=32, T=128`, `M=4,096` Tokens)

| Model Config | PyTorch FP16 SDPA | `ZeroDrift s4 Sp2:4` (Fused BTHD) | **Speedup vs. FP16** | `sm_86` vs `sm_75` Diff |
| :--- | :---: | :---: | :---: | :---: |
| `12L × D=1024 × D_ff=2048` (`128.3M`) | `32.35 ms` (`126,612 tok/s`) | **`31.39 ms` (`130,475 tok/s`)** | **`1.03×`** *(2.67× over un-fused)* | **`0` (BIT-EXACT)** |
| `4L × D=2048 × D_ff=4096` (`169.9M`) | `28.13 ms` (`145,633 tok/s`) | **`22.20 ms` (`184,472 tok/s`)** | **`1.27×`** *(2.55× over un-fused)* | **`0` (BIT-EXACT)** |

#### 5c. Scaled `63.5M` (`6L × D=1024 × D_ff=2048`) 4-Number Countdown RLVR Showdown (`512` Held-Out Problems, `7`-Token Expressions)

All three arms initialize from the identical 950-step SubLN SFT checkpoint (`FP16 = 15.4%`, `ZeroDrift s4 Sp2:4 = 16.2%`, **`Logit Cosine(STE, ZeroDrift) = 0.99787`**):

| Arm (`63.5M` params) | Held-Out `pass@1` (512 Eval) | Train Reward | Wall Time & 3-GPU Throughput | Cross-Arch `Step-0 KL` | Highlights |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Arm A: `FP16 GRPO`** (80 steps, `B=128`) | `23.8%` (`+8.4 pp`) | `0.252 → 0.300` | `81.77 s` (`1,878 tok/s`) | `1.34e-06` (`max\|Δlp\| = 8.81e-02`) | Standard FP16 backprop |
| **Arm B: `ZeroDrift-IntRL`** (80 steps, `B=128`) | **`21.9%`** (`+5.7 pp`) | `0.221 →` **`0.310`** | **`34.25 s` (`4,485 tok/s`, `2.39×` faster!)** | **`0.000000`** (`q16_diff = 0`) | **`2.39×` faster than FP16 GRPO**, `sm_75 == sm_86` (`21.9% == 21.9%`) |
| **Arm C: `BitPlane-QES v2`** (75 steps, `r=4`, **0 backprop**) | `16.4%` (`+0.2 pp`; `r=8` `17.4%` / `+1.2 pp`) | `0.282` final | **`65.34 s` (`198,345 tok/s`, `105.6×` GRPO!)** | **`0.000000`** (`q16_diff = 0`) | **0 backprop, 0 FP32 master weights, 0 Adam**, **`193,748` surgical `2:4` support swaps** |

---

## Quickstart & Reproducibility

### Requirements
- Linux x86_64 with PyTorch (`>= 2.2`, CUDA enabled) and NVIDIA CUDA Toolkit (`nvcc >= 11.8`).
- One or more NVIDIA GPUs with native `s4.s4` Tensor Cores: **Turing (`sm_75`)** and/or **Ampere (`sm_80`, `sm_86`)**.

### Build & Run All Proofs

```bash
git clone https://github.com/xero00000/zerodrift-intrl.git
cd zerodrift-intrl

# 1. Build multi-architecture CUDA PTX extension (sm_75 + sm_80 + sm_86)
#    (Optionally set CUDA_HOME=/path/to/cuda or ZERODRIFT_CUDA_ARCHS="75,86")
python3 build.py

# 2. Day-1 Bit-Exactness Proof Gate (vs pure-CPU int64 + cross-arch sm_86 vs sm_75)
python3 prove_cross_arch_bitexact.py

# 3. Realized TOPS + Zero-SFU Integer Nonlinearity Benchmark across all visible GPUs
python3 bench_s4_tops.py

# 4. Day-2 Live 3-GPU RLVR Showdown + Depth-Scaling Drift Stress Test (requires >= 3 GPUs)
python3 day2_rlvr_showdown.py

# 5. Day-3 Scale-Up (44M-254M Drift Cascade + 63.5M 4-Number Countdown RLVR + BitPlane-QES v2)
python3 day3_scale_up.py
```

---

## Hardware Support & Honest Boundaries

| GPU Architecture | SM | Native `s4.s4` Dense MMA | Native `s4.s4` 2:4 Sparse MMA | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Turing** (RTX 20-series, T4, Quadro RTX) | `sm_75` | `mma.sync.m8n8k32.s4` | Emulated bit-identically via pruned dense `W_dense` | **Fully Supported & Verified** |
| **Ampere** (A100, RTX 30-series, A4000/A6000) | `sm_80`, `sm_86` | `mma.sync.m16n8k64.s4` | `mma.sp.sync.m16n8k128.s4` | **Fully Supported & Verified** |
| **Ada / Hopper** (RTX 40-series, H100/H200) | `sm_89`, `sm_90` | Removed from ISA | Removed from ISA | Out of scope (use `s8.s8` fallback) |
| **Blackwell** (RTX 50-series, B200) | `sm_100`, `sm_120` | Replaced by `NVFP4` (float) | `NVFP4` (non-associative float) | Out of scope for bit-exact integer `s4` |

See [`PAPER.md`](PAPER.md) for the complete mathematical formulation, kernel microarchitecture, ablation notes, and open research directions.

---

## Companion Projects

- [**Expert Streaming Engine (`ESE`)**](https://github.com/xero00000/expert-streaming-engine) — CUDA-Graph-native 3-tier MoE streaming, `TurboKV 3.0`, `FlashKV`, and `DoSA++` sparse attention inference engine.
- [**`ese-moe-trainer`**](https://github.com/xero00000/ese-moe-trainer) — Hardware-calibrated multi-GPU heterogeneous local MoE fine-tuning & RLVR trainer (`1,039 tok/s` on 40L `Qwen4-35B`).

## Citation

```bibtex
@misc{zerodrift_intrl_2026,
  title  = {ZeroDrift-IntRL and BitPlane-QES: Bit-Exact Heterogeneous RLVR and Zero-Backprop Evolutionary Optimization via Native s4.s4 Tensor Cores},
  author = {xero00000},
  year   = {2026},
  url    = {https://github.com/xero00000/zerodrift-intrl}
}
```
