"""
High-level Python API for ZeroDrift-IntRL + BitPlane-QES native s4.s4 Tensor Core ops.

Provides:
  - Native sm_75 (m8n8k32) & sm_86 (m16n8k64 dense, m16n8k128 2:4 sparse) s4.s4 -> .s64 GEMMs
  - Empirical Law 1 Asymmetric Hot-Mask 2nd Radix-16 Plane Linear layer
  - Empirical Law 1 2-Plane Radix-16 lm_head (Q=2 weight planes)
  - BitPlane-QES deterministic sub-LSB 16^-1 perturbation helper
  - 100% Deterministic Integer / Fixed-Point Nonlinearities (RMSNorm, SiLU, SwiGLU, LogSoftmax)
  - 2-Layer ZeroDrift Transformer LM for cross-architecture bit-exactness proof
  - Pure-CPU int64 reference implementations for ground-truth validation
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import s4_mma_ext


# ---------------------------------------------------------------------------
# Pure-CPU Ground-Truth Reference Functions (zero CUDA, 100% exact int64)
# ---------------------------------------------------------------------------

def cpu_pack_s4_dense(x_i8: torch.Tensor) -> torch.Tensor:
    """CPU reference pack: int8 [-8, 7] [R, C] -> uint8 [R, C/2]."""
    assert x_i8.dtype == torch.int8 and x_i8.dim() == 2 and x_i8.size(1) % 2 == 0
    x = x_i8.to(torch.int16)
    lo = x[:, 0::2] & 0x0F
    hi = (x[:, 1::2] & 0x0F) << 4
    return (lo | hi).to(torch.uint8).contiguous()


def cpu_unpack_s4_dense(x_u8: torch.Tensor) -> torch.Tensor:
    """CPU reference unpack: uint8 [R, C/2] -> int8 [-8, 7] [R, C]."""
    assert x_u8.dtype == torch.uint8 and x_u8.dim() == 2
    R, C2 = x_u8.shape
    u = x_u8.to(torch.int16)
    lo = u & 0x0F
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = (u >> 4) & 0x0F
    hi = torch.where(hi >= 8, hi - 16, hi)
    out = torch.empty((R, C2 * 2), dtype=torch.int8)
    out[:, 0::2] = lo.to(torch.int8)
    out[:, 1::2] = hi.to(torch.int8)
    return out


def cpu_prune_4_8_pairwise(W_i8: torch.Tensor) -> torch.Tensor:
    """Exact CPU reference for pair-wise 4:8 (2:4 over bytes) pruning matching pack_s4_sparse_24."""
    assert W_i8.dtype == torch.int8 and W_i8.dim() == 2
    N, K = W_i8.shape
    assert N % 16 == 0 and K % 128 == 0
    w = W_i8.clamp(-8, 7).view(N, K // 8, 4, 2).to(torch.int32)
    scores = w.abs().sum(dim=-1)  # [N, K//8, 4]
    # Deterministic top-2 with lower-index tie break: subtract tiny tie-break epsilon scaled by pair idx
    # Specifically: score_adj = score * 8 + (3 - pair_idx)
    pair_idx = torch.arange(4, dtype=torch.int32).view(1, 1, 4)
    key = scores * 8 + (3 - pair_idx)
    top2 = key.topk(2, dim=-1).indices  # [N, K//8, 2]
    mask = torch.zeros((N, K // 8, 4), dtype=torch.bool)
    mask.scatter_(-1, top2, True)
    pruned = torch.where(mask.unsqueeze(-1), w, torch.zeros_like(w))
    return pruned.view(N, K).to(torch.int8).contiguous()


def cpu_matmul_i64(X_i8: torch.Tensor, W_i8: torch.Tensor) -> torch.Tensor:
    """Pure-CPU exact int64 matmul: X[M, K] @ W[N, K]^T -> int64[M, N]."""
    return torch.matmul(X_i8.to(torch.int64), W_i8.to(torch.int64).t())


def cpu_slice_radix16_hot(
    X_i32: torch.Tensor, hot_group_idx: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU reference for Radix-16 hot-mask bit-plane slicing (returns int8 X0, X1_hot)."""
    M, K = X_i32.shape
    num_g = K // 8
    is_hot = torch.zeros(num_g, dtype=torch.bool)
    is_hot[hot_group_idx.to(torch.long)] = True
    is_hot_ch = is_hot.repeat_interleave(8).view(1, K)

    xc_hot = X_i32.clamp(-128, 119)
    x1_all = ((xc_hot + 8) >> 4).clamp(-8, 7)
    x0_hot = xc_hot - (x1_all << 4)
    x0_cold = X_i32.clamp(-8, 7)
    X0 = torch.where(is_hot_ch, x0_hot, x0_cold).to(torch.int8)

    # Gather X1_hot in 8-channel groups
    x1_groups = x1_all.view(M, num_g, 8)
    X1_hot = x1_groups[:, hot_group_idx.to(torch.long), :].reshape(M, -1).to(torch.int8)
    return X0, X1_hot


# ---------------------------------------------------------------------------
# Device capability helper & unified MMA dispatch
# ---------------------------------------------------------------------------

def get_device_sm(device: torch.device) -> Tuple[int, int]:
    return torch.cuda.get_device_capability(device)


def s4_gemm_dense_i64(
    X_packed: torch.Tensor,
    W_packed: torch.Tensor,
    mode: str = "auto",
    split_k: int = 1,
) -> torch.Tensor:
    """Native dense s4.s4 -> .s32 -> .s64 GEMM dispatching to sm_86 m16n8k64 or sm_75 m8n8k32."""
    if mode == "auto":
        major, minor = get_device_sm(X_packed.device)
        mode = "sm86_dense" if (major, minor) >= (8, 0) else "sm75_dense"
    if mode == "sm86_dense":
        return s4_mma_ext.s4_gemm_dense_sm86(X_packed, W_packed, split_k)
    elif mode == "sm75_dense":
        return s4_mma_ext.s4_gemm_dense_sm75(X_packed, W_packed, split_k)
    else:
        raise ValueError(f"Unknown dense mode: {mode}")


# ---------------------------------------------------------------------------
# Weight Containers (Supporting Both sm_86 2:4 Sparse & sm_75/sm_86 Dense)
# ---------------------------------------------------------------------------

@dataclass
class S4LinearWeight:
    """
    Holds identical pair-wise 4:8 sparse s4 weights in BOTH:
      - sm_86 compressed sparse format (W_comp, E_meta) for mma.sp.m16n8k128
      - exact pruned dense packed format (W_dense) for sm_75 m8n8k32 / sm_86 dense
    Plus optional hot-mask gathered slices (W_hot_comp, E_hot_meta, W_hot_dense)
    preserving exact 4:8 pair-wise sparsity across 8-channel hot groups!
    """
    N: int
    K: int
    W_dense: torch.Tensor                # [N, K/2] uint8 (pruned 4:8 sparse if sparse_24=True)
    W_comp: Optional[torch.Tensor]       # [N, K/4] uint8
    E_meta: Optional[torch.Tensor]       # [N/16, K/128, 32] int32
    sparse_24: bool = True
    # Cached hot-channel slices (updated whenever hot_group_idx changes)
    hot_group_idx: Optional[torch.Tensor] = None
    W_hot_dense: Optional[torch.Tensor] = None
    W_hot_comp: Optional[torch.Tensor] = None
    E_hot_meta: Optional[torch.Tensor] = None

    @classmethod
    def from_int8(
        cls,
        W_i8: torch.Tensor,
        device: torch.device,
        sparse_24: bool = True,
    ) -> "S4LinearWeight":
        N, K = W_i8.shape
        W_dev = W_i8.to(device=device, dtype=torch.int8).contiguous()
        if sparse_24:
            W_comp, E_meta, W_dense = s4_mma_ext.pack_s4_sparse_24(W_dev)
            return cls(N=N, K=K, W_dense=W_dense, W_comp=W_comp, E_meta=E_meta, sparse_24=True)
        else:
            W_dense = s4_mma_ext.pack_s4_dense(W_dev)
            return cls(N=N, K=K, W_dense=W_dense, W_comp=None, E_meta=None, sparse_24=False)

    def bind_hot_groups(self, hot_group_idx: torch.Tensor) -> None:
        """
        Pre-gather hot 8-channel groups into W_hot (exact 4:8 sparsity preserved!).
        Requires K_hot = len(hot_group_idx) * 8 to be a multiple of 128 when sparse_24=True.
        """
        hg = hot_group_idx.to(device=self.W_dense.device, dtype=torch.int32).contiguous()
        self.hot_group_idx = hg
        self.W_hot_dense = s4_mma_ext.gather_s4_groups(self.W_dense, hg)
        if self.sparse_24:
            # Because each 8-channel group already has <= 2 non-zero pairs, re-packing
            # W_hot_dense via pack_s4_sparse_24 is 100% LOSSLESS (preserves exact non-zero pairs)!
            W_hot_i8 = s4_mma_ext.unpack_s4_dense(self.W_hot_dense)
            W_hc, E_hm, W_hd_check = s4_mma_ext.pack_s4_sparse_24(W_hot_i8)
            self.W_hot_comp = W_hc
            self.E_hot_meta = E_hm
            self.W_hot_dense = W_hd_check
        else:
            self.W_hot_comp = None
            self.E_hot_meta = None


def s4_linear_i64(
    X0_packed: torch.Tensor,
    weight: S4LinearWeight,
    X1_hot_packed: Optional[torch.Tensor] = None,
    mode: str = "auto",
    split_k: int = 1,
    out_int32: bool = False,
    mul_q16: int = 0,
    out_rshift: int = 16,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Empirical Law 1 Asymmetric Hot-Mask 2nd Radix-16 Plane Linear Layer:
      Y_s64 = MMA_s4(X0, W0^T) + 16 * MMA_s4(X1_hot, W0_hot^T)
    Optional fused register epilogue:
      Y_out = ((Y_s64 * mul_q16 + (1 << (out_rshift - 1))) >> out_rshift) + residual
    Exact int64 (default) or exact int32 output across sm_86 sparse (m16n8k128),
    sm_86 dense (m16n8k64), and sm_75 dense (m8n8k32).
    """
    if mode == "auto":
        major, minor = get_device_sm(X0_packed.device)
        if (major, minor) >= (8, 0) and weight.sparse_24:
            mode = "sm86_sparse"
        elif (major, minor) >= (8, 0):
            mode = "sm86_dense"
        else:
            mode = "sm75_dense"

    use_hot = (X1_hot_packed is not None) and (X1_hot_packed.size(1) > 0)
    if mode == "sm86_sparse":
        assert weight.W_comp is not None and weight.E_meta is not None
        if use_hot:
            assert weight.W_hot_comp is not None and weight.E_hot_meta is not None
            return s4_mma_ext.s4_gemm_sparse_sm86(
                X0_packed, weight.W_comp, weight.E_meta, split_k,
                X1_hot_packed, weight.W_hot_comp, weight.E_hot_meta, out_int32,
                mul_q16, out_rshift, residual,
            )
        return s4_mma_ext.s4_gemm_sparse_sm86(
            X0_packed, weight.W_comp, weight.E_meta, split_k, None, None, None, out_int32,
            mul_q16, out_rshift, residual,
        )
    elif mode == "sm86_dense":
        if use_hot:
            assert weight.W_hot_dense is not None
            return s4_mma_ext.s4_gemm_dense_sm86(
                X0_packed, weight.W_dense, split_k, X1_hot_packed, weight.W_hot_dense, out_int32,
                mul_q16, out_rshift, residual,
            )
        return s4_mma_ext.s4_gemm_dense_sm86(
            X0_packed, weight.W_dense, split_k, None, None, out_int32,
            mul_q16, out_rshift, residual,
        )
    elif mode == "sm75_dense":
        if use_hot:
            assert weight.W_hot_dense is not None
            return s4_mma_ext.s4_gemm_dense_sm75(
                X0_packed, weight.W_dense, split_k, X1_hot_packed, weight.W_hot_dense, out_int32,
                mul_q16, out_rshift, residual,
            )
        return s4_mma_ext.s4_gemm_dense_sm75(
            X0_packed, weight.W_dense, split_k, None, None, out_int32,
            mul_q16, out_rshift, residual,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


def s4_lm_head_2plane_i64(
    X0_packed: torch.Tensor,
    W0: S4LinearWeight,
    W1: S4LinearWeight,
    X1_hot_packed: Optional[torch.Tensor] = None,
    mode: str = "auto",
    split_k: int = 1,
) -> torch.Tensor:
    """
    Empirical Law 1 2-Plane Radix-16 lm_head (Q=2 weight planes: W = W0 + 16*W1):
      Y_s64 = (X0 @ W0^T + 16 * X1_hot @ W0_hot^T)
            + 16 * (X0 @ W1^T + 16 * X1_hot @ W1_hot^T)
    100% exact int64 accumulation!
    """
    y0 = s4_linear_i64(X0_packed, W0, X1_hot_packed=X1_hot_packed, mode=mode, split_k=split_k)
    y1 = s4_linear_i64(X0_packed, W1, X1_hot_packed=X1_hot_packed, mode=mode, split_k=split_k)
    return s4_mma_ext.add_shifted_i64(y0, y1, 4, 1)


def qes_sub_lsb_linear_i64(
    X0_packed: torch.Tensor,
    weight: S4LinearWeight,
    seed: int,
    step: int,
    sign: int = 1,
    max_mag: int = 1,
    mode: str = "auto",
    split_k: int = 1,
) -> torch.Tensor:
    """
    BitPlane-QES Sub-LSB 16^-1 Perturbation Helper:
      Computes 16 * (X0 @ W0^T) + sign * (X0 @ E_eps^T) in exact int64,
      representing W_pert = W0 + sign * 16^-1 * E_eps!
    When weight.sparse_24 is True, E_eps shares weight.E_meta's exact 4:8 support
    so sm_86 2:4 sparse and sm_75 dense compute bit-for-bit identical ES rollouts!
    """
    dev_idx = X0_packed.device.index
    E_dense, E_comp = s4_mma_ext.qes_generate_perturbation_s4(
        weight.N,
        weight.K,
        int(seed),
        int(step),
        int(max_mag),
        int(dev_idx),
        weight.E_meta if weight.sparse_24 else None,
    )
    y_base = s4_linear_i64(X0_packed, weight, X1_hot_packed=None, mode=mode, split_k=split_k)

    if mode == "auto":
        major, minor = get_device_sm(X0_packed.device)
        if (major, minor) >= (8, 0) and weight.sparse_24:
            mode = "sm86_sparse"
        elif (major, minor) >= (8, 0):
            mode = "sm86_dense"
        else:
            mode = "sm75_dense"

    if mode == "sm86_sparse":
        y_eps = s4_mma_ext.s4_gemm_sparse_sm86(X0_packed, E_comp, weight.E_meta, split_k)
    elif mode == "sm86_dense":
        y_eps = s4_mma_ext.s4_gemm_dense_sm86(X0_packed, E_dense, split_k)
    else:
        y_eps = s4_mma_ext.s4_gemm_dense_sm75(X0_packed, E_dense, split_k)

    # 16 * y_base + sign * y_eps in exact int64
    y_base_x16 = y_base << 4
    return s4_mma_ext.add_shifted_i64(y_base_x16, y_eps, 0, 1 if sign >= 0 else -1)


# ---------------------------------------------------------------------------
# Empirical Law 1 Deterministic Integer EMA Hot-Channel Mask Builder
# ---------------------------------------------------------------------------

def select_ema_hot_groups(
    ema_group_scores_i64: torch.Tensor,
    K_hot: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pure-integer deterministic selection of top (K_hot // 8) 8-channel groups
    (tie-broken deterministically by lower group index).
    Returns:
      - hot_group_idx: int32 [K_hot // 8] (sorted ascending for coalesced gather)
      - is_hot_group:  uint8 [K // 8]
    """
    num_groups = ema_group_scores_i64.numel()
    n_hot_g = K_hot // 8
    assert K_hot % 8 == 0 and n_hot_g <= num_groups
    # Deterministic tie-breaking purely in int64 on CPU/GPU
    scores_cpu = ema_group_scores_i64.detach().to("cpu", dtype=torch.int64)
    order = sorted(range(num_groups), key=lambda g: (-int(scores_cpu[g].item()), g))
    chosen = sorted(order[:n_hot_g])
    hot_group_idx = torch.tensor(chosen, dtype=torch.int32)
    is_hot_group = torch.zeros(num_groups, dtype=torch.uint8)
    is_hot_group[hot_group_idx.to(torch.long)] = 1
    return hot_group_idx, is_hot_group


# ---------------------------------------------------------------------------
# 2-Layer ZeroDrift Transformer LM (Cross-Arch Bit-Exact Proof Model)
# ---------------------------------------------------------------------------

class ZeroDriftTransformerLayer:
    """
    Single Transformer block with 100% deterministic integer math:
      - Deterministic Integer RMSNorm (zero float SFUs)
      - Q/K/V/O Linear projections (with 4% EMA hot-mask 2nd Radix-16 plane)
      - Deterministic Integer SwiGLU MLP (gate, up, int_swiglu, down) with 4% hot-mask 2nd plane
      - Exact int64 residual stream
    Note: Operates token-independently on [B, D] (decoding / per-token prefill step) so
    batch row [0] of B=16 on sm_86 sparse is mathematically identical to B=1 on sm_75 dense!
    """
    def __init__(
        self,
        D: int,
        D_ff: int,
        K_hot_d: int,
        K_hot_ff: int,
        params: dict,
        device: torch.device,
        sparse_24: bool = True,
    ):
        self.D = D
        self.D_ff = D_ff
        self.device = device

        self.gamma1 = params["gamma1"].to(device=device, dtype=torch.int32).contiguous()
        self.gamma2 = params["gamma2"].to(device=device, dtype=torch.int32).contiguous()

        self.hot_idx_d = params["hot_idx_d"].to(device=device, dtype=torch.int32).contiguous()
        self.is_hot_d = params["is_hot_d"].to(device=device, dtype=torch.uint8).contiguous()
        self.hot_idx_ff = params["hot_idx_ff"].to(device=device, dtype=torch.int32).contiguous()
        self.is_hot_ff = params["is_hot_ff"].to(device=device, dtype=torch.uint8).contiguous()

        self.wq = S4LinearWeight.from_int8(params["wq"], device, sparse_24=sparse_24)
        self.wk = S4LinearWeight.from_int8(params["wk"], device, sparse_24=sparse_24)
        self.wv = S4LinearWeight.from_int8(params["wv"], device, sparse_24=sparse_24)
        self.wo = S4LinearWeight.from_int8(params["wo"], device, sparse_24=sparse_24)
        self.w_gate = S4LinearWeight.from_int8(params["w_gate"], device, sparse_24=sparse_24)
        self.w_up = S4LinearWeight.from_int8(params["w_up"], device, sparse_24=sparse_24)
        self.w_down = S4LinearWeight.from_int8(params["w_down"], device, sparse_24=sparse_24)

        for w in (self.wq, self.wk, self.wv, self.wo, self.w_gate, self.w_up):
            w.bind_hot_groups(self.hot_idx_d)
        self.w_down.bind_hot_groups(self.hot_idx_ff)

    def forward(
        self,
        h_i64: torch.Tensor,
        mode: str = "auto",
        split_k: int = 1,
    ) -> torch.Tensor:
        # 1. Pre-Attention Deterministic Integer RMSNorm -> Q4/Q5 integer scale (~[-40, +40] for hot channels)
        x_norm = s4_mma_ext.int_rmsnorm(h_i64, self.gamma1, eps_int=1, out_rshift=20)
        x0, x1_hot = s4_mma_ext.slice_radix16_hot_planes(x_norm, self.hot_idx_d, self.is_hot_d)

        # 2. Q, K, V projections (exact int64) + deterministic integer gated self-mixing -> O projection
        q = s4_linear_i64(x0, self.wq, X1_hot_packed=x1_hot, mode=mode, split_k=split_k)
        k = s4_linear_i64(x0, self.wk, X1_hot_packed=x1_hot, mode=mode, split_k=split_k)
        v = s4_linear_i64(x0, self.wv, X1_hot_packed=x1_hot, mode=mode, split_k=split_k)

        # Deterministic integer attention mixing (single-token self-gate via exact integer SiLU(q+k) * v)
        attn_act = s4_mma_ext.int_swiglu(q + k, v, in_rshift=6, out_rshift=16)
        a0, a1_hot = s4_mma_ext.slice_radix16_hot_planes(attn_act, self.hot_idx_d, self.is_hot_d)
        o = s4_linear_i64(a0, self.wo, X1_hot_packed=a1_hot, mode=mode, split_k=split_k)

        # Exact int64 residual connection
        h_i64 = h_i64 + o

        # 3. Pre-MLP Deterministic Integer RMSNorm
        m_norm = s4_mma_ext.int_rmsnorm(h_i64, self.gamma2, eps_int=1, out_rshift=20)
        m0, m1_hot = s4_mma_ext.slice_radix16_hot_planes(m_norm, self.hot_idx_d, self.is_hot_d)

        # 4. SwiGLU MLP (gate + up + deterministic int_swiglu + down)
        gate = s4_linear_i64(m0, self.w_gate, X1_hot_packed=m1_hot, mode=mode, split_k=split_k)
        up = s4_linear_i64(m0, self.w_up, X1_hot_packed=m1_hot, mode=mode, split_k=split_k)
        mlp_act = s4_mma_ext.int_swiglu(gate, up, in_rshift=6, out_rshift=16)
        u0, u1_hot = s4_mma_ext.slice_radix16_hot_planes(mlp_act, self.hot_idx_ff, self.is_hot_ff)
        down = s4_linear_i64(u0, self.w_down, X1_hot_packed=u1_hot, mode=mode, split_k=split_k)

        return h_i64 + down


class ZeroDriftTwoLayerLM:
    """
    Full 2-Layer ZeroDrift Transformer + 2-Plane Radix-16 lm_head + Deterministic Integer LogSoftmax.
    """
    def __init__(
        self,
        D: int,
        D_ff: int,
        V: int,
        K_hot_d: int,
        K_hot_ff: int,
        params: dict,
        device: torch.device,
        sparse_24: bool = True,
    ):
        self.device = device
        self.layers = [
            ZeroDriftTransformerLayer(D, D_ff, K_hot_d, K_hot_ff, params["layers"][i], device, sparse_24=sparse_24)
            for i in range(2)
        ]
        self.gamma_f = params["gamma_f"].to(device=device, dtype=torch.int32).contiguous()
        self.hot_idx_f = params["hot_idx_f"].to(device=device, dtype=torch.int32).contiguous()
        self.is_hot_f = params["is_hot_f"].to(device=device, dtype=torch.uint8).contiguous()

        # Empirical Law 1: 2-plane Radix-16 lm_head (Q=2 weight planes: W0 + 16*W1)
        self.lm_head_w0 = S4LinearWeight.from_int8(params["lm_w0"], device, sparse_24=sparse_24)
        self.lm_head_w1 = S4LinearWeight.from_int8(params["lm_w1"], device, sparse_24=sparse_24)
        self.lm_head_w0.bind_hot_groups(self.hot_idx_f)
        self.lm_head_w1.bind_hot_groups(self.hot_idx_f)

    def forward_logprobs(
        self,
        h0_i64: torch.Tensor,
        mode: str = "auto",
        split_k: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = h0_i64.to(device=self.device, dtype=torch.int64).contiguous()
        for layer in self.layers:
            h = layer.forward(h, mode=mode, split_k=split_k)
        h_norm = s4_mma_ext.int_rmsnorm(h, self.gamma_f, eps_int=1, out_rshift=20)
        x0, x1_hot = s4_mma_ext.slice_radix16_hot_planes(h_norm, self.hot_idx_f, self.is_hot_f)
        logits_i64 = s4_lm_head_2plane_i64(
            x0, self.lm_head_w0, self.lm_head_w1, X1_hot_packed=x1_hot, mode=mode, split_k=split_k
        )
        logprobs_q16 = s4_mma_ext.int_logsoftmax(logits_i64, in_rshift=6)
        return logits_i64, logprobs_q16


def build_synthetic_2layer_params(
    D: int = 2048,
    D_ff: int = 4096,
    V: int = 4096,
    K_hot_d: int = 128,
    K_hot_ff: int = 256,
    seed: int = 20261223,
) -> dict:
    """Create deterministic synthetic int8 weights, Q12 gammas, and 4% EMA hot masks on CPU."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rand_s4(rows: int, cols: int) -> torch.Tensor:
        return torch.randint(-8, 8, (rows, cols), generator=g, dtype=torch.int8)

    def rand_gamma(dim: int) -> torch.Tensor:
        # Q12 around 1.0 (4096), range [3072, 5120]
        return torch.randint(3072, 5121, (dim,), generator=g, dtype=torch.int32)

    def rand_hot(K: int, K_hot: int):
        ema = torch.randint(0, 100000, (K // 8,), generator=g, dtype=torch.int64)
        return select_ema_hot_groups(ema, K_hot)

    layers = []
    for _ in range(2):
        hot_idx_d, is_hot_d = rand_hot(D, K_hot_d)
        hot_idx_ff, is_hot_ff = rand_hot(D_ff, K_hot_ff)
        layers.append({
            "gamma1": rand_gamma(D),
            "gamma2": rand_gamma(D),
            "hot_idx_d": hot_idx_d,
            "is_hot_d": is_hot_d,
            "hot_idx_ff": hot_idx_ff,
            "is_hot_ff": is_hot_ff,
            "wq": rand_s4(D, D),
            "wk": rand_s4(D, D),
            "wv": rand_s4(D, D),
            "wo": rand_s4(D, D),
            "w_gate": rand_s4(D_ff, D),
            "w_up": rand_s4(D_ff, D),
            "w_down": rand_s4(D, D_ff),
        })

    hot_idx_f, is_hot_f = rand_hot(D, K_hot_d)
    return {
        "layers": layers,
        "gamma_f": rand_gamma(D),
        "hot_idx_f": hot_idx_f,
        "is_hot_f": is_hot_f,
        "lm_w0": rand_s4(V, D),
        "lm_w1": rand_s4(V, D),
    }
