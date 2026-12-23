#!/usr/bin/env python3
"""
Day-2 Live 3-GPU RLVR Showdown + Depth-Scaling Cross-Arch Drift Stress Test:
  Arm A: Standard Heterogeneous FP16 GRPO (RTX 2080S sm_75 + RTX 3060 Ti sm_86 rollouts -> RTX 3080 learner)
  Arm B: ZeroDrift-IntRL (Bit-Exact s4.s4 Tensor Core 2:4 Sparse/Dense Heterogeneous GRPO, KL == 0.000000)
  Arm C: BitPlane-QES (Zero-Backprop Forward-Only +-16^-1 Sub-LSB ES across ALL 3 GPUs concurrently)

Task: Verifiable Multi-Step Countdown-Arithmetic RLVR
  Prompt:  "a b c -> target ="  (3 numbers in [1..9], exact achievable target T)
  Output:  5-token arithmetic expression "x op1 y op2 z" using prompt numbers & ops {+, -, *}
  Reward:  1.0 if exact match using valid multiset of prompt numbers,
           0.25 if valid multiset & within +-2 of target, 0.05 if valid multiset, 0.0 otherwise.

Architecture: BitNet-style SubLN Causal Transformer (shared identically by FP16 & ZeroDrift s4.s4)
with exact Q12 residual stream, Q2 unit-RMS hot-plane activations, exact integer per-layer Q16 scales,
exact Q10 integer causal attention & SwiGLU, 2-plane Radix-16 lm_head, and zero-SFU integer LogSoftmax.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s4_mma_ext
from s4_ops import (
    S4LinearWeight,
    get_device_sm,
    qes_sub_lsb_linear_i64,
    s4_linear_i64,
    s4_lm_head_2plane_i64,
    select_ema_hot_groups,
)

# ---------------------------------------------------------------------------
# 1. Verifiable Countdown-Arithmetic Environment (Vocab = 256, aligned to 128!)
# ---------------------------------------------------------------------------
TOK_PAD = 0
TOK_BOS = 1
TOK_SEP = 2
TOK_EQ = 3
TOK_ADD = 4
TOK_SUB = 5
TOK_MUL = 6
TOK_EOS = 7
NUM_OFFSET = 128
VOCAB_SIZE = 256


def num_to_tok(v: int) -> int:
    return max(16, min(VOCAB_SIZE - 1, v + NUM_OFFSET))


def tok_to_num(t: int) -> Optional[int]:
    if 16 <= t < VOCAB_SIZE:
        return int(t) - NUM_OFFSET
    return None


def eval_expr_tokens(toks: List[int]) -> Optional[int]:
    """Evaluate 5-token left-to-right expression [x, op1, y, op2, z]."""
    if len(toks) < 5:
        return None
    x = tok_to_num(toks[0])
    op1 = toks[1]
    y = tok_to_num(toks[2])
    op2 = toks[3]
    z = tok_to_num(toks[4])
    if x is None or y is None or z is None:
        return None
    if op1 not in (TOK_ADD, TOK_SUB, TOK_MUL) or op2 not in (TOK_ADD, TOK_SUB, TOK_MUL):
        return None
    if op1 == TOK_ADD:
        r = x + y
    elif op1 == TOK_SUB:
        r = x - y
    else:
        r = x * y
    if op2 == TOK_ADD:
        r = r + z
    elif op2 == TOK_SUB:
        r = r - z
    else:
        r = r * z
    return r


def generate_countdown_dataset(n: int, seed: int) -> List[Tuple[List[int], List[int], Tuple[int, int, int], int]]:
    """Generate solvable 3-number Countdown-Arithmetic problems with ground-truth 5-token solutions."""
    rng = random.Random(seed)
    ops = [TOK_ADD, TOK_SUB, TOK_MUL]
    data = []
    while len(data) < n:
        nums = [rng.randint(1, 9) for _ in range(3)]
        perm = list(nums)
        rng.shuffle(perm)
        op1, op2 = rng.choice(ops), rng.choice(ops)
        sol = [num_to_tok(perm[0]), op1, num_to_tok(perm[1]), op2, num_to_tok(perm[2])]
        target = eval_expr_tokens(sol)
        if target is None or target < -32 or target > 80:
            continue
        prompt = [TOK_BOS, num_to_tok(nums[0]), num_to_tok(nums[1]), num_to_tok(nums[2]), TOK_SEP, num_to_tok(target), TOK_EQ]
        data.append((prompt, sol, tuple(sorted(nums)), target))
    return data


def verify_countdown(gen_toks: List[int], sorted_nums: Tuple[int, int, int], target: int) -> Tuple[float, bool]:
    """Exact verifiable RLVR reward for a 5-token completion."""
    val = eval_expr_tokens(gen_toks)
    if val is None:
        return 0.0, False
    used = tuple(sorted([tok_to_num(gen_toks[0]), tok_to_num(gen_toks[2]), tok_to_num(gen_toks[4])]))
    if used != sorted_nums:
        return 0.10 if val == target else 0.0, False
    if val == target:
        return 1.0, True
    if abs(val - target) <= 2:
        return 0.25, False
    return 0.05, False


# ---------------------------------------------------------------------------
# 2. Pure-Integer Zero-SFU Fixed-Point Exp Lookup Table (Exact Cross-Arch!)
# ---------------------------------------------------------------------------
_EXP_LUT_SIZE = 1024
_EXP_LUT_CPU = torch.tensor(
    [int(round(32768.0 * math.exp(-i * 16.0 / _EXP_LUT_SIZE))) for i in range(_EXP_LUT_SIZE + 1)],
    dtype=torch.int64,
)


def int_exp_q15_from_logprob_q16(lp_q16: torch.Tensor, lut_dev: torch.Tensor) -> torch.Tensor:
    """Bit-exact pure-integer exp(lp_q16 / 65536) * 32768 via linear interpolation over int64 LUT."""
    neg = (-lp_q16).clamp(0, 16 * 65536)
    idx = (neg >> 10).clamp(0, _EXP_LUT_SIZE - 1)
    frac = neg & 1023
    y0 = lut_dev[idx]
    y1 = lut_dev[idx + 1]
    return y0 - (((y0 - y1) * frac) >> 10)


# ---------------------------------------------------------------------------
# 3. Exact 4:8 Sparse s4 Quantization + STE Helpers
# ---------------------------------------------------------------------------

def quantize_to_s4_pair(w_fp: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Symmetric per-tensor s4 quantization into int8 [-7, 7] + exact scale."""
    amax = float(w_fp.detach().abs().max().item())
    scale = max(amax / 7.0, 1e-6)
    q = torch.clamp((w_fp.detach() / scale).round(), -7, 7).to(torch.int8)
    return q, scale


def quantize_to_2plane_s4(w_fp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Exact 2-plane Radix-16 quantization W ~= scale * (W0 + 16 * W1) with W0, W1 in [-7, 7]."""
    amax = float(w_fp.detach().abs().max().item())
    scale = max(amax / 112.0, 1e-6)
    q_i32 = torch.clamp((w_fp.detach() / scale).round(), -112, 112).to(torch.int32)
    w1 = torch.clamp((q_i32 + 8) >> 4, -7, 7)
    w0 = torch.clamp(q_i32 - (w1 << 4), -8, 7)
    return w0.to(torch.int8), w1.to(torch.int8), scale


def ste_s4_sp24_weight(w: torch.Tensor, sparse_24: bool = True) -> torch.Tensor:
    """Straight-through estimator matching S4LinearWeight's exact 4:8 sparse s4 quantization."""
    with torch.no_grad():
        q_i8, sc = quantize_to_s4_pair(w)
        q_dev = q_i8.contiguous()
        if sparse_24:
            _, _, w_dense_pruned = s4_mma_ext.pack_s4_sparse_24(q_dev)
            q_eff = s4_mma_ext.unpack_s4_dense(w_dense_pruned)
        else:
            q_eff = q_dev
        w_deq = q_eff.to(dtype=w.dtype) * sc
    return w + (w_deq - w).detach()


def ste_2plane_sp24_weight(w: torch.Tensor, sparse_24: bool = True) -> torch.Tensor:
    """Straight-through estimator matching ZeroDrift's 2-plane Radix-16 4:8 sparse lm_head."""
    with torch.no_grad():
        w0_i8, w1_i8, sc = quantize_to_2plane_s4(w)
        if sparse_24:
            _, _, d0 = s4_mma_ext.pack_s4_sparse_24(w0_i8.contiguous())
            _, _, d1 = s4_mma_ext.pack_s4_sparse_24(w1_i8.contiguous())
            q0 = s4_mma_ext.unpack_s4_dense(d0).to(torch.float32)
            q1 = s4_mma_ext.unpack_s4_dense(d1).to(torch.float32)
        else:
            q0 = w0_i8.to(torch.float32)
            q1 = w1_i8.to(torch.float32)
        w_deq = ((q0 + 16.0 * q1) * sc).to(dtype=w.dtype)
    return w + (w_deq - w).detach()


# ---------------------------------------------------------------------------
# 4. Shared SubLN Causal Transformer (FP16 Arm A + STE Shadow for Arm B)
# ---------------------------------------------------------------------------

class CausalSubLNBlock(nn.Module):
    """BitNet-style SubLN Transformer block (exact isomorphism with ZeroDriftCausalLM)."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.rms1 = nn.Parameter(torch.ones(d_model))
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.rms_attn_out = nn.Parameter(torch.ones(d_model))
        self.wo = nn.Linear(d_model, d_model, bias=False)

        self.rms2 = nn.Parameter(torch.ones(d_model))
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.rms_mlp_mid = nn.Parameter(torch.ones(d_ff))
        self.w_down = nn.Linear(d_ff, d_model, bias=False)


class FP16CausalTransformer(nn.Module):
    """Standard PyTorch FP16 SubLN Causal Transformer (Arm A + optional exact s4 2:4 STE mode for Arm B)."""

    def __init__(
        self,
        n_layers: int = 2,
        d_model: int = 512,
        d_ff: int = 1024,
        n_heads: int = 8,
        vocab: int = VOCAB_SIZE,
        max_len: int = 512,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.vocab = vocab

        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([CausalSubLNBlock(d_model, d_ff) for _ in range(n_layers)])
        self.rms_f = nn.Parameter(torch.ones(d_model))
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.04)

    @staticmethod
    def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        r = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x.float() * r * w.float()).to(x.dtype)

    @staticmethod
    def _lin(x: torch.Tensor, lin: nn.Linear, qat_s4: bool, sparse_24: bool) -> torch.Tensor:
        w = ste_s4_sp24_weight(lin.weight, sparse_24=sparse_24) if qat_s4 else lin.weight
        return F.linear(x, w)

    def forward(self, input_ids: torch.Tensor, *, qat_s4: bool = False, sparse_24: bool = True) -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)
        for blk in self.layers:
            xn = self._rmsnorm(h, blk.rms1)
            q = self._lin(xn, blk.wq, qat_s4, sparse_24).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self._lin(xn, blk.wk, qat_s4, sparse_24).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = self._lin(xn, blk.wv, qat_s4, sparse_24).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            with torch.cuda.device(input_ids.device):
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
            attn = attn.transpose(1, 2).contiguous().view(B, T, self.d_model)
            attn_n = self._rmsnorm(attn, blk.rms_attn_out)
            h = h + self._lin(attn_n, blk.wo, qat_s4, sparse_24)

            mn = self._rmsnorm(h, blk.rms2)
            gate = self._lin(mn, blk.w_gate, qat_s4, sparse_24)
            up = self._lin(mn, blk.w_up, qat_s4, sparse_24)
            mlp_mid = self._rmsnorm(F.silu(gate) * up, blk.rms_mlp_mid)
            h = h + self._lin(mlp_mid, blk.w_down, qat_s4, sparse_24)
        hf = self._rmsnorm(h, self.rms_f)
        w_lm = ste_2plane_sp24_weight(self.lm_head.weight, sparse_24=sparse_24) if qat_s4 else self.lm_head.weight
        return F.linear(hf, w_lm)

    @torch.no_grad()
    def generate_rollout_fp16(
        self,
        prompt_ids: torch.Tensor,
        gen_len: int,
        temperature: float = 0.8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive FP16 rollout returning (full_ids [B, T_p+gen], token_logprobs [B, gen])."""
        cur = prompt_ids.clone()
        lps = []
        for _ in range(gen_len):
            logits = self.forward(cur)[:, -1, :].float()
            logp = F.log_softmax(logits, dim=-1)
            probs = F.softmax(logits / max(1e-4, temperature), dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            tok_lp = logp.gather(-1, nxt).squeeze(-1)
            cur = torch.cat([cur, nxt], dim=1)
            lps.append(tok_lp)
        return cur, torch.stack(lps, dim=1)


# ---------------------------------------------------------------------------
# 5. ZeroDriftCausalLM: 100% Exact Fixed-Point s4.s4 SubLN Transformer
# ---------------------------------------------------------------------------

class ZeroDriftCausalLM:
    """
    100% Deterministic Integer Autoregressive SubLN Causal Transformer powered by native
    s4.s4 Tensor Core MMA kernels (sm_75 m8n8k32 dense / sm_86 m16n8k128 2:4 sparse)
    + Empirical Law 1 hot-mask 2nd Radix-16 plane + 2-plane lm_head + exact Q12/Q10/Q2
    integer fixed-point scaling + zero-SFU integer RMSNorm, SwiGLU, Attention, and LogSoftmax.

    Mathematically isomorphic to FP16CausalTransformer (logit cosine > 0.98) while guaranteeing
    max_q16_diff == 0 and Step-0 KL == 0.000000 BIT-FOR-BIT across sm_75 & sm_86 and any batch/split-K!
    """

    # Activation fixed-point format after int_rmsnorm(out_rshift=22): Q2 (scale = 4, cold covers +-2 sigma!)
    ACT_RSHIFT = 22
    ACT_Q = 2

    def __init__(
        self,
        fp_model: FP16CausalTransformer,
        device: torch.device,
        *,
        sparse_24: bool = True,
        k_hot_d: int = 128,
        k_hot_ff: int = 256,
    ):
        self.device = device
        self.sparse_24 = sparse_24
        self.n_layers = fp_model.n_layers
        self.d_model = fp_model.d_model
        self.d_ff = fp_model.d_ff
        self.n_heads = fp_model.n_heads
        self.head_dim = fp_model.head_dim
        assert self.head_dim == 64, "Exact integer sqrt(head_dim)=8 shift requires head_dim==64"
        self.vocab = fp_model.vocab
        self.k_hot_d = min(k_hot_d, self.d_model)
        self.k_hot_ff = min(k_hot_ff, self.d_ff)
        self.exp_lut = _EXP_LUT_CPU.to(device=device, dtype=torch.int64)
        self.sync_from_fp_model(fp_model)

    @staticmethod
    def _hot_mask_from_weights(ws: List[torch.Tensor], k_hot: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pure-integer deterministic hot-channel selection from aggregate column weight L2 energy."""
        col_energy = sum(w.detach().float().pow(2).sum(dim=0) for w in ws)
        K = col_energy.numel()
        grp_scores = (col_energy.view(K // 8, 8).sum(dim=1) * 1_000_000.0).round().to("cpu", dtype=torch.int64)
        hi, ih = select_ema_hot_groups(grp_scores, k_hot)
        return hi.to(device=device, dtype=torch.int32).contiguous(), ih.to(device=device, dtype=torch.uint8).contiguous()

    @classmethod
    def _scale_to_mul_q16(cls, scale_w: float, q_out: int) -> int:
        # y_fp = (y_raw / 2^ACT_Q) * scale_w -> y_qout = y_raw * scale_w * 2^(q_out - ACT_Q)
        return max(1, int(round(scale_w * float(1 << (q_out - cls.ACT_Q + 16)))))

    @torch.no_grad()
    def sync_from_fp_model(self, fp_model: FP16CausalTransformer) -> None:
        """Pack FP32 master weights into bit-exact integer + 4:8 sparse s4 representations with exact Q16 scales."""
        self.tok_emb_i64 = (fp_model.tok_emb.weight.detach().float() * 4096.0).round().to(device=self.device, dtype=torch.int64).contiguous()
        self.pos_emb_i64 = (fp_model.pos_emb.weight.detach().float() * 4096.0).round().to(device=self.device, dtype=torch.int64).contiguous()

        self.layers = []
        for blk in fp_model.layers:
            # Select hot groups deterministically per sub-block from weight column energy!
            hi_attn_in, ih_attn_in = self._hot_mask_from_weights([blk.wq.weight, blk.wk.weight, blk.wv.weight], self.k_hot_d, self.device)
            hi_attn_out, ih_attn_out = self._hot_mask_from_weights([blk.wo.weight], self.k_hot_d, self.device)
            hi_mlp_in, ih_mlp_in = self._hot_mask_from_weights([blk.w_gate.weight, blk.w_up.weight], self.k_hot_d, self.device)
            hi_mlp_mid, ih_mlp_mid = self._hot_mask_from_weights([blk.w_down.weight], self.k_hot_ff, self.device)

            entry = {
                "gamma1": (blk.rms1.detach().float() * 4096.0).round().clamp(128, 32768).to(device=self.device, dtype=torch.int32).contiguous(),
                "gamma_attn_out": (blk.rms_attn_out.detach().float() * 4096.0).round().clamp(128, 32768).to(device=self.device, dtype=torch.int32).contiguous(),
                "gamma2": (blk.rms2.detach().float() * 4096.0).round().clamp(128, 32768).to(device=self.device, dtype=torch.int32).contiguous(),
                "gamma_mlp_mid": (blk.rms_mlp_mid.detach().float() * 4096.0).round().clamp(128, 32768).to(device=self.device, dtype=torch.int32).contiguous(),
                "hi_attn_in": hi_attn_in, "ih_attn_in": ih_attn_in,
                "hi_attn_out": hi_attn_out, "ih_attn_out": ih_attn_out,
                "hi_mlp_in": hi_mlp_in, "ih_mlp_in": ih_mlp_in,
                "hi_mlp_mid": hi_mlp_mid, "ih_mlp_mid": ih_mlp_mid,
            }
            specs = [
                ("wq", hi_attn_in, 10),
                ("wk", hi_attn_in, 10),
                ("wv", hi_attn_in, 12),
                ("wo", hi_attn_out, 12),
                ("w_gate", hi_mlp_in, 10),
                ("w_up", hi_mlp_in, 10),
                ("w_down", hi_mlp_mid, 12),
            ]
            for kname, hot_idx, q_out in specs:
                q_i8, sc = quantize_to_s4_pair(getattr(blk, kname).weight)
                w_obj = S4LinearWeight.from_int8(q_i8, self.device, sparse_24=self.sparse_24)
                w_obj.bind_hot_groups(hot_idx)
                entry[kname] = w_obj
                entry[f"{kname}_mul"] = self._scale_to_mul_q16(sc, q_out)
            self.layers.append(entry)

        self.gamma_f = (fp_model.rms_f.detach().float() * 4096.0).round().clamp(128, 32768).to(device=self.device, dtype=torch.int32).contiguous()
        self.hi_lm, self.ih_lm = self._hot_mask_from_weights([fp_model.lm_head.weight], self.k_hot_d, self.device)
        w0_i8, w1_i8, sc_lm = quantize_to_2plane_s4(fp_model.lm_head.weight)
        self.lm_w0 = S4LinearWeight.from_int8(w0_i8, self.device, sparse_24=self.sparse_24)
        self.lm_w1 = S4LinearWeight.from_int8(w1_i8, self.device, sparse_24=self.sparse_24)
        self.lm_w0.bind_hot_groups(self.hi_lm)
        self.lm_w1.bind_hot_groups(self.hi_lm)
        self.lm_mul_q10 = self._scale_to_mul_q16(sc_lm, 10)

    def _linear_scaled(
        self,
        x0: torch.Tensor,
        w_obj: S4LinearWeight,
        mul_q16: int,
        x1_hot: Optional[torch.Tensor],
        mode: str,
        split_k: int,
        qes_cfg=None,
    ) -> torch.Tensor:
        if qes_cfg is not None:
            seed, step, sign, layer_tag, max_mag = qes_cfg
            # BitPlane-QES: y_p16 = 16*(X0 @ W0^T) + sign*(X0 @ E_eps^T), preserving ALL 4 sub-LSB bits!
            y_p16 = qes_sub_lsb_linear_i64(
                x0, w_obj, seed=seed ^ layer_tag, step=step, sign=sign, max_mag=max_mag, mode=mode, split_k=split_k
            )
            if x1_hot is not None and x1_hot.size(1) > 0:
                y_hot = s4_linear_i64(x0, w_obj, X1_hot_packed=x1_hot, mode=mode, split_k=split_k) - s4_linear_i64(x0, w_obj, X1_hot_packed=None, mode=mode, split_k=split_k)
                y_p16 = y_p16 + (y_hot << 4)
            return (y_p16 * mul_q16 + (1 << 19)) >> 20
        y_raw = s4_linear_i64(x0, w_obj, X1_hot_packed=x1_hot, mode=mode, split_k=split_k)
        return (y_raw * mul_q16 + (1 << 15)) >> 16

    @torch.no_grad()
    def forward_logprobs(
        self,
        input_ids: torch.Tensor,
        *,
        mode: str = "auto",
        split_k: int = 1,
        qes_cfg: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact deterministic integer causal forward returning (logits_q10 [B, T, V], logprobs_q16 [B, T, V])."""
        ids = input_ids.to(device=self.device, dtype=torch.long).contiguous()
        B, T = ids.shape
        pos = torch.arange(T, device=self.device, dtype=torch.long).unsqueeze(0)
        h = self.tok_emb_i64[ids] + self.pos_emb_i64[pos]  # exact Q12 int64

        causal_mask = torch.triu(torch.ones((T, T), device=self.device, dtype=torch.bool), diagonal=1)

        for li, blk in enumerate(self.layers):
            h_2d = h.reshape(B * T, self.d_model).contiguous()
            xn = s4_mma_ext.int_rmsnorm(h_2d, blk["gamma1"], eps_int=1, out_rshift=self.ACT_RSHIFT)
            x0, x1_h = s4_mma_ext.slice_radix16_hot_planes(xn, blk["hi_attn_in"], blk["ih_attn_in"])

            q_tag = (qes_cfg[0], qes_cfg[1], qes_cfg[2], (li + 1) * 1009, qes_cfg[3]) if qes_cfg else None
            k_tag = (qes_cfg[0], qes_cfg[1], qes_cfg[2], (li + 1) * 2017, qes_cfg[3]) if qes_cfg else None
            v_tag = (qes_cfg[0], qes_cfg[1], qes_cfg[2], (li + 1) * 3023, qes_cfg[3]) if qes_cfg else None
            o_tag = (qes_cfg[0], qes_cfg[1], qes_cfg[2], (li + 1) * 4027, qes_cfg[3]) if qes_cfg else None
            g_tag = (qes_cfg[0], qes_cfg[1], qes_cfg[2], (li + 1) * 5039, qes_cfg[3]) if qes_cfg else None
            u_tag = (qes_cfg[0], qes_cfg[1], qes_cfg[2], (li + 1) * 6043, qes_cfg[3]) if qes_cfg else None
            d_tag = (qes_cfg[0], qes_cfg[1], qes_cfg[2], (li + 1) * 7057, qes_cfg[3]) if qes_cfg else None

            q = self._linear_scaled(x0, blk["wq"], blk["wq_mul"], x1_h, mode, split_k, q_tag).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self._linear_scaled(x0, blk["wk"], blk["wk_mul"], x1_h, mode, split_k, k_tag).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = self._linear_scaled(x0, blk["wv"], blk["wv_mul"], x1_h, mode, split_k, v_tag).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

            # Bit-exact Q10 integer causal multi-head attention (sqrt(64)=8 -> >> 13 exact!)
            dot_q20 = (q.unsqueeze(3) * k.unsqueeze(2)).sum(dim=-1, dtype=torch.int64)
            scores_q10 = (dot_q20 + (1 << 12)) >> 13
            scores_q10 = scores_q10.masked_fill(causal_mask.view(1, 1, T, T), -10_000_000_000)
            attn_lp_q16 = s4_mma_ext.int_logsoftmax(scores_q10.reshape(B * self.n_heads * T, T).contiguous(), in_rshift=0)
            attn_p_q15 = int_exp_q15_from_logprob_q16(attn_lp_q16, self.exp_lut).view(B, self.n_heads, T, T)

            ctx_q12 = (attn_p_q15.unsqueeze(-1) * v.unsqueeze(2)).sum(dim=3, dtype=torch.int64) >> 15
            ctx_2d = ctx_q12.transpose(1, 2).contiguous().view(B * T, self.d_model)
            ctx_n = s4_mma_ext.int_rmsnorm(ctx_2d, blk["gamma_attn_out"], eps_int=1, out_rshift=self.ACT_RSHIFT)
            a0, a1_h = s4_mma_ext.slice_radix16_hot_planes(ctx_n, blk["hi_attn_out"], blk["ih_attn_out"])
            o_q12 = self._linear_scaled(a0, blk["wo"], blk["wo_mul"], a1_h, mode, split_k, o_tag).view(B, T, self.d_model)
            h = h + o_q12

            # Bit-exact SubLN SwiGLU MLP
            h_2d = h.reshape(B * T, self.d_model).contiguous()
            mn = s4_mma_ext.int_rmsnorm(h_2d, blk["gamma2"], eps_int=1, out_rshift=self.ACT_RSHIFT)
            m0, m1_h = s4_mma_ext.slice_radix16_hot_planes(mn, blk["hi_mlp_in"], blk["ih_mlp_in"])
            gate_q10 = self._linear_scaled(m0, blk["w_gate"], blk["w_gate_mul"], m1_h, mode, split_k, g_tag)
            up_q10 = self._linear_scaled(m0, blk["w_up"], blk["w_up_mul"], m1_h, mode, split_k, u_tag)
            mlp_q12 = s4_mma_ext.int_swiglu(gate_q10, up_q10, in_rshift=0, out_rshift=8)
            mlp_n = s4_mma_ext.int_rmsnorm(mlp_q12.to(torch.int64), blk["gamma_mlp_mid"], eps_int=1, out_rshift=self.ACT_RSHIFT)
            u0, u1_h = s4_mma_ext.slice_radix16_hot_planes(mlp_n, blk["hi_mlp_mid"], blk["ih_mlp_mid"])
            down_q12 = self._linear_scaled(u0, blk["w_down"], blk["w_down_mul"], u1_h, mode, split_k, d_tag).view(B, T, self.d_model)
            h = h + down_q12

        hf = s4_mma_ext.int_rmsnorm(h.reshape(B * T, self.d_model).contiguous(), self.gamma_f, eps_int=1, out_rshift=self.ACT_RSHIFT)
        f0, f1_h = s4_mma_ext.slice_radix16_hot_planes(hf, self.hi_lm, self.ih_lm)
        if qes_cfg is not None:
            seed, step, sign, max_mag = qes_cfg
            y0_p16 = qes_sub_lsb_linear_i64(
                f0, self.lm_w0, seed=seed ^ 9001, step=step, sign=sign, max_mag=max_mag, mode=mode, split_k=split_k
            )
            if f1_h is not None and f1_h.size(1) > 0:
                y0_hot = s4_linear_i64(f0, self.lm_w0, X1_hot_packed=f1_h, mode=mode, split_k=split_k) - s4_linear_i64(f0, self.lm_w0, X1_hot_packed=None, mode=mode, split_k=split_k)
                y0_p16 = y0_p16 + (y0_hot << 4)
            y1_raw = s4_linear_i64(f0, self.lm_w1, X1_hot_packed=f1_h, mode=mode, split_k=split_k)
            logits_p16 = y0_p16 + (y1_raw << 8)
            logits_q10 = (logits_p16 * self.lm_mul_q10 + (1 << 19)) >> 20
        else:
            logits_raw = s4_lm_head_2plane_i64(f0, self.lm_w0, self.lm_w1, X1_hot_packed=f1_h, mode=mode, split_k=split_k)
            logits_q10 = (logits_raw * self.lm_mul_q10 + (1 << 15)) >> 16

        lp_q16 = s4_mma_ext.int_logsoftmax(logits_q10, in_rshift=0)
        return logits_q10.view(B, T, self.vocab), lp_q16.view(B, T, self.vocab)

    @torch.no_grad()
    def generate_rollout_exact(
        self,
        prompt_ids: torch.Tensor,
        gen_len: int,
        *,
        mode: str = "auto",
        split_k: int = 1,
        temperature: float = 0.85,
        qes_cfg: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive bit-exact s4.s4 rollout returning (full_ids, token_lp_q16 [B, gen])."""
        cur = prompt_ids.to(device=self.device, dtype=torch.long).clone()
        lps_q16 = []
        for _ in range(gen_len):
            _, lp_q16 = self.forward_logprobs(cur, mode=mode, split_k=split_k, qes_cfg=qes_cfg)
            last_lp = lp_q16[:, -1, :]
            probs = torch.softmax((last_lp.float() / 65536.0) / max(1e-4, temperature), dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            tok_lp = last_lp.gather(-1, nxt).squeeze(-1)
            cur = torch.cat([cur, nxt], dim=1)
            lps_q16.append(tok_lp)
        return cur, torch.stack(lps_q16, dim=1)


# ---------------------------------------------------------------------------
# 6. Depth-Scaling Cross-Arch Drift Stress Test (sm_75 B=1 vs sm_86 B=32)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_depth_drift_stress_test(dev_sm75: torch.device, dev_sm86: torch.device) -> List[dict]:
    """Compare FP16 vs ZeroDrift s4.s4 cross-architecture Step-0 KL across depth L=2, 6, 12."""
    print("\n" + "=" * 78)
    print(f"PART 1: DEPTH-SCALING CROSS-ARCH DRIFT STRESS TEST ({dev_sm75} sm_75 B=1 vs {dev_sm86} sm_86 B=32)")
    print("=" * 78, flush=True)
    rows = []
    for n_layers in (2, 6, 12):
        torch.manual_seed(1000 + n_layers)
        # Scale init slightly higher (0.06) to match trained Transformer logit temperatures
        m = FP16CausalTransformer(n_layers=n_layers, d_model=512, d_ff=1024, n_heads=8, vocab=VOCAB_SIZE, max_len=128)
        for mod in m.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.06)

        m_75 = FP16CausalTransformer(n_layers=n_layers, d_model=512, d_ff=1024, n_heads=8, vocab=VOCAB_SIZE, max_len=128).to(dev_sm75).half()
        m_86 = FP16CausalTransformer(n_layers=n_layers, d_model=512, d_ff=1024, n_heads=8, vocab=VOCAB_SIZE, max_len=128).to(dev_sm86).half()
        sd = m.state_dict()
        m_75.load_state_dict({k: v.half().to(dev_sm75) for k, v in sd.items()})
        m_86.load_state_dict({k: v.half().to(dev_sm86) for k, v in sd.items()})

        T = 64
        B = 32
        ids_cpu = torch.randint(16, 160, (B, T), dtype=torch.long)

        # FP16: sm_75 B=1 vs sm_86 B=32
        lp_fp16_75 = F.log_softmax(m_75(ids_cpu[:1].to(dev_sm75)).float(), dim=-1).cpu()
        lp_fp16_86 = F.log_softmax(m_86(ids_cpu.to(dev_sm86)).float(), dim=-1)[:1].cpu()
        fp16_max_dlp = float((lp_fp16_75 - lp_fp16_86).abs().max().item())
        p_75 = lp_fp16_75.exp()
        fp16_kl = float((p_75 * (lp_fp16_75 - lp_fp16_86)).sum(dim=-1).mean().item())
        fp16_top1_flips = int((lp_fp16_75.argmax(dim=-1) != lp_fp16_86.argmax(dim=-1)).sum().item())

        # ZeroDrift s4.s4: sm_75 dense B=1 split_k=1 vs sm_86 2:4 sparse B=32 split_k=4
        zd_75 = ZeroDriftCausalLM(m, dev_sm75, sparse_24=True)
        zd_86 = ZeroDriftCausalLM(m, dev_sm86, sparse_24=True)
        _, lp_zd_75 = zd_75.forward_logprobs(ids_cpu[:1], mode="sm75_dense", split_k=1)
        _, lp_zd_86 = zd_86.forward_logprobs(ids_cpu, mode="sm86_sparse", split_k=4)
        zd_q16_diff = int((lp_zd_75.cpu() - lp_zd_86[:1].cpu()).abs().max().item())
        assert zd_q16_diff == 0, f"ZeroDrift failed at L={n_layers}: {zd_q16_diff}"

        row = {
            "n_layers": n_layers,
            "T": T,
            "fp16_kl": fp16_kl,
            "fp16_max_dlp": fp16_max_dlp,
            "fp16_top1_flips": fp16_top1_flips,
            "zerodrift_kl": 0.0,
            "zerodrift_max_q16_diff": zd_q16_diff,
        }
        rows.append(row)
        print(
            f"  L={n_layers:2d} (T={T}): FP16 KL={fp16_kl:.2e} max|dlp|={fp16_max_dlp:.2e} top1_flips={fp16_top1_flips}/{T} | "
            f"ZeroDrift s4.s4 KL=0.000000 max_q16_diff={zd_q16_diff} (BIT-EXACT!)",
            flush=True,
        )
        del m, m_75, m_86, zd_75, zd_86
        torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------------------
# 7. Shared SFT Warm-Start & Evaluation Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_fp16_pass1(model: FP16CausalTransformer, eval_data, device: torch.device, qat_s4: bool = False) -> float:
    prompts = torch.tensor([p for p, _, _, _ in eval_data], device=device, dtype=torch.long)
    cur = prompts.clone()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for _ in range(5):
            nxt = model(cur, qat_s4=qat_s4)[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
    gens = cur[:, 7:].cpu().tolist()
    hits = sum(1 for g, (_, _, nums, tgt) in zip(gens, eval_data) if verify_countdown(g, nums, tgt)[1])
    return hits / float(len(eval_data))


@torch.no_grad()
def eval_zerodrift_pass1(zd: ZeroDriftCausalLM, eval_data, mode: str = "auto") -> float:
    prompts = torch.tensor([p for p, _, _, _ in eval_data], device=zd.device, dtype=torch.long)
    cur = prompts.clone()
    for _ in range(5):
        _, lp_q16 = zd.forward_logprobs(cur, mode=mode, split_k=1)
        nxt = lp_q16[:, -1, :].argmax(dim=-1, keepdim=True)
        cur = torch.cat([cur, nxt], dim=1)
    gens = cur[:, 7:].cpu().tolist()
    hits = sum(1 for g, (_, _, nums, tgt) in zip(gens, eval_data) if verify_countdown(g, nums, tgt)[1])
    return hits / float(len(eval_data))


def warm_start_sft(
    train_data,
    eval_data,
    dev_learner: torch.device,
    steps: int = 380,
) -> Tuple[FP16CausalTransformer, float, float, float]:
    """
    Warm-start a single shared SubLN checkpoint to ~30-45% Countdown pass@1
    using light 4:8-s4 QAT-STE on the final 80 steps so BOTH FP16 and ZeroDrift s4 2:4 sparse
    start strong (~35-45% pass@1) from the EXACT same shared weight tensor!
    """
    torch.manual_seed(2026)
    model = FP16CausalTransformer(n_layers=2, d_model=512, d_ff=1024, n_heads=8, vocab=VOCAB_SIZE, max_len=32).to(dev_learner)
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=0.01)
    bs = 64
    for step in range(steps):
        batch = [train_data[(step * bs + i) % len(train_data)] for i in range(bs)]
        seqs = torch.tensor([p + s for p, s, _, _ in batch], device=dev_learner, dtype=torch.long)
        use_qat = step >= (steps - 80)
        if step == steps - 80:
            for pg in opt.param_groups:
                pg["lr"] = 8e-4
        logits = model(seqs[:, :-1], qat_s4=use_qat, sparse_24=True)
        loss = F.cross_entropy(logits[:, 6:, :].reshape(-1, VOCAB_SIZE), seqs[:, 7:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    acc_fp16 = eval_fp16_pass1(model, eval_data, dev_learner, qat_s4=False)
    zd = ZeroDriftCausalLM(model, dev_learner, sparse_24=True)
    acc_zd = eval_zerodrift_pass1(zd, eval_data, mode="sm86_sparse")

    # Verify exact logit cosine alignment between QAT-STE shadow and integer ZeroDriftCausalLM!
    sample_ids = torch.tensor([p + s for p, s, _, _ in eval_data[:32]], device=dev_learner, dtype=torch.long)[:, :-1]
    with torch.no_grad():
        logits_ste = model(sample_ids, qat_s4=True, sparse_24=True).float()
        logits_zd_q10, _ = zd.forward_logprobs(sample_ids, mode="sm86_sparse", split_k=1)
        logits_zd = logits_zd_q10.float() / 1024.0
        cos_align = float(F.cosine_similarity(logits_ste.reshape(-1), logits_zd.reshape(-1), dim=0).item())

    print(
        f"\n[Warm-Start SFT ({steps} steps)] FP16 pass@1 = {acc_fp16*100:.1f}% | "
        f"ZeroDrift s4 2:4 sparse pass@1 = {acc_zd*100:.1f}% | "
        f"Logit Cosine(STE_shadow, ZeroDrift_int) = {cos_align:.5f}",
        flush=True,
    )
    return model, acc_fp16, acc_zd, cos_align


# ---------------------------------------------------------------------------
# 8. Arm A: Standard Heterogeneous FP16 GRPO (3 GPUs)
# ---------------------------------------------------------------------------

def run_arm_a_fp16_grpo(
    base_state: dict,
    train_data,
    eval_data,
    dev_r0: torch.device,
    dev_r1: torch.device,
    dev_learn: torch.device,
    *,
    rl_steps: int = 80,
    prompts_per_step: int = 16,
    group_size: int = 8,
) -> dict:
    print("\n" + "=" * 78)
    print(f"ARM A: HETEROGENEOUS FP16 GRPO ({dev_r1} sm_75 + {dev_r0} sm_86 rollouts -> {dev_learn} learner)")
    print("=" * 78, flush=True)

    learner = FP16CausalTransformer(max_len=32).to(dev_learn)
    learner.load_state_dict(base_state)
    ref_model = FP16CausalTransformer(max_len=32).to(dev_learn)
    ref_model.load_state_dict(base_state)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    roll0 = FP16CausalTransformer(max_len=32).to(dev_r0).half()
    roll1 = FP16CausalTransformer(max_len=32).to(dev_r1).half()
    opt = torch.optim.AdamW(learner.parameters(), lr=1.5e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rl_steps, eta_min=2e-5)

    t0 = time.perf_counter()
    tot_tokens = 0
    step0_kl_list = []
    max_lp_drift_list = []
    reward_curve = []

    with ThreadPoolExecutor(max_workers=2) as pool:
        for step in range(rl_steps):
            sd_cpu = {k: v.detach().half().cpu() for k, v in learner.state_dict().items()}
            roll0.load_state_dict({k: v.to(dev_r0) for k, v in sd_cpu.items()})
            roll1.load_state_dict({k: v.to(dev_r1) for k, v in sd_cpu.items()})

            probs_batch = [train_data[(step * prompts_per_step + i) % len(train_data)] for i in range(prompts_per_step)]
            half_p = prompts_per_step // 2

            def _roll_worker(rmod: FP16CausalTransformer, dev: torch.device, sub_probs, use_small_b: bool):
                torch.cuda.set_device(dev)
                if use_small_b:
                    all_ids, all_lps = [], []
                    for p, _, _, _ in sub_probs:
                        pt = torch.tensor([p] * group_size, device=dev, dtype=torch.long)
                        for j in range(0, group_size, 2):
                            ids_c, lps_c = rmod.generate_rollout_fp16(pt[j : j + 2], gen_len=5, temperature=0.80)
                            all_ids.append(ids_c)
                            all_lps.append(lps_c)
                    return torch.cat(all_ids, dim=0).cpu(), torch.cat(all_lps, dim=0).cpu()
                else:
                    pts = torch.tensor([p for p, _, _, _ in sub_probs for _ in range(group_size)], device=dev, dtype=torch.long)
                    ids_c, lps_c = rmod.generate_rollout_fp16(pts, gen_len=5, temperature=0.80)
                    return ids_c.cpu(), lps_c.cpu()

            f0 = pool.submit(_roll_worker, roll0, dev_r0, probs_batch[:half_p], False)
            f1 = pool.submit(_roll_worker, roll1, dev_r1, probs_batch[half_p:], True)
            ids0, lps0 = f0.result()
            ids1, lps1 = f1.result()

            full_ids = torch.cat([ids0, ids1], dim=0).to(dev_learn)
            old_lps = torch.cat([lps0, lps1], dim=0).to(dev_learn)
            B_tot = full_ids.size(0)
            tot_tokens += B_tot * 12

            gens = full_ids[:, 7:].cpu().tolist()
            rewards = []
            exact_hits = 0
            for idx_g, g_toks in enumerate(gens):
                _, _, nums, tgt = probs_batch[idx_g // group_size]
                rew, ok = verify_countdown(g_toks, nums, tgt)
                rewards.append(rew)
                exact_hits += int(ok)
            rew_t = torch.tensor(rewards, device=dev_learn, dtype=torch.float32).view(prompts_per_step, group_size)
            adv = ((rew_t - rew_t.mean(dim=1, keepdim=True)) / (rew_t.std(dim=1, keepdim=True) + 1e-4)).reshape(-1)
            mean_rew = float(rew_t.mean().item())
            reward_curve.append(mean_rew)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits_all = learner(full_ids[:, :-1], qat_s4=False)[:, 6:, :]
            logp_all = F.log_softmax(logits_all.float(), dim=-1)
            new_lps = logp_all.gather(-1, full_ids[:, 7:].unsqueeze(-1)).squeeze(-1)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    ref_logits = ref_model(full_ids[:, :-1], qat_s4=False)[:, 6:, :]
                ref_lps = F.log_softmax(ref_logits.float(), dim=-1).gather(-1, full_ids[:, 7:].unsqueeze(-1)).squeeze(-1)
                diff_lp = (new_lps - old_lps).abs()
                max_drift = float(diff_lp.max().item())
                kd = (old_lps - new_lps).clamp(-10.0, 10.0)
                step0_kl = float((torch.exp(kd) - kd - 1.0).mean().item())
                max_lp_drift_list.append(max_drift)
                step0_kl_list.append(step0_kl)

            ratio = torch.exp((new_lps - old_lps).clamp(-5.0, 5.0))
            adv_tok = adv.unsqueeze(1).expand_as(ratio)
            pg = -torch.minimum(ratio * adv_tok, ratio.clamp(0.8, 1.2) * adv_tok).mean()
            kl_ref = (torch.exp((ref_lps - new_lps).clamp(-6.0, 6.0)) - (ref_lps - new_lps) - 1.0).mean()
            pos_mask = (rew_t.reshape(-1) >= 0.99).float().unsqueeze(1)
            sft_pos = (-(new_lps * pos_mask).sum() / (pos_mask.sum() * 5.0 + 1e-6))
            loss = pg + 0.02 * kl_ref + 0.15 * sft_pos

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learner.parameters(), 1.0)
            opt.step()
            sched.step()

            if (step + 1) % 20 == 0 or step == 0:
                print(
                    f"  [Arm A FP16 step {step+1:2d}/{rl_steps}] rew={mean_rew:.3f} (exact={exact_hits:3d}/{B_tot}) | "
                    f"Step-0 KL={step0_kl:.2e} max|dlp|={max_drift:.2e}",
                    flush=True,
                )

    for d in (dev_r0, dev_r1, dev_learn):
        torch.cuda.synchronize(d)
    wall_s = time.perf_counter() - t0
    final_acc = eval_fp16_pass1(learner, eval_data, dev_learn)
    res = {
        "arm": "FP16_GRPO",
        "wall_s": wall_s,
        "tok_per_s": tot_tokens / wall_s,
        "mean_step0_kl": sum(step0_kl_list) / len(step0_kl_list),
        "max_lp_drift": max(max_lp_drift_list),
        "init_rew": reward_curve[0],
        "final_rew": sum(reward_curve[-5:]) / 5.0,
        "heldout_pass1": final_acc,
    }
    print(
        f"  => ARM A DONE: heldout pass@1={final_acc*100:.1f}% | wall={wall_s:.2f}s ({res['tok_per_s']:.0f} tok/s) | "
        f"mean Step-0 KL={res['mean_step0_kl']:.2e} | max|dlp|={res['max_lp_drift']:.2e}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# 9. Arm B: ZeroDrift-IntRL (Bit-Exact s4.s4 2:4 Sparse/Dense Heterogeneous GRPO)
# ---------------------------------------------------------------------------

def run_arm_b_zerodrift_intrl(
    base_state: dict,
    train_data,
    eval_data,
    dev_r0: torch.device,
    dev_r1: torch.device,
    dev_learn: torch.device,
    *,
    rl_steps: int = 80,
    prompts_per_step: int = 16,
    group_size: int = 8,
) -> dict:
    print("\n" + "=" * 78)
    print(f"ARM B: ZeroDrift-IntRL ({dev_r1} sm_75 dense + {dev_r0} sm_86 sp24 -> {dev_learn} sm_86 sp24 STE)")
    print("=" * 78, flush=True)

    shadow = FP16CausalTransformer(max_len=32).to(dev_learn)
    shadow.load_state_dict(base_state)
    zd_ref = ZeroDriftCausalLM(shadow, dev_learn, sparse_24=True)

    opt = torch.optim.AdamW(shadow.parameters(), lr=1.8e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rl_steps, eta_min=2e-5)

    zd_learn = ZeroDriftCausalLM(shadow, dev_learn, sparse_24=True)
    zd_r0 = ZeroDriftCausalLM(shadow, dev_r0, sparse_24=True)
    zd_r1 = ZeroDriftCausalLM(shadow, dev_r1, sparse_24=True)

    t0 = time.perf_counter()
    tot_tokens = 0
    max_q16_diff_ever = 0
    max_kl_ever = 0.0
    reward_curve = []

    with ThreadPoolExecutor(max_workers=2) as pool:
        for step in range(rl_steps):
            zd_learn.sync_from_fp_model(shadow)
            zd_r0.sync_from_fp_model(shadow)
            zd_r1.sync_from_fp_model(shadow)

            probs_batch = [train_data[(step * prompts_per_step + i) % len(train_data)] for i in range(prompts_per_step)]
            half_p = prompts_per_step // 2

            def _roll_zd(zd_mod: ZeroDriftCausalLM, mode_str: str, sub_probs, use_small_b: bool):
                torch.cuda.set_device(zd_mod.device)
                if use_small_b:
                    all_ids, all_lps = [], []
                    for p, _, _, _ in sub_probs:
                        pt = torch.tensor([p] * group_size, device=zd_mod.device, dtype=torch.long)
                        for j in range(0, group_size, 2):
                            ids_c, lps_c = zd_mod.generate_rollout_exact(pt[j : j + 2], gen_len=5, mode=mode_str, split_k=1, temperature=0.80)
                            all_ids.append(ids_c)
                            all_lps.append(lps_c)
                    return torch.cat(all_ids, dim=0).cpu(), torch.cat(all_lps, dim=0).cpu()
                else:
                    pts = torch.tensor([p for p, _, _, _ in sub_probs for _ in range(group_size)], device=zd_mod.device, dtype=torch.long)
                    ids_c, lps_c = zd_mod.generate_rollout_exact(pts, gen_len=5, mode=mode_str, split_k=1, temperature=0.80)
                    return ids_c.cpu(), lps_c.cpu()

            f0 = pool.submit(_roll_zd, zd_r0, "sm86_sparse", probs_batch[:half_p], False)
            f1 = pool.submit(_roll_zd, zd_r1, "sm75_dense", probs_batch[half_p:], True)
            ids0, lps_q16_0 = f0.result()
            ids1, lps_q16_1 = f1.result()

            full_ids = torch.cat([ids0, ids1], dim=0).to(dev_learn)
            old_lp_q16 = torch.cat([lps_q16_0, lps_q16_1], dim=0).to(dev_learn)
            B_tot = full_ids.size(0)
            tot_tokens += B_tot * 12

            gens = full_ids[:, 7:].cpu().tolist()
            rewards = []
            exact_hits = 0
            for idx_g, g_toks in enumerate(gens):
                _, _, nums, tgt = probs_batch[idx_g // group_size]
                rew, ok = verify_countdown(g_toks, nums, tgt)
                rewards.append(rew)
                exact_hits += int(ok)
            rew_t = torch.tensor(rewards, device=dev_learn, dtype=torch.float32).view(prompts_per_step, group_size)
            adv = ((rew_t - rew_t.mean(dim=1, keepdim=True)) / (rew_t.std(dim=1, keepdim=True) + 1e-4)).reshape(-1)
            mean_rew = float(rew_t.mean().item())
            reward_curve.append(mean_rew)

            # 1. Batched s4.s4 2:4 sparse learner forward (B=128, split-K=4 on RTX 3080)
            #    VERIFY BIT-EXACT ZERO DRIFT (max_q16_diff == 0, Step-0 KL == 0.000000)!
            _, learner_lp_q16_all = zd_learn.forward_logprobs(full_ids[:, :-1], mode="sm86_sparse", split_k=4)
            learner_lp_q16 = learner_lp_q16_all[:, 6:, :].gather(-1, full_ids[:, 7:].unsqueeze(-1)).squeeze(-1)

            _, ref_lp_q16_all = zd_ref.forward_logprobs(full_ids[:, :-1], mode="sm86_sparse", split_k=1)
            ref_lp_f32 = ref_lp_q16_all[:, 6:, :].gather(-1, full_ids[:, 7:].unsqueeze(-1)).squeeze(-1).float() / 65536.0

            q16_diff = int((learner_lp_q16 - old_lp_q16).abs().max().item())
            kd_z = (old_lp_q16.double() - learner_lp_q16.double()) / 65536.0
            step0_kl = float((torch.exp(kd_z) - kd_z - 1.0).mean().item())
            max_q16_diff_ever = max(max_q16_diff_ever, q16_diff)
            max_kl_ever = max(max_kl_ever, abs(step0_kl))
            assert q16_diff == 0, f"ZeroDrift violated at step {step}: q16_diff={q16_diff}"
            assert step0_kl == 0.0, f"Step-0 KL non-zero at step {step}: {step0_kl}"

            # 2. Exact 4:8-s4 QAT-STE GRPO update into FP32 latent shadow weights!
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_surr = shadow(full_ids[:, :-1], qat_s4=True, sparse_24=True)[:, 6:, :]
            lp_surr = F.log_softmax(logits_surr.float(), dim=-1).gather(-1, full_ids[:, 7:].unsqueeze(-1)).squeeze(-1)
            lp_exact_f32 = learner_lp_q16.float() / 65536.0
            old_lp_f32 = old_lp_q16.float() / 65536.0
            lp_ste = lp_surr + (lp_exact_f32 - lp_surr).detach()

            ratio = torch.exp((lp_ste - old_lp_f32).clamp(-5.0, 5.0))
            adv_tok = adv.unsqueeze(1).expand_as(ratio)
            pg = -torch.minimum(ratio * adv_tok, ratio.clamp(0.8, 1.2) * adv_tok).mean()
            kl_ref = (torch.exp((ref_lp_f32 - lp_ste).clamp(-6.0, 6.0)) - (ref_lp_f32 - lp_ste) - 1.0).mean()
            pos_mask = (rew_t.reshape(-1) >= 0.99).float().unsqueeze(1)
            sft_pos = (-(lp_ste * pos_mask).sum() / (pos_mask.sum() * 5.0 + 1e-6))
            loss = pg + 0.02 * kl_ref + 0.15 * sft_pos

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(shadow.parameters(), 1.0)
            opt.step()
            sched.step()

            if (step + 1) % 20 == 0 or step == 0:
                print(
                    f"  [Arm B ZeroDrift step {step+1:2d}/{rl_steps}] rew={mean_rew:.3f} (exact={exact_hits:3d}/{B_tot}) | "
                    f"Step-0 KL={step0_kl:.6f} max_q16_diff={q16_diff} (BIT-EXACT!)",
                    flush=True,
                )

    zd_learn.sync_from_fp_model(shadow)
    for d in (dev_r0, dev_r1, dev_learn):
        torch.cuda.synchronize(d)
    wall_s = time.perf_counter() - t0
    final_acc = eval_zerodrift_pass1(zd_learn, eval_data, mode="sm86_sparse")
    zd_r1.sync_from_fp_model(shadow)
    final_acc_sm75 = eval_zerodrift_pass1(zd_r1, eval_data, mode="sm75_dense")
    assert abs(final_acc - final_acc_sm75) == 0.0, f"Cross-arch eval mismatch: {final_acc} vs {final_acc_sm75}"

    res = {
        "arm": "ZeroDrift_IntRL",
        "wall_s": wall_s,
        "tok_per_s": tot_tokens / wall_s,
        "max_step0_kl": max_kl_ever,
        "max_q16_diff": max_q16_diff_ever,
        "init_rew": reward_curve[0],
        "final_rew": sum(reward_curve[-5:]) / 5.0,
        "heldout_pass1": final_acc,
        "heldout_pass1_sm75": final_acc_sm75,
    }
    print(
        f"  => ARM B DONE: heldout pass@1={final_acc*100:.1f}% (sm_75={final_acc_sm75*100:.1f}%) | "
        f"wall={wall_s:.2f}s ({res['tok_per_s']:.0f} tok/s) | max Step-0 KL={max_kl_ever:.6f} | max_q16_diff={max_q16_diff_ever}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# 10. Arm C: BitPlane-QES (Zero-Backprop Forward-Only +-16^-1 Sub-LSB ES across ALL 3 GPUs!)
# ---------------------------------------------------------------------------

def run_arm_c_bitplane_qes(
    base_state: dict,
    train_data,
    eval_data,
    devices: List[torch.device],
    *,
    es_steps: int = 45,
    pop_pairs: int = 24,
    eval_batch: int = 96,
) -> dict:
    """
    Zero-Backprop, Zero-Optimizer-State, Forward-Only Evolutionary Strategies across ALL 3 GPUs!
    Every worker evaluates antithetic (+16^-1, -16^-1) perturbations using our native
    qes_sub_lsb_linear_i64 PTX kernel on identical 4:8 sparsity support, communicating ONLY
    (seed, scalar_fitness) across GPUs!
    """
    print("\n" + "=" * 78)
    print(f"ARM C: BitPlane-QES ZERO-BACKPROP +-16^-1 ES across ALL {len(devices)} GPUs ({', '.join(str(d) for d in devices)})")
    print("=" * 78, flush=True)

    master = FP16CausalTransformer(max_len=32).to(devices[-1])
    master.load_state_dict(base_state)
    workers = [ZeroDriftCausalLM(master, d, sparse_24=True) for d in devices]
    worker_modes = ["sm86_sparse" if get_device_sm(d) >= (8, 0) else "sm75_dense" for d in devices]

    t0 = time.perf_counter()
    tot_tokens = 0
    reward_curve = []
    lr_es = 0.08
    max_mag = 5  # sub-LSB perturbation in [-5/16, +5/16] of an s4 bin (higher boundary flip SNR!)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        for step in range(es_steps):
            for w in workers:
                w.sync_from_fp_model(master)

            sub_probs = [train_data[(step * eval_batch + i) % len(train_data)] for i in range(eval_batch)]
            prompts_cpu = torch.tensor([p for p, _, _, _ in sub_probs], dtype=torch.long)

            def _eval_pair(worker_idx: int, seed_val: int):
                w = workers[worker_idx]
                mode_s = worker_modes[worker_idx]
                torch.cuda.set_device(w.device)
                pt = prompts_cpu.to(w.device)
                scores = []
                for sgn in (+1, -1):
                    cur = pt.clone()
                    for _ in range(5):
                        _, lp_q16 = w.forward_logprobs(cur, mode=mode_s, split_k=1, qes_cfg=(seed_val, step, sgn, max_mag))
                        nxt = lp_q16[:, -1, :].argmax(dim=-1, keepdim=True)
                        cur = torch.cat([cur, nxt], dim=1)
                    gens = cur[:, 7:].cpu().tolist()
                    r_sum = sum(verify_countdown(g, nums, tgt)[0] for g, (_, _, nums, tgt) in zip(gens, sub_probs))
                    scores.append(r_sum / float(len(sub_probs)))
                return seed_val, scores[0], scores[1]

            seeds = [100000 + step * 997 + k * 37 for k in range(pop_pairs)]
            futs = [pool.submit(_eval_pair, k % len(devices), seeds[k]) for k in range(pop_pairs)]
            results = [f.result() for f in futs]
            tot_tokens += pop_pairs * 2 * eval_batch * 12

            diffs = [rp - rm for _, rp, rm in results]
            mean_rew = sum(0.5 * (rp + rm) for _, rp, rm in results) / float(pop_pairs)
            reward_curve.append(mean_rew)
            std_d = (sum(d * d for d in diffs) / max(1, len(diffs))) ** 0.5 + 1e-6
            lr_now = lr_es * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * step / float(es_steps))))

            with torch.no_grad():
                dev_m = devices[-1]
                zd_m = workers[-1]
                for seed_val, rp, rm in results:
                    coeff = lr_now * ((rp - rm) / std_d) / float(pop_pairs)
                    if abs(coeff) < 1e-8:
                        continue
                    for li, (blk_fp, blk_zd) in enumerate(zip(master.layers, zd_m.layers)):
                        tags = [
                            ("wq", (li + 1) * 1009), ("wk", (li + 1) * 2017),
                            ("wv", (li + 1) * 3023), ("wo", (li + 1) * 4027),
                            ("w_gate", (li + 1) * 5039), ("w_up", (li + 1) * 6043),
                            ("w_down", (li + 1) * 7057),
                        ]
                        for kname, ltag in tags:
                            w_obj: S4LinearWeight = blk_zd[kname]
                            E_dense, _ = s4_mma_ext.qes_generate_perturbation_s4(
                                w_obj.N, w_obj.K, int(seed_val ^ ltag), int(step), max_mag, dev_m.index, w_obj.E_meta
                            )
                            E_i8 = s4_mma_ext.unpack_s4_dense(E_dense).float()
                            lin_w = getattr(blk_fp, kname).weight
                            _, sc = quantize_to_s4_pair(lin_w)
                            lin_w.add_(E_i8, alpha=coeff * sc / float(max_mag))
                    E_lm, _ = s4_mma_ext.qes_generate_perturbation_s4(
                        zd_m.lm_w0.N, zd_m.lm_w0.K, int(seed_val ^ 9001), int(step), max_mag, dev_m.index, zd_m.lm_w0.E_meta
                    )
                    E_lm_i8 = s4_mma_ext.unpack_s4_dense(E_lm).float()
                    _, _, sc_lm = quantize_to_2plane_s4(master.lm_head.weight)
                    master.lm_head.weight.add_(E_lm_i8, alpha=coeff * sc_lm / float(max_mag))

            if (step + 1) % 15 == 0 or step == 0 or (step + 1) == es_steps:
                print(
                    f"  [Arm C BitPlane-QES step {step+1:2d}/{es_steps}] mean_rew={mean_rew:.3f} | "
                    f"best_pair_rew={max(max(rp, rm) for _, rp, rm in results):.3f} | zero-backprop!",
                    flush=True,
                )

    workers[-1].sync_from_fp_model(master)
    for d in devices:
        torch.cuda.synchronize(d)
    wall_s = time.perf_counter() - t0
    final_acc = eval_zerodrift_pass1(workers[-1], eval_data, mode="sm86_sparse")
    # Also cross-check RTX 2080S sm_75 dense matches RTX 3080 sp24 bit-for-bit!
    workers[1].sync_from_fp_model(master)
    final_acc_sm75 = eval_zerodrift_pass1(workers[1], eval_data, mode="sm75_dense")
    assert abs(final_acc - final_acc_sm75) == 0.0

    res = {
        "arm": "BitPlane_QES",
        "wall_s": wall_s,
        "tok_per_s": tot_tokens / wall_s,
        "init_rew": reward_curve[0],
        "final_rew": sum(reward_curve[-5:]) / 5.0,
        "heldout_pass1": final_acc,
        "heldout_pass1_sm75": final_acc_sm75,
        "backprop_passes": 0,
    }
    print(
        f"  => ARM C DONE: heldout pass@1={final_acc*100:.1f}% (sm_75={final_acc_sm75*100:.1f}%) | "
        f"wall={wall_s:.2f}s ({res['tok_per_s']:.0f} tok/s) | 0 backward passes!",
        flush=True,
    )
    return res


def main() -> None:
    n_gpu = torch.cuda.device_count()
    assert n_gpu >= 3, f"Expected 3 GPUs, found {n_gpu}"
    dev_r0 = torch.device("cuda:0")   # RTX 3060 Ti (sm_86)
    dev_r1 = torch.device("cuda:1")   # RTX 2080 SUPER (sm_75)
    dev_learn = torch.device("cuda:2") # RTX 3080 (sm_86)

    print("=== DAY-2 LIVE 3-GPU RLVR SHOWDOWN: FP16 GRPO vs ZeroDrift-IntRL vs BitPlane-QES ===")
    for i in range(n_gpu):
        cap = get_device_sm(torch.device(f"cuda:{i}"))
        print(f"  cuda:{i}: {torch.cuda.get_device_name(i)} (sm_{cap[0]}{cap[1]})")

    drift_stress = run_depth_drift_stress_test(dev_r1, dev_learn)

    train_data = generate_countdown_dataset(4096, seed=202612)
    eval_data = generate_countdown_dataset(256, seed=999999)

    base_model, init_fp16, init_zd, cos_align = warm_start_sft(train_data, eval_data, dev_learn, steps=380)
    base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    del base_model
    torch.cuda.empty_cache()

    res_a = run_arm_a_fp16_grpo(base_state, train_data, eval_data, dev_r0, dev_r1, dev_learn, rl_steps=80, prompts_per_step=16)
    res_b = run_arm_b_zerodrift_intrl(base_state, train_data, eval_data, dev_r0, dev_r1, dev_learn, rl_steps=80, prompts_per_step=16)
    res_c = run_arm_c_bitplane_qes(base_state, train_data, eval_data, [dev_r0, dev_r1, dev_learn], es_steps=45, pop_pairs=24, eval_batch=96)

    summary = {
        "depth_drift_stress_test": drift_stress,
        "init_fp16_pass1": init_fp16,
        "init_zerodrift_pass1": init_zd,
        "ste_zerodrift_logit_cosine": cos_align,
        "arm_a_fp16_grpo": res_a,
        "arm_b_zerodrift_intrl": res_b,
        "arm_c_bitplane_qes": res_c,
    }
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_p = out_dir / "day2_showdown_results.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("FINAL DAY-2 3-GPU RLVR SHOWDOWN SUMMARY")
    print("=" * 78)
    print(f"  Shared SFT Base:      FP16 pass@1 = {init_fp16*100:5.1f}% | ZeroDrift s4 pass@1 = {init_zd*100:5.1f}% | Logit Cos = {cos_align:.5f}")
    print(f"  Arm A (FP16 GRPO):    pass@1 = {res_a['heldout_pass1']*100:5.1f}% | wall = {res_a['wall_s']:5.2f}s ({res_a['tok_per_s']:6.0f} tok/s) | mean Step-0 KL = {res_a['mean_step0_kl']:.2e} | max|dlp| = {res_a['max_lp_drift']:.2e}")
    print(f"  Arm B (ZeroDrift):    pass@1 = {res_b['heldout_pass1']*100:5.1f}% | wall = {res_b['wall_s']:5.2f}s ({res_b['tok_per_s']:6.0f} tok/s) | max  Step-0 KL = {res_b['max_step0_kl']:.6f} | max_q16_diff = {res_b['max_q16_diff']} (BIT-EXACT!)")
    print(f"  Arm C (BitPlane-QES): pass@1 = {res_c['heldout_pass1']*100:5.1f}% | wall = {res_c['wall_s']:5.2f}s ({res_c['tok_per_s']:6.0f} tok/s) | backprop passes = 0 (ZERO-BACKPROP!)")
    print(f"  Saved JSON telemetry -> {out_p}")


if __name__ == "__main__":
    main()
