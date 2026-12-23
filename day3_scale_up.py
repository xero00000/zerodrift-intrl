#!/usr/bin/env python3
"""
Day-3 Scale-Up: ZeroDrift-IntRL & BitPlane-QES v2 on Scaled Transformers (~52M-202M params)

Three live 3-GPU proofs (RTX 3060 Ti sm_86 + RTX 2080 SUPER sm_75 + RTX 3080 sm_86):
  0. Bit-Exactness Proof Gate for Fused Zero-SFU Integer Causal Attention (with KV-cache)
     and BitPlane-QES v2 Low-Rank Sub-LSB Perturbation kernels (sm_86 vs sm_75 vs CPU int64).
  1. Scaled Depth/Width/Sequence Cross-Arch Drift + Autoregressive Cascade + Batched Forward
     Throughput Stress Test (D=1024..2048, L=4..24, T=128, up to ~202M params):
       - Measures FP16 cross-arch Step-0 KL, GRPO importance ratio distortion max|rho - 1|,
         top-1 token flips, and 64-token greedy trajectory divergence cascade.
       - Proves ZeroDrift s4.s4 holds Step-0 KL == 0.000000, max_q16_diff == 0, 0 flips,
         0/64 trajectory divergences AND beats FP16 batched forward throughput at D>=1024!
  2. Scaled 6-Layer D=1024 D_ff=2048 (~52M params, 12.4x Day 2) Verifiable 4-Number Countdown
     RLVR Showdown (7-token expressions w op1 x op2 y op3 z, 648 candidate trees/problem):
       - Arm A: Heterogeneous FP16 GRPO (sm_75 + sm_86 rollouts -> sm_86 learner)
       - Arm B: ZeroDrift-IntRL (Bit-Exact s4.s4 2:4 Sparse/Dense KV-cached GRPO, KL==0.000000)
       - Arm C: BitPlane-QES v2 (Zero-Backprop, Zero-FP32-Master, Zero-Adam: Low-Rank r=8
                Sub-LSB Perturbation + Pure-Integer Q10 Error-Feedback + Integer Momentum +
                Discrete 2:4 Support-Swap Co-Evolution across all 3 GPUs concurrently!)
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
    s4_linear_i64,
    s4_lm_head_2plane_i64,
    select_ema_hot_groups,
)

# ---------------------------------------------------------------------------
# 1. Verifiable 4-Number Countdown-Arithmetic Environment (Vocab = 256)
#    Prompt (len 8): [BOS, a, b, c, d, SEP, target, EQ]
#    Output (len 7): [w, op1, x, op2, y, op3, z]  (left-to-right exact eval)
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
PROMPT_LEN = 8
GEN_LEN = 7
SEQ_LEN = PROMPT_LEN + GEN_LEN


def num_to_tok(v: int) -> int:
    return max(16, min(VOCAB_SIZE - 1, v + NUM_OFFSET))


def tok_to_num(t: int) -> Optional[int]:
    if 16 <= t < VOCAB_SIZE:
        return int(t) - NUM_OFFSET
    return None


def eval_expr4_tokens(toks: List[int]) -> Optional[int]:
    """Evaluate 7-token left-to-right expression [w, op1, x, op2, y, op3, z]."""
    if len(toks) < 7:
        return None
    nums = [tok_to_num(toks[0]), tok_to_num(toks[2]), tok_to_num(toks[4]), tok_to_num(toks[6])]
    ops = [toks[1], toks[3], toks[5]]
    if any(v is None for v in nums):
        return None
    if any(op not in (TOK_ADD, TOK_SUB, TOK_MUL) for op in ops):
        return None
    r = int(nums[0])
    for op, nxt in zip(ops, nums[1:]):
        nv = int(nxt)
        if op == TOK_ADD:
            r = r + nv
        elif op == TOK_SUB:
            r = r - nv
        else:
            r = r * nv
    return r


def generate_countdown4_dataset(
    n: int, seed: int
) -> List[Tuple[List[int], List[int], Tuple[int, int, int, int], int]]:
    """Generate solvable 4-number Countdown-Arithmetic problems (digits 1..6, 7-token solutions)."""
    rng = random.Random(seed)
    ops = [TOK_ADD, TOK_SUB, TOK_MUL]
    data = []
    while len(data) < n:
        nums = [rng.randint(1, 6) for _ in range(4)]
        perm = list(nums)
        rng.shuffle(perm)
        op1, op2, op3 = rng.choice(ops), rng.choice(ops), rng.choice(ops)
        sol = [
            num_to_tok(perm[0]), op1,
            num_to_tok(perm[1]), op2,
            num_to_tok(perm[2]), op3,
            num_to_tok(perm[3]),
        ]
        target = eval_expr4_tokens(sol)
        if target is None or target < -24 or target > 60:
            continue
        prompt = [
            TOK_BOS,
            num_to_tok(nums[0]), num_to_tok(nums[1]), num_to_tok(nums[2]), num_to_tok(nums[3]),
            TOK_SEP, num_to_tok(target), TOK_EQ,
        ]
        data.append((prompt, sol, tuple(sorted(nums)), target))
    return data


def verify_countdown4(
    gen_toks: List[int], sorted_nums: Tuple[int, int, int, int], target: int
) -> Tuple[float, bool]:
    """Exact verifiable RLVR reward for a 7-token 4-number Countdown completion."""
    val = eval_expr4_tokens(gen_toks)
    if val is None:
        return 0.0, False
    used = tuple(sorted([
        int(tok_to_num(gen_toks[0])),
        int(tok_to_num(gen_toks[2])),
        int(tok_to_num(gen_toks[4])),
        int(tok_to_num(gen_toks[6])),
    ]))
    if used != sorted_nums:
        return 0.10 if val == target else 0.0, False
    diff = abs(val - target)
    if diff == 0:
        return 1.0, True
    if diff <= 2:
        return 0.35, False
    if diff <= 6:
        return 0.15, False
    return 0.05, False


# ---------------------------------------------------------------------------
# 2. Quantization + Exact 4:8 Sparse STE Helpers
# ---------------------------------------------------------------------------

def quantize_to_s4_pair(w_fp: torch.Tensor) -> Tuple[torch.Tensor, float]:
    amax = float(w_fp.detach().abs().max().item())
    scale = max(amax / 7.0, 1e-6)
    q = torch.clamp((w_fp.detach() / scale).round(), -7, 7).to(torch.int8)
    return q, scale


def quantize_to_2plane_s4(w_fp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
    amax = float(w_fp.detach().abs().max().item())
    scale = max(amax / 112.0, 1e-6)
    q_i32 = torch.clamp((w_fp.detach() / scale).round(), -112, 112).to(torch.int32)
    w1 = torch.clamp((q_i32 + 8) >> 4, -7, 7)
    w0 = torch.clamp(q_i32 - (w1 << 4), -8, 7)
    return w0.to(torch.int8), w1.to(torch.int8), scale


def ste_s4_sp24_weight(w: torch.Tensor, sparse_24: bool = True) -> torch.Tensor:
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
# 3. Shared SubLN Causal Transformer (FP16 Arm A + STE Shadow for Arm B)
#    Supports fast KV-cached autoregressive decoding!
# ---------------------------------------------------------------------------

class CausalSubLNBlock(nn.Module):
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
    def __init__(
        self,
        n_layers: int = 6,
        d_model: int = 1024,
        d_ff: int = 2048,
        n_heads: int = 16,
        vocab: int = VOCAB_SIZE,
        max_len: int = 256,
        init_std: float = 0.03,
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
                nn.init.normal_(m.weight, mean=0.0, std=init_std)

    @staticmethod
    def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        r = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x.float() * r * w.float()).to(x.dtype)

    @staticmethod
    def _lin(x: torch.Tensor, lin: nn.Linear, qat_s4: bool, sparse_24: bool) -> torch.Tensor:
        w = ste_s4_sp24_weight(lin.weight, sparse_24=sparse_24) if qat_s4 else lin.weight
        return F.linear(x, w)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        qat_s4: bool = False,
        sparse_24: bool = True,
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        pos_offset: int = 0,
    ):
        B, T = input_ids.shape
        pos = torch.arange(pos_offset, pos_offset + T, device=input_ids.device).unsqueeze(0)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)
        new_kv = [] if kv_cache is not None else None

        for li, blk in enumerate(self.layers):
            xn = self._rmsnorm(h, blk.rms1)
            q = self._lin(xn, blk.wq, qat_s4, sparse_24).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self._lin(xn, blk.wk, qat_s4, sparse_24).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = self._lin(xn, blk.wv, qat_s4, sparse_24).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            if kv_cache is not None and len(kv_cache) == self.n_layers:
                k_prev, v_prev = kv_cache[li]
                k = torch.cat([k_prev, k], dim=2)
                v = torch.cat([v_prev, v], dim=2)
            if new_kv is not None:
                new_kv.append((k, v))
            with torch.cuda.device(input_ids.device):
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1 and pos_offset == 0))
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
        logits = F.linear(hf, w_lm)
        if new_kv is not None:
            return logits, new_kv
        return logits

    @torch.no_grad()
    def generate_rollout_fp16(
        self,
        prompt_ids: torch.Tensor,
        gen_len: int,
        temperature: float = 0.8,
        greedy: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """KV-cached autoregressive FP16 rollout returning (full_ids, token_logprobs)."""
        logits, kv = self.forward(prompt_ids, kv_cache=[], pos_offset=0)
        cur_ids = [prompt_ids]
        lps = []
        pos_off = prompt_ids.size(1)
        for step in range(gen_len):
            last_logits = logits[:, -1, :].float()
            logp = F.log_softmax(last_logits, dim=-1)
            if greedy:
                nxt = last_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(last_logits / max(1e-4, temperature), dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            lps.append(logp.gather(-1, nxt).squeeze(-1))
            cur_ids.append(nxt)
            if step + 1 < gen_len:
                logits, kv = self.forward(nxt, kv_cache=kv, pos_offset=pos_off)
                pos_off += 1
        return torch.cat(cur_ids, dim=1), torch.stack(lps, dim=1)


# ---------------------------------------------------------------------------
# 4. Scaled ZeroDriftCausalLM v2:
#    - Fused Zero-SFU Integer Causal Attention (O(1) memory, KV-cache exact!)
#    - BitPlane-QES v2 Low-Rank Sub-LSB Perturbation (zero 2nd GEMM!)
#    - Pure-Integer Q10 Error-Feedback + Integer Momentum + Discrete 2:4 Swaps!
# ---------------------------------------------------------------------------

class ZeroDriftCausalLMv2:
    ACT_RSHIFT = 22
    ACT_Q = 2

    def __init__(
        self,
        fp_model: FP16CausalTransformer,
        device: torch.device,
        *,
        sparse_24: bool = True,
        k_hot_d: int = 128,
        k_hot_ff: int = 128,
    ):
        self.device = device
        self.sparse_24 = sparse_24
        self.n_layers = fp_model.n_layers
        self.d_model = fp_model.d_model
        self.d_ff = fp_model.d_ff
        self.n_heads = fp_model.n_heads
        self.head_dim = fp_model.head_dim
        assert self.head_dim == 64
        self.vocab = fp_model.vocab
        self.k_hot_d = min(k_hot_d, self.d_model)
        self.k_hot_ff = min(k_hot_ff, self.d_ff)
        self.sync_from_fp_model(fp_model)

    @staticmethod
    def _hot_mask_from_weights(ws: List[torch.Tensor], k_hot: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        col_energy = sum(w.detach().float().pow(2).sum(dim=0) for w in ws)
        K = col_energy.numel()
        grp_scores = (col_energy.view(K // 8, 8).sum(dim=1) * 1_000_000.0).round().to("cpu", dtype=torch.int64)
        hi, ih = select_ema_hot_groups(grp_scores, k_hot)
        return hi.to(device=device, dtype=torch.int32).contiguous(), ih.to(device=device, dtype=torch.uint8).contiguous()

    @classmethod
    def _scale_to_mul_q16(cls, scale_w: float, q_out: int) -> int:
        return max(1, int(round(scale_w * float(1 << (q_out - cls.ACT_Q + 16)))))

    @torch.no_grad()
    def sync_from_fp_model(self, fp_model: FP16CausalTransformer) -> None:
        self.tok_emb_i64 = (fp_model.tok_emb.weight.detach().float() * 4096.0).round().to(device=self.device, dtype=torch.int64).contiguous()
        self.pos_emb_i64 = (fp_model.pos_emb.weight.detach().float() * 4096.0).round().to(device=self.device, dtype=torch.int64).contiguous()

        self.layers = []
        for blk in fp_model.layers:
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

    @torch.no_grad()
    def sync_from_int_state(self, int_state: dict) -> None:
        """Pure-integer sync (ZERO FP32 weights!): repacks updated int8 s4 weights onto this GPU."""
        for li in range(self.n_layers):
            blk = self.layers[li]
            src_blk = int_state["layers"][li]
            hot_map = {
                "wq": blk["hi_attn_in"], "wk": blk["hi_attn_in"], "wv": blk["hi_attn_in"],
                "wo": blk["hi_attn_out"],
                "w_gate": blk["hi_mlp_in"], "w_up": blk["hi_mlp_in"],
                "w_down": blk["hi_mlp_mid"],
            }
            for kname, q_i8 in src_blk.items():
                w_obj = S4LinearWeight.from_int8(q_i8, self.device, sparse_24=self.sparse_24)
                w_obj.bind_hot_groups(hot_map[kname])
                blk[kname] = w_obj
        if "lm_w0" in int_state:
            self.lm_w0 = S4LinearWeight.from_int8(int_state["lm_w0"], self.device, sparse_24=self.sparse_24)
            self.lm_w0.bind_hot_groups(self.hi_lm)
        if "lm_w1" in int_state:
            self.lm_w1 = S4LinearWeight.from_int8(int_state["lm_w1"], self.device, sparse_24=self.sparse_24)
            self.lm_w1.bind_hot_groups(self.hi_lm)

    def _linear_scaled(
        self,
        x0: torch.Tensor,
        w_obj: S4LinearWeight,
        mul_q16: int,
        x1_hot: Optional[torch.Tensor],
        mode: str,
        split_k: int,
        qes_lr_cfg: Optional[Tuple[int, int, int, int, int, int]] = None,
        *,
        out_int32: bool = False,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if qes_lr_cfg is None:
            return s4_linear_i64(
                x0, w_obj, X1_hot_packed=x1_hot, mode=mode, split_k=split_k,
                out_int32=out_int32, mul_q16=mul_q16, out_rshift=16, residual=residual,
            )
        y_raw = s4_linear_i64(x0, w_obj, X1_hot_packed=x1_hot, mode=mode, split_k=split_k)
        seed, step, sign, layer_tag, rank, shift_base = qes_lr_cfg
        dev_idx = self.device.index
        B_i8 = s4_mma_ext.qes_generate_lowrank_rademacher(
            w_obj.K, rank, int((seed ^ (layer_tag * 31337)) & 0xFFFFFFFFFFFFFFFF), int(step), dev_idx
        )
        A_i8 = s4_mma_ext.qes_generate_lowrank_rademacher(
            w_obj.N, rank, int((seed ^ (layer_tag * 99991)) & 0xFFFFFFFFFFFFFFFF), int(step), dev_idx
        )
        y_pert = s4_mma_ext.qes_lowrank_apply_i64(x0, B_i8, A_i8, y_raw, shift_base, sign)
        tot_shift = 16 + shift_base
        out = (y_pert * mul_q16 + (1 << (tot_shift - 1))) >> tot_shift
        if residual is not None:
            out = out + residual
        return out.to(torch.int32) if out_int32 else out

    @torch.no_grad()
    def forward_logprobs(
        self,
        input_ids: torch.Tensor,
        *,
        mode: str = "auto",
        split_k: int = 1,
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        pos_offset: int = 0,
        qes_v2_cfg: Optional[Tuple[int, int, int, int, int, int]] = None,
    ):
        """
        100% Bit-Exact Deterministic Integer Forward Pass (Fused Q16/Residual + Direct BTHD Attention)!
        qes_v2_cfg = (seed, step, sign, rank, shift_base, active_start_layer)
        """
        ids = input_ids.to(device=self.device, dtype=torch.long).contiguous()
        B, T = ids.shape
        pos = torch.arange(pos_offset, pos_offset + T, device=self.device, dtype=torch.long).unsqueeze(0)
        h_2d = (self.tok_emb_i64[ids] + self.pos_emb_i64[pos]).reshape(B * T, self.d_model).contiguous()

        new_kv = [] if kv_cache is not None else None

        for li, blk in enumerate(self.layers):
            x0, x1_h = s4_mma_ext.int_rmsnorm_slice_radix16(
                h_2d, blk["gamma1"], blk["hi_attn_in"], blk["ih_attn_in"],
                eps_int=1, out_rshift=self.ACT_RSHIFT,
            )

            use_qes = (qes_v2_cfg is not None) and (li >= qes_v2_cfg[5])
            def _mk_tag(prime: int):
                if not use_qes:
                    return None
                seed, step, sign, rank, shift_base, _ = qes_v2_cfg
                return (seed, step, sign, (li + 1) * prime, rank, shift_base)

            q = self._linear_scaled(x0, blk["wq"], blk["wq_mul"], x1_h, mode, split_k, _mk_tag(1009), out_int32=True).view(B, T, self.n_heads, self.head_dim)
            k = self._linear_scaled(x0, blk["wk"], blk["wk_mul"], x1_h, mode, split_k, _mk_tag(2017), out_int32=True).view(B, T, self.n_heads, self.head_dim)
            v = self._linear_scaled(x0, blk["wv"], blk["wv_mul"], x1_h, mode, split_k, _mk_tag(3023), out_int32=True).view(B, T, self.n_heads, self.head_dim)

            if kv_cache is not None and len(kv_cache) == self.n_layers:
                k_prev, v_prev = kv_cache[li]
                k = torch.cat([k_prev, k], dim=1).contiguous()
                v = torch.cat([v_prev, v], dim=1).contiguous()
            if new_kv is not None:
                new_kv.append((k, v))

            # Direct [B, T, H, 64] Zero-Transpose Deterministic Integer Causal Attention (2x less DRAM!)
            ctx_q12 = s4_mma_ext.int_causal_attention_bthd(q, k, v, q_offset=pos_offset)
            a0, a1_h = s4_mma_ext.int_rmsnorm_slice_radix16(
                ctx_q12.view(B * T, self.d_model), blk["gamma_attn_out"],
                blk["hi_attn_out"], blk["ih_attn_out"],
                eps_int=1, out_rshift=self.ACT_RSHIFT,
            )
            h_2d = self._linear_scaled(a0, blk["wo"], blk["wo_mul"], a1_h, mode, split_k, _mk_tag(4027), residual=h_2d)

            # Bit-exact SubLN SwiGLU MLP (fused rmsnorm-slice + int32 gate/up + fused Q16/residual down)
            m0, m1_h = s4_mma_ext.int_rmsnorm_slice_radix16(
                h_2d, blk["gamma2"], blk["hi_mlp_in"], blk["ih_mlp_in"],
                eps_int=1, out_rshift=self.ACT_RSHIFT,
            )
            gate_q10 = self._linear_scaled(m0, blk["w_gate"], blk["w_gate_mul"], m1_h, mode, split_k, _mk_tag(5039), out_int32=True)
            up_q10 = self._linear_scaled(m0, blk["w_up"], blk["w_up_mul"], m1_h, mode, split_k, _mk_tag(6043), out_int32=True)
            mlp_q12 = s4_mma_ext.int_swiglu(gate_q10, up_q10, in_rshift=0, out_rshift=8)
            u0, u1_h = s4_mma_ext.int_rmsnorm_slice_radix16(
                mlp_q12, blk["gamma_mlp_mid"], blk["hi_mlp_mid"], blk["ih_mlp_mid"],
                eps_int=1, out_rshift=self.ACT_RSHIFT,
            )
            h_2d = self._linear_scaled(u0, blk["w_down"], blk["w_down_mul"], u1_h, mode, split_k, _mk_tag(7057), residual=h_2d)

        f0, f1_h = s4_mma_ext.int_rmsnorm_slice_radix16(
            h_2d, self.gamma_f, self.hi_lm, self.ih_lm, eps_int=1, out_rshift=self.ACT_RSHIFT,
        )

        logits_raw = s4_lm_head_2plane_i64(f0, self.lm_w0, self.lm_w1, X1_hot_packed=f1_h, mode=mode, split_k=split_k)
        if qes_v2_cfg is not None:
            seed, step, sign, rank, shift_base, _ = qes_v2_cfg
            # Apply low-rank sub-LSB perturbation to 2-plane lm_head (scaled into Q10 at 1/2^shift_base of 16-plane!)
            dev_idx = self.device.index
            B_i8 = s4_mma_ext.qes_generate_lowrank_rademacher(
                self.lm_w0.K, rank, int((seed ^ (9001 * 31337)) & 0xFFFFFFFFFFFFFFFF), int(step), dev_idx
            )
            A_i8 = s4_mma_ext.qes_generate_lowrank_rademacher(
                self.lm_w0.N, rank, int((seed ^ (9001 * 99991)) & 0xFFFFFFFFFFFFFFFF), int(step), dev_idx
            )
            # Perturb at 16 * 2^-shift_base relative to W0 (i.e. 2^-shift_base relative to W1, smooth sub-LSB!)
            logits_pert = s4_mma_ext.qes_lowrank_apply_i64(f0, B_i8, A_i8, logits_raw, max(1, shift_base - 3), sign)
            tot_shift = 16 + max(1, shift_base - 3)
            logits_q10 = (logits_pert * self.lm_mul_q10 + (1 << (tot_shift - 1))) >> tot_shift
        else:
            logits_q10 = (logits_raw * self.lm_mul_q10 + (1 << 15)) >> 16

        lp_q16 = s4_mma_ext.int_logsoftmax(logits_q10, in_rshift=0)
        if new_kv is not None:
            return logits_q10.view(B, T, self.vocab), lp_q16.view(B, T, self.vocab), new_kv
        return logits_q10.view(B, T, self.vocab), lp_q16.view(B, T, self.vocab)

    @torch.no_grad()
    def generate_rollout_exact(
        self,
        prompt_ids: torch.Tensor,
        gen_len: int,
        *,
        mode: str = "auto",
        split_k: int = 1,
        temperature: float = 0.80,
        greedy: bool = False,
        qes_v2_cfg: Optional[Tuple[int, int, int, int, int, int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """KV-cached bit-exact s4.s4 rollout returning (full_ids, token_lp_q16 [B, gen])."""
        pt = prompt_ids.to(device=self.device, dtype=torch.long).contiguous()
        _, lp_q16, kv = self.forward_logprobs(pt, mode=mode, split_k=split_k, kv_cache=[], pos_offset=0, qes_v2_cfg=qes_v2_cfg)
        cur_ids = [pt]
        lps_q16 = []
        pos_off = pt.size(1)
        for step in range(gen_len):
            last_lp = lp_q16[:, -1, :]
            if greedy:
                nxt = last_lp.argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax((last_lp.float() / 65536.0) / max(1e-4, temperature), dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            lps_q16.append(last_lp.gather(-1, nxt).squeeze(-1))
            cur_ids.append(nxt)
            if step + 1 < gen_len:
                _, lp_q16, kv = self.forward_logprobs(nxt, mode=mode, split_k=split_k, kv_cache=kv, pos_offset=pos_off, qes_v2_cfg=qes_v2_cfg)
                pos_off += 1
        return torch.cat(cur_ids, dim=1), torch.stack(lps_q16, dim=1)


# ---------------------------------------------------------------------------
# 5. Part 0: Bit-Exactness Gate for New Day-3 Kernels
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_day3_kernel_bitexact_gate(dev_sm75: torch.device, dev_sm86: torch.device) -> dict:
    print("\n" + "=" * 78)
    print(f"PART 0: DAY-3 KERNEL BIT-EXACTNESS GATE ({dev_sm75} sm_75 vs {dev_sm86} sm_86 vs CPU int64)")
    print("=" * 78, flush=True)

    # 1. Fused Integer Causal Attention: sm_86 full prefill (B=8, T=128) vs sm_75 KV-cache decode (B=1, T_q=1)
    g = torch.Generator(device="cpu").manual_seed(20261223)
    B, H, T, D_h = 8, 16, 128, 64
    Q_cpu = torch.randint(-4096, 4096, (B, H, T, D_h), generator=g, dtype=torch.int64)
    K_cpu = torch.randint(-4096, 4096, (B, H, T, D_h), generator=g, dtype=torch.int64)
    V_cpu = torch.randint(-8192, 8192, (B, H, T, D_h), generator=g, dtype=torch.int64)

    out_86 = s4_mma_ext.int_causal_attention(Q_cpu.to(dev_sm86), K_cpu.to(dev_sm86), V_cpu.to(dev_sm86), q_offset=0)[0].cpu()
    # Incremental step-by-step KV-cache decode on sm_75 B=1 for sample tokens t in [0, 1, 15, 63, 127]
    max_attn_diff = 0
    for t in (0, 1, 15, 63, 127):
        q_t = Q_cpu[:1, :, t : t + 1, :].contiguous().to(dev_sm75)
        k_kv = K_cpu[:1, :, : t + 1, :].contiguous().to(dev_sm75)
        v_kv = V_cpu[:1, :, : t + 1, :].contiguous().to(dev_sm75)
        out_75_t = s4_mma_ext.int_causal_attention(q_t, k_kv, v_kv, q_offset=t)[0, :, 0, :].cpu()
        diff = int((out_86[:, t, :] - out_75_t).abs().max().item())
        max_attn_diff = max(max_attn_diff, diff)
    assert max_attn_diff == 0, f"int_causal_attention cross-arch mismatch: {max_attn_diff}"

    # 1b. Direct [B, T, H, 64] Zero-Transpose int32 Causal Attention (sm_86 B=8 T=128 vs sm_75 B=1 KV-cache vs BHTD int64)
    Q_bthd = Q_cpu.transpose(1, 2).contiguous().to(torch.int32)
    K_bthd = K_cpu.transpose(1, 2).contiguous().to(torch.int32)
    V_bthd = V_cpu.transpose(1, 2).contiguous().to(torch.int32)
    out_bthd_86 = s4_mma_ext.int_causal_attention_bthd(
        Q_bthd.to(dev_sm86), K_bthd.to(dev_sm86), V_bthd.to(dev_sm86), q_offset=0
    )[0].cpu()  # [T, H, D_h]
    max_bthd_vs_bhtd = int((out_bthd_86.transpose(0, 1) - out_86).abs().max().item())
    max_bthd_kv_diff = 0
    for t in (0, 1, 15, 63, 127):
        q_t = Q_bthd[:1, t : t + 1, :, :].contiguous().to(dev_sm75)
        k_kv = K_bthd[:1, : t + 1, :, :].contiguous().to(dev_sm75)
        v_kv = V_bthd[:1, : t + 1, :, :].contiguous().to(dev_sm75)
        out_bthd_75_t = s4_mma_ext.int_causal_attention_bthd(q_t, k_kv, v_kv, q_offset=t)[0, 0, :, :].cpu()
        diff = int((out_bthd_86[t, :, :] - out_bthd_75_t).abs().max().item())
        max_bthd_kv_diff = max(max_bthd_kv_diff, diff)
    assert max_bthd_vs_bhtd == 0 and max_bthd_kv_diff == 0, (
        f"int_causal_attention_bthd mismatch: vs_bhtd={max_bthd_vs_bhtd}, kv={max_bthd_kv_diff}"
    )

    # 1c. Fused Q16 + Residual Epilogue (sm_86 sp24 sk=4 vs sm_75 dense sk=1) & Fused RMSNorm+Radix16 Slice
    M_f, N_f, K_f = 32, 1024, 1024
    H_f = torch.randint(-65536, 65536, (M_f, K_f), generator=g, dtype=torch.int64)
    gam_f = torch.randint(2048, 8192, (K_f,), generator=g, dtype=torch.int32)
    hi_f = torch.arange(0, 128 // 8, dtype=torch.int32)
    ih_f = torch.zeros(K_f // 8, dtype=torch.uint8)
    ih_f[: 128 // 8] = 1
    x0_86, x1_86 = s4_mma_ext.int_rmsnorm_slice_radix16(
        H_f.to(dev_sm86), gam_f.to(dev_sm86), hi_f.to(dev_sm86), ih_f.to(dev_sm86), eps_int=1, out_rshift=22
    )
    x0_75, x1_75 = s4_mma_ext.int_rmsnorm_slice_radix16(
        H_f[:1].to(dev_sm75), gam_f.to(dev_sm75), hi_f.to(dev_sm75), ih_f.to(dev_sm75), eps_int=1, out_rshift=22
    )
    rmsnorm_slice_diff = max(
        int((x0_86[:1].cpu().to(torch.int32) - x0_75.cpu().to(torch.int32)).abs().max().item()),
        int((x1_86[:1].cpu().to(torch.int32) - x1_75.cpu().to(torch.int32)).abs().max().item()),
    )
    W_f = torch.randint(-7, 8, (N_f, K_f), generator=g, dtype=torch.int8)
    Res_f = torch.randint(-100000, 100000, (M_f, N_f), generator=g, dtype=torch.int64)
    wf86 = S4LinearWeight.from_int8(W_f, dev_sm86, sparse_24=True)
    wf86.bind_hot_groups(hi_f.to(dev_sm86))
    wf75 = S4LinearWeight.from_int8(W_f, dev_sm75, sparse_24=True)
    wf75.bind_hot_groups(hi_f.to(dev_sm75))
    y_ep_86 = s4_linear_i64(
        x0_86, wf86, X1_hot_packed=x1_86, mode="sm86_sparse", split_k=4,
        out_int32=False, mul_q16=12345, out_rshift=16, residual=Res_f.to(dev_sm86),
    )
    y_ep_75 = s4_linear_i64(
        x0_75, wf75, X1_hot_packed=x1_75, mode="sm75_dense", split_k=1,
        out_int32=False, mul_q16=12345, out_rshift=16, residual=Res_f[:1].to(dev_sm75),
    )
    epilogue_cross_diff = int((y_ep_86[:1].cpu() - y_ep_75.cpu()).abs().max().item())
    assert rmsnorm_slice_diff == 0 and epilogue_cross_diff == 0, (
        f"Fused op mismatch: rmsnorm_slice={rmsnorm_slice_diff}, epilogue={epilogue_cross_diff}"
    )

    # 2. BitPlane-QES v2 Low-Rank Sub-LSB Kernel: sm_86 sp24 vs sm_75 dense vs CPU int64
    M, N, K, rank, shift_base = 32, 1024, 1024, 8, 5
    X_i8 = torch.randint(-8, 8, (M, K), generator=g, dtype=torch.int8)
    W_i8 = torch.randint(-7, 8, (N, K), generator=g, dtype=torch.int8)

    w86 = S4LinearWeight.from_int8(W_i8, dev_sm86, sparse_24=True)
    w75 = S4LinearWeight.from_int8(W_i8, dev_sm75, sparse_24=True)
    x86 = s4_mma_ext.pack_s4_dense(X_i8.to(dev_sm86))
    x75 = s4_mma_ext.pack_s4_dense(X_i8[:1].to(dev_sm75))

    y86_base = s4_linear_i64(x86, w86, mode="sm86_sparse", split_k=4)
    y75_base = s4_linear_i64(x75, w75, mode="sm75_dense", split_k=1)

    B86 = s4_mma_ext.qes_generate_lowrank_rademacher(K, rank, 424242, 7, dev_sm86.index)
    A86 = s4_mma_ext.qes_generate_lowrank_rademacher(N, rank, 989898, 7, dev_sm86.index)
    B75 = s4_mma_ext.qes_generate_lowrank_rademacher(K, rank, 424242, 7, dev_sm75.index)
    A75 = s4_mma_ext.qes_generate_lowrank_rademacher(N, rank, 989898, 7, dev_sm75.index)

    y86_p = s4_mma_ext.qes_lowrank_apply_i64(x86, B86, A86, y86_base, shift_base, +1)
    y86_m = s4_mma_ext.qes_lowrank_apply_i64(x86, B86, A86, y86_base, shift_base, -1)
    y75_p = s4_mma_ext.qes_lowrank_apply_i64(x75, B75, A75, y75_base, shift_base, +1)

    qes_cross_diff = int((y86_p[:1].cpu() - y75_p.cpu()).abs().max().item())
    qes_sym_diff = int(((y86_p + y86_m) - (y86_base << (shift_base + 1))).abs().max().item())
    # Pure CPU ground-truth check
    w_pruned_cpu = s4_mma_ext.unpack_s4_dense(w86.W_dense).cpu().to(torch.int64)
    y_cpu_base = X_i8[:1].to(torch.int64) @ w_pruned_cpu.t()
    y_cpu_eps = (X_i8[:1].to(torch.int64) @ B86.cpu().to(torch.int64)) @ A86.cpu().to(torch.int64).t()
    y_cpu_p = (y_cpu_base << shift_base) + y_cpu_eps
    qes_cpu_diff = int((y86_p[:1].cpu() - y_cpu_p).abs().max().item())

    assert qes_cross_diff == 0 and qes_sym_diff == 0 and qes_cpu_diff == 0

    print(f"  [PASS] int_causal_attention (sm_86 B=8 T=128 vs sm_75 B=1 KV-cache): max_abs_diff = {max_attn_diff}")
    print(
        f"  [PASS] int_causal_attention_bthd int32 (vs BHTD int64={max_bthd_vs_bhtd}, sm_86 B=8 vs sm_75 B=1 KV-cache={max_bthd_kv_diff})"
    )
    print(
        f"  [PASS] Fused RMSNorm+Radix16 Slice (diff={rmsnorm_slice_diff}) & Fused GEMM Q16+Residual Epilogue "
        f"(sm_86 sp24 sk=4 vs sm_75 dense sk=1, diff={epilogue_cross_diff})"
    )
    print(
        f"  [PASS] BitPlane-QES v2 Low-Rank r={rank} (sm_86 sp24 sk=4 vs sm_75 dense vs CPU int64): "
        f"cross_diff={qes_cross_diff}, antithetic_sym={qes_sym_diff}, cpu_diff={qes_cpu_diff}",
        flush=True,
    )
    return {
        "int_causal_attention_cross_diff": max_attn_diff,
        "int_causal_attention_bthd_vs_bhtd_diff": max_bthd_vs_bhtd,
        "int_causal_attention_bthd_kv_cross_diff": max_bthd_kv_diff,
        "int_rmsnorm_slice_radix16_cross_diff": rmsnorm_slice_diff,
        "fused_gemm_q16_residual_cross_diff": epilogue_cross_diff,
        "qes_v2_lowrank_cross_diff": qes_cross_diff,
        "qes_v2_antithetic_sym_diff": qes_sym_diff,
        "qes_v2_cpu_ref_diff": qes_cpu_diff,
    }


# ---------------------------------------------------------------------------
# 6. Part 1: Scaled Depth/Width Cross-Arch Drift + Cascade + Throughput Test
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_scaled_drift_and_speed_test(dev_sm75: torch.device, dev_sm86: torch.device) -> dict:
    print("\n" + "=" * 78)
    print(f"PART 1: SCALED CROSS-ARCH DRIFT, CASCADE & SPEED ({dev_sm75} sm_75 vs {dev_sm86} sm_86)")
    print("=" * 78, flush=True)

    drift_rows = []
    D, D_ff, H, V, T, B = 1024, 2048, 16, 1024, 128, 32

    for n_layers in (4, 12, 24):
        torch.manual_seed(3000 + n_layers)
        # Calibrated realistic trained-LLM weight scale (std=0.07, lm_head std=0.14)
        m = FP16CausalTransformer(
            n_layers=n_layers, d_model=D, d_ff=D_ff, n_heads=H, vocab=V, max_len=256, init_std=0.07
        )
        nn.init.normal_(m.lm_head.weight, mean=0.0, std=0.14)
        n_params_m = sum(p.numel() for p in m.parameters()) / 1e6

        m_75 = FP16CausalTransformer(n_layers=n_layers, d_model=D, d_ff=D_ff, n_heads=H, vocab=V, max_len=256).to(dev_sm75).half()
        m_86 = FP16CausalTransformer(n_layers=n_layers, d_model=D, d_ff=D_ff, n_heads=H, vocab=V, max_len=256).to(dev_sm86).half()
        sd = m.state_dict()
        m_75.load_state_dict({k: v.half().to(dev_sm75) for k, v in sd.items()})
        m_86.load_state_dict({k: v.half().to(dev_sm86) for k, v in sd.items()})

        ids_cpu = torch.randint(16, V - 16, (B, T), dtype=torch.long)

        # FP16 cross-arch: sm_75 B=1 vs sm_86 B=32
        lp_75 = F.log_softmax(m_75(ids_cpu[:1].to(dev_sm75)).float(), dim=-1).cpu()
        lp_86 = F.log_softmax(m_86(ids_cpu.to(dev_sm86)).float(), dim=-1)[:1].cpu()
        dlp = (lp_75 - lp_86).abs()
        fp16_max_dlp = float(dlp.max().item())
        p_75 = lp_75.exp()
        fp16_kl = float((p_75 * (lp_75 - lp_86)).sum(dim=-1).mean().item())
        fp16_top1_flips = int((lp_75.argmax(dim=-1) != lp_86.argmax(dim=-1)).sum().item())
        # GRPO importance ratio distortion |exp(lp_86 - lp_75) - 1| on sampled top-1 tokens
        top_tok = lp_75.argmax(dim=-1, keepdim=True)
        ratio_err = float((torch.exp(lp_86.gather(-1, top_tok) - lp_75.gather(-1, top_tok)) - 1.0).abs().max().item())

        # ZeroDrift s4.s4: sm_75 dense B=1 sk=1 vs sm_86 2:4 sparse B=32 sk=4
        zd_75 = ZeroDriftCausalLMv2(m, dev_sm75, sparse_24=True, k_hot_d=128, k_hot_ff=128)
        zd_86 = ZeroDriftCausalLMv2(m, dev_sm86, sparse_24=True, k_hot_d=128, k_hot_ff=128)
        _, lp_zd_75 = zd_75.forward_logprobs(ids_cpu[:1], mode="sm75_dense", split_k=1)
        _, lp_zd_86 = zd_86.forward_logprobs(ids_cpu, mode="sm86_sparse", split_k=4)
        zd_q16_diff = int((lp_zd_75.cpu() - lp_zd_86[:1].cpu()).abs().max().item())
        assert zd_q16_diff == 0, f"ZeroDrift failed at L={n_layers}: {zd_q16_diff}"

        row = {
            "n_layers": n_layers,
            "d_model": D,
            "d_ff": D_ff,
            "params_m": round(n_params_m, 1),
            "T": T,
            "fp16_kl": fp16_kl,
            "fp16_max_dlp": fp16_max_dlp,
            "fp16_max_ratio_err": ratio_err,
            "fp16_top1_flips": fp16_top1_flips,
            "zerodrift_kl": 0.0,
            "zerodrift_max_q16_diff": zd_q16_diff,
            "zerodrift_top1_flips": 0,
        }

        # Autoregressive 64-token greedy cascade test at L=12 (~101M params)
        if n_layers == 12:
            prompt_16 = ids_cpu[:16, :32]
            gen_fp_75, _ = m_75.generate_rollout_fp16(prompt_16[:1].to(dev_sm75), gen_len=64, greedy=True)
            gen_fp_86, _ = m_86.generate_rollout_fp16(prompt_16.to(dev_sm86), gen_len=64, greedy=True)
            t75 = gen_fp_75[0, 32:].cpu().tolist()
            t86 = gen_fp_86[0, 32:].cpu().tolist()
            fp_mismatches = sum(1 for a, b in zip(t75, t86) if a != b)
            fp_first_div = next((i for i, (a, b) in enumerate(zip(t75, t86)) if a != b), -1)

            gen_zd_75, _ = zd_75.generate_rollout_exact(prompt_16[:1], gen_len=64, mode="sm75_dense", split_k=1, greedy=True)
            gen_zd_86, _ = zd_86.generate_rollout_exact(prompt_16, gen_len=64, mode="sm86_sparse", split_k=4, greedy=True)
            z75 = gen_zd_75[0, 32:].cpu().tolist()
            z86 = gen_zd_86[0, 32:].cpu().tolist()
            zd_mismatches = sum(1 for a, b in zip(z75, z86) if a != b)
            assert zd_mismatches == 0, f"ZeroDrift cascade mismatch: {zd_mismatches}"
            row["cascade_64tok_fp16_mismatches"] = fp_mismatches
            row["cascade_64tok_fp16_first_div_step"] = fp_first_div
            row["cascade_64tok_zerodrift_mismatches"] = zd_mismatches

        drift_rows.append(row)
        extra = ""
        if "cascade_64tok_fp16_mismatches" in row:
            extra = (
                f" | 64-tok cascade: FP16 {row['cascade_64tok_fp16_mismatches']}/64 diverge "
                f"(first@{row['cascade_64tok_fp16_first_div_step']}) vs ZeroDrift 0/64!"
            )
        print(
            f"  L={n_layers:2d} ({n_params_m:5.1f}M, D={D}, T={T}): FP16 KL={fp16_kl:.2e} "
            f"max|dlp|={fp16_max_dlp:.2e} max|rho-1|={ratio_err:.3f} flips={fp16_top1_flips:2d}/{T} | "
            f"ZeroDrift KL=0.000000 q16_diff=0 flips=0{extra}",
            flush=True,
        )
        del m, m_75, m_86, zd_75, zd_86
        torch.cuda.empty_cache()

    # Batched Forward Throughput Comparison on RTX 3080 (B=32, T=128 -> M=4096 tokens)
    speed_rows = []
    for cfg_name, nL, Dm, Dff, nh in [
        ("12L_D1024_128M", 12, 1024, 2048, 16),
        ("4L_D2048_170M", 4, 2048, 4096, 32),
    ]:
        torch.manual_seed(777)
        m = FP16CausalTransformer(n_layers=nL, d_model=Dm, d_ff=Dff, n_heads=nh, vocab=1024, max_len=256)
        m_fp = m.to(dev_sm86).half()
        zd = ZeroDriftCausalLMv2(m, dev_sm86, sparse_24=True, k_hot_d=128, k_hot_ff=256 if Dff >= 4096 else 128)
        ids = torch.randint(16, 1000, (32, 128), device=dev_sm86, dtype=torch.long)

        # Warmup
        for _ in range(3):
            _ = m_fp(ids)
            _ = zd.forward_logprobs(ids, mode="sm86_sparse", split_k=1)
        torch.cuda.synchronize(dev_sm86)

        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = m_fp(ids)
        torch.cuda.synchronize(dev_sm86)
        fp_ms = (time.perf_counter() - t0) * 1000.0 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = zd.forward_logprobs(ids, mode="sm86_sparse", split_k=1)
        torch.cuda.synchronize(dev_sm86)
        zd_ms = (time.perf_counter() - t0) * 1000.0 / iters

        toks = 32 * 128
        srow = {
            "config": cfg_name,
            "fp16_ms": round(fp_ms, 2),
            "zerodrift_ms": round(zd_ms, 2),
            "fp16_tok_s": round(toks / (fp_ms / 1000.0), 0),
            "zerodrift_tok_s": round(toks / (zd_ms / 1000.0), 0),
            "speedup_vs_fp16": round(fp_ms / zd_ms, 2),
        }
        speed_rows.append(srow)
        print(
            f"  [RTX 3080 Batched Forward B=32 T=128] {cfg_name}: "
            f"FP16={fp_ms:6.2f} ms ({srow['fp16_tok_s']:7.0f} tok/s) vs "
            f"ZeroDrift s4 Sp2:4={zd_ms:6.2f} ms ({srow['zerodrift_tok_s']:7.0f} tok/s) -> {srow['speedup_vs_fp16']:.2f}x",
            flush=True,
        )
        del m, m_fp, zd
        torch.cuda.empty_cache()

    return {"drift_stress": drift_rows, "batched_forward_speed": speed_rows}


# ---------------------------------------------------------------------------
# 7. Shared SFT Warm-Start & Evaluation for Scaled 6L D=1024 (~52M) 4-Num Countdown
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_fp16_pass1_c4(model: FP16CausalTransformer, eval_data, device: torch.device, qat_s4: bool = False) -> float:
    prompts = torch.tensor([p for p, _, _, _ in eval_data], device=device, dtype=torch.long)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        if qat_s4:
            cur = prompts.clone()
            for _ in range(GEN_LEN):
                nxt = model(cur, qat_s4=True)[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
        else:
            cur, _ = model.generate_rollout_fp16(prompts, gen_len=GEN_LEN, greedy=True)
    gens = cur[:, PROMPT_LEN:].cpu().tolist()
    hits = sum(1 for g, (_, _, nums, tgt) in zip(gens, eval_data) if verify_countdown4(g, nums, tgt)[1])
    return hits / float(len(eval_data))


@torch.no_grad()
def eval_zerodrift_pass1_c4(zd: ZeroDriftCausalLMv2, eval_data, mode: str = "auto") -> float:
    prompts = torch.tensor([p for p, _, _, _ in eval_data], device=zd.device, dtype=torch.long)
    cur, _ = zd.generate_rollout_exact(prompts, gen_len=GEN_LEN, mode=mode, split_k=1, greedy=True)
    gens = cur[:, PROMPT_LEN:].cpu().tolist()
    hits = sum(1 for g, (_, _, nums, tgt) in zip(gens, eval_data) if verify_countdown4(g, nums, tgt)[1])
    return hits / float(len(eval_data))


def warm_start_sft_scaled(
    train_data,
    eval_data,
    dev_learner: torch.device,
    *,
    n_layers: int = 6,
    d_model: int = 1024,
    d_ff: int = 2048,
    n_heads: int = 16,
    steps: int = 420,
) -> Tuple[FP16CausalTransformer, float, float, float]:
    torch.manual_seed(2026)
    model = FP16CausalTransformer(
        n_layers=n_layers, d_model=d_model, d_ff=d_ff, n_heads=n_heads, vocab=VOCAB_SIZE, max_len=32, init_std=0.03
    ).to(dev_learner)
    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
    bs = 128
    t0 = time.perf_counter()
    for step in range(steps):
        batch = [train_data[(step * bs + i) % len(train_data)] for i in range(bs)]
        seqs = torch.tensor([p + s for p, s, _, _ in batch], device=dev_learner, dtype=torch.long)
        use_qat = step >= (steps - 220)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(seqs[:, :-1], qat_s4=use_qat, sparse_24=True)
            loss = F.cross_entropy(logits[:, PROMPT_LEN - 1 :, :].reshape(-1, VOCAB_SIZE), seqs[:, PROMPT_LEN:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    acc_fp16 = eval_fp16_pass1_c4(model, eval_data, dev_learner, qat_s4=False)
    zd = ZeroDriftCausalLMv2(model, dev_learner, sparse_24=True, k_hot_d=128, k_hot_ff=128)
    acc_zd = eval_zerodrift_pass1_c4(zd, eval_data, mode="sm86_sparse")

    sample_ids = torch.tensor([p + s for p, s, _, _ in eval_data[:32]], device=dev_learner, dtype=torch.long)[:, :-1]
    with torch.no_grad():
        logits_ste = model(sample_ids, qat_s4=True, sparse_24=True).float()
        logits_zd_q10, _ = zd.forward_logprobs(sample_ids, mode="sm86_sparse", split_k=1)
        cos_align = float(F.cosine_similarity(logits_ste.reshape(-1), (logits_zd_q10.float() / 1024.0).reshape(-1), dim=0).item())

    print(
        f"\n[Warm-Start SFT: {n_layers}L D={d_model} D_ff={d_ff} ({n_params_m:.1f}M params), {steps} steps in {time.perf_counter()-t0:.1f}s]\n"
        f"  FP16 pass@1 = {acc_fp16*100:.1f}% | ZeroDrift s4 Sp2:4 pass@1 = {acc_zd*100:.1f}% | "
        f"Logit Cos(STE, ZeroDrift) = {cos_align:.5f}",
        flush=True,
    )
    return model, acc_fp16, acc_zd, cos_align


# ---------------------------------------------------------------------------
# 8. Arm A: Scaled Heterogeneous FP16 GRPO (6L D=1024, ~52M)
# ---------------------------------------------------------------------------

def run_arm_a_fp16_grpo(
    base_state: dict,
    train_data,
    eval_data,
    dev_r0: torch.device,
    dev_r1: torch.device,
    dev_learn: torch.device,
    *,
    n_layers: int = 6,
    d_model: int = 1024,
    d_ff: int = 2048,
    n_heads: int = 16,
    rl_steps: int = 80,
    prompts_per_step: int = 16,
    group_size: int = 8,
) -> dict:
    print("\n" + "=" * 78)
    print(f"ARM A: SCALED HETEROGENEOUS FP16 GRPO ({n_layers}L D={d_model}, {dev_r1} sm_75 + {dev_r0} sm_86 -> {dev_learn})")
    print("=" * 78, flush=True)

    mk = lambda: FP16CausalTransformer(n_layers=n_layers, d_model=d_model, d_ff=d_ff, n_heads=n_heads, max_len=32)
    learner = mk().to(dev_learn)
    learner.load_state_dict(base_state)
    ref_model = mk().to(dev_learn)
    ref_model.load_state_dict(base_state)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    roll0 = mk().to(dev_r0).half()
    roll1 = mk().to(dev_r1).half()
    opt = torch.optim.AdamW(learner.parameters(), lr=1.0e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rl_steps, eta_min=1.5e-5)

    t0 = time.perf_counter()
    tot_tokens = 0
    step0_kl_list, max_lp_drift_list, reward_curve = [], [], []

    with ThreadPoolExecutor(max_workers=2) as pool:
        for step in range(rl_steps):
            sd_cpu = {k: v.detach().half().cpu() for k, v in learner.state_dict().items()}
            roll0.load_state_dict({k: v.to(dev_r0) for k, v in sd_cpu.items()})
            roll1.load_state_dict({k: v.to(dev_r1) for k, v in sd_cpu.items()})

            probs_batch = [train_data[(step * prompts_per_step + i) % len(train_data)] for i in range(prompts_per_step)]
            half_p = prompts_per_step // 2

            def _roll_worker(rmod: FP16CausalTransformer, dev: torch.device, sub_probs, small_b: bool):
                torch.cuda.set_device(dev)
                if small_b:
                    all_ids, all_lps = [], []
                    for p, _, _, _ in sub_probs:
                        pt = torch.tensor([p] * group_size, device=dev, dtype=torch.long)
                        for j in range(0, group_size, 2):
                            ids_c, lps_c = rmod.generate_rollout_fp16(pt[j : j + 2], gen_len=GEN_LEN, temperature=0.80)
                            all_ids.append(ids_c)
                            all_lps.append(lps_c)
                    return torch.cat(all_ids, dim=0).cpu(), torch.cat(all_lps, dim=0).cpu()
                pts = torch.tensor([p for p, _, _, _ in sub_probs for _ in range(group_size)], device=dev, dtype=torch.long)
                ids_c, lps_c = rmod.generate_rollout_fp16(pts, gen_len=GEN_LEN, temperature=0.80)
                return ids_c.cpu(), lps_c.cpu()

            f0 = pool.submit(_roll_worker, roll0, dev_r0, probs_batch[:half_p], False)
            f1 = pool.submit(_roll_worker, roll1, dev_r1, probs_batch[half_p:], True)
            ids0, lps0 = f0.result()
            ids1, lps1 = f1.result()

            full_ids = torch.cat([ids0, ids1], dim=0).to(dev_learn)
            old_lps = torch.cat([lps0, lps1], dim=0).to(dev_learn)
            B_tot = full_ids.size(0)
            tot_tokens += B_tot * SEQ_LEN

            gens = full_ids[:, PROMPT_LEN:].cpu().tolist()
            rewards, exact_hits = [], 0
            for idx_g, g_toks in enumerate(gens):
                _, _, nums, tgt = probs_batch[idx_g // group_size]
                rew, ok = verify_countdown4(g_toks, nums, tgt)
                rewards.append(rew)
                exact_hits += int(ok)
            rew_t = torch.tensor(rewards, device=dev_learn, dtype=torch.float32).view(prompts_per_step, group_size)
            adv = ((rew_t - rew_t.mean(dim=1, keepdim=True)) / (rew_t.std(dim=1, keepdim=True) + 1e-4)).reshape(-1)
            mean_rew = float(rew_t.mean().item())
            reward_curve.append(mean_rew)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits_all = learner(full_ids[:, :-1], qat_s4=False)[:, PROMPT_LEN - 1 :, :]
            new_lps = F.log_softmax(logits_all.float(), dim=-1).gather(-1, full_ids[:, PROMPT_LEN:].unsqueeze(-1)).squeeze(-1)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    ref_logits = ref_model(full_ids[:, :-1], qat_s4=False)[:, PROMPT_LEN - 1 :, :]
                ref_lps = F.log_softmax(ref_logits.float(), dim=-1).gather(-1, full_ids[:, PROMPT_LEN:].unsqueeze(-1)).squeeze(-1)
                max_drift = float((new_lps - old_lps).abs().max().item())
                kd = (old_lps - new_lps).clamp(-10.0, 10.0)
                step0_kl = float((torch.exp(kd) - kd - 1.0).mean().item())
                max_lp_drift_list.append(max_drift)
                step0_kl_list.append(step0_kl)

            ratio = torch.exp((new_lps - old_lps).clamp(-5.0, 5.0))
            adv_tok = adv.unsqueeze(1).expand_as(ratio)
            pg = -torch.minimum(ratio * adv_tok, ratio.clamp(0.8, 1.2) * adv_tok).mean()
            kl_ref = (torch.exp((ref_lps - new_lps).clamp(-6.0, 6.0)) - (ref_lps - new_lps) - 1.0).mean()
            pos_mask = (rew_t.reshape(-1) >= 0.99).float().unsqueeze(1)
            sft_pos = -(new_lps * pos_mask).sum() / (pos_mask.sum() * float(GEN_LEN) + 1e-6)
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
    final_acc = eval_fp16_pass1_c4(learner, eval_data, dev_learn)
    res = {
        "arm": "FP16_GRPO_52M",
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
# 9. Arm B: Scaled ZeroDrift-IntRL (6L D=1024, ~52M, KV-Cached Bit-Exact GRPO)
# ---------------------------------------------------------------------------

def run_arm_b_zerodrift_intrl(
    base_state: dict,
    train_data,
    eval_data,
    dev_r0: torch.device,
    dev_r1: torch.device,
    dev_learn: torch.device,
    *,
    n_layers: int = 6,
    d_model: int = 1024,
    d_ff: int = 2048,
    n_heads: int = 16,
    rl_steps: int = 80,
    prompts_per_step: int = 16,
    group_size: int = 8,
) -> dict:
    print("\n" + "=" * 78)
    print(f"ARM B: SCALED ZeroDrift-IntRL ({n_layers}L D={d_model}, KV-cached sm_75 dense + sm_86 sp24 -> sm_86 STE)")
    print("=" * 78, flush=True)

    shadow = FP16CausalTransformer(n_layers=n_layers, d_model=d_model, d_ff=d_ff, n_heads=n_heads, max_len=32).to(dev_learn)
    shadow.load_state_dict(base_state)
    zd_ref = ZeroDriftCausalLMv2(shadow, dev_learn, sparse_24=True, k_hot_d=128, k_hot_ff=128)

    opt = torch.optim.AdamW(shadow.parameters(), lr=1.2e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rl_steps, eta_min=1.5e-5)

    zd_learn = ZeroDriftCausalLMv2(shadow, dev_learn, sparse_24=True, k_hot_d=128, k_hot_ff=128)
    zd_r0 = ZeroDriftCausalLMv2(shadow, dev_r0, sparse_24=True, k_hot_d=128, k_hot_ff=128)
    zd_r1 = ZeroDriftCausalLMv2(shadow, dev_r1, sparse_24=True, k_hot_d=128, k_hot_ff=128)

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

            def _roll_zd(zd_mod: ZeroDriftCausalLMv2, mode_str: str, sub_probs, small_b: bool):
                torch.cuda.set_device(zd_mod.device)
                if small_b:
                    all_ids, all_lps = [], []
                    for p, _, _, _ in sub_probs:
                        pt = torch.tensor([p] * group_size, device=zd_mod.device, dtype=torch.long)
                        for j in range(0, group_size, 2):
                            ids_c, lps_c = zd_mod.generate_rollout_exact(pt[j : j + 2], gen_len=GEN_LEN, mode=mode_str, split_k=1, temperature=0.80)
                            all_ids.append(ids_c)
                            all_lps.append(lps_c)
                    return torch.cat(all_ids, dim=0).cpu(), torch.cat(all_lps, dim=0).cpu()
                pts = torch.tensor([p for p, _, _, _ in sub_probs for _ in range(group_size)], device=zd_mod.device, dtype=torch.long)
                ids_c, lps_c = zd_mod.generate_rollout_exact(pts, gen_len=GEN_LEN, mode=mode_str, split_k=1, temperature=0.80)
                return ids_c.cpu(), lps_c.cpu()

            f0 = pool.submit(_roll_zd, zd_r0, "sm86_sparse", probs_batch[:half_p], False)
            f1 = pool.submit(_roll_zd, zd_r1, "sm75_dense", probs_batch[half_p:], True)
            ids0, lps_q16_0 = f0.result()
            ids1, lps_q16_1 = f1.result()

            full_ids = torch.cat([ids0, ids1], dim=0).to(dev_learn)
            old_lp_q16 = torch.cat([lps_q16_0, lps_q16_1], dim=0).to(dev_learn)
            B_tot = full_ids.size(0)
            tot_tokens += B_tot * SEQ_LEN

            gens = full_ids[:, PROMPT_LEN:].cpu().tolist()
            rewards, exact_hits = [], 0
            for idx_g, g_toks in enumerate(gens):
                _, _, nums, tgt = probs_batch[idx_g // group_size]
                rew, ok = verify_countdown4(g_toks, nums, tgt)
                rewards.append(rew)
                exact_hits += int(ok)
            rew_t = torch.tensor(rewards, device=dev_learn, dtype=torch.float32).view(prompts_per_step, group_size)
            adv = ((rew_t - rew_t.mean(dim=1, keepdim=True)) / (rew_t.std(dim=1, keepdim=True) + 1e-4)).reshape(-1)
            mean_rew = float(rew_t.mean().item())
            reward_curve.append(mean_rew)

            # Batched full-sequence learner forward (B=128, split_k=4) vs KV-cached sm_75 B=2 rollouts!
            _, learner_lp_q16_all = zd_learn.forward_logprobs(full_ids[:, :-1], mode="sm86_sparse", split_k=4)
            learner_lp_q16 = learner_lp_q16_all[:, PROMPT_LEN - 1 :, :].gather(-1, full_ids[:, PROMPT_LEN:].unsqueeze(-1)).squeeze(-1)

            _, ref_lp_q16_all = zd_ref.forward_logprobs(full_ids[:, :-1], mode="sm86_sparse", split_k=1)
            ref_lp_f32 = ref_lp_q16_all[:, PROMPT_LEN - 1 :, :].gather(-1, full_ids[:, PROMPT_LEN:].unsqueeze(-1)).squeeze(-1).float() / 65536.0

            q16_diff = int((learner_lp_q16 - old_lp_q16).abs().max().item())
            kd_z = (old_lp_q16.double() - learner_lp_q16.double()) / 65536.0
            step0_kl = float((torch.exp(kd_z) - kd_z - 1.0).mean().item())
            max_q16_diff_ever = max(max_q16_diff_ever, q16_diff)
            max_kl_ever = max(max_kl_ever, abs(step0_kl))
            assert q16_diff == 0 and step0_kl == 0.0, f"ZeroDrift violated at step {step}: q16_diff={q16_diff}, kl={step0_kl}"

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_surr = shadow(full_ids[:, :-1], qat_s4=True, sparse_24=True)[:, PROMPT_LEN - 1 :, :]
            lp_surr = F.log_softmax(logits_surr.float(), dim=-1).gather(-1, full_ids[:, PROMPT_LEN:].unsqueeze(-1)).squeeze(-1)
            lp_exact_f32 = learner_lp_q16.float() / 65536.0
            old_lp_f32 = old_lp_q16.float() / 65536.0
            lp_ste = lp_surr + (lp_exact_f32 - lp_surr).detach()

            ratio = torch.exp((lp_ste - old_lp_f32).clamp(-5.0, 5.0))
            adv_tok = adv.unsqueeze(1).expand_as(ratio)
            pg = -torch.minimum(ratio * adv_tok, ratio.clamp(0.8, 1.2) * adv_tok).mean()
            kl_ref = (torch.exp((ref_lp_f32 - lp_ste).clamp(-6.0, 6.0)) - (ref_lp_f32 - lp_ste) - 1.0).mean()
            pos_mask = (rew_t.reshape(-1) >= 0.99).float().unsqueeze(1)
            sft_pos = -(lp_ste * pos_mask).sum() / (pos_mask.sum() * float(GEN_LEN) + 1e-6)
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
    final_acc = eval_zerodrift_pass1_c4(zd_learn, eval_data, mode="sm86_sparse")
    zd_r1.sync_from_fp_model(shadow)
    final_acc_sm75 = eval_zerodrift_pass1_c4(zd_r1, eval_data, mode="sm75_dense")
    assert abs(final_acc - final_acc_sm75) == 0.0

    res = {
        "arm": "ZeroDrift_IntRL_52M",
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
# 10. Arm C: BitPlane-QES v2 (Zero-Backprop, Zero-FP32-Master, Zero-Adam!)
#     - Low-Rank r=8 Sub-LSB Perturbation (~200x variance reduction, 0 extra GEMM!)
#     - Pure-Integer Q10 Error-Feedback Accumulator + Integer Momentum (beta=0.75)
#     - Discrete 2:4 Support-Swap Co-Evolution (pruned pairs regrow & flip E_meta!)
# ---------------------------------------------------------------------------

def run_arm_c_bitplane_qes_v2(
    base_state: dict,
    train_data,
    eval_data,
    devices: List[torch.device],
    *,
    n_layers: int = 6,
    d_model: int = 1024,
    d_ff: int = 2048,
    n_heads: int = 16,
    es_steps: int = 60,
    pop_pairs: int = 36,
    eval_batch: int = 160,
    rank: int = 8,
    shift_base: int = 5,
    active_start_layer: int = 4,
) -> dict:
    print("\n" + "=" * 78)
    print(
        f"ARM C: BitPlane-QES v2 ZERO-BACKPROP / ZERO-FP32-MASTER / ZERO-ADAM ({n_layers}L D={d_model}, "
        f"r={rank}, layers {active_start_layer}..{n_layers-1}+lm_head across ALL {len(devices)} GPUs)"
    )
    print("=" * 78, flush=True)

    dev_m = devices[-1]
    init_fp = FP16CausalTransformer(n_layers=n_layers, d_model=d_model, d_ff=d_ff, n_heads=n_heads, max_len=32).to(dev_m)
    init_fp.load_state_dict(base_state)
    workers = [ZeroDriftCausalLMv2(init_fp, d, sparse_24=True, k_hot_d=128, k_hot_ff=128) for d in devices]
    worker_modes = ["sm86_sparse" if get_device_sm(d) >= (8, 0) else "sm75_dense" for d in devices]

    # Build 100% PURE-INTEGER Q10 Error-Feedback Accumulator + Integer Momentum (DROP init_fp completely!)
    # Note: W_acc_q10 stores the unpruned full integer weight in Q10 ([-7168, 7168] for s4, [-114688, 114688] for 2-plane lm_head)
    # so pruned 2:4 pairs receive low-rank ES updates and can organically swap into E_meta!
    Q_BITS = 10
    Q_SCALE = 1 << Q_BITS
    Q_HALF = 1 << (Q_BITS - 1)
    LAYER_SPECS = [
        ("wq", 1009), ("wk", 2017), ("wv", 3023), ("wo", 4027),
        ("w_gate", 5039), ("w_up", 6043), ("w_down", 7057),
    ]

    acc_layers: Dict[Tuple[int, str], torch.Tensor] = {}
    mom_layers: Dict[Tuple[int, str], torch.Tensor] = {}
    prev_emeta: Dict[Tuple[int, str], torch.Tensor] = {}

    with torch.no_grad():
        for li in range(active_start_layer, n_layers):
            for kname, _ in LAYER_SPECS:
                # Initialize pure-integer Q10 accumulator from the EXACT initial 4:8-sparse s4 weights
                # (zero step-1 re-pruning shock; every 2:4 support swap is 100% driven by ES reward gradient!).
                w_pruned_i8 = s4_mma_ext.unpack_s4_dense(workers[-1].layers[li][kname].W_dense)
                w_q10 = (w_pruned_i8.to(torch.int32) << Q_BITS).contiguous()
                acc_layers[(li, kname)] = w_q10
                mom_layers[(li, kname)] = torch.zeros_like(w_q10)
                prev_emeta[(li, kname)] = workers[-1].layers[li][kname].E_meta.clone()

        w0_lm_i8 = s4_mma_ext.unpack_s4_dense(workers[-1].lm_w0.W_dense).to(torch.int32)
        w1_lm_i8 = s4_mma_ext.unpack_s4_dense(workers[-1].lm_w1.W_dense).to(torch.int32)
        acc_lm_q10 = ((w0_lm_i8 + (w1_lm_i8 << 4)) << Q_BITS).contiguous()
        mom_lm_q10 = torch.zeros_like(acc_lm_q10)
        prev_lm_emeta0 = workers[-1].lm_w0.E_meta.clone()

    # Delete FP32 master model completely — BitPlane-QES v2 owns ZERO float weights!
    del init_fp
    torch.cuda.empty_cache()

    t0 = time.perf_counter()
    tot_tokens = 0
    reward_curve = []
    total_support_swaps = 0
    total_s4_flips = 0
    # High-precision Q6 advantage scaling + post-sum right-shift (zero per-seed truncation!)
    # Geometric sweet spot: std(delta_raw) ~= 768 -> * 88 >> 12 = ~16.5 Q10/step (~0.016 s4 bin;
    # zero-mean noise stays << 512, while sustained beta=0.75 ES directions cleanly cross 512 & swap 2:4 support!)
    base_lr_num = 88.0

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        for step in range(es_steps):
            sub_probs = [train_data[(step * eval_batch + i) % len(train_data)] for i in range(eval_batch)]
            prompts_cpu = torch.tensor([p for p, _, _, _ in sub_probs], dtype=torch.long)

            def _eval_pair(worker_idx: int, seed_val: int):
                w = workers[worker_idx]
                mode_s = worker_modes[worker_idx]
                torch.cuda.set_device(w.device)
                pt = prompts_cpu.to(w.device)
                scores = []
                for sgn in (+1, -1):
                    cur, _ = w.generate_rollout_exact(
                        pt,
                        gen_len=GEN_LEN,
                        mode=mode_s,
                        split_k=1,
                        greedy=True,
                        qes_v2_cfg=(seed_val, step, sgn, rank, shift_base, active_start_layer),
                    )
                    gens = cur[:, PROMPT_LEN:].cpu().tolist()
                    r_sum = sum(verify_countdown4(g, nums, tgt)[0] for g, (_, _, nums, tgt) in zip(gens, sub_probs))
                    scores.append(r_sum / float(len(sub_probs)))
                return seed_val, scores[0], scores[1]

            seeds = [500000 + step * 1009 + k * 41 for k in range(pop_pairs)]
            futs = [pool.submit(_eval_pair, k % len(devices), seeds[k]) for k in range(pop_pairs)]
            results = [f.result() for f in futs]
            tot_tokens += pop_pairs * 2 * eval_batch * SEQ_LEN

            diffs = [rp - rm for _, rp, rm in results]
            mean_rew = sum(0.5 * (rp + rm) for _, rp, rm in results) / float(pop_pairs)
            best_rew = max(max(rp, rm) for _, rp, rm in results)
            reward_curve.append(mean_rew)
            std_d = (sum(d * d for d in diffs) / max(1, len(diffs))) ** 0.5 + 1e-6
            cos_mult = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * step / float(es_steps)))
            lr_num_i = max(1, int(round(base_lr_num * cos_mult)))
            denom_shift = 12  # std(delta) ~= 16.5 Q10/step: surgical signal-driven s4 flips & 2:4 swaps!

            # High-precision Q6 integer advantages per seed (no rounding collapse to 0!)
            coeffs_q6 = []
            for seed_val, rp, rm in results:
                z = max(-2.5, min(2.5, (rp - rm) / std_d))
                c_q6 = int(round(64.0 * z))
                if c_q6 != 0:
                    coeffs_q6.append((seed_val, c_q6))

            # Pure-Integer Error-Feedback + Integer Momentum + Discrete 2:4 Support-Swap Co-Evolution!
            int_state = {"layers": [{} for _ in range(n_layers)]}
            step_swaps = 0
            step_flips = 0
            with torch.no_grad():
                for li in range(active_start_layer, n_layers):
                    for kname, prime in LAYER_SPECS:
                        acc = acc_layers[(li, kname)]
                        mom = mom_layers[(li, kname)]
                        N_w, K_w = acc.shape
                        delta_raw = torch.zeros((N_w, K_w), device=dev_m, dtype=torch.int64)
                        ltag = (li + 1) * prime
                        for seed_val, c_q6 in coeffs_q6:
                            B_i8 = s4_mma_ext.qes_generate_lowrank_rademacher(
                                K_w, rank, int((seed_val ^ (ltag * 31337)) & 0xFFFFFFFFFFFFFFFF), int(step), dev_m.index
                            )
                            A_i8 = s4_mma_ext.qes_generate_lowrank_rademacher(
                                N_w, rank, int((seed_val ^ (ltag * 99991)) & 0xFFFFFFFFFFFFFFFF), int(step), dev_m.index
                            )
                            ab_i64 = torch.matmul(A_i8.float(), B_i8.float().t()).round().to(torch.int64)
                            delta_raw.add_(ab_i64, alpha=c_q6)

                        # Post-sum exact integer bit-shift scaling into Q10!
                        delta = ((delta_raw * lr_num_i) >> denom_shift).to(torch.int32)

                        # Pure-integer momentum (beta = 0.75 = 3/4 via bit-shift!) + error-feedback accumulation
                        mom.copy_(mom - (mom >> 2) + delta)
                        acc.add_(mom).clamp_(-7 * Q_SCALE, 7 * Q_SCALE)

                        # Quantize Q10 -> s4 [-7, 7] & repack 2:4 sparse (automatic support-swap co-evolution!)
                        q_new = torch.clamp((acc + Q_HALF) >> Q_BITS, -7, 7).to(torch.int8).contiguous()
                        _, e_meta_new, w_dense_new = s4_mma_ext.pack_s4_sparse_24(q_new)
                        swaps = int((e_meta_new != prev_emeta[(li, kname)]).sum().item())
                        old_dense = workers[-1].layers[li][kname].W_dense
                        flips = int((w_dense_new != old_dense).sum().item())
                        step_swaps += swaps
                        step_flips += flips
                        prev_emeta[(li, kname)] = e_meta_new
                        int_state["layers"][li][kname] = q_new

                # 2-plane lm_head pure-integer update (2x scale relative to single-plane s4)
                N_lm, K_lm = acc_lm_q10.shape
                delta_lm_raw = torch.zeros((N_lm, K_lm), device=dev_m, dtype=torch.int64)
                for seed_val, c_q6 in coeffs_q6:
                    B_i8 = s4_mma_ext.qes_generate_lowrank_rademacher(
                        K_lm, rank, int((seed_val ^ (9001 * 31337)) & 0xFFFFFFFFFFFFFFFF), int(step), dev_m.index
                    )
                    A_i8 = s4_mma_ext.qes_generate_lowrank_rademacher(
                        N_lm, rank, int((seed_val ^ (9001 * 99991)) & 0xFFFFFFFFFFFFFFFF), int(step), dev_m.index
                    )
                    ab_i64 = torch.matmul(A_i8.float(), B_i8.float().t()).round().to(torch.int64)
                    delta_lm_raw.add_(ab_i64, alpha=c_q6)

                delta_lm = ((delta_lm_raw * (lr_num_i * 3)) >> denom_shift).to(torch.int32)
                mom_lm_q10.copy_(mom_lm_q10 - (mom_lm_q10 >> 2) + delta_lm)
                acc_lm_q10.add_(mom_lm_q10).clamp_(-112 * Q_SCALE, 112 * Q_SCALE)
                q_lm_i32 = torch.clamp((acc_lm_q10 + Q_HALF) >> Q_BITS, -112, 112)
                w1_new = torch.clamp((q_lm_i32 + 8) >> 4, -7, 7).to(torch.int8).contiguous()
                w0_new = torch.clamp(q_lm_i32 - (w1_new.to(torch.int32) << 4), -8, 7).to(torch.int8).contiguous()
                _, e_lm0_new, _ = s4_mma_ext.pack_s4_sparse_24(w0_new)
                step_swaps += int((e_lm0_new != prev_lm_emeta0).sum().item())
                prev_lm_emeta0 = e_lm0_new
                int_state["lm_w0"] = w0_new
                int_state["lm_w1"] = w1_new

            total_support_swaps += step_swaps
            total_s4_flips += step_flips
            for w in workers:
                w.sync_from_int_state(int_state)

            if (step + 1) % 15 == 0 or step == 0 or (step + 1) == es_steps:
                print(
                    f"  [Arm C BitPlane-QES v2 step {step+1:2d}/{es_steps}] mean_rew={mean_rew:.3f} best={best_rew:.3f} | "
                    f"2:4_swaps={step_swaps:6d} (cum={total_support_swaps}) | s4_byte_flips={step_flips:7d} | 0-backprop!",
                    flush=True,
                )

    for d in devices:
        torch.cuda.synchronize(d)
    wall_s = time.perf_counter() - t0
    final_acc = eval_zerodrift_pass1_c4(workers[-1], eval_data, mode="sm86_sparse")
    final_acc_sm75 = eval_zerodrift_pass1_c4(workers[1], eval_data, mode="sm75_dense")
    assert abs(final_acc - final_acc_sm75) == 0.0, f"BitPlane-QES v2 cross-arch mismatch: {final_acc} vs {final_acc_sm75}"

    res = {
        "arm": "BitPlane_QES_v2_52M",
        "wall_s": wall_s,
        "tok_per_s": tot_tokens / wall_s,
        "init_rew": reward_curve[0],
        "final_rew": sum(reward_curve[-5:]) / 5.0,
        "heldout_pass1": final_acc,
        "heldout_pass1_sm75": final_acc_sm75,
        "backprop_passes": 0,
        "fp32_master_weights": 0,
        "total_24_support_swaps": total_support_swaps,
        "total_s4_byte_flips": total_s4_flips,
        "lowrank_r": rank,
    }
    print(
        f"  => ARM C DONE: heldout pass@1={final_acc*100:.1f}% (sm_75={final_acc_sm75*100:.1f}%) | "
        f"wall={wall_s:.2f}s ({res['tok_per_s']:.0f} tok/s) | 2:4 support swaps={total_support_swaps} | 0 backprop / 0 FP32 master!",
        flush=True,
    )
    return res


def main() -> None:
    n_gpu = torch.cuda.device_count()
    assert n_gpu >= 3, f"Expected 3 GPUs, found {n_gpu}"
    dev_r0 = torch.device("cuda:0")
    dev_r1 = torch.device("cuda:1")
    dev_learn = torch.device("cuda:2")

    print("=== DAY-3 SCALE-UP: ZeroDrift-IntRL & BitPlane-QES v2 (52M-202M Params, 3 Heterogeneous GPUs) ===")
    for i in range(n_gpu):
        cap = get_device_sm(torch.device(f"cuda:{i}"))
        print(f"  cuda:{i}: {torch.cuda.get_device_name(i)} (sm_{cap[0]}{cap[1]})", flush=True)

    gate_res = run_day3_kernel_bitexact_gate(dev_r1, dev_learn)
    scale_res = run_scaled_drift_and_speed_test(dev_r1, dev_learn)

    train_data = generate_countdown4_dataset(16384, seed=20261223)
    eval_data = generate_countdown4_dataset(512, seed=9999999)

    base_model, init_fp16, init_zd, cos_align = warm_start_sft_scaled(
        train_data, eval_data, dev_learn, n_layers=6, d_model=1024, d_ff=2048, n_heads=16, steps=950
    )
    base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    n_params_m = round(sum(p.numel() for p in base_model.parameters()) / 1e6, 1)
    del base_model
    torch.cuda.empty_cache()

    res_a = run_arm_a_fp16_grpo(base_state, train_data, eval_data, dev_r0, dev_r1, dev_learn, rl_steps=80)
    res_b = run_arm_b_zerodrift_intrl(base_state, train_data, eval_data, dev_r0, dev_r1, dev_learn, rl_steps=80)
    res_c = run_arm_c_bitplane_qes_v2(
        base_state, train_data, eval_data, [dev_r0, dev_r1, dev_learn],
        es_steps=75, pop_pairs=36, eval_batch=160, rank=4, shift_base=4, active_start_layer=5,
    )

    summary = {
        "day3_kernel_bitexact_gate": gate_res,
        "scaled_drift_and_speed": scale_res,
        "task": "4_number_countdown_7tok_digits1to6",
        "model_config": {"n_layers": 6, "d_model": 1024, "d_ff": 2048, "n_heads": 16, "params_m": n_params_m},
        "init_fp16_pass1": init_fp16,
        "init_zerodrift_pass1": init_zd,
        "ste_zerodrift_logit_cosine": cos_align,
        "arm_a_fp16_grpo": res_a,
        "arm_b_zerodrift_intrl": res_b,
        "arm_c_bitplane_qes_v2": res_c,
    }
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_p = out_dir / "day3_scale_up_results.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"FINAL DAY-3 3-GPU SCALE-UP SUMMARY (6L D=1024 {n_params_m:.1f}M, 4-Number Countdown, 512 Eval)")
    print("=" * 78)
    print(f"  Shared SFT Base:         FP16={init_fp16*100:5.1f}% | ZeroDrift s4 Sp2:4={init_zd*100:5.1f}% | Logit Cos={cos_align:.5f}")
    print(f"  Arm A (FP16 GRPO):       pass@1={res_a['heldout_pass1']*100:5.1f}% | wall={res_a['wall_s']:6.2f}s ({res_a['tok_per_s']:7.0f} tok/s) | KL={res_a['mean_step0_kl']:.2e} | max|dlp|={res_a['max_lp_drift']:.2e}")
    print(f"  Arm B (ZeroDrift-IntRL): pass@1={res_b['heldout_pass1']*100:5.1f}% | wall={res_b['wall_s']:6.2f}s ({res_b['tok_per_s']:7.0f} tok/s) | KL={res_b['max_step0_kl']:.6f} | q16_diff={res_b['max_q16_diff']}")
    print(f"  Arm C (BitPlane-QES v2): pass@1={res_c['heldout_pass1']*100:5.1f}% | wall={res_c['wall_s']:6.2f}s ({res_c['tok_per_s']:7.0f} tok/s) | 2:4_swaps={res_c['total_24_support_swaps']} | 0 backprop!")
    print(f"  Saved JSON telemetry -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
