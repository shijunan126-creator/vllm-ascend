# SPDX-License-Identifier: Apache-2.0
"""CANN 9.3+ / Triton-Ascend 3.6+ fused operators for InfiX-V1-base on Ascend 950PR.

Phase 1 (operator-level fusion) kernels validated on Ascend950PR_9579 with
CANN 9.3.0-beta.2 against full 5-layer hybrid repeating unit [0, 1, 2, 3, 4]
(Dense FFN + 3x SWA + 1x FullAttn):

- Zero-Copy Strided-QKV Persistent-Core 2D Triton-Ascend `QKNorm + fp32 Partial RoPE + KV-Cache`:
  reads Q, K, V directly from fused `[T, q_size+k_size+v_size]` without `.split().contiguous()`
  copies, and optionally scatters K/V directly into static BSND KV-cache buffers.
- Fused `Add + RMSNorm + Dynamic MXFP8 Quant` (`npu_add_rms_norm_dynamic_mx_quant`, ~11.1us,
  faster than BF16 `npu_add_rms_norm` alone) & adaptive `InfixV1MXFP8Linear` (`1GMM` for small T,
  `npu_quant_matmul` for large T — unlocks 3-in-1 SWA QKV `N=17920` at 2.75x-2.82x speedup!).
- CANN native `npu_swiglu_mx_quant` (supporting both standard SwiGLU and Layers 39..41 `limit=16.0`)
  plus Adaptive Triton `SwiGLU (+ limit) + FP8 E4M3 Quant`.
- Full CANN 9.3 fused MoE pipeline across 4 precision modes:
  `bf16`, `fp8` (E4M3 per-channel), `mxfp8` (group-32 E8M0 FRACTAL_NZ + adaptive GMSQv2), and
  `w4a8_mxfp4` (`float4_e2m1fn_x2` FRACTAL_NZ weights + MXFP8 activations: -73.4% MoE HBM,
  54.3x S=11 / 31.8x S=640 / 47.1x Decode 433.3 tok/s on 5-layer real weights!).
- Native BSND `npu_fused_infer_attention_score_v2` helper supporting
  `learnable_sink (bf16)`, FullAttn (`128/128`), and SWA (`192/128`, `W=512`).
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch_npu

ACL_FORMAT_FRACTAL_NZ = 29
_DISABLE_FUSED_MOE_INIT_QUANT = os.environ.get("INFIX_DISABLE_FUSED_MOE_INIT_QUANT", "0") == "1"

try:
    from vllm.triton_utils import tl, triton

    _HAS_TRITON = True
except Exception:
    try:
        import triton
        import triton.language as tl

        _HAS_TRITON = True
    except Exception:  # pragma: no cover
        _HAS_TRITON = False


_VECTOR_CORE_NUM: int | None = None


def _get_vector_core_num() -> int:
    global _VECTOR_CORE_NUM
    if _VECTOR_CORE_NUM is None:
        try:
            _VECTOR_CORE_NUM = int(torch.npu.get_device_properties(0).vector_core_num)
        except Exception:
            _VECTOR_CORE_NUM = 56
    return _VECTOR_CORE_NUM


_CAUSAL_MASK_CACHE: dict[torch.device, torch.Tensor] = {}


def get_fia_causal_mask(device: torch.device) -> torch.Tensor:
    """Return cached 2048x2048 upper-triangular boolean mask for FIA_v2 sparse_mode=2/4."""
    mask = _CAUSAL_MASK_CACHE.get(device)
    if mask is None:
        mask = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=device), diagonal=1)
        _CAUSAL_MASK_CACHE[device] = mask
    return mask


class InfixV1PrecomputedRoPE(nn.Module):
    """Precomputed fp32 cos/sin lookup table for per-layer Partial RoPE."""

    def __init__(
        self,
        head_dim: int,
        partial_rotary_factor: float,
        rope_theta: float,
        max_position_embeddings: int = 8192,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.rotary_dim = int(self.head_dim * float(partial_rotary_factor))
        if self.rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim={self.rotary_dim} must be even")
        self.rope_theta = float(rope_theta)
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32, device=device) / self.rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_position_embeddings, device=inv_freq.device)

    def _build_cache(self, max_len: int, device: torch.device) -> None:
        pos = torch.arange(max_len, dtype=torch.float32, device=device)
        freqs = torch.outer(pos, self.inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_table", emb.cos().contiguous(), persistent=False)
        self.register_buffer("sin_table", emb.sin().contiguous(), persistent=False)
        self.register_buffer("cos_half", freqs.cos().contiguous(), persistent=False)
        self.register_buffer("sin_half", freqs.sin().contiguous(), persistent=False)
        self._max_cached = max_len

    def _ensure_capacity(self, positions: torch.Tensor) -> None:
        # Never read positions.max() back to the host here: `.item()` is a
        # device->host synchronization that stalls the NPU stream once per
        # attention layer (~59 us per call on Ascend950PR_9579 / CANN 9.3.0-beta.2,
        # ~0.20 ms across 5 layers, and breaks ACLGraph capture). The table is
        # pre-built for max_position_embeddings at model init; grow it explicitly
        # on the host via ensure_capacity_host() when a longer context is needed.
        if self.cos_table.device != positions.device:
            self._build_cache(self._max_cached, device=positions.device)

    def ensure_capacity_host(self, max_position: int) -> None:
        """Grow the RoPE cache from a host-known max position (zero device sync)."""
        if max_position + 1 > self._max_cached:
            self._build_cache(max_position + 1, device=self.cos_table.device)

    def get_cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(cos, sin)` in fp32 with shape `[..., 1, rotary_dim]`."""
        self._ensure_capacity(positions)
        cos = self.cos_table[positions].unsqueeze(-2)
        sin = self.sin_table[positions].unsqueeze(-2)
        return cos, sin


def infix_v1_merged_qk_partial_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply fp32 Partial RoPE to Q and K in a single `npu_rotary_mul` call."""
    nq = q.shape[-2]
    nkv = k.shape[-2]
    head_dim = q.shape[-1]
    qk = torch.cat((q, k), dim=-2)
    qk_rot, qk_pass = qk.split([rotary_dim, head_dim - rotary_dim], dim=-1)
    squeeze_batch = qk_rot.ndim == 3
    if squeeze_batch:
        qk_rot_4d, cos_4d, sin_4d = qk_rot.unsqueeze(0), cos.unsqueeze(0), sin.unsqueeze(0)
    else:
        qk_rot_4d, cos_4d, sin_4d = qk_rot, cos, sin
    qk_rot_out = torch_npu.npu_rotary_mul(qk_rot_4d.float(), cos_4d, sin_4d).to(q.dtype)
    if squeeze_batch:
        qk_rot_out = qk_rot_out.squeeze(0)
    qk_out = torch.cat((qk_rot_out, qk_pass), dim=-1)
    return qk_out.split([nq, nkv], dim=-2)


if _HAS_TRITON:

    @triton.jit
    def _infix_v1_qknorm_rope_persistent_kernel(
        q_ptr,
        k_ptr,
        q_out_ptr,
        k_out_ptr,
        qw_ptr,
        kw_ptr,
        cos_half_ptr,
        sin_half_ptr,
        pos_ptr,
        tokens,
        NUM_Q_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        ROTARY_PAIRS: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_TAIL: tl.constexpr,
        BLOCK_P: tl.constexpr,
        NUM_PROGS: tl.constexpr,
    ):
        """Persistent-core 2D vectorized QKNorm + fp32 Partial RoPE for Ascend 950PR.

        Hoists q/k norm weights once per vector core, loads cos/sin once per token,
        and processes BLOCK_H heads in 2D UB vector tiles (1.44x-7.46x faster than
        multi-op CANN across S=1..2048, cos=1.000000).
        """
        pid = tl.program_id(0)
        pairs = tl.arange(0, BLOCK_P)
        pair_mask = pairs < ROTARY_PAIRS
        tail_len: tl.constexpr = HEAD_DIM - 2 * ROTARY_PAIRS
        tail_offs = tl.arange(0, BLOCK_TAIL)
        tail_mask = tail_offs < tail_len

        qw0 = tl.load(qw_ptr + pairs, mask=pair_mask, other=0.0).to(tl.float32)[None, :]
        qw1 = tl.load(qw_ptr + ROTARY_PAIRS + pairs, mask=pair_mask, other=0.0).to(tl.float32)[None, :]
        qwt = tl.load(qw_ptr + (2 * ROTARY_PAIRS) + tail_offs, mask=tail_mask, other=0.0).to(tl.float32)[None, :]
        kw0 = tl.load(kw_ptr + pairs, mask=pair_mask, other=0.0).to(tl.float32)[None, :]
        kw1 = tl.load(kw_ptr + ROTARY_PAIRS + pairs, mask=pair_mask, other=0.0).to(tl.float32)[None, :]
        kwt = tl.load(kw_ptr + (2 * ROTARY_PAIRS) + tail_offs, mask=tail_mask, other=0.0).to(tl.float32)[None, :]

        q_hblocks: tl.constexpr = (NUM_Q_HEADS + BLOCK_H - 1) // BLOCK_H
        k_hblocks: tl.constexpr = (NUM_KV_HEADS + BLOCK_H - 1) // BLOCK_H
        tasks_per_tok: tl.constexpr = q_hblocks + k_hblocks
        total_tasks = tokens * tasks_per_tok
        h_offs_base = tl.arange(0, BLOCK_H)

        for task_id in range(pid, total_tasks, NUM_PROGS):
            tok_id = task_id // tasks_per_tok
            sub_id = task_id % tasks_per_tok
            pos = tl.load(pos_ptr + tok_id)
            cos_v = tl.load(cos_half_ptr + pos * ROTARY_PAIRS + pairs, mask=pair_mask, other=1.0).to(tl.float32)[
                None, :
            ]
            sin_v = tl.load(sin_half_ptr + pos * ROTARY_PAIRS + pairs, mask=pair_mask, other=0.0).to(tl.float32)[
                None, :
            ]

            if sub_id < q_hblocks:
                h_offs = sub_id * BLOCK_H + h_offs_base
                h_mask = h_offs < NUM_Q_HEADS
                base = (tok_id * NUM_Q_HEADS + h_offs[:, None]) * HEAD_DIM
                x0 = tl.load(q_ptr + base + pairs[None, :], mask=h_mask[:, None] & pair_mask[None, :], other=0.0).to(
                    tl.float32
                )
                x1 = tl.load(
                    q_ptr + base + ROTARY_PAIRS + pairs[None, :], mask=h_mask[:, None] & pair_mask[None, :], other=0.0
                ).to(tl.float32)
                xt = tl.load(
                    q_ptr + base + (2 * ROTARY_PAIRS) + tail_offs[None, :],
                    mask=h_mask[:, None] & tail_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1) + tl.sum(xt * xt, axis=1)
                inv_rms = tl.rsqrt(sq / HEAD_DIM + EPS)[:, None]
                n0 = (x0 * inv_rms * qw0).to(tl.bfloat16).to(tl.float32)
                n1 = (x1 * inv_rms * qw1).to(tl.bfloat16).to(tl.float32)
                nt = (xt * inv_rms * qwt).to(tl.bfloat16)
                r0 = (n0 * cos_v - n1 * sin_v).to(tl.bfloat16)
                r1 = (n0 * sin_v + n1 * cos_v).to(tl.bfloat16)
                tl.store(q_out_ptr + base + pairs[None, :], r0, mask=h_mask[:, None] & pair_mask[None, :])
                tl.store(
                    q_out_ptr + base + ROTARY_PAIRS + pairs[None, :], r1, mask=h_mask[:, None] & pair_mask[None, :]
                )
                tl.store(
                    q_out_ptr + base + (2 * ROTARY_PAIRS) + tail_offs[None, :],
                    nt,
                    mask=h_mask[:, None] & tail_mask[None, :],
                )
            else:
                k_sub = sub_id - q_hblocks
                h_offs = k_sub * BLOCK_H + h_offs_base
                h_mask = h_offs < NUM_KV_HEADS
                base = (tok_id * NUM_KV_HEADS + h_offs[:, None]) * HEAD_DIM
                x0 = tl.load(k_ptr + base + pairs[None, :], mask=h_mask[:, None] & pair_mask[None, :], other=0.0).to(
                    tl.float32
                )
                x1 = tl.load(
                    k_ptr + base + ROTARY_PAIRS + pairs[None, :], mask=h_mask[:, None] & pair_mask[None, :], other=0.0
                ).to(tl.float32)
                xt = tl.load(
                    k_ptr + base + (2 * ROTARY_PAIRS) + tail_offs[None, :],
                    mask=h_mask[:, None] & tail_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1) + tl.sum(xt * xt, axis=1)
                inv_rms = tl.rsqrt(sq / HEAD_DIM + EPS)[:, None]
                n0 = (x0 * inv_rms * kw0).to(tl.bfloat16).to(tl.float32)
                n1 = (x1 * inv_rms * kw1).to(tl.bfloat16).to(tl.float32)
                nt = (xt * inv_rms * kwt).to(tl.bfloat16)
                r0 = (n0 * cos_v - n1 * sin_v).to(tl.bfloat16)
                r1 = (n0 * sin_v + n1 * cos_v).to(tl.bfloat16)
                tl.store(k_out_ptr + base + pairs[None, :], r0, mask=h_mask[:, None] & pair_mask[None, :])
                tl.store(
                    k_out_ptr + base + ROTARY_PAIRS + pairs[None, :], r1, mask=h_mask[:, None] & pair_mask[None, :]
                )
                tl.store(
                    k_out_ptr + base + (2 * ROTARY_PAIRS) + tail_offs[None, :],
                    nt,
                    mask=h_mask[:, None] & tail_mask[None, :],
                )

    @triton.jit
    def _infix_v1_qknorm_rope_kvcache_tok_kernel(
        qkv_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        qw_ptr,
        kw_ptr,
        cos_half_ptr,
        sin_half_ptr,
        pos_ptr,
        tokens,
        QKV_STRIDE: tl.constexpr,
        K_OFFSET: tl.constexpr,
        V_OFFSET: tl.constexpr,
        NUM_Q_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        V_HEAD_DIM: tl.constexpr,
        ROTARY_PAIRS: tl.constexpr,
        EPS: tl.constexpr,
        Q_CHUNK: tl.constexpr,
        WRITE_CACHE: tl.constexpr,
        BATCH_SEQ_STRIDE: tl.constexpr = 0,
    ):
        """Roofline-saturated 56-core Token-Parallel Strided-QKV `QKNorm + fp32 Partial RoPE + Static KV-Cache`.

        Eliminates 3-way branch divergence & tail masks (15.7us @ T=1 [4.35x], 37.7us @ T=640
        achieving 1,216 GB/s = 83.8% of Ascend 950PR_9579's 1,451 GB/s peak HBM bandwidth, cos=1.000000).
        """
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        tail_len: tl.constexpr = HEAD_DIM - 2 * ROTARY_PAIRS
        pairs = tl.arange(0, ROTARY_PAIRS)
        tail_offs = tl.arange(0, tail_len)
        v_offs = tl.arange(0, V_HEAD_DIM)
        q_h_base = tl.arange(0, Q_CHUNK)
        kv_h_base = tl.arange(0, NUM_KV_HEADS)

        qw0 = tl.load(qw_ptr + pairs).to(tl.float32)[None, :]
        qw1 = tl.load(qw_ptr + ROTARY_PAIRS + pairs).to(tl.float32)[None, :]
        qwt = tl.load(qw_ptr + (2 * ROTARY_PAIRS) + tail_offs).to(tl.float32)[None, :]
        kw0 = tl.load(kw_ptr + pairs).to(tl.float32)[None, :]
        kw1 = tl.load(kw_ptr + ROTARY_PAIRS + pairs).to(tl.float32)[None, :]
        kwt = tl.load(kw_ptr + (2 * ROTARY_PAIRS) + tail_offs).to(tl.float32)[None, :]

        for tok_id in range(pid, tokens, num_progs):
            pos = tl.load(pos_ptr + tok_id).to(tl.int32)
            cos_v = tl.load(cos_half_ptr + pos * ROTARY_PAIRS + pairs).to(tl.float32)[None, :]
            sin_v = tl.load(sin_half_ptr + pos * ROTARY_PAIRS + pairs).to(tl.float32)[None, :]
            tok_qkv = tok_id * QKV_STRIDE

            for qb in range(0, NUM_Q_HEADS, Q_CHUNK):
                h = qb + q_h_base
                in_q = tok_qkv + h[:, None] * HEAD_DIM
                out_q = (tok_id * NUM_Q_HEADS + h[:, None]) * HEAD_DIM
                x0 = tl.load(qkv_ptr + in_q + pairs[None, :]).to(tl.float32)
                x1 = tl.load(qkv_ptr + in_q + ROTARY_PAIRS + pairs[None, :]).to(tl.float32)
                xt = tl.load(qkv_ptr + in_q + (2 * ROTARY_PAIRS) + tail_offs[None, :]).to(tl.float32)
                sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1) + tl.sum(xt * xt, axis=1)
                inv_rms = tl.rsqrt(sq / HEAD_DIM + EPS)[:, None]
                n0 = (x0 * inv_rms * qw0).to(tl.bfloat16).to(tl.float32)
                n1 = (x1 * inv_rms * qw1).to(tl.bfloat16).to(tl.float32)
                nt = (xt * inv_rms * qwt).to(tl.bfloat16)
                tl.store(q_out_ptr + out_q + pairs[None, :], (n0 * cos_v - n1 * sin_v).to(tl.bfloat16))
                tl.store(q_out_ptr + out_q + ROTARY_PAIRS + pairs[None, :], (n0 * sin_v + n1 * cos_v).to(tl.bfloat16))
                tl.store(q_out_ptr + out_q + (2 * ROTARY_PAIRS) + tail_offs[None, :], nt)

            in_k = tok_qkv + K_OFFSET + kv_h_base[:, None] * HEAD_DIM
            dst_tok = (
                (tok_id * BATCH_SEQ_STRIDE + pos)
                if (WRITE_CACHE and BATCH_SEQ_STRIDE > 0)
                else (pos if WRITE_CACHE else tok_id)
            )
            out_k = (dst_tok * NUM_KV_HEADS + kv_h_base[:, None]) * HEAD_DIM
            kx0 = tl.load(qkv_ptr + in_k + pairs[None, :]).to(tl.float32)
            kx1 = tl.load(qkv_ptr + in_k + ROTARY_PAIRS + pairs[None, :]).to(tl.float32)
            kxt = tl.load(qkv_ptr + in_k + (2 * ROTARY_PAIRS) + tail_offs[None, :]).to(tl.float32)
            ksq = tl.sum(kx0 * kx0, axis=1) + tl.sum(kx1 * kx1, axis=1) + tl.sum(kxt * kxt, axis=1)
            kinv = tl.rsqrt(ksq / HEAD_DIM + EPS)[:, None]
            kn0 = (kx0 * kinv * kw0).to(tl.bfloat16).to(tl.float32)
            kn1 = (kx1 * kinv * kw1).to(tl.bfloat16).to(tl.float32)
            knt = (kxt * kinv * kwt).to(tl.bfloat16)
            tl.store(k_out_ptr + out_k + pairs[None, :], (kn0 * cos_v - kn1 * sin_v).to(tl.bfloat16))
            tl.store(k_out_ptr + out_k + ROTARY_PAIRS + pairs[None, :], (kn0 * sin_v + kn1 * cos_v).to(tl.bfloat16))
            tl.store(k_out_ptr + out_k + (2 * ROTARY_PAIRS) + tail_offs[None, :], knt)

            in_v = tok_qkv + V_OFFSET + kv_h_base[:, None] * V_HEAD_DIM
            out_v = (dst_tok * NUM_KV_HEADS + kv_h_base[:, None]) * V_HEAD_DIM
            tl.store(v_out_ptr + out_v + v_offs[None, :], tl.load(qkv_ptr + in_v + v_offs[None, :]))

    @triton.jit
    def _infix_v1_qknorm_rope_kvcache_small_kernel(
        qkv_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        qw_ptr,
        kw_ptr,
        cos_half_ptr,
        sin_half_ptr,
        pos_ptr,
        QKV_STRIDE: tl.constexpr,
        K_OFFSET: tl.constexpr,
        V_OFFSET: tl.constexpr,
        NUM_Q_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        V_HEAD_DIM: tl.constexpr,
        ROTARY_PAIRS: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        WRITE_CACHE: tl.constexpr,
        BATCH_SEQ_STRIDE: tl.constexpr = 0,
    ):
        """Zero-loop direct-mapped Strided-QKV kernel for small prefill batches (2 <= T <= 15)."""
        pid = tl.program_id(0)
        q_blocks: tl.constexpr = NUM_Q_HEADS // BLOCK_Q
        tasks_per_tok: tl.constexpr = q_blocks + 2
        tok_id = pid // tasks_per_tok
        sub_id = pid % tasks_per_tok
        pos = tl.load(pos_ptr + tok_id).to(tl.int32)
        tok_qkv = tok_id * QKV_STRIDE

        tail_len: tl.constexpr = HEAD_DIM - 2 * ROTARY_PAIRS
        pairs = tl.arange(0, ROTARY_PAIRS)
        tail_offs = tl.arange(0, tail_len)

        if sub_id < q_blocks:
            cos_v = tl.load(cos_half_ptr + pos * ROTARY_PAIRS + pairs).to(tl.float32)[None, :]
            sin_v = tl.load(sin_half_ptr + pos * ROTARY_PAIRS + pairs).to(tl.float32)[None, :]
            qw0 = tl.load(qw_ptr + pairs).to(tl.float32)[None, :]
            qw1 = tl.load(qw_ptr + ROTARY_PAIRS + pairs).to(tl.float32)[None, :]
            qwt = tl.load(qw_ptr + (2 * ROTARY_PAIRS) + tail_offs).to(tl.float32)[None, :]
            h = sub_id * BLOCK_Q + tl.arange(0, BLOCK_Q)
            in_q = tok_qkv + h[:, None] * HEAD_DIM
            out_q = (tok_id * NUM_Q_HEADS + h[:, None]) * HEAD_DIM
            x0 = tl.load(qkv_ptr + in_q + pairs[None, :]).to(tl.float32)
            x1 = tl.load(qkv_ptr + in_q + ROTARY_PAIRS + pairs[None, :]).to(tl.float32)
            xt = tl.load(qkv_ptr + in_q + (2 * ROTARY_PAIRS) + tail_offs[None, :]).to(tl.float32)
            sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1) + tl.sum(xt * xt, axis=1)
            inv_rms = tl.rsqrt(sq / HEAD_DIM + EPS)[:, None]
            n0 = (x0 * inv_rms * qw0).to(tl.bfloat16).to(tl.float32)
            n1 = (x1 * inv_rms * qw1).to(tl.bfloat16).to(tl.float32)
            nt = (xt * inv_rms * qwt).to(tl.bfloat16)
            tl.store(q_out_ptr + out_q + pairs[None, :], (n0 * cos_v - n1 * sin_v).to(tl.bfloat16))
            tl.store(q_out_ptr + out_q + ROTARY_PAIRS + pairs[None, :], (n0 * sin_v + n1 * cos_v).to(tl.bfloat16))
            tl.store(q_out_ptr + out_q + (2 * ROTARY_PAIRS) + tail_offs[None, :], nt)
        elif sub_id == q_blocks:
            cos_v = tl.load(cos_half_ptr + pos * ROTARY_PAIRS + pairs).to(tl.float32)[None, :]
            sin_v = tl.load(sin_half_ptr + pos * ROTARY_PAIRS + pairs).to(tl.float32)[None, :]
            kw0 = tl.load(kw_ptr + pairs).to(tl.float32)[None, :]
            kw1 = tl.load(kw_ptr + ROTARY_PAIRS + pairs).to(tl.float32)[None, :]
            kwt = tl.load(kw_ptr + (2 * ROTARY_PAIRS) + tail_offs).to(tl.float32)[None, :]
            kh = tl.arange(0, NUM_KV_HEADS)
            in_k = tok_qkv + K_OFFSET + kh[:, None] * HEAD_DIM
            dst_tok = (
                (tok_id * BATCH_SEQ_STRIDE + pos)
                if (WRITE_CACHE and BATCH_SEQ_STRIDE > 0)
                else (pos if WRITE_CACHE else tok_id)
            )
            out_k = (dst_tok * NUM_KV_HEADS + kh[:, None]) * HEAD_DIM
            kx0 = tl.load(qkv_ptr + in_k + pairs[None, :]).to(tl.float32)
            kx1 = tl.load(qkv_ptr + in_k + ROTARY_PAIRS + pairs[None, :]).to(tl.float32)
            kxt = tl.load(qkv_ptr + in_k + (2 * ROTARY_PAIRS) + tail_offs[None, :]).to(tl.float32)
            ksq = tl.sum(kx0 * kx0, axis=1) + tl.sum(kx1 * kx1, axis=1) + tl.sum(kxt * kxt, axis=1)
            kinv = tl.rsqrt(ksq / HEAD_DIM + EPS)[:, None]
            kn0 = (kx0 * kinv * kw0).to(tl.bfloat16).to(tl.float32)
            kn1 = (kx1 * kinv * kw1).to(tl.bfloat16).to(tl.float32)
            knt = (kxt * kinv * kwt).to(tl.bfloat16)
            tl.store(k_out_ptr + out_k + pairs[None, :], (kn0 * cos_v - kn1 * sin_v).to(tl.bfloat16))
            tl.store(k_out_ptr + out_k + ROTARY_PAIRS + pairs[None, :], (kn0 * sin_v + kn1 * cos_v).to(tl.bfloat16))
            tl.store(k_out_ptr + out_k + (2 * ROTARY_PAIRS) + tail_offs[None, :], knt)
        else:
            vh = tl.arange(0, NUM_KV_HEADS)
            vo = tl.arange(0, V_HEAD_DIM)
            in_v = tok_qkv + V_OFFSET + vh[:, None] * V_HEAD_DIM
            dst_tok_v = (
                (tok_id * BATCH_SEQ_STRIDE + pos)
                if (WRITE_CACHE and BATCH_SEQ_STRIDE > 0)
                else (pos if WRITE_CACHE else tok_id)
            )
            out_v = (dst_tok_v * NUM_KV_HEADS + vh[:, None]) * V_HEAD_DIM
            tl.store(v_out_ptr + out_v + vo[None, :], tl.load(qkv_ptr + in_v + vo[None, :]))

    @triton.jit
    def _infix_v1_scatter_mx_scale_kernel(
        src_s_ptr,
        row_idx_ptr,
        dst_s_ptr,
        total_rows,
        K_TOP: tl.constexpr,
        S_COLS: tl.constexpr,
    ):
        """56-core MXFP8 E8M0 scale scatter for pre-routing MoE quantization (1.61x @ T>=128, bit-exact)."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        cols = tl.arange(0, S_COLS)
        for i in range(pid, total_rows, num_progs):
            tok = i // K_TOP
            dst = tl.load(row_idx_ptr + i)
            tl.store(dst_s_ptr + dst * S_COLS + cols, tl.load(src_s_ptr + tok * S_COLS + cols))

    @triton.jit
    def _infix_v1_swiglu_fp8_quant_kernel(
        gu_ptr,
        out_fp8_ptr,
        scale_ptr,
        num_rows,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        LIMIT: tl.constexpr,
        NUM_PROGS: tl.constexpr,
    ):
        """Fused SwiGLU (+ optional clamp LIMIT=16.0) + Per-Token FP8 E4M3 Dynamic Quant."""
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        cmask = cols < D
        row_blocks = (num_rows + BLOCK_R - 1) // BLOCK_R

        for rb in range(pid, row_blocks, NUM_PROGS):
            rows = rb * BLOCK_R + tl.arange(0, BLOCK_R)
            rmask = rows < num_rows
            mask = rmask[:, None] & cmask[None, :]
            in_base = rows[:, None] * (2 * D)
            g = tl.load(gu_ptr + in_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            u = tl.load(gu_ptr + in_base + D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if LIMIT > 0.0:
                g = tl.minimum(g, LIMIT)
                u = tl.maximum(tl.minimum(u, LIMIT), -LIMIT)
            act = g * tl.sigmoid(g) * u
            amax = tl.max(tl.abs(act), axis=1)
            scale = tl.maximum(amax / 448.0, 1e-12)
            q = (act / scale[:, None]).to(tl.float8e4nv)
            tl.store(out_fp8_ptr + rows[:, None] * D + cols[None, :], q, mask=mask)
            tl.store(scale_ptr + rows, scale, mask=rmask)


def infix_v1_qknorm_partial_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    rope_cache: InfixV1PrecomputedRoPE,
    positions: torch.Tensor,
    eps: float = 1e-5,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Q/K per-head RMSNorm + fp32 Partial RoPE (`q: [T, Nq, D]`, `k: [T, Nkv, D]`)."""
    tokens, nq, head_dim = q.shape
    nkv = k.shape[1]
    if use_triton and _HAS_TRITON and q.dtype == torch.bfloat16 and tokens > 0:
        rope_cache._ensure_capacity(positions)
        q_in = q.contiguous()
        k_in = k.contiguous()
        q_out = torch.empty_like(q_in)
        k_out = torch.empty_like(k_in)
        rotary_pairs = rope_cache.rotary_dim // 2
        block_p = 32 if rotary_pairs <= 32 else (64 if rotary_pairs <= 64 else 128)
        tail_len = head_dim - rope_cache.rotary_dim
        block_tail = 64 if tail_len <= 64 else 128
        block_h = 4 if tokens == 1 else (16 if tokens <= 16 else 32)
        num_progs = _get_vector_core_num()
        _infix_v1_qknorm_rope_persistent_kernel[(num_progs,)](
            q_in,
            k_in,
            q_out,
            k_out,
            q_norm_weight,
            k_norm_weight,
            rope_cache.cos_half,
            rope_cache.sin_half,
            positions.reshape(-1),
            tokens,
            NUM_Q_HEADS=nq,
            NUM_KV_HEADS=nkv,
            HEAD_DIM=head_dim,
            ROTARY_PAIRS=rotary_pairs,
            EPS=float(eps),
            BLOCK_H=block_h,
            BLOCK_TAIL=block_tail,
            BLOCK_P=block_p,
            NUM_PROGS=num_progs,
        )
        return q_out, k_out

    q_normed = torch_npu.npu_rms_norm(q, q_norm_weight, epsilon=eps)[0]
    k_normed = torch_npu.npu_rms_norm(k, k_norm_weight, epsilon=eps)[0]
    cos, sin = rope_cache.get_cos_sin(positions)
    return infix_v1_merged_qk_partial_rope(q_normed, k_normed, cos, sin, rope_cache.rotary_dim)


def _dispatch_strided_qkv_triton(
    qkv_2d: torch.Tensor,
    q_out: torch.Tensor,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    pos_flat: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    eps: float,
    write_cache: bool,
    batch_seq_stride: int,
) -> None:
    tokens = qkv_2d.shape[0]
    if tokens <= 0:
        return
    q_size = num_q_heads * head_dim
    k_size = num_kv_heads * head_dim
    v_size = num_kv_heads * v_head_dim
    rotary_pairs = cos_half.shape[-1]
    if 1 <= tokens <= 15 and num_q_heads % 8 == 0:
        bq = 4 if tokens == 1 else (8 if tokens <= 4 else 16 if num_q_heads % 16 == 0 else 8)
        grid = (tokens * (num_q_heads // bq + 2),)
        _infix_v1_qknorm_rope_kvcache_small_kernel[grid](
            qkv_2d,
            q_out,
            k_dst,
            v_dst,
            q_norm_weight,
            k_norm_weight,
            cos_half,
            sin_half,
            pos_flat,
            QKV_STRIDE=q_size + k_size + v_size,
            K_OFFSET=q_size,
            V_OFFSET=q_size + k_size,
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            V_HEAD_DIM=v_head_dim,
            ROTARY_PAIRS=rotary_pairs,
            EPS=float(eps),
            BLOCK_Q=bq,
            WRITE_CACHE=write_cache,
            BATCH_SEQ_STRIDE=int(batch_seq_stride),
        )
    else:
        q_chunk = 16 if num_q_heads % 16 == 0 else (8 if num_q_heads % 8 == 0 else num_q_heads)
        _infix_v1_qknorm_rope_kvcache_tok_kernel[(min(_get_vector_core_num(), tokens),)](
            qkv_2d,
            q_out,
            k_dst,
            v_dst,
            q_norm_weight,
            k_norm_weight,
            cos_half,
            sin_half,
            pos_flat,
            tokens,
            QKV_STRIDE=q_size + k_size + v_size,
            K_OFFSET=q_size,
            V_OFFSET=q_size + k_size,
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            V_HEAD_DIM=v_head_dim,
            ROTARY_PAIRS=rotary_pairs,
            EPS=float(eps),
            Q_CHUNK=q_chunk,
            WRITE_CACHE=write_cache,
            BATCH_SEQ_STRIDE=int(batch_seq_stride),
        )


@torch.library.custom_op("infix_v1::strided_qkv_no_cache", mutates_args=())
def _strided_qkv_no_cache_op(
    qkv_2d: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    pos_flat: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = qkv_2d.shape[0]
    q_out = torch.empty((tokens, num_q_heads, head_dim), dtype=qkv_2d.dtype, device=qkv_2d.device)
    k_out = torch.empty((tokens, num_kv_heads, head_dim), dtype=qkv_2d.dtype, device=qkv_2d.device)
    v_out = torch.empty((tokens, num_kv_heads, v_head_dim), dtype=qkv_2d.dtype, device=qkv_2d.device)
    _dispatch_strided_qkv_triton(
        qkv_2d,
        q_out,
        k_out,
        v_out,
        q_norm_weight,
        k_norm_weight,
        cos_half,
        sin_half,
        pos_flat,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        eps=eps,
        write_cache=False,
        batch_seq_stride=0,
    )
    return q_out, k_out, v_out


@_strided_qkv_no_cache_op.register_fake
def _strided_qkv_no_cache_fake(
    qkv_2d: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    pos_flat: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = qkv_2d.shape[0]
    return (
        qkv_2d.new_empty((tokens, num_q_heads, head_dim)),
        qkv_2d.new_empty((tokens, num_kv_heads, head_dim)),
        qkv_2d.new_empty((tokens, num_kv_heads, v_head_dim)),
    )


@torch.library.custom_op("infix_v1::strided_qkv_cache", mutates_args=("k_cache", "v_cache"))
def _strided_qkv_cache_op(
    qkv_2d: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    pos_flat: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    eps: float,
    batch_seq_stride: int,
) -> torch.Tensor:
    tokens = qkv_2d.shape[0]
    q_out = torch.empty((tokens, num_q_heads, head_dim), dtype=qkv_2d.dtype, device=qkv_2d.device)
    _dispatch_strided_qkv_triton(
        qkv_2d,
        q_out,
        k_cache,
        v_cache,
        q_norm_weight,
        k_norm_weight,
        cos_half,
        sin_half,
        pos_flat,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        eps=eps,
        write_cache=True,
        batch_seq_stride=batch_seq_stride,
    )
    return q_out


@_strided_qkv_cache_op.register_fake
def _strided_qkv_cache_fake(
    qkv_2d: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    pos_flat: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    eps: float,
    batch_seq_stride: int,
) -> torch.Tensor:
    return qkv_2d.new_empty((qkv_2d.shape[0], num_q_heads, head_dim))


def infix_v1_strided_qkv_qknorm_rope_kvcache(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    rope_cache: InfixV1PrecomputedRoPE,
    positions: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    eps: float = 1e-5,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    batch_seq_stride: int = 0,
    q_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy Strided-QKV `QKNorm + fp32 Partial RoPE + Direct Static KV-Cache` (Stage 7+ / ACLGraph).

    Wrapped via `torch.library.custom_op` so `torch.compile` / Dynamo dynamic-shape tracing
    produces zero graph breaks and zero SymInt constraint violations.
    """
    qkv_2d = qkv.reshape(-1, qkv.shape[-1])
    if not qkv_2d.is_contiguous():
        qkv_2d = qkv_2d.contiguous()
    write_cache = k_cache is not None and v_cache is not None

    if _HAS_TRITON and qkv_2d.dtype == torch.bfloat16:
        rope_cache._ensure_capacity(positions)
        pos_flat = positions.reshape(-1)
        if write_cache:
            assert k_cache is not None and v_cache is not None
            if q_out is not None and not torch.compiler.is_compiling():
                _dispatch_strided_qkv_triton(
                    qkv_2d,
                    q_out,
                    k_cache,
                    v_cache,
                    q_norm_weight,
                    k_norm_weight,
                    rope_cache.cos_half,
                    rope_cache.sin_half,
                    pos_flat,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    v_head_dim=v_head_dim,
                    eps=float(eps),
                    write_cache=True,
                    batch_seq_stride=int(batch_seq_stride),
                )
                return q_out, k_cache, v_cache
            q_res = _strided_qkv_cache_op(
                qkv_2d,
                q_norm_weight,
                k_norm_weight,
                rope_cache.cos_half,
                rope_cache.sin_half,
                pos_flat,
                k_cache,
                v_cache,
                int(num_q_heads),
                int(num_kv_heads),
                int(head_dim),
                int(v_head_dim),
                float(eps),
                int(batch_seq_stride),
            )
            if q_out is not None:
                q_out.copy_(q_res.view_as(q_out))
                return q_out, k_cache, v_cache
            return q_res, k_cache, v_cache

        q_res, k_res, v_res = _strided_qkv_no_cache_op(
            qkv_2d,
            q_norm_weight,
            k_norm_weight,
            rope_cache.cos_half,
            rope_cache.sin_half,
            pos_flat,
            int(num_q_heads),
            int(num_kv_heads),
            int(head_dim),
            int(v_head_dim),
            float(eps),
        )
        if q_out is not None:
            q_out.copy_(q_res.view_as(q_out))
            return q_out, k_res, v_res
        return q_res, k_res, v_res

    tokens = qkv_2d.shape[0]
    q_size = num_q_heads * head_dim
    k_size = num_kv_heads * head_dim
    v_size = num_kv_heads * v_head_dim
    q, k, v = qkv_2d.split([q_size, k_size, v_size], dim=-1)
    q_out_calc, k_out = infix_v1_qknorm_partial_rope(
        q.view(tokens, num_q_heads, head_dim),
        k.view(tokens, num_kv_heads, head_dim),
        q_norm_weight,
        k_norm_weight,
        rope_cache,
        positions,
        eps=eps,
        use_triton=False,
    )
    if q_out is not None:
        q_out.copy_(q_out_calc.view_as(q_out))
    else:
        q_out = q_out_calc
    v_out = v.view(tokens, num_kv_heads, v_head_dim).contiguous()
    if write_cache:
        assert k_cache is not None and v_cache is not None
        pos = positions.reshape(-1)
        if batch_seq_stride > 0:
            batch_idx = torch.arange(tokens, device=pos.device, dtype=pos.dtype)
            k_cache[batch_idx, pos] = k_out
            v_cache[batch_idx, pos] = v_out
        else:
            k_cache[0, pos] = k_out
            v_cache[0, pos] = v_out
        return q_out, k_cache, v_cache
    return q_out, k_out, v_out


@torch.library.custom_op("infix_v1::rms_norm_dyn_mx_quant", mutates_args=())
def _rms_norm_dyn_mx_quant_op(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_q, x_s, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
        x_2d, weight, epsilon=eps, dst_type=torch_npu.float8_e4m3fn
    )
    return x_q, x_s


@_rms_norm_dyn_mx_quant_op.register_fake
def _rms_norm_dyn_mx_quant_fake(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    t, hd = x_2d.shape
    return (
        torch.empty((t, hd), dtype=torch.float8_e4m3fn, device=x_2d.device),
        torch.empty((t, hd // 64, 2), dtype=torch.uint8, device=x_2d.device),
    )


@torch.library.custom_op("infix_v1::add_rms_norm_dyn_mx_quant", mutates_args=())
def _add_rms_norm_dyn_mx_quant_op(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    residual_2d: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_q, res_2d, x_s, _ = torch_npu.npu_add_rms_norm_dynamic_mx_quant(
        residual_2d, x_2d, weight, epsilon=eps, dst_type=torch_npu.float8_e4m3fn
    )
    return x_q, x_s, res_2d


@_add_rms_norm_dyn_mx_quant_op.register_fake
def _add_rms_norm_dyn_mx_quant_fake(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    residual_2d: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t, hd = x_2d.shape
    return (
        torch.empty((t, hd), dtype=torch.float8_e4m3fn, device=x_2d.device),
        torch.empty((t, hd // 64, 2), dtype=torch.uint8, device=x_2d.device),
        torch.empty_like(x_2d),
    )


def infix_v1_add_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Native CANN 9.3 `(Residual Add +) RMSNorm` via `torch_npu.npu_add_rms_norm` (Ascend 950PR safe)."""
    if residual is None:
        out, _ = torch_npu.npu_rms_norm(x, weight, epsilon=eps)
        return out, x
    out, _, res_out = torch_npu.npu_add_rms_norm(x, residual, weight, epsilon=eps)
    return out, res_out


def infix_v1_add_rms_norm_dynamic_mx_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused `(Residual Add +) RMSNorm + Dynamic MXFP8 Quant` (~11.1us on Ascend 950PR).

    Returns `(x_mx_q, x_mx_scale, residual_out)` with `x_mx_q` in `float8_e4m3fn` and
    `x_mx_scale` in `uint8` (E8M0 group-32 scale).
    """
    orig_shape = x.shape
    hd = orig_shape[-1]
    x_2d = x.reshape(-1, hd)
    if residual is None:
        x_q, x_s = _rms_norm_dyn_mx_quant_op(x_2d, weight, float(eps))
        return x_q, x_s, x
    x_q, x_s, res_out = _add_rms_norm_dyn_mx_quant_op(x_2d, weight, residual.reshape(-1, hd), float(eps))
    return x_q, x_s, res_out.view(orig_shape)


_MXFP8_GL_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def _get_mxfp8_gl(t: int, device: torch.device) -> torch.Tensor:
    key = (device, t)
    g = _MXFP8_GL_CACHE.get(key)
    if g is None:
        g = torch.tensor([t], dtype=torch.int64, device=device)
        _MXFP8_GL_CACHE[key] = g
    return g


@torch.library.custom_op("infix_v1::mxfp8_matmul_prequant", mutates_args=())
def _mxfp8_matmul_prequant_op(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    w_t: torch.Tensor,
    s_t: torch.Tensor,
    use_1gmm_small_t: bool,
    small_t_thresh: int,
) -> torch.Tensor:
    t = x_q.shape[0]
    if use_1gmm_small_t and t <= small_t_thresh:
        gl = _get_mxfp8_gl(t, x_q.device)
        return torch_npu.npu_grouped_matmul(
            [x_q],
            [w_t.unsqueeze(0)],
            scale=[s_t.unsqueeze(0)],
            per_token_scale=[x_s],
            group_list=gl,
            split_item=2,
            group_type=0,
            output_dtype=torch.bfloat16,
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        )[0]
    return torch_npu.npu_quant_matmul(
        x_q,
        w_t,
        s_t,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=x_s,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, 32],
    )


@_mxfp8_matmul_prequant_op.register_fake
def _mxfp8_matmul_prequant_fake(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    w_t: torch.Tensor,
    s_t: torch.Tensor,
    use_1gmm_small_t: bool,
    small_t_thresh: int,
) -> torch.Tensor:
    return torch.empty((x_q.shape[0], w_t.shape[1]), dtype=torch.bfloat16, device=x_q.device)


@torch.library.custom_op("infix_v1::mxfp8_linear", mutates_args=())
def _mxfp8_linear_op(
    x_2d: torch.Tensor,
    w_t: torch.Tensor,
    s_t: torch.Tensor,
    use_1gmm_small_t: bool,
    small_t_thresh: int,
) -> torch.Tensor:
    x_q, x_s = torch_npu.npu_dynamic_mx_quant(x_2d, dst_type=torch_npu.float8_e4m3fn)
    return _mxfp8_matmul_prequant_op(x_q, x_s, w_t, s_t, use_1gmm_small_t, small_t_thresh)


@_mxfp8_linear_op.register_fake
def _mxfp8_linear_fake(
    x_2d: torch.Tensor,
    w_t: torch.Tensor,
    s_t: torch.Tensor,
    use_1gmm_small_t: bool,
    small_t_thresh: int,
) -> torch.Tensor:
    return torch.empty((x_2d.shape[0], w_t.shape[1]), dtype=torch.bfloat16, device=x_2d.device)


class InfixV1MXFP8Linear(nn.Module):
    """Adaptive MXFP8 Linear (`1GMM` for small T, `npu_quant_matmul` for large T) on Ascend 950PR.

    Backed by `torch.library.custom_op` so `torch.compile` / Dynamo dynamic-shape tracing
    has zero `ConstraintViolationError` and zero graph breaks, while device-keyed `_MXFP8_GL_CACHE`
    remains safe across `.to(device)` migrations and cold `NPUGraph` captures (`B=1..32`).
    """

    def __init__(self, weight_bf16: torch.Tensor, use_1gmm_small_t: bool = True, small_t_thresh: int = 32) -> None:
        super().__init__()
        self.out_features, self.in_features = weight_bf16.shape
        self.use_1gmm_small_t = use_1gmm_small_t
        self.small_t_thresh = small_t_thresh
        with torch.no_grad():
            wq, ws = torch_npu.npu_dynamic_mx_quant(weight_bf16.contiguous(), dst_type=torch_npu.float8_e4m3fn)
            self.w_t = nn.Parameter(wq.t().contiguous(), requires_grad=False)
            self.s_t = nn.Parameter(ws.transpose(0, 1).contiguous(), requires_grad=False)
        if use_1gmm_small_t:
            dev = self.w_t.device
            for b in (1, 2, 4, 8, 16, 32):
                if b <= small_t_thresh:
                    _get_mxfp8_gl(b, dev)

    def forward_prequant(self, x_q: torch.Tensor, x_s: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
        out = _mxfp8_matmul_prequant_op(
            x_q,
            x_s,
            self.w_t,
            self.s_t,
            bool(self.use_1gmm_small_t),
            int(self.small_t_thresh),
        )
        return out.view(*orig_shape[:-1], self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        out = _mxfp8_linear_op(
            x.reshape(-1, self.in_features),
            self.w_t,
            self.s_t,
            bool(self.use_1gmm_small_t),
            int(self.small_t_thresh),
        )
        return out.view(*orig_shape[:-1], self.out_features)


@torch.library.custom_op("infix_v1::adaptive_mxfp8_linear", mutates_args=())
def _adaptive_mxfp8_linear_op(
    x_2d: torch.Tensor,
    bf16_weight: torch.Tensor,
    mx_w_t: torch.Tensor,
    mx_s_t: torch.Tensor,
    mxfp8_thresh: int,
) -> torch.Tensor:
    if x_2d.shape[0] >= mxfp8_thresh:
        return _mxfp8_linear_op(x_2d, mx_w_t, mx_s_t, False, 0)
    return torch.nn.functional.linear(x_2d, bf16_weight)


@_adaptive_mxfp8_linear_op.register_fake
def _adaptive_mxfp8_linear_fake(
    x_2d: torch.Tensor,
    bf16_weight: torch.Tensor,
    mx_w_t: torch.Tensor,
    mx_s_t: torch.Tensor,
    mxfp8_thresh: int,
) -> torch.Tensor:
    return x_2d.new_empty((x_2d.shape[0], bf16_weight.shape[0]))


class InfixV1AdaptiveMXFP8Linear(nn.Module):
    """Token-count adaptive BF16/MXFP8 linear (`T < mxfp8_thresh`: BF16 L2-hit; `T >= mxfp8_thresh`: MXFP8).

    Verified on Ascend950PR_9579 for `o_proj` and `share_expert`: avoids T=1/11 dynamic-quant
    overhead while saving -0.42 ms (-2.8%) at S=640 across 5 layers with <0.3 GiB extra weight HBM.
    Dynamo-safe under dynamic token shapes via `infix_v1::adaptive_mxfp8_linear`.
    """

    def __init__(self, bf16_linear: nn.Module, mxfp8_thresh: int = 128) -> None:
        super().__init__()
        self.bf16_linear = bf16_linear
        self.mxfp8_thresh = int(mxfp8_thresh)
        self.mx_linear = InfixV1MXFP8Linear(bf16_linear.weight.data, use_1gmm_small_t=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self.bf16_linear, "bias", None) is None:
            orig_shape = x.shape
            out = _adaptive_mxfp8_linear_op(
                x.reshape(-1, orig_shape[-1]),
                self.bf16_linear.weight,
                self.mx_linear.w_t,
                self.mx_linear.s_t,
                self.mxfp8_thresh,
            )
            return out.view(*orig_shape[:-1], self.mx_linear.out_features)
        num_tokens = x.numel() // x.shape[-1]
        if num_tokens >= self.mxfp8_thresh:
            return self.mx_linear(x)
        out = self.bf16_linear(x)
        return out[0] if isinstance(out, tuple) else out


def infix_v1_swiglu(x: torch.Tensor, limit: float = 0.0) -> torch.Tensor:
    """Fused SwiGLU or ClippedSwiGLU (`limit > 0`, e.g. 16.0 on layers 39..41)."""
    if limit > 0.0:
        return torch_npu.npu_clipped_swiglu(x, dim=-1, alpha=1.0, limit=limit, bias=0.0, interleaved=False)
    return torch_npu.npu_swiglu(x, dim=-1)


@torch.library.custom_op("infix_v1::swiglu_mx_quant", mutates_args=())
def _swiglu_mx_quant_op(gu: torch.Tensor, limit: float) -> tuple[torch.Tensor, torch.Tensor]:
    if limit > 0.0:
        return torch_npu.npu_swiglu_mx_quant(
            gu,
            activate_left=True,
            swiglu_mode=2,
            clamp_limit=limit,
            glu_alpha=1.0,
            glu_bias=0.0,
            dst_type=torch_npu.float8_e4m3fn,
        )
    return torch_npu.npu_swiglu_mx_quant(
        gu,
        activate_left=True,
        swiglu_mode=0,
        dst_type=torch_npu.float8_e4m3fn,
    )


@_swiglu_mx_quant_op.register_fake
def _swiglu_mx_quant_fake(gu: torch.Tensor, limit: float) -> tuple[torch.Tensor, torch.Tensor]:
    t = gu.shape[0]
    inter = gu.shape[-1] // 2
    return (
        torch.empty((t, inter), dtype=torch.float8_e4m3fn, device=gu.device),
        torch.empty((t, inter // 64, 2), dtype=torch.uint8, device=gu.device),
    )


def infix_v1_swiglu_mx_quant(gu: torch.Tensor, limit: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """CANN 9.3 native fused `SwiGLU (+ optional clamp limit=16.0) + Dynamic MXFP8 Quant` (~14-15us)."""
    return _swiglu_mx_quant_op(gu, float(limit))


@torch.library.custom_op("infix_v1::adaptive_mxfp8_mlp", mutates_args=())
def _adaptive_mxfp8_mlp_op(
    x_2d: torch.Tensor,
    bf16_gu_w: torch.Tensor,
    bf16_down_w: torch.Tensor,
    mx_gu_w_t: torch.Tensor,
    mx_gu_s_t: torch.Tensor,
    mx_down_w_t: torch.Tensor,
    mx_down_s_t: torch.Tensor,
    mxfp8_thresh: int,
    swiglu_limit: float,
) -> torch.Tensor:
    if x_2d.shape[0] >= mxfp8_thresh:
        gu = _mxfp8_linear_op(x_2d, mx_gu_w_t, mx_gu_s_t, False, 0)
        act_q, act_s = _swiglu_mx_quant_op(gu, swiglu_limit)
        return _mxfp8_matmul_prequant_op(act_q, act_s, mx_down_w_t, mx_down_s_t, False, 0)
    gu = torch.nn.functional.linear(x_2d, bf16_gu_w)
    act = infix_v1_swiglu(gu, limit=swiglu_limit)
    return torch.nn.functional.linear(act, bf16_down_w)


@_adaptive_mxfp8_mlp_op.register_fake
def _adaptive_mxfp8_mlp_fake(
    x_2d: torch.Tensor,
    bf16_gu_w: torch.Tensor,
    bf16_down_w: torch.Tensor,
    mx_gu_w_t: torch.Tensor,
    mx_gu_s_t: torch.Tensor,
    mx_down_w_t: torch.Tensor,
    mx_down_s_t: torch.Tensor,
    mxfp8_thresh: int,
    swiglu_limit: float,
) -> torch.Tensor:
    return x_2d.new_empty((x_2d.shape[0], bf16_down_w.shape[0]))


def infix_v1_adaptive_mxfp8_mlp(
    x: torch.Tensor,
    bf16_gu_w: torch.Tensor,
    bf16_down_w: torch.Tensor,
    gate_up_mx: InfixV1MXFP8Linear,
    down_mx: InfixV1MXFP8Linear,
    *,
    mxfp8_thresh: int = 128,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Dynamo-safe token-count adaptive BF16/MXFP8 SwiGLU MLP (used by Shared Expert)."""
    orig_shape = x.shape
    out = _adaptive_mxfp8_mlp_op(
        x.reshape(-1, orig_shape[-1]),
        bf16_gu_w,
        bf16_down_w,
        gate_up_mx.w_t,
        gate_up_mx.s_t,
        down_mx.w_t,
        down_mx.s_t,
        int(mxfp8_thresh),
        float(swiglu_limit),
    )
    return out.view(*orig_shape[:-1], down_mx.out_features)


def infix_v1_swiglu_fp8_quant(gu: torch.Tensor, limit: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Adaptive SwiGLU (+ optional clamp) + Per-Token FP8 E4M3 Dynamic Quant."""
    t_rows, two_d = gu.shape
    inter = two_d // 2
    if _HAS_TRITON and gu.dtype == torch.bfloat16 and (t_rows <= 512 or limit > 0.0):
        out_fp8 = torch.empty((t_rows, inter), dtype=torch.float8_e4m3fn, device=gu.device)
        scale = torch.empty((t_rows,), dtype=torch.float32, device=gu.device)
        block_d = 1 << (inter - 1).bit_length()
        block_r = 1 if t_rows <= 48 else 4
        num_progs = _get_vector_core_num()
        _infix_v1_swiglu_fp8_quant_kernel[(num_progs,)](
            gu.contiguous(),
            out_fp8,
            scale,
            t_rows,
            D=inter,
            BLOCK_D=block_d,
            BLOCK_R=block_r,
            LIMIT=float(limit),
            NUM_PROGS=num_progs,
        )
        return out_fp8, scale

    act = infix_v1_swiglu(gu, limit=limit)
    return torch_npu.npu_dynamic_quant(act, dst_type=torch_npu.float8_e4m3fn)


def _routed_moe_impl(
    x_2d: torch.Tensor,
    gate_weight: torch.Tensor,
    router_bias: torch.Tensor | None,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    num_experts: int,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    swiglu_limit: float,
    shared_out_2d: torch.Tensor | None,
    residual_2d: torch.Tensor | None,
    w_gate_up_scale: torch.Tensor | None,
    w_down_scale: torch.Tensor | None,
    quant_mode: str,
    gate_weight_t: torch.Tensor | None,
    router_precision: str,
    prequant_x: torch.Tensor | None = None,
    prequant_x_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    hd = x_2d.shape[-1]
    num_tokens = x_2d.shape[0]

    # Scoped HF32 (default: 3.47x faster @ T=640, 99.84%-100% real top-13 match) or exact FP32 fallback
    prev_hf32 = torch_npu.npu.matmul.allow_hf32
    torch_npu.npu.matmul.allow_hf32 = router_precision == "hf32"
    try:
        if gate_weight_t is not None:
            router_logits = torch.mm(x_2d.to(torch.float32), gate_weight_t)
        else:
            router_logits = x_2d.to(torch.float32) @ gate_weight.t().to(torch.float32)
    finally:
        torch_npu.npu.matmul.allow_hf32 = prev_hf32

    topk_weights, topk_indices, _ = torch_npu.npu_moe_gating_top_k(
        router_logits,
        top_k,
        bias=router_bias,
        k_group=1,
        group_count=1,
        group_select_mode=0,
        renorm=0 if norm_topk_prob else 1,
        norm_type=1,  # sigmoid
        out_flag=False,
        routed_scaling_factor=routed_scaling_factor,
        eps=1e-20,
    )
    topk_idx_i32 = topk_indices.to(torch.int32)

    # Real Layer 1 MoE sweep: GMSQv2 wins at decode (T<=64) and T=512..1024;
    # GMM1+swiglu_mx_quant wins at T>=2048 under real router skew.
    use_mxfp8_gmsqv2 = (
        quant_mode == "mxfp8"
        and swiglu_limit == 0.0
        and (num_tokens <= 64 or 512 <= num_tokens <= 1024)
    )
    gl_type = 0 if use_mxfp8_gmsqv2 else 1

    # Fused Routing + MXFP8 Quant (CANN 9.3 quant_mode=3): eliminates both DynamicMxQuant
    # and _infix_v1_scatter_mx_scale_kernel (1.36x-1.55x faster across T=1..8192).
    use_fused_mx_init = (
        not _DISABLE_FUSED_MOE_INIT_QUANT
        and quant_mode in ("mxfp8", "w4a8_mxfp4")
        and x_2d.dtype == torch.bfloat16
        and hd % 64 == 0
    )
    # Ultra-low-BS fused GMM2 + FinalizeRouting beats GMM2 + npu_moe_finalize_routing at T<=2.
    use_fused_gmm2_finalize = (
        quant_mode == "mxfp8"
        and num_tokens <= 2
        and residual_2d is None
    )
    row_idx_type = 1 if use_fused_gmm2_finalize else 0

    # Adaptive Pre-Routing MXFP8 Quant (fallback when fused quant_mode=3 is disabled or non-BF16).
    use_preroute_mx = (
        not use_fused_mx_init
        and quant_mode in ("mxfp8", "w4a8_mxfp4")
        and num_tokens >= 128
        and _HAS_TRITON
        and hd % 64 == 0
    )
    if use_fused_mx_init:
        ex_q, row_idx, group_list, ex_s_2d = torch_npu.npu_moe_init_routing_v2(
            x_2d,
            topk_idx_i32,
            active_num=num_tokens * top_k,
            expert_capacity=-1,
            expert_num=num_experts,
            drop_pad_mode=0,
            expert_tokens_num_type=gl_type,
            expert_tokens_num_flag=True,
            quant_mode=3,
            active_expert_range=[0, num_experts],
            row_idx_type=row_idx_type,
        )
        ex_s = ex_s_2d.reshape(num_tokens * top_k, hd // 64, 2)
        exp_x = None
    elif use_preroute_mx:
        if prequant_x is not None and prequant_x_scale is not None:
            xq_in, xs_in = prequant_x, prequant_x_scale
        else:
            xq_in, xs_in = torch_npu.npu_dynamic_mx_quant(x_2d, dst_type=torch_npu.float8_e4m3fn)
        exp_i8, row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
            xq_in.view(torch.int8),
            topk_idx_i32,
            active_num=num_tokens * top_k,
            expert_capacity=-1,
            expert_num=num_experts,
            drop_pad_mode=0,
            expert_tokens_num_type=gl_type,
            expert_tokens_num_flag=True,
            quant_mode=-1,
            active_expert_range=[0, num_experts],
            row_idx_type=row_idx_type,
        )
        ex_q = exp_i8.view(torch.float8_e4m3fn)
        scale_cols = hd // 32
        ex_s = torch.empty((num_tokens * top_k, scale_cols // 2, 2), dtype=torch.uint8, device=x_2d.device)
        _infix_v1_scatter_mx_scale_kernel[(min(_get_vector_core_num(), num_tokens * top_k),)](
            xs_in.view(num_tokens, scale_cols),
            row_idx,
            ex_s.view(num_tokens * top_k, scale_cols),
            num_tokens * top_k,
            K_TOP=top_k,
            S_COLS=scale_cols,
        )
        exp_x = None
    else:
        exp_x, row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
            x_2d,
            topk_idx_i32,
            active_num=num_tokens * top_k,
            expert_capacity=-1,
            expert_num=num_experts,
            drop_pad_mode=0,
            expert_tokens_num_type=gl_type,
            expert_tokens_num_flag=True,
            quant_mode=-1,
            active_expert_range=[0, num_experts],
            row_idx_type=row_idx_type,
        )
        ex_q = ex_s = None

    if quant_mode == "w4a8_mxfp4":
        if ex_q is None:
            ex_q, ex_s = torch_npu.npu_dynamic_mx_quant(exp_x, dst_type=torch_npu.float8_e4m3fn)
        gu = torch_npu.npu_grouped_matmul(
            [ex_q],
            [w_gate_up],
            scale=None,
            antiquant_scale=[w_gate_up_scale],
            per_token_scale=[ex_s],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            group_list=group_list,
            split_item=2,
            group_type=0,
            group_list_type=1,
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
            output_dtype=x_2d.dtype,
        )[0]
        ac_q, ac_s = infix_v1_swiglu_mx_quant(gu, limit=swiglu_limit)
        down = torch_npu.npu_grouped_matmul(
            [ac_q],
            [w_down],
            scale=None,
            antiquant_scale=[w_down_scale],
            per_token_scale=[ac_s],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            group_list=group_list,
            split_item=2,
            group_type=0,
            group_list_type=1,
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
            output_dtype=x_2d.dtype,
        )[0]
    elif quant_mode == "mxfp8":
        if ex_q is None:
            ex_q, ex_s = torch_npu.npu_dynamic_mx_quant(exp_x, dst_type=torch_npu.float8_e4m3fn)
        if use_mxfp8_gmsqv2:
            ac_q, ac_s = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
                x=ex_q,
                weight=[w_gate_up],
                group_list=group_list,
                weight_scale=[w_gate_up_scale],
                x_scale=ex_s,
                dequant_mode=2,
                quant_mode=2,
                dequant_dtype=torch.float32,
                quant_dtype=torch.float8_e4m3fn,
                x_dtype=None,
                weight_dtype=None,
                weight_scale_dtype=torch_npu.float8_e8m0fnu,
                x_scale_dtype=torch_npu.float8_e8m0fnu,
            )
        else:
            gu = torch_npu.npu_grouped_matmul(
                [ex_q],
                [w_gate_up],
                scale=[w_gate_up_scale],
                per_token_scale=[ex_s],
                group_list=group_list,
                split_item=3,
                group_type=0,
                group_list_type=1,
                output_dtype=x_2d.dtype,
                scale_dtype=torch_npu.float8_e8m0fnu,
                per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            )[0]
            ac_q, ac_s = infix_v1_swiglu_mx_quant(gu, limit=swiglu_limit)
        if use_fused_gmm2_finalize:
            orig_t = torch.div(row_idx, top_k, rounding_mode="floor").to(torch.int64)
            sorted_w = topk_weights.reshape(-1)[row_idx]
            out_f32 = torch_npu.npu_grouped_matmul_finalize_routing(
                x=ac_q,
                w=w_down,
                group_list=group_list,
                scale=w_down_scale,
                pertoken_scale=ac_s,
                shared_input=shared_out_2d,
                logit=sorted_w,
                row_index=orig_t,
                dtype=torch.float32,
                output_bs=num_tokens,
                group_list_type=gl_type,
                scale_dtype=torch_npu.float8_e8m0fnu,
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            )
            return out_f32.to(x_2d.dtype)
        down = torch_npu.npu_grouped_matmul(
            [ac_q],
            [w_down],
            scale=[w_down_scale],
            per_token_scale=[ac_s],
            group_list=group_list,
            split_item=3,
            group_type=0,
            group_list_type=gl_type,
            output_dtype=x_2d.dtype,
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        )[0]
    elif quant_mode == "fp8":
        ex_q, ex_s = torch_npu.npu_dynamic_quant(exp_x, dst_type=torch_npu.float8_e4m3fn)
        gu = torch_npu.npu_grouped_matmul(
            [ex_q],
            [w_gate_up],
            scale=[w_gate_up_scale],
            per_token_scale=[ex_s],
            group_list=group_list,
            split_item=3,
            group_type=0,
            group_list_type=1,
            output_dtype=x_2d.dtype,
        )[0]
        ac_q, ac_s = infix_v1_swiglu_fp8_quant(gu, limit=swiglu_limit)
        down = torch_npu.npu_grouped_matmul(
            [ac_q],
            [w_down],
            scale=[w_down_scale],
            per_token_scale=[ac_s],
            group_list=group_list,
            split_item=3,
            group_type=0,
            group_list_type=1,
            output_dtype=x_2d.dtype,
        )[0]
    else:
        gu = torch_npu.npu_grouped_matmul(
            [exp_x],
            [w_gate_up],
            group_list=group_list,
            split_item=3,
            group_type=0,
            group_list_type=1,
        )[0]
        act = infix_v1_swiglu(gu, limit=swiglu_limit)
        down = torch_npu.npu_grouped_matmul(
            [act],
            [w_down],
            group_list=group_list,
            split_item=3,
            group_type=0,
            group_list_type=1,
        )[0]

    return torch_npu.npu_moe_finalize_routing(
        down,
        shared_out_2d,
        residual_2d,
        None,
        topk_weights.to(x_2d.dtype),
        row_idx,
        topk_idx_i32,
        drop_pad_mode=2,
    )


@torch.library.custom_op("infix_v1::fused_moe", mutates_args=())
def _fused_moe_op(
    x_2d: torch.Tensor,
    gate_weight: torch.Tensor,
    router_bias: torch.Tensor | None,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    num_experts: int,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    swiglu_limit: float,
    shared_out_2d: torch.Tensor | None,
    residual_2d: torch.Tensor | None,
    w_gate_up_scale: torch.Tensor | None,
    w_down_scale: torch.Tensor | None,
    quant_mode: str,
    gate_weight_t: torch.Tensor | None,
    router_precision: str,
) -> torch.Tensor:
    return _routed_moe_impl(
        x_2d,
        gate_weight,
        router_bias,
        w_gate_up,
        w_down,
        num_experts,
        top_k,
        routed_scaling_factor,
        norm_topk_prob,
        swiglu_limit,
        shared_out_2d,
        residual_2d,
        w_gate_up_scale,
        w_down_scale,
        quant_mode,
        gate_weight_t,
        router_precision,
    )


@_fused_moe_op.register_fake
def _fused_moe_fake(
    x_2d: torch.Tensor,
    gate_weight: torch.Tensor,
    router_bias: torch.Tensor | None,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    num_experts: int,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    swiglu_limit: float,
    shared_out_2d: torch.Tensor | None,
    residual_2d: torch.Tensor | None,
    w_gate_up_scale: torch.Tensor | None,
    w_down_scale: torch.Tensor | None,
    quant_mode: str,
    gate_weight_t: torch.Tensor | None,
    router_precision: str,
) -> torch.Tensor:
    return torch.empty_like(x_2d)


@torch.library.custom_op("infix_v1::moe_block_shared_quant", mutates_args=())
def _moe_block_shared_quant_op(
    x_2d: torch.Tensor,
    sh_bf16_gu_w: torch.Tensor,
    sh_bf16_dn_w: torch.Tensor,
    sh_mx_gu_w_t: torch.Tensor,
    sh_mx_gu_s_t: torch.Tensor,
    sh_mx_dn_w_t: torch.Tensor,
    sh_mx_dn_s_t: torch.Tensor,
    mxfp8_thresh: int,
    shared_swiglu_limit: float,
    gate_weight: torch.Tensor,
    router_bias: torch.Tensor | None,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    num_experts: int,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    swiglu_limit: float,
    w_gate_up_scale: torch.Tensor | None,
    w_down_scale: torch.Tensor | None,
    quant_mode: str,
    gate_weight_t: torch.Tensor | None,
    router_precision: str,
) -> torch.Tensor:
    num_tokens, hd = x_2d.shape
    if (
        num_tokens >= mxfp8_thresh
        and quant_mode in ("mxfp8", "w4a8_mxfp4")
        and _HAS_TRITON
        and hd % 64 == 0
    ):
        xq, xs = torch_npu.npu_dynamic_mx_quant(x_2d, dst_type=torch_npu.float8_e4m3fn)
        gu = _mxfp8_matmul_prequant_op(xq, xs, sh_mx_gu_w_t, sh_mx_gu_s_t, False, 0)
        act_q, act_s = _swiglu_mx_quant_op(gu, shared_swiglu_limit)
        shared_out = _mxfp8_matmul_prequant_op(act_q, act_s, sh_mx_dn_w_t, sh_mx_dn_s_t, False, 0)
    else:
        gu = torch.nn.functional.linear(x_2d, sh_bf16_gu_w)
        act = infix_v1_swiglu(gu, limit=shared_swiglu_limit)
        shared_out = torch.nn.functional.linear(act, sh_bf16_dn_w)
        xq = xs = None
    return _routed_moe_impl(
        x_2d,
        gate_weight,
        router_bias,
        w_gate_up,
        w_down,
        num_experts,
        top_k,
        routed_scaling_factor,
        norm_topk_prob,
        swiglu_limit,
        shared_out,
        None,
        w_gate_up_scale,
        w_down_scale,
        quant_mode,
        gate_weight_t,
        router_precision,
        prequant_x=xq,
        prequant_x_scale=xs,
    )


@_moe_block_shared_quant_op.register_fake
def _moe_block_shared_quant_fake(
    x_2d: torch.Tensor,
    sh_bf16_gu_w: torch.Tensor,
    sh_bf16_dn_w: torch.Tensor,
    sh_mx_gu_w_t: torch.Tensor,
    sh_mx_gu_s_t: torch.Tensor,
    sh_mx_dn_w_t: torch.Tensor,
    sh_mx_dn_s_t: torch.Tensor,
    mxfp8_thresh: int,
    shared_swiglu_limit: float,
    gate_weight: torch.Tensor,
    router_bias: torch.Tensor | None,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    num_experts: int,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    swiglu_limit: float,
    w_gate_up_scale: torch.Tensor | None,
    w_down_scale: torch.Tensor | None,
    quant_mode: str,
    gate_weight_t: torch.Tensor | None,
    router_precision: str,
) -> torch.Tensor:
    return torch.empty_like(x_2d)


def infix_v1_moe_block_forward(
    x: torch.Tensor,
    sh_bf16_gu_w: torch.Tensor,
    sh_bf16_dn_w: torch.Tensor,
    sh_gate_up_mx: InfixV1MXFP8Linear,
    sh_down_mx: InfixV1MXFP8Linear,
    *,
    mxfp8_thresh: int,
    shared_swiglu_limit: float,
    gate_weight: torch.Tensor,
    router_bias: torch.Tensor | None,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    num_experts: int,
    top_k: int,
    routed_scaling_factor: float = 2.0,
    norm_topk_prob: bool = True,
    swiglu_limit: float = 0.0,
    w_gate_up_scale: torch.Tensor | None = None,
    w_down_scale: torch.Tensor | None = None,
    quant_mode: str = "mxfp8",
    gate_weight_t: torch.Tensor | None = None,
    router_precision: str = "hf32",
) -> torch.Tensor:
    """Dynamo-safe single-quant shared + routed MoE block for prefill and decode."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    out = _moe_block_shared_quant_op(
        x_2d,
        sh_bf16_gu_w,
        sh_bf16_dn_w,
        sh_gate_up_mx.w_t,
        sh_gate_up_mx.s_t,
        sh_down_mx.w_t,
        sh_down_mx.s_t,
        int(mxfp8_thresh),
        float(shared_swiglu_limit),
        gate_weight,
        router_bias,
        w_gate_up,
        w_down,
        int(num_experts),
        int(top_k),
        float(routed_scaling_factor),
        bool(norm_topk_prob),
        float(swiglu_limit),
        w_gate_up_scale,
        w_down_scale,
        str(quant_mode),
        gate_weight_t,
        str(router_precision),
    )
    return out.view(orig_shape)


def infix_v1_fused_moe_forward(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    router_bias: torch.Tensor | None,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    routed_scaling_factor: float = 2.0,
    norm_topk_prob: bool = True,
    swiglu_limit: float = 0.0,
    shared_out: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    w_gate_up_scale: torch.Tensor | None = None,
    w_down_scale: torch.Tensor | None = None,
    quant_mode: str = "auto",
    gate_weight_t: torch.Tensor | None = None,
    router_precision: str = "hf32",
) -> torch.Tensor:
    """Full CANN 9.3 fused MoE forward supporting `bf16`, `fp8`, `mxfp8`, and `w4a8_mxfp4`.

    Wrapped via `torch.library.custom_op("infix_v1::fused_moe")` so `torch.compile` / Dynamo
    dynamic-shape tracing has zero graph breaks and zero `npu_moe_init_routing_v2` SymInt errors.
    """
    orig_shape = x.shape
    hd = orig_shape[-1]
    x_2d = x.reshape(-1, hd)
    if quant_mode == "auto":
        quant_mode = "fp8" if (w_gate_up_scale is not None and w_down_scale is not None) else "bf16"
    skip1 = shared_out.reshape(-1, hd) if shared_out is not None else None
    skip2 = residual.reshape(-1, hd) if residual is not None else None
    out = _fused_moe_op(
        x_2d,
        gate_weight,
        router_bias,
        w_gate_up,
        w_down,
        int(num_experts),
        int(top_k),
        float(routed_scaling_factor),
        bool(norm_topk_prob),
        float(swiglu_limit),
        skip1,
        skip2,
        w_gate_up_scale,
        w_down_scale,
        str(quant_mode),
        gate_weight_t,
        str(router_precision),
    )
    return out.view(orig_shape)


def infix_v1_fia_v2_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_query_heads: int,
    num_key_value_heads: int,
    softmax_scale: float,
    learnable_sink: torch.Tensor | None = None,
    sliding_window: int | None = None,
    is_decode: bool = False,
    actual_seq_kvlen: list[int] | None = None,
) -> torch.Tensor:
    """Native BSND `npu_fused_infer_attention_score_v2` for FullAttn and SWA (192/128).

    When `is_decode=True` and `actual_seq_kvlen` is provided (static BSND KV buffer), uses the
    exact same `FIA_v2` kernel semantics as `aclgraph.py` (`sparse_mode=4, pre_tokens=sliding_window-1`
    for SWA; `sparse_mode=0` for FullAttn) for 100% bit-exact Eager <-> ACLGraph parity across S>512.
    """
    sink = learnable_sink.to(q.dtype) if learnable_sink is not None else None
    if is_decode:
        if actual_seq_kvlen is not None:
            cmask = get_fia_causal_mask(q.device) if sliding_window is not None else None
            return torch_npu.npu_fused_infer_attention_score_v2(
                q.contiguous(),
                k,
                v,
                atten_mask=cmask,
                actual_seq_kvlen=actual_seq_kvlen,
                learnable_sink=sink,
                num_query_heads=num_query_heads,
                num_key_value_heads=num_key_value_heads,
                softmax_scale=softmax_scale,
                pre_tokens=(sliding_window - 1) if sliding_window is not None else 2147483647,
                next_tokens=0,
                input_layout="BSND",
                sparse_mode=4 if sliding_window is not None else 0,
            )[0]
        sk = k.shape[1]
        if sliding_window is not None and sk > sliding_window:
            k = k[:, -sliding_window:, :, :].contiguous()
            v = v[:, -sliding_window:, :, :].contiguous()
        return torch_npu.npu_fused_infer_attention_score_v2(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            learnable_sink=sink,
            num_query_heads=num_query_heads,
            num_key_value_heads=num_key_value_heads,
            softmax_scale=softmax_scale,
            input_layout="BSND",
            sparse_mode=0,
        )[0]

    cmask = get_fia_causal_mask(q.device)
    if sliding_window is not None:
        return torch_npu.npu_fused_infer_attention_score_v2(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            atten_mask=cmask,
            learnable_sink=sink,
            num_query_heads=num_query_heads,
            num_key_value_heads=num_key_value_heads,
            softmax_scale=softmax_scale,
            pre_tokens=sliding_window - 1,
            next_tokens=0,
            input_layout="BSND",
            sparse_mode=4,
        )[0]

    return torch_npu.npu_fused_infer_attention_score_v2(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        atten_mask=cmask,
        learnable_sink=sink,
        num_query_heads=num_query_heads,
        num_key_value_heads=num_key_value_heads,
        softmax_scale=softmax_scale,
        input_layout="BSND",
        sparse_mode=2,
    )[0]
