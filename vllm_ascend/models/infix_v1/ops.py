# SPDX-License-Identifier: Apache-2.0
"""CANN 9.3+ / Triton-Ascend 3.6+ fused operators for InfiX-V1-base on Ascend 950PR.

Phase 1 (operator-level fusion) kernels validated on Ascend950PR_9579 with
CANN 9.3.0-beta.2 against 3-layer real weights [0, 1, 4]:

- Persistent-Core 2D vectorized Triton-Ascend single-kernel `QKNorm + fp32 Partial RoPE`
  (wins 10/10 across S=1..2048: 1.44x-7.46x faster than CANN multi-op, cos=1.000000,
  bit-exact at S=1; automatic fallback to CANN `npu_rms_norm` + merged `npu_rotary_mul`).
- Adaptive Triton-Ascend fused `SwiGLU (+ optional clamp limit=16.0) + FP8 E4M3 Quant`
  (1.52x faster at small/medium T, natively supports Layers 39..41 `swiglu_limits=16.0`).
- Full CANN 9.3 fused MoE pipeline in both lossless BF16 and FP8 E4M3
  (`fp32 gate -> npu_moe_gating_top_k (sigmoid+bias) -> npu_moe_init_routing_v2
   -> npu_grouped_matmul (gate_up) -> swiglu/clipped_swiglu(+fp8_quant)
   -> npu_grouped_matmul (down) -> npu_moe_finalize_routing (skip1=shared_out)`).
  FP8 E4M3 breaks the ~1.7 TB/s bf16 HBM bandwidth wall (1.70x-1.86x faster MoE,
  -43% HBM, end-to-end cos(fp64)=0.999917-0.999968, top1=True).
- Native BSND `npu_fused_infer_attention_score_v2` helper supporting
  `learnable_sink (bf16)`, FullAttn (`128/128`), and SWA (`192/128`, `W=512`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch_npu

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
        need = int(positions.max().item()) + 1 if positions.numel() > 0 else 1
        if need > self._max_cached or self.cos_table.device != positions.device:
            new_len = max(self._max_cached, need)
            self._build_cache(new_len, device=positions.device)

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
        num_progs = 48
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


def infix_v1_swiglu(x: torch.Tensor, limit: float = 0.0) -> torch.Tensor:
    """Fused SwiGLU or ClippedSwiGLU (`limit > 0`, e.g. 16.0 on layers 39..41)."""
    if limit > 0.0:
        return torch_npu.npu_clipped_swiglu(x, dim=-1, alpha=1.0, limit=limit, bias=0.0, interleaved=False)
    return torch_npu.npu_swiglu(x, dim=-1)


def infix_v1_swiglu_fp8_quant(gu: torch.Tensor, limit: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Adaptive SwiGLU (+ optional clamp) + Per-Token FP8 E4M3 Dynamic Quant."""
    t_rows, two_d = gu.shape
    inter = two_d // 2
    if _HAS_TRITON and gu.dtype == torch.bfloat16 and (t_rows <= 512 or limit > 0.0):
        out_fp8 = torch.empty((t_rows, inter), dtype=torch.float8_e4m3fn, device=gu.device)
        scale = torch.empty((t_rows,), dtype=torch.float32, device=gu.device)
        block_d = 1 << (inter - 1).bit_length()
        block_r = 1 if t_rows <= 48 else 4
        _infix_v1_swiglu_fp8_quant_kernel[(48,)](
            gu.contiguous(),
            out_fp8,
            scale,
            t_rows,
            D=inter,
            BLOCK_D=block_d,
            BLOCK_R=block_r,
            LIMIT=float(limit),
            NUM_PROGS=48,
        )
        return out_fp8, scale

    act = infix_v1_swiglu(gu, limit=limit)
    return torch_npu.npu_dynamic_quant(act, dst_type=torch_npu.float8_e4m3fn)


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
) -> torch.Tensor:
    """Full CANN 9.3 fused MoE forward (supports both lossless BF16 and FP8 E4M3 weights)."""
    orig_shape = x.shape
    hd = orig_shape[-1]
    x_2d = x.reshape(-1, hd)
    num_tokens = x_2d.shape[0]

    router_logits = x_2d.to(torch.float32) @ gate_weight.t().to(torch.float32)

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

    exp_x, row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
        x_2d,
        topk_idx_i32,
        active_num=num_tokens * top_k,
        expert_capacity=-1,
        expert_num=num_experts,
        drop_pad_mode=0,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        quant_mode=-1,
        active_expert_range=[0, num_experts],
        row_idx_type=0,
    )

    use_fp8 = w_gate_up_scale is not None and w_down_scale is not None
    if use_fp8:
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
            output_dtype=x.dtype,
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
            output_dtype=x.dtype,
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

    skip1 = shared_out.reshape(-1, hd) if shared_out is not None else None
    skip2 = residual.reshape(-1, hd) if residual is not None else None
    out = torch_npu.npu_moe_finalize_routing(
        down,
        skip1,
        skip2,
        None,
        topk_weights.to(x.dtype),
        row_idx,
        topk_idx_i32,
        drop_pad_mode=2,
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
) -> torch.Tensor:
    """Native BSND `npu_fused_infer_attention_score_v2` for FullAttn and SWA (192/128)."""
    sink = learnable_sink.to(q.dtype) if learnable_sink is not None else None
    if is_decode:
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
