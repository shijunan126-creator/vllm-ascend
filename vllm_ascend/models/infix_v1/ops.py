# SPDX-License-Identifier: Apache-2.0
"""CANN 9.3+ / Ascend 950PR fused operators for InfiX-V1-base.

Phase 1 (operator-level fusion) kernels validated on Ascend950PR_9579 with
CANN 9.3.0-beta.2 against 3-layer real weights [0, 1, 4]:

- Precomputed fp32 Partial RoPE cache + merged Q+K single-launch `npu_rotary_mul`
- Optional Triton-Ascend single-kernel fused `QKNorm + fp32 Partial RoPE`
  (generalized from `vllm_ascend.ops.triton.step5.fused_qknorm_rope` and
  inspired by `deepseek-ai/DeepInfer` `tilelang_ops/asc/fused_transform.py`)
  supporting both FullAttn (`head_dim=128`) and SWA (`head_dim=192`)
- Full CANN 9.3 fused MoE pipeline:
  `fp32 gate -> npu_moe_gating_top_k (sigmoid+bias) -> npu_moe_init_routing_v2
   -> npu_grouped_matmul (gate_up) -> npu_swiglu / npu_clipped_swiglu
   -> npu_grouped_matmul (down) -> npu_moe_finalize_routing (skip1=shared_out)`
- Native BSND `npu_fused_infer_attention_score_v2` helper supporting
  `learnable_sink (bf16)`, FullAttn (`128/128`), and SWA (`192/128`, `W=512`)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch_npu

try:
    from vllm.triton_utils import tl, triton

    _HAS_TRITON = True
except Exception:  # pragma: no cover - optional when running standalone outside vLLM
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
    """Precomputed fp32 cos/sin lookup table for per-layer Partial RoPE.

    Eliminates per-layer `inv_freq @ position_ids` + `cos()` + `sin()` kernel
    launches while preserving exact Megatron `--rope-fp32` numerical parity.
    """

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
        emb = torch.cat((freqs, freqs), dim=-1)  # [max_len, rotary_dim]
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
    """Apply fp32 Partial RoPE to Q and K in a single `npu_rotary_mul` call.

    Expects `q: [..., Nq, D]` and `k: [..., Nkv, D]` (BSND or TND layout),
    `cos/sin: [..., 1, rotary_dim]` in fp32. Verified bit-exact (`max_abs=0.0`)
    against PyTorch fp32 reference on Ascend 950PR.
    """
    nq = q.shape[-2]
    nkv = k.shape[-2]
    head_dim = q.shape[-1]
    qk = torch.cat((q, k), dim=-2)
    qk_rot, qk_pass = qk.split([rotary_dim, head_dim - rotary_dim], dim=-1)
    # npu_rotary_mul requires 4D [B, S, N, D]; unsqueeze if 3D TND
    squeeze_batch = qk_rot.ndim == 3
    if squeeze_batch:
        qk_rot_4d = qk_rot.unsqueeze(0)
        cos_4d = cos.unsqueeze(0)
        sin_4d = sin.unsqueeze(0)
    else:
        qk_rot_4d, cos_4d, sin_4d = qk_rot, cos, sin
    qk_rot_out = torch_npu.npu_rotary_mul(qk_rot_4d.float(), cos_4d, sin_4d).to(q.dtype)
    if squeeze_batch:
        qk_rot_out = qk_rot_out.squeeze(0)
    qk_out = torch.cat((qk_rot_out, qk_pass), dim=-1)
    return qk_out.split([nq, nkv], dim=-2)


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["tokens"])
    def _infix_v1_qknorm_partial_rope_kernel(
        q_ptr,
        k_ptr,
        q_out_ptr,
        k_out_ptr,
        q_weight_ptr,
        k_weight_ptr,
        cos_half_ptr,
        sin_half_ptr,
        positions_ptr,
        tokens,
        stride_q_tok,
        stride_k_tok,
        stride_cos,
        NUM_Q_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        ROTARY_PAIRS: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused per-head RMSNorm (standard gamma, no +1 bias) + fp32 Partial RoPE.

        Generalized for both InfiX-V1 FullAttn (`HEAD_DIM=128, ROTARY_PAIRS=32`)
        and SWA (`HEAD_DIM=192, ROTARY_PAIRS=32`) on Ascend 950 SIMD vector cores.
        """
        pid_m = tl.program_id(0)
        offs_t = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        t_mask = offs_t < tokens

        dims = tl.arange(0, BLOCK_D)
        dim_mask = dims < HEAD_DIM
        pairs = tl.arange(0, BLOCK_R)
        pair_mask = pairs < ROTARY_PAIRS

        pos = tl.load(positions_ptr + offs_t, mask=t_mask, other=0)
        rope_row = pos[:, None] * stride_cos + pairs[None, :]
        rope_mask = t_mask[:, None] & pair_mask[None, :]
        cos_val = tl.load(cos_half_ptr + rope_row, mask=rope_mask, other=1.0).to(tl.float32)
        sin_val = tl.load(sin_half_ptr + rope_row, mask=rope_mask, other=0.0).to(tl.float32)

        idx0 = tl.broadcast_to(pairs[None, :], (BLOCK_M, BLOCK_R))
        idx1 = idx0 + ROTARY_PAIRS

        q_w = tl.load(q_weight_ptr + dims, mask=dim_mask, other=0.0).to(tl.float32)
        k_w = tl.load(k_weight_ptr + dims, mask=dim_mask, other=0.0).to(tl.float32)

        non_rot_mask = (dims >= 2 * ROTARY_PAIRS) & dim_mask
        rot_store_mask = t_mask[:, None] & pair_mask[None, :]
        non_rot_store_mask = non_rot_mask[None, :] & t_mask[:, None]

        for qh in tl.range(NUM_Q_HEADS):
            base = offs_t[:, None] * stride_q_tok + qh * HEAD_DIM
            vals = tl.load(q_ptr + base + dims[None, :], mask=t_mask[:, None] & dim_mask[None, :], other=0.0).to(
                tl.float32
            )
            inv_rms = tl.rsqrt(tl.sum(vals * vals, axis=1) / HEAD_DIM + EPS)
            normed = (vals * inv_rms[:, None] * q_w[None, :]).to(tl.bfloat16)
            normed_f32 = normed.to(tl.float32)
            v0 = tl.gather(normed_f32, idx0, axis=1)
            v1 = tl.gather(normed_f32, idx1, axis=1)
            r0 = (v0 * cos_val - v1 * sin_val).to(tl.bfloat16)
            r1 = tl.fma(v0, sin_val, v1 * cos_val).to(tl.bfloat16)
            tl.store(q_out_ptr + base + idx0, r0, mask=rot_store_mask)
            tl.store(q_out_ptr + base + idx1, r1, mask=rot_store_mask)
            tl.store(q_out_ptr + base + dims[None, :], normed, mask=non_rot_store_mask)

        for kh in tl.range(NUM_KV_HEADS):
            base = offs_t[:, None] * stride_k_tok + kh * HEAD_DIM
            vals = tl.load(k_ptr + base + dims[None, :], mask=t_mask[:, None] & dim_mask[None, :], other=0.0).to(
                tl.float32
            )
            inv_rms = tl.rsqrt(tl.sum(vals * vals, axis=1) / HEAD_DIM + EPS)
            normed = (vals * inv_rms[:, None] * k_w[None, :]).to(tl.bfloat16)
            normed_f32 = normed.to(tl.float32)
            v0 = tl.gather(normed_f32, idx0, axis=1)
            v1 = tl.gather(normed_f32, idx1, axis=1)
            r0 = (v0 * cos_val - v1 * sin_val).to(tl.bfloat16)
            r1 = tl.fma(v0, sin_val, v1 * cos_val).to(tl.bfloat16)
            tl.store(k_out_ptr + base + idx0, r0, mask=rot_store_mask)
            tl.store(k_out_ptr + base + idx1, r1, mask=rot_store_mask)
            tl.store(k_out_ptr + base + dims[None, :], normed, mask=non_rot_store_mask)


def infix_v1_qknorm_partial_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    rope_cache: InfixV1PrecomputedRoPE,
    positions: torch.Tensor,
    eps: float = 1e-5,
    use_triton: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Q/K per-head RMSNorm + fp32 Partial RoPE.

    `q: [T, Nq, D]`, `k: [T, Nkv, D]`, `positions: [T]`.
    Uses the Triton-Ascend single-kernel fusion when `use_triton=True` and
    Triton-Ascend is available; otherwise uses CANN `npu_rms_norm` + merged
    Q+K `npu_rotary_mul` (verified 0.050ms/layer on 950PR).
    """
    tokens, nq, head_dim = q.shape
    nkv = k.shape[1]
    if use_triton and _HAS_TRITON and q.dtype == torch.bfloat16 and tokens > 0:
        rope_cache._ensure_capacity(positions)
        q_flat = q.contiguous().view(tokens, nq * head_dim)
        k_flat = k.contiguous().view(tokens, nkv * head_dim)
        q_out = torch.empty_like(q_flat)
        k_out = torch.empty_like(k_flat)
        block_d = 128 if head_dim <= 128 else 256
        rotary_pairs = rope_cache.rotary_dim // 2
        block_r = 32 if rotary_pairs <= 32 else (64 if rotary_pairs <= 64 else 128)
        block_m = 16
        grid = (triton.cdiv(tokens, block_m),)
        _infix_v1_qknorm_partial_rope_kernel[grid](
            q_flat,
            k_flat,
            q_out,
            k_out,
            q_norm_weight,
            k_norm_weight,
            rope_cache.cos_half,
            rope_cache.sin_half,
            positions,
            tokens,
            q_flat.stride(0),
            k_flat.stride(0),
            rope_cache.cos_half.stride(0),
            NUM_Q_HEADS=nq,
            NUM_KV_HEADS=nkv,
            HEAD_DIM=head_dim,
            ROTARY_PAIRS=rotary_pairs,
            EPS=float(eps),
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            BLOCK_R=block_r,
        )
        return q_out.view(tokens, nq, head_dim), k_out.view(tokens, nkv, head_dim)

    q_normed = torch_npu.npu_rms_norm(q, q_norm_weight, epsilon=eps)[0]
    k_normed = torch_npu.npu_rms_norm(k, k_norm_weight, epsilon=eps)[0]
    cos, sin = rope_cache.get_cos_sin(positions)
    return infix_v1_merged_qk_partial_rope(q_normed, k_normed, cos, sin, rope_cache.rotary_dim)


def infix_v1_swiglu(x: torch.Tensor, limit: float = 0.0) -> torch.Tensor:
    """Fused SwiGLU or ClippedSwiGLU (`limit > 0`, e.g. 16.0 on layers 39..41)."""
    if limit > 0.0:
        return torch_npu.npu_clipped_swiglu(x, dim=-1, alpha=1.0, limit=limit, bias=0.0, interleaved=False)
    return torch_npu.npu_swiglu(x, dim=-1)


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
) -> torch.Tensor:
    """Full CANN 9.3 fused MoE forward for InfiX-V1 (`288` experts, `top_k=13`).

    Preserves fp32 router gate precision (empirically validated on real weights:
    bf16 gate flips ~1.4-2.3% of top-13 expert rows) while accelerating the
    routed expert pipeline 15-20x via `npu_grouped_matmul`.
    """
    orig_shape = x.shape
    hd = orig_shape[-1]
    x_2d = x.reshape(-1, hd)
    num_tokens = x_2d.shape[0]

    # Keep router gate in fp32 to match InfiX-V1 `need_fp32_gate=True`.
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
