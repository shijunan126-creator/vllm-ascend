# SPDX-License-Identifier: Apache-2.0
"""Ascend 950PR model implementation for InfiX-V1 (`InfixV1ForCausalLM`).

Architecture summary (`InfiX-ai/InfiX-V1-base`, 209B total / 14B active):
  - 42 decoder layers: Layer 0 is Dense (`intermediate_size=15488`) + FullAttn;
    Layers 1..41 are MoE (`288` routed experts, `top_k=13`, `moe_intermediate_size=1408`,
    `shared_expert_intermediate_size=1408`, fp32 sigmoid+bias router, scale=2.0).
  - Hybrid attention pattern (`layer_types`): 3x SWA + 1x FullAttn repeating:
      * FullAttn: 64 Q / 4 KV heads, `head_dim=128`, `v_head_dim=128`,
        `partial_rotary_factor=0.5` (`rotary_dim=64`), `rope_theta=1e7`.
      * SWA:      80 Q / 8 KV heads, `swa_head_dim=192`, `swa_v_head_dim=128`,
        `swa_partial_rotary_factor=0.334` (`rotary_dim=64`), `swa_rope_theta=5e4`,
        `sliding_window=512`.
  - Per-head Q/K RMSNorm (`qk_layernorm=True`), learnable per-head attention sink
    (`softmax_type="learnable"`, `softmax_offset`), and per-layer SwiGLU clamps
    (`swiglu_limits=16.0` on layers 39..41, `swiglu_limits_shared=16.0` on layer 41).

Phase 1 operator-level optimizations (CANN 9.3.0-beta.2 on Ascend 950PR):
  1. Cross-layer fused Residual + RMSNorm (`RMSNorm(x, residual)` -> `npu_add_rms_norm`)
  2. Layer-aware QKV projection fusion:
       - FullAttn: 1x merged `QKVParallelLinear` (1.33x-1.58x speedup on 950PR)
       - SWA:      separate `q_proj` + merged `kv_proj` (avoids empirical `N=17920` Cube tiling regression)
  3. Precomputed fp32 Partial RoPE + fused Q/K RMSNorm + merged Q+K `npu_rotary_mul` (or Triton-Ascend kernel)
  4. Native CANN `npu_fused_infer_attention_score_v2` via `vllm.Attention(..., sinks=self.softmax_offset)`
     (with automatic V zero-pad 128->192 for SWA compatibility with uniform-dim PagedKV)
  5. Merged `gate_up_proj` + `npu_swiglu` / `npu_clipped_swiglu` on Dense & Shared MLPs
  6. Full CANN 9.3 fused MoE (`npu_moe_gating_top_k` + `npu_moe_init_routing_v2`
     + `npu_grouped_matmul` + `npu_swiglu`/`npu_clipped_swiglu` + `npu_moe_finalize_routing`)

Phase 2 ACLGraph adaptation (Ascend 950PR, CANN 9.3.0-beta.2):
  - `InfixV1Model` is decorated with `@support_torch_compile` for vLLM-Ascend's
    `FULL_DECODE_ONLY` / `PIECEWISE` ACLGraph capture (zero `.item()`/`.cpu()`/`.tolist()`
    host syncs in any hot path; static-shape specialization per captured batch size).
  - `vllm_ascend.models.infix_v1.aclgraph` provides `InfixV1ACLGraphRunner` and shared-workspace
    Updatable `FIA_v2.out` helpers for standalone/BSND multi-batch decode with native SWA `W=512`.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors

from vllm_ascend.models.infix_v1.ring_swa import is_infix_full_mxfp8_kv_enabled, to_ring_swa_spec
from vllm_ascend.models.infix_v1.ops import (
    InfixV1AdaptiveMXFP8Linear,
    InfixV1MXFP8Linear,
    InfixV1PrecomputedRoPE,
    infix_v1_adaptive_mxfp8_mlp,
    infix_v1_add_rms_norm,
    infix_v1_add_rms_norm_dynamic_mx_quant,
    infix_v1_fused_moe_forward,
    infix_v1_moe_block_forward,
    infix_v1_qknorm_partial_rope,
    infix_v1_strided_qkv_qknorm_rope_kvcache,
    infix_v1_swiglu,
    infix_v1_swiglu_mx_quant,
)


def _get_per_layer_limit(config: Any, key: str, layer_idx: int) -> float:
    limits = getattr(config, key, None) or []
    if 0 <= layer_idx < len(limits) and limits[layer_idx] is not None:
        return float(limits[layer_idx])
    return 0.0


class InfixV1MLP(nn.Module):
    """Fused Gate+Up SwiGLU / ClippedSwiGLU MLP (Dense Layer 0 & Shared Expert)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        swiglu_limit: float = 0.0,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.swiglu_limit = float(swiglu_limit)
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        self.mxfp8_mode: str = "off"  # "off" | "always" (Dense L0) | "adaptive" (Shared Expert T>=128)
        self.mxfp8_adaptive_thresh: int = 128
        self.gate_up_mx: InfixV1MXFP8Linear | None = None
        self.down_mx: InfixV1MXFP8Linear | None = None

    def enable_mxfp8(
        self,
        mode: str = "always",
        *,
        small_t_thresh_gu: int = 32,
        small_t_thresh_down: int = 32,
        adaptive_thresh: int = 128,
    ) -> None:
        """Enable Stage 7 MXFP8 MLP (`always` for Dense L0; `adaptive` at T>=128 for Shared Expert).

        Idempotent and guarded for `tensor_parallel_size == 1` (since `down_mx` bypasses
        `RowParallelLinear`'s TP all-reduce).
        """
        assert mode in ("always", "adaptive")
        if get_tensor_model_parallel_world_size() != 1:
            raise NotImplementedError(
                "InfixV1MLP MXFP8 fast path requires tensor_parallel_size == 1 "
                "(down_mx bypasses RowParallelLinear TP all-reduce)."
            )
        if self.mxfp8_mode == mode and self.gate_up_mx is not None and self.down_mx is not None:
            self.mxfp8_adaptive_thresh = int(adaptive_thresh)
            return
        self.mxfp8_mode = mode
        self.mxfp8_adaptive_thresh = int(adaptive_thresh)
        use_1gmm = mode == "always"
        self.gate_up_mx = InfixV1MXFP8Linear(
            self.gate_up_proj.weight.data,
            use_1gmm_small_t=use_1gmm,
            small_t_thresh=small_t_thresh_gu,
        )
        self.down_mx = InfixV1MXFP8Linear(
            self.down_proj.weight.data,
            use_1gmm_small_t=use_1gmm,
            small_t_thresh=small_t_thresh_down,
        )

    def forward_prequant(
        self,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        orig_shape: tuple[int, ...],
    ) -> torch.Tensor:
        assert self.gate_up_mx is not None and self.down_mx is not None
        gu = self.gate_up_mx.forward_prequant(x_q, x_s, orig_shape)
        gu_2d = gu.reshape(-1, gu.shape[-1])
        act_q, act_s = infix_v1_swiglu_mx_quant(gu_2d, limit=self.swiglu_limit)
        return self.down_mx.forward_prequant(act_q, act_s, orig_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mxfp8_mode == "always" and self.gate_up_mx is not None and self.down_mx is not None:
            gu = self.gate_up_mx(x)
            act_q, act_s = infix_v1_swiglu_mx_quant(gu.reshape(-1, gu.shape[-1]), limit=self.swiglu_limit)
            return self.down_mx.forward_prequant(act_q, act_s, x.shape)
        if self.mxfp8_mode == "adaptive" and self.gate_up_mx is not None and self.down_mx is not None:
            if (
                getattr(self.gate_up_proj, "bias", None) is None
                and getattr(self.down_proj, "bias", None) is None
            ):
                return infix_v1_adaptive_mxfp8_mlp(
                    x,
                    self.gate_up_proj.weight,
                    self.down_proj.weight,
                    self.gate_up_mx,
                    self.down_mx,
                    mxfp8_thresh=self.mxfp8_adaptive_thresh,
                    swiglu_limit=self.swiglu_limit,
                )
            num_tokens = x.numel() // x.shape[-1]
            if num_tokens >= self.mxfp8_adaptive_thresh:
                gu = self.gate_up_mx(x)
                act_q, act_s = infix_v1_swiglu_mx_quant(gu.reshape(-1, gu.shape[-1]), limit=self.swiglu_limit)
                return self.down_mx.forward_prequant(act_q, act_s, x.shape)
        gu, _ = self.gate_up_proj(x)
        act = infix_v1_swiglu(gu, limit=self.swiglu_limit)
        out, _ = self.down_proj(act)
        return out


class InfixV1MoEBlock(nn.Module):
    """CANN 9.3 fused MoE + Shared Expert block for InfiX-V1 layers 1..41."""

    def __init__(
        self,
        config: Any,
        layer_idx: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_experts = int(config.n_routed_experts)
        self.top_k = int(config.num_experts_per_tok)
        self.moe_intermediate_size = int(config.moe_intermediate_size)
        self.routed_scaling_factor = float(getattr(config, "routed_scaling_factor", 2.0))
        self.norm_topk_prob = bool(getattr(config, "norm_topk_prob", True))
        self.swiglu_limit = _get_per_layer_limit(config, "swiglu_limits", layer_idx)
        shared_limit = _get_per_layer_limit(config, "swiglu_limits_shared", layer_idx)

        # Router gate & bias kept in fp32 (verified: bf16 gate flips ~1.4-2.3% top-13 rows)
        self.gate_weight = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        self.use_moe_router_bias = bool(getattr(config, "use_moe_router_bias", True))
        if self.use_moe_router_bias:
            self.router_bias = nn.Parameter(
                torch.zeros(self.num_experts, dtype=torch.float32),
                requires_grad=False,
            )
        else:
            self.router_bias = None

        # Pre-packed GMM weight layout: w_gate_up [E, H, 2*D], w_down [E, D, H]
        self.w_gate_up = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, 2 * self.moe_intermediate_size, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.w_down = nn.Parameter(
            torch.empty(self.num_experts, self.moe_intermediate_size, self.hidden_size, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.w_gate_up_scale: nn.Parameter | None = None
        self.w_down_scale: nn.Parameter | None = None
        self.moe_quant_mode: str = "bf16"
        self.router_precision: str = "hf32"  # "hf32" (default, 3.47x @ T=640) or "fp32" exact fallback
        self._gate_weight_t: torch.Tensor | None = None
        self._w_gate_up_view: torch.Tensor | None = None
        self._w_gate_up_scale_view: torch.Tensor | None = None
        self._w_down_view: torch.Tensor | None = None
        self._w_down_scale_view: torch.Tensor | None = None

        self.share_expert = InfixV1MLP(
            hidden_size=self.hidden_size,
            intermediate_size=int(config.shared_expert_intermediate_size),
            quant_config=quant_config,
            swiglu_limit=shared_limit,
            reduce_results=True,
            prefix=f"{prefix}.share_expert",
        )

    def quantize_experts(self, mode: str = "mxfp8") -> None:
        """Convert loaded BF16 MoE expert weights in-place to `fp8`, `mxfp8` (NZ), or `w4a8_mxfp4` (NZ).

        - `fp8`:        per-channel FP8 E4M3 (-50% MoE HBM, 1.70x-1.86x MoE speedup)
        - `mxfp8`:      group-32 E8M0 MXFP8 FRACTAL_NZ (-48% MoE HBM, adaptive GMSQv2 + npu_swiglu_mx_quant)
        - `w4a8_mxfp4`: group-32 E8M0 FP4 E2M1 FRACTAL_NZ (-73.4% MoE HBM, 2.78x-3.23x MoE speedup;
                        full 42-layer 209B InfiX-V1 fits on a single 128 GiB Ascend 950PR card!)
        """
        import torch_npu
        from vllm_ascend.models.infix_v1.ops import ACL_FORMAT_FRACTAL_NZ

        if mode not in ("fp8", "mxfp8", "w4a8_mxfp4"):
            raise ValueError(f"Unsupported MoE quant mode: {mode}")
        if self.moe_quant_mode == mode:
            return
        if self.moe_quant_mode != "bf16":
            raise RuntimeError(
                f"MoE experts are already quantized to '{self.moe_quant_mode}'; "
                f"cannot re-quantize in-place to '{mode}' without reloading BF16 weights."
            )

        with torch.no_grad():
            self._gate_weight_t = self.gate_weight.t().float().contiguous()
            w1_nk = self.w_gate_up.transpose(1, 2).contiguous()
            w2_nk = self.w_down.transpose(1, 2).contiguous()
            if mode == "fp8":
                w1_q, w1_s = torch_npu.npu_dynamic_quant(w1_nk, dst_type=torch_npu.float8_e4m3fn)
                w2_q, w2_s = torch_npu.npu_dynamic_quant(w2_nk, dst_type=torch_npu.float8_e4m3fn)
                self.w_gate_up = nn.Parameter(w1_q.transpose(1, 2).contiguous(), requires_grad=False)
                self.w_gate_up_scale = nn.Parameter(w1_s.contiguous(), requires_grad=False)
                self.w_down = nn.Parameter(w2_q.transpose(1, 2).contiguous(), requires_grad=False)
                self.w_down_scale = nn.Parameter(w2_s.contiguous(), requires_grad=False)
                self._w_gate_up_view = self.w_gate_up
                self._w_gate_up_scale_view = self.w_gate_up_scale
                self._w_down_view = self.w_down
                self._w_down_scale_view = self.w_down_scale
            elif mode == "mxfp8":
                w1_q, w1_s = torch_npu.npu_dynamic_mx_quant(w1_nk, dst_type=torch_npu.float8_e4m3fn)
                w2_q, w2_s = torch_npu.npu_dynamic_mx_quant(w2_nk, dst_type=torch_npu.float8_e4m3fn)
                self.w_gate_up = nn.Parameter(
                    torch_npu.npu_format_cast(
                        w1_q.transpose(1, 2).contiguous(),
                        ACL_FORMAT_FRACTAL_NZ,
                        customize_dtype=torch.float8_e4m3fn,
                    ),
                    requires_grad=False,
                )
                self.w_gate_up_scale = nn.Parameter(w1_s.transpose(1, 2).contiguous(), requires_grad=False)
                self.w_down = nn.Parameter(
                    torch_npu.npu_format_cast(
                        w2_q.transpose(1, 2).contiguous(),
                        ACL_FORMAT_FRACTAL_NZ,
                        customize_dtype=torch.float8_e4m3fn,
                    ),
                    requires_grad=False,
                )
                self.w_down_scale = nn.Parameter(w2_s.transpose(1, 2).contiguous(), requires_grad=False)
                self._w_gate_up_view = self.w_gate_up
                self._w_gate_up_scale_view = self.w_gate_up_scale
                self._w_down_view = self.w_down
                self._w_down_scale_view = self.w_down_scale
            else:
                w1_q, w1_s = torch_npu.npu_dynamic_mx_quant(w1_nk, dst_type=torch_npu.float4_e2m1fn_x2)
                w2_q, w2_s = torch_npu.npu_dynamic_mx_quant(w2_nk, dst_type=torch_npu.float4_e2m1fn_x2)
                self.w_gate_up = nn.Parameter(
                    torch_npu.npu_format_cast(
                        w1_q,
                        ACL_FORMAT_FRACTAL_NZ,
                        customize_dtype=torch.float8_e4m3fn,
                        input_dtype=torch_npu.float4_e2m1fn_x2,
                    ),
                    requires_grad=False,
                )
                self.w_gate_up_scale = nn.Parameter(w1_s.contiguous(), requires_grad=False)
                self.w_down = nn.Parameter(
                    torch_npu.npu_format_cast(
                        w2_q,
                        ACL_FORMAT_FRACTAL_NZ,
                        customize_dtype=torch.float8_e4m3fn,
                        input_dtype=torch_npu.float4_e2m1fn_x2,
                    ),
                    requires_grad=False,
                )
                self.w_down_scale = nn.Parameter(w2_s.contiguous(), requires_grad=False)
                # Cache transposed NZ views once (zero per-call view overhead)
                self._w_gate_up_view = self.w_gate_up.transpose(1, 2)
                self._w_gate_up_scale_view = self.w_gate_up_scale.transpose(-3, -2)
                self._w_down_view = self.w_down.transpose(1, 2)
                self._w_down_scale_view = self.w_down_scale.transpose(-3, -2)
            self.moe_quant_mode = mode

    def quantize_experts_to_fp8(self) -> None:
        """Backward-compatible alias for `quantize_experts(mode='fp8')`."""
        self.quantize_experts(mode="fp8")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        sh = self.share_expert
        if (
            self.moe_quant_mode in ("mxfp8", "w4a8_mxfp4")
            and sh.mxfp8_mode == "adaptive"
            and sh.gate_up_mx is not None
            and sh.down_mx is not None
            and getattr(sh.gate_up_proj, "bias", None) is None
            and getattr(sh.down_proj, "bias", None) is None
        ):
            return infix_v1_moe_block_forward(
                hidden_states,
                sh.gate_up_proj.weight,
                sh.down_proj.weight,
                sh.gate_up_mx,
                sh.down_mx,
                mxfp8_thresh=sh.mxfp8_adaptive_thresh,
                shared_swiglu_limit=sh.swiglu_limit,
                gate_weight=self.gate_weight,
                router_bias=self.router_bias,
                w_gate_up=self._w_gate_up_view if self._w_gate_up_view is not None else self.w_gate_up,
                w_down=self._w_down_view if self._w_down_view is not None else self.w_down,
                num_experts=self.num_experts,
                top_k=self.top_k,
                routed_scaling_factor=self.routed_scaling_factor,
                norm_topk_prob=self.norm_topk_prob,
                swiglu_limit=self.swiglu_limit,
                w_gate_up_scale=self._w_gate_up_scale_view if self._w_gate_up_scale_view is not None else self.w_gate_up_scale,
                w_down_scale=self._w_down_scale_view if self._w_down_scale_view is not None else self.w_down_scale,
                quant_mode=self.moe_quant_mode,
                gate_weight_t=self._gate_weight_t,
                router_precision=self.router_precision,
            )
        shared_out = sh(hidden_states)
        return infix_v1_fused_moe_forward(
            hidden_states,
            self.gate_weight,
            self.router_bias,
            self._w_gate_up_view if self._w_gate_up_view is not None else self.w_gate_up,
            self._w_down_view if self._w_down_view is not None else self.w_down,
            num_experts=self.num_experts,
            top_k=self.top_k,
            routed_scaling_factor=self.routed_scaling_factor,
            norm_topk_prob=self.norm_topk_prob,
            swiglu_limit=self.swiglu_limit,
            shared_out=shared_out,
            w_gate_up_scale=self._w_gate_up_scale_view if self._w_gate_up_scale_view is not None else self.w_gate_up_scale,
            w_down_scale=self._w_down_scale_view if self._w_down_scale_view is not None else self.w_down_scale,
            quant_mode=self.moe_quant_mode,
            gate_weight_t=self._gate_weight_t,
            router_precision=self.router_precision,
        )


class InfixV1Attention(nn.Module):
    """Hybrid FullAttn (128/128) + SWA (192/128, W=512) with QK-RMSNorm, Partial RoPE, and Learnable Sink."""

    def __init__(
        self,
        config: Any,
        layer_idx: int,
        rope_cache: InfixV1PrecomputedRoPE,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        use_triton_qknorm_rope: bool = True,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = int(config.hidden_size)
        self.rope_cache = rope_cache
        self.rms_norm_eps = float(config.rms_norm_eps)
        self.use_triton_qknorm_rope = use_triton_qknorm_rope

        layer_types = getattr(config, "layer_types", None) or []
        self.is_sliding = 0 <= layer_idx < len(layer_types) and layer_types[layer_idx] == "sliding_attention"

        def _per_layer(attr: str, swa_attr: str, default: Any = None) -> Any:
            base = getattr(config, attr, default)
            if not self.is_sliding:
                return base
            swa = getattr(config, swa_attr, None)
            return swa if swa is not None else base

        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(_per_layer("num_attention_heads", "swa_num_attention_heads"))
        self.total_num_kv_heads = int(_per_layer("num_key_value_heads", "swa_num_key_value_heads"))
        assert self.total_num_heads % tp_size == 0
        assert self.total_num_kv_heads % tp_size == 0 or tp_size % self.total_num_kv_heads == 0

        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(_per_layer("head_dim", "swa_head_dim"))
        v_head_dim = _per_layer("v_head_dim", "swa_v_head_dim")
        self.v_head_dim = int(v_head_dim) if v_head_dim is not None else self.head_dim
        self.sliding_window = int(config.sliding_window) if self.is_sliding else None
        self.scaling = self.head_dim**-0.5

        self.q_size = self.num_heads * self.head_dim
        self.k_size = self.num_kv_heads * self.head_dim
        self.v_size = self.num_kv_heads * self.v_head_dim

        # Layer-aware projection fusion (empirically verified on Ascend 950PR):
        #   FullAttn: 1x QKVParallelLinear (1.33x-1.58x speedup)
        #   SWA:      q_proj + merged kv_proj (1.16x-1.20x speedup; avoids N=17920 Cube tiling regression)
        if not self.is_sliding and self.head_dim == self.v_head_dim:
            self.qkv_proj: nn.Module | None = QKVParallelLinear(
                hidden_size=self.hidden_size,
                head_size=self.head_dim,
                total_num_heads=self.total_num_heads,
                total_num_kv_heads=self.total_num_kv_heads,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
            self.q_proj = None
            self.kv_proj = None
        else:
            self.qkv_proj = None
            self.q_proj = ColumnParallelLinear(
                self.hidden_size,
                self.total_num_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_proj",
            )
            self.kv_proj = MergedColumnParallelLinear(
                self.hidden_size,
                [self.total_num_kv_heads * self.head_dim, self.total_num_kv_heads * self.v_head_dim],
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.kv_proj",
            )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.q_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=torch.bfloat16))
        self.k_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=torch.bfloat16))

        softmax_type = getattr(config, "softmax_type", "vanilla")
        if softmax_type == "learnable":
            # Kept in bf16 to satisfy CANN 9.3 FIA_v2 `learnable_sink` dtype requirement
            self.softmax_offset: nn.Parameter | None = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.bfloat16))
        else:
            self.softmax_offset = None

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=self.sliding_window,
            head_size_v=self.v_head_dim,
            v_head_size=self.v_head_dim,
            sinks=self.softmax_offset,
            prefix=f"{prefix}.attn",
        )
        if self.v_head_dim != self.head_dim and hasattr(self.attn, "get_kv_cache_spec"):
            # Keep the true V width (128) in the KV-cache spec, but scale the SWA
            # block size by 2 (128 -> 256).  InfiX SWA stores (192+128)*8*2 = 5120
            # bytes/token while FullAttn stores (128+128)*4*2 = 2048 bytes/token;
            # with SWA block 128 the pages are 655360 vs 262144 bytes (ratio 2.5),
            # so vLLM pads every FullAttn page to 655360 (wasting 2.5x).  With SWA
            # block 256 the SWA page is 1310720 = 5 * FullAttn page, and vLLM
            # instead raises the FullAttn block size 128 -> 640 with zero padding.
            # Requires vllm_ascend.utils.calc_split_factor to use exact rational
            # arithmetic: the old float factor (320/192) truncated one K element
            # off each SWA page and tripped the reshape divisibility assert.
            _orig_get_kv_cache_spec = self.attn.get_kv_cache_spec

            def _aligned_swa_kv_cache_spec(vllm_config: Any, _orig=_orig_get_kv_cache_spec) -> Any:
                spec = _orig(vllm_config)
                if spec is not None:
                    spec = replace(spec, block_size=spec.block_size * 2)
                    return to_ring_swa_spec(spec, vllm_config)
                return spec

            self.attn.get_kv_cache_spec = _aligned_swa_kv_cache_spec  # type: ignore[method-assign]
        elif not self.is_sliding and is_infix_full_mxfp8_kv_enabled():
            from vllm_ascend.attention.attention_c8_mxfp import (
                AscendC8MXFPAttentionBackend,
                AscendC8MXFPAttentionBackendImpl,
                mxfp_cache_spec,
            )

            self.attn.kv_cache_torch_dtype = torch.float8_e4m3fn
            if hasattr(self.attn, "impl"):
                self.attn.attn_backend = AscendC8MXFPAttentionBackend
                self.attn.impl.__class__ = AscendC8MXFPAttentionBackendImpl
                self.attn.impl.enable_hamming_sparse = False

            v_width = self.num_kv_heads * self.v_head_dim
            v_scale_raw = torch.full((v_width,), 127, dtype=torch.uint8)
            v_scale_path = os.environ.get("INFIX_V_SCALE_PATH", "")
            v_scale_loaded = False
            if v_scale_path and os.path.exists(v_scale_path):
                loaded = torch.load(v_scale_path, map_location="cpu")
                key_candidates = [f"{prefix}.attn", f"layer_{layer_idx}", str(layer_idx)]
                for kc in key_candidates:
                    if kc in loaded:
                        v_scale_raw.copy_(loaded[kc].to(torch.uint8).flatten()[:v_width])
                        v_scale_loaded = True
                        break
            if not v_scale_loaded:
                message = (
                    f"InfiX-V1 FullAttn layer {layer_idx} has no calibrated V scale in "
                    f"{v_scale_path or '<unset>'}; using the default E8M0 scale 127. "
                    "Calibrate every FullAttn layer (INFIX_V_SCALE_PATH) or set "
                    "INFIX_REQUIRE_V_SCALE=1 to fail fast."
                )
                if os.environ.get("INFIX_REQUIRE_V_SCALE", "0") == "1":
                    raise ValueError(message)
                logger.warning(message)
            v_scale_raw.view(torch.int8).masked_fill_(v_scale_raw.view(torch.int8) == 0, 127)
            v_exp = v_scale_raw.to(torch.float32) - 127.0
            v_recip = (1.0 / torch.exp2(v_exp)).to(torch.bfloat16)
            self.attn.register_buffer("v_cache_scale", v_scale_raw, persistent=False)
            self.attn.register_buffer("v_cache_scale_float_reciprocal", v_recip, persistent=False)

            if hasattr(self.attn, "get_kv_cache_spec"):
                _orig_full_spec = self.attn.get_kv_cache_spec

                def _full_mxfp8_kv_cache_spec(vllm_config: Any, _orig=_orig_full_spec) -> Any:
                    spec = _orig(vllm_config)
                    if spec is not None:
                        if os.environ.get("INFIX_ENABLE_SHARED_KV", "0") == "1":
                            # 2 x 512 PA_NZ kernel blocks (1,081,344 B) padded to 1,310,720 B SWA page
                            spec = replace(spec, block_size=1024, page_size_padded=1_310_720)
                        else:
                            spec = replace(spec, block_size=512)
                        return mxfp_cache_spec(spec)
                    return spec

                self.attn.get_kv_cache_spec = _full_mxfp8_kv_cache_spec  # type: ignore[method-assign]
        self.qkv_mx: InfixV1MXFP8Linear | None = None
        self.o_proj_mx: InfixV1MXFP8Linear | None = None
        self.o_proj_adaptive: InfixV1AdaptiveMXFP8Linear | None = None

    def enable_mxfp8(self, adaptive_o_proj: bool = True, adaptive_thresh: int = 128) -> None:
        """Enable Stage 7a-Max 3-in-1 MXFP8 QKV (1GMM/QMM) + Strided-QKV Triton + MXFP8 o_proj.

        For wide `o_proj` (`K >= 8192`, i.e. SWA `10240->4096` and FullAttn `8192->4096`),
        L2-cold MXFP8 `QuantBatchMatmulV3` beats BF16 `MatMulV3` even at `B=1` (`44.5us` vs
        `55.1us` on SWA) while halving HBM weight bandwidth, so always-on MXFP8 is used.
        Idempotent and guarded for `tensor_parallel_size == 1`.
        """
        if get_tensor_model_parallel_world_size() != 1:
            raise NotImplementedError("InfixV1Attention MXFP8 fast path requires tensor_parallel_size == 1.")
        if self.qkv_mx is None:
            if self.qkv_proj is not None:
                w_qkv = self.qkv_proj.weight.data
            else:
                assert self.q_proj is not None and self.kv_proj is not None
                w_qkv = torch.cat([self.q_proj.weight.data, self.kv_proj.weight.data], dim=0)
            self.qkv_mx = InfixV1MXFP8Linear(w_qkv, use_1gmm_small_t=True, small_t_thresh=32)
        if adaptive_o_proj and self.o_proj_mx is None and self.o_proj_adaptive is None:
            o_in_features = int(self.o_proj.weight.shape[1])
            if o_in_features >= 8192:
                self.o_proj_mx = InfixV1MXFP8Linear(self.o_proj.weight.data, use_1gmm_small_t=False)
            else:
                self.o_proj_adaptive = InfixV1AdaptiveMXFP8Linear(self.o_proj, mxfp8_thresh=adaptive_thresh)

    def _finish_attn_and_o_proj(
        self,
        num_tokens: int,
        q_3d: torch.Tensor,
        k_3d: torch.Tensor,
        v_3d: torch.Tensor,
    ) -> torch.Tensor:
        q_flat = q_3d.reshape(num_tokens, -1)
        k_flat = k_3d.reshape(num_tokens, -1)
        attn_head_size_v = getattr(self.attn, "head_size_v", self.head_dim)
        if self.v_head_dim != self.head_dim and attn_head_size_v != self.v_head_dim:
            v_padded = F.pad(v_3d, (0, self.head_dim - self.v_head_dim))
            attn_out = self.attn(q_flat, k_flat, v_padded.reshape(num_tokens, -1))
            attn_out = attn_out.view(num_tokens, self.num_heads, self.head_dim)[..., : self.v_head_dim]
            attn_out = attn_out.reshape(num_tokens, self.num_heads * self.v_head_dim)
        else:
            attn_out = self.attn(q_flat, k_flat, v_3d.reshape(num_tokens, -1))
        if self.o_proj_mx is not None:
            return self.o_proj_mx(attn_out)
        if self.o_proj_adaptive is not None:
            return self.o_proj_adaptive(attn_out)
        output, _ = self.o_proj(attn_out)
        return output

    def forward_prequant(
        self,
        positions: torch.Tensor,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        num_tokens: int,
    ) -> torch.Tensor:
        """Stage 7a-Max pre-quantized path: fused AddRMSNormDynMXQuant -> 3-in-1 MXFP8 QKV -> Strided-QKV Triton."""
        assert self.qkv_mx is not None
        qkv = self.qkv_mx.forward_prequant(x_q, x_s, (num_tokens, self.hidden_size))
        q_3d, k_3d, v_3d = infix_v1_strided_qkv_qknorm_rope_kvcache(
            qkv,
            self.q_norm_weight,
            self.k_norm_weight,
            self.rope_cache,
            positions,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            v_head_dim=self.v_head_dim,
            eps=self.rms_norm_eps,
        )
        return self._finish_attn_and_o_proj(num_tokens, q_3d, k_3d, v_3d)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        if self.qkv_mx is not None:
            qkv = self.qkv_mx(hidden_states)
            q_3d, k_3d, v_3d = infix_v1_strided_qkv_qknorm_rope_kvcache(
                qkv,
                self.q_norm_weight,
                self.k_norm_weight,
                self.rope_cache,
                positions,
                num_q_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                v_head_dim=self.v_head_dim,
                eps=self.rms_norm_eps,
            )
            return self._finish_attn_and_o_proj(num_tokens, q_3d, k_3d, v_3d)

        if self.qkv_proj is not None:
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.k_size, self.v_size], dim=-1)
        else:
            assert self.q_proj is not None and self.kv_proj is not None
            q, _ = self.q_proj(hidden_states)
            kv, _ = self.kv_proj(hidden_states)
            k, v = kv.split([self.k_size, self.v_size], dim=-1)

        q_3d = q.view(num_tokens, self.num_heads, self.head_dim)
        k_3d = k.view(num_tokens, self.num_kv_heads, self.head_dim)

        q_3d, k_3d = infix_v1_qknorm_partial_rope(
            q_3d,
            k_3d,
            self.q_norm_weight,
            self.k_norm_weight,
            self.rope_cache,
            positions,
            eps=self.rms_norm_eps,
            use_triton=self.use_triton_qknorm_rope,
        )
        v_3d = v.view(num_tokens, self.num_kv_heads, self.v_head_dim)
        return self._finish_attn_and_o_proj(num_tokens, q_3d, k_3d, v_3d)


class InfixV1DecoderLayer(nn.Module):
    """Single InfiX-V1 decoder layer using cross-layer fused Residual + RMSNorm."""

    def __init__(
        self,
        config: Any,
        layer_idx: int,
        rope_cache: InfixV1PrecomputedRoPE,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = int(config.hidden_size)
        first_k_dense = int(getattr(config, "first_k_dense_replace", 1))
        self.is_moe_layer = layer_idx >= first_k_dense

        self.input_layernorm = RMSNorm(self.hidden_size, eps=float(config.rms_norm_eps))
        self.post_attention_layernorm = RMSNorm(self.hidden_size, eps=float(config.rms_norm_eps))

        self.self_attn = InfixV1Attention(
            config=config,
            layer_idx=layer_idx,
            rope_cache=rope_cache,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )

        if self.is_moe_layer:
            self.moe = InfixV1MoEBlock(
                config=config,
                layer_idx=layer_idx,
                quant_config=quant_config,
                prefix=f"{prefix}.moe",
            )
            self.mlp = None
        else:
            dense_limit = _get_per_layer_limit(config, "swiglu_limits_shared", layer_idx)
            self.mlp = InfixV1MLP(
                hidden_size=self.hidden_size,
                intermediate_size=int(config.intermediate_size),
                quant_config=quant_config,
                swiglu_limit=dense_limit,
                prefix=f"{prefix}.mlp",
            )
            self.moe = None

        self.rms_norm_eps = float(config.rms_norm_eps)
        self.use_stage7_mxfp8: bool = False

    def enable_stage7_mxfp8(
        self,
        *,
        moe_mode: str = "mxfp8",
        adaptive_o_shared: bool = True,
        adaptive_thresh: int = 128,
        router_precision: str = "hf32",
    ) -> None:
        """Wire all Stage 7a-Max Roofline-saturated MXFP8 ops into this decoder layer.

        Idempotent and guarded for `tensor_parallel_size == 1`.
        Note: `self_attn` continues using vLLM's PagedAttention backend (`vllm.Attention`);
        standalone static BSND `FIA_v2` decode is provided separately via `aclgraph.InfixV1ACLGraphRunner`.
        """
        if get_tensor_model_parallel_world_size() != 1:
            raise NotImplementedError("InfixV1DecoderLayer Stage 7 MXFP8 requires tensor_parallel_size == 1.")
        self.self_attn.enable_mxfp8(adaptive_o_proj=adaptive_o_shared, adaptive_thresh=adaptive_thresh)
        if self.is_moe_layer:
            assert self.moe is not None
            self.moe.router_precision = router_precision
            self.moe.quantize_experts(mode=moe_mode)
            if adaptive_o_shared:
                self.moe.share_expert.enable_mxfp8(mode="adaptive", adaptive_thresh=adaptive_thresh)
        else:
            assert self.mlp is not None
            self.mlp.enable_mxfp8(mode="always")
        self.use_stage7_mxfp8 = True

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_stage7_mxfp8:
            num_tokens = hidden_states.shape[0]
            x_q, x_s, residual = infix_v1_add_rms_norm_dynamic_mx_quant(
                hidden_states,
                self.input_layernorm.weight,
                residual,
                eps=self.rms_norm_eps,
            )
            attn_out = self.self_attn.forward_prequant(positions, x_q, x_s, num_tokens)
            if self.is_moe_layer:
                assert self.moe is not None
                hidden_states, residual = infix_v1_add_rms_norm(
                    attn_out, self.post_attention_layernorm.weight, residual, eps=self.rms_norm_eps
                )
                hidden_states = self.moe(hidden_states)
            else:
                assert self.mlp is not None
                n2_q, n2_s, residual = infix_v1_add_rms_norm_dynamic_mx_quant(
                    attn_out,
                    self.post_attention_layernorm.weight,
                    residual,
                    eps=self.rms_norm_eps,
                )
                hidden_states = self.mlp.forward_prequant(n2_q, n2_s, attn_out.shape)
            return hidden_states, residual

        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)

        if self.is_moe_layer:
            assert self.moe is not None
            hidden_states = self.moe(hidden_states)
        else:
            assert self.mlp is not None
            hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class InfixV1Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                int(config.vocab_size),
                int(config.hidden_size),
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        cfg_max_pos = int(getattr(config, "max_position_embeddings", 8192))
        vllm_max_len = getattr(vllm_config.model_config, "max_model_len", None)
        if vllm_max_len is not None and int(vllm_max_len) > 0:
            max_pos = int(vllm_max_len)
        else:
            max_pos = min(cfg_max_pos, 32768)
        self.full_rope = InfixV1PrecomputedRoPE(
            head_dim=int(config.head_dim),
            partial_rotary_factor=float(getattr(config, "partial_rotary_factor", 0.5)),
            rope_theta=float(config.rope_theta),
            max_position_embeddings=max_pos,
        )
        self.swa_rope = InfixV1PrecomputedRoPE(
            head_dim=int(getattr(config, "swa_head_dim", config.head_dim)),
            partial_rotary_factor=float(getattr(config, "swa_partial_rotary_factor", 0.334)),
            rope_theta=float(getattr(config, "swa_rope_theta", config.rope_theta)),
            max_position_embeddings=max_pos,
        )
        layer_types = getattr(config, "layer_types", None) or []

        def _make_layer(prefix: str) -> InfixV1DecoderLayer:
            idx = int(prefix.rsplit(".", 1)[-1])
            is_swa = 0 <= idx < len(layer_types) and layer_types[idx] == "sliding_attention"
            return InfixV1DecoderLayer(
                config=config,
                layer_idx=idx,
                rope_cache=self.swa_rope if is_swa else self.full_rope,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            int(config.num_hidden_layers),
            _make_layer,
            prefix=f"{prefix}.layers",
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(int(config.hidden_size), eps=float(config.rms_norm_eps))
        else:
            self.norm = PPMissingLayer()

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], int(config.hidden_size)
        )

    def ensure_rope_capacity(self, max_position: int) -> None:
        """Pre-grow both FullAttn and SWA RoPE tables on the host before ACLGraph capture."""
        self.full_rope.ensure_capacity_host(max_position)
        self.swa_rope.ensure_capacity_host(max_position)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        for layer in self.layers[self.start_layer : self.end_layer]:
            hidden_states, residual = layer(positions, hidden_states, residual)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states, "residual": residual})

        hidden_states, _ = infix_v1_add_rms_norm(
            hidden_states, self.norm.weight, residual, eps=float(self.config.rms_norm_eps)
        )
        return hidden_states


class AscendInfixV1ForCausalLM(nn.Module, SupportsPP):
    """vLLM-Ascend entrypoint registered for `InfixV1ForCausalLM`."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        if os.environ.get("INFIX_ROUTER_KEEP_DTYPE", "0") != "1":
            try:
                from vllm_ascend.utils import is_950

                if is_950() and hasattr(torch, "npu") and hasattr(torch.npu, "CubeMathType"):
                    torch.npu.matmul.allow_hf32 = True
                    torch.npu.matmul.cube_math_type = torch.npu.CubeMathType.USE_HF32
                    from vllm.logger import init_logger

                    init_logger(__name__).info_once(
                        "InfiX-V1 on A5: enabled USE_HF32 for fp32 router matmuls "
                        "(override with INFIX_ROUTER_KEEP_DTYPE=1)."
                    )
            except Exception:
                pass
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self._quant_config = quant_config
        self.model = InfixV1Model(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                int(config.vocab_size),
                int(config.hidden_size),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            self.logits_processor = LogitsProcessor(int(config.vocab_size))
        else:
            self.lm_head = PPMissingLayer()
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
        self.lm_head_mx: InfixV1MXFP8Linear | None = None
        self._stage7_enabled: bool = False
        self._stage7_moe_mode: str | None = None

    def process_weights_after_loading(self) -> None:
        """vLLM post-load hook: activate Stage 7a-Max MXFP8 automatically on single-rank Ascend 950PR.

        Controlled via `VLLM_ASCEND_INFIX_V1_STAGE7_MODE` (`mxfp8` default | `fp8` | `w4a8_mxfp4` | `off`).
        Skipped automatically when an external `quant_config` is supplied or `tensor_parallel_size > 1`
        so multi-GPU TP runs stay on TP-safe `RowParallelLinear` BF16 without silent accuracy bugs.

        Memory note: full 42-layer 209B InfiX-V1 in `mxfp8` requires ~219 GiB total weights
        (use multi-card `TP > 1` or explicitly set `VLLM_ASCEND_INFIX_V1_STAGE7_MODE=w4a8_mxfp4`
        [~114 GiB] when fitting all 42 layers on a single 128 GiB Ascend 950PR card).
        """
        mode = os.environ.get("VLLM_ASCEND_INFIX_V1_STAGE7_MODE", "mxfp8").strip().lower()
        if mode in ("", "off", "none", "bf16", "0", "false"):
            return
        if self._quant_config is not None:
            return
        if get_tensor_model_parallel_world_size() != 1:
            return
        self.enable_stage7_mxfp8(moe_mode=mode)

    def enable_stage7_mxfp8(
        self,
        *,
        moe_mode: str = "mxfp8",
        adaptive_o_shared: bool = True,
        adaptive_thresh: int = 128,
        router_precision: str = "hf32",
        mxfp8_lm_head: bool = True,
    ) -> None:
        """Activate full Stage 7a-Max Roofline-saturated MXFP8 serving path across all layers & lm_head.

        Idempotent and requires `tensor_parallel_size == 1`. Must be invoked after weights are loaded
        (called automatically by vLLM via `process_weights_after_loading()`).
        """
        if get_tensor_model_parallel_world_size() != 1:
            raise NotImplementedError(
                "AscendInfixV1ForCausalLM.enable_stage7_mxfp8 requires tensor_parallel_size == 1."
            )
        if self._stage7_enabled:
            if self._stage7_moe_mode != moe_mode:
                raise RuntimeError(
                    f"Stage 7 MXFP8 is already enabled with moe_mode='{self._stage7_moe_mode}'; "
                    f"cannot switch to '{moe_mode}' without reloading weights."
                )
            return
        for layer in self.model.layers[self.model.start_layer : self.model.end_layer]:
            layer.enable_stage7_mxfp8(
                moe_mode=moe_mode,
                adaptive_o_shared=adaptive_o_shared,
                adaptive_thresh=adaptive_thresh,
                router_precision=router_precision,
            )
        if mxfp8_lm_head and get_pp_group().is_last_rank and self.lm_head_mx is None:
            self.lm_head_mx = InfixV1MXFP8Linear(self.lm_head.weight.data, use_1gmm_small_t=False)
        self._stage7_enabled = True
        self._stage7_moe_mode = moe_mode

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Compute vocabulary logits with `LogitsProcessor`-equivalent vocab trimming, scaling, and soft-cap.

        Note: In vLLM serving, `compute_logits` is invoked only on sampled last-token hidden states
        (typically `B` rows rather than full prefill `T`), so quantizing `hidden_states` here (~11us)
        is cheaper than quantizing all prefill tokens in `InfixV1Model.forward()`. The standalone
        single-token BSND runner (`InfixV1ACLGraphRunner`) reuses final-norm MXFP8 outputs directly.
        """
        if (
            self.lm_head_mx is not None
            and get_tensor_model_parallel_world_size() == 1
            and getattr(self.lm_head, "bias", None) is None
            and not getattr(self.logits_processor, "logits_as_input", False)
        ):
            logits = self.lm_head_mx(hidden_states)
            org_vocab_size = getattr(self.logits_processor, "org_vocab_size", None)
            if org_vocab_size is not None and logits.shape[-1] > org_vocab_size:
                logits = logits[..., :org_vocab_size]
            scale = getattr(self.logits_processor, "scale", 1.0)
            if scale != 1.0:
                logits = logits * scale
            soft_cap = getattr(self.logits_processor, "soft_cap", None)
            if soft_cap is not None:
                logits = torch.tanh(logits / soft_cap) * soft_cap
            return logits
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue

            # 1) Dense & Shared MLP gate_proj / up_proj -> merged gate_up_proj
            if ".mlp.gate_proj." in name or ".share_expert.gate_proj." in name:
                dst = name.replace(".gate_proj.", ".gate_up_proj.")
                if ".share_expert." in dst:
                    dst = dst.replace(".share_expert.", ".moe.share_expert.")
                if is_pp_missing_parameter(dst, self):
                    continue
                param = params_dict[dst]
                param.weight_loader(param, loaded_weight, 0)
                loaded_params.add(dst)
                continue

            if ".mlp.up_proj." in name or ".share_expert.up_proj." in name:
                dst = name.replace(".up_proj.", ".gate_up_proj.")
                if ".share_expert." in dst:
                    dst = dst.replace(".share_expert.", ".moe.share_expert.")
                if is_pp_missing_parameter(dst, self):
                    continue
                param = params_dict[dst]
                param.weight_loader(param, loaded_weight, 1)
                loaded_params.add(dst)
                continue

            if ".share_expert.down_proj." in name:
                dst = name.replace(".share_expert.", ".moe.share_expert.")
                if is_pp_missing_parameter(dst, self):
                    continue
                param = params_dict[dst]
                getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight)
                loaded_params.add(dst)
                continue

            # 2) Stacked 3D MoE expert weights [E, out, in] -> pre-transposed GMM layout
            if ".moe.gate_proj.weight" in name:
                dst = name.replace(".moe.gate_proj.weight", ".moe.w_gate_up")
                if is_pp_missing_parameter(dst, self):
                    continue
                param = params_dict[dst]
                inter = param.shape[-1] // 2
                with torch.no_grad():
                    param[:, :, :inter].copy_(loaded_weight.transpose(1, 2).to(param.dtype))
                loaded_params.add(dst)
                continue

            if ".moe.up_proj.weight" in name:
                dst = name.replace(".moe.up_proj.weight", ".moe.w_gate_up")
                if is_pp_missing_parameter(dst, self):
                    continue
                param = params_dict[dst]
                inter = param.shape[-1] // 2
                with torch.no_grad():
                    param[:, :, inter:].copy_(loaded_weight.transpose(1, 2).to(param.dtype))
                loaded_params.add(dst)
                continue

            if ".moe.down_proj.weight" in name:
                dst = name.replace(".moe.down_proj.weight", ".moe.w_down")
                if is_pp_missing_parameter(dst, self):
                    continue
                param = params_dict[dst]
                with torch.no_grad():
                    param.copy_(loaded_weight.transpose(1, 2).to(param.dtype))
                loaded_params.add(dst)
                continue

            if ".moe.gate.weight" in name:
                dst = name.replace(".moe.gate.weight", ".moe.gate_weight")
                if is_pp_missing_parameter(dst, self):
                    continue
                param = params_dict[dst]
                with torch.no_grad():
                    param.copy_(loaded_weight.to(torch.float32))
                loaded_params.add(dst)
                continue

            # 3) QK RMSNorm weights
            if ".self_attn.q_norm.weight" in name:
                dst = name.replace(".self_attn.q_norm.weight", ".self_attn.q_norm_weight")
                if is_pp_missing_parameter(dst, self):
                    continue
                with torch.no_grad():
                    params_dict[dst].copy_(loaded_weight.to(params_dict[dst].dtype))
                loaded_params.add(dst)
                continue

            if ".self_attn.k_norm.weight" in name:
                dst = name.replace(".self_attn.k_norm.weight", ".self_attn.k_norm_weight")
                if is_pp_missing_parameter(dst, self):
                    continue
                with torch.no_grad():
                    params_dict[dst].copy_(loaded_weight.to(params_dict[dst].dtype))
                loaded_params.add(dst)
                continue

            # 4) Layer-aware QKV projections (FullAttn -> qkv_proj; SWA -> q_proj + kv_proj)
            if ".self_attn.q_proj." in name:
                qkv_name = name.replace(".q_proj.", ".qkv_proj.")
                if qkv_name in params_dict:
                    param = params_dict[qkv_name]
                    param.weight_loader(param, loaded_weight, "q")
                    loaded_params.add(qkv_name)
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight)
                loaded_params.add(name)
                continue

            if ".self_attn.k_proj." in name:
                qkv_name = name.replace(".k_proj.", ".qkv_proj.")
                if qkv_name in params_dict:
                    param = params_dict[qkv_name]
                    param.weight_loader(param, loaded_weight, "k")
                    loaded_params.add(qkv_name)
                    continue
                kv_name = name.replace(".k_proj.", ".kv_proj.")
                if is_pp_missing_parameter(kv_name, self):
                    continue
                param = params_dict[kv_name]
                param.weight_loader(param, loaded_weight, 0)
                loaded_params.add(kv_name)
                continue

            if ".self_attn.v_proj." in name:
                qkv_name = name.replace(".v_proj.", ".qkv_proj.")
                if qkv_name in params_dict:
                    param = params_dict[qkv_name]
                    param.weight_loader(param, loaded_weight, "v")
                    loaded_params.add(qkv_name)
                    continue
                kv_name = name.replace(".v_proj.", ".kv_proj.")
                if is_pp_missing_parameter(kv_name, self):
                    continue
                param = params_dict[kv_name]
                param.weight_loader(param, loaded_weight, 1)
                loaded_params.add(kv_name)
                continue

            # 5) Remaining direct parameters (embed_tokens, o_proj, softmax_offset, norms, lm_head, router_bias)
            if is_pp_missing_parameter(name, self):
                continue
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(name)

        return loaded_params
