# SPDX-License-Identifier: Apache-2.0
"""Phase 2 Updatable ACLGraph (`torch.npu.NPUGraph`) runtime utilities for InfiX-V1 on Ascend 950PR.

Validated on Ascend950PR_9579 (CANN 9.3.0-beta.2) against full 5-layer real weights [0, 1, 2, 3, 4]:
  - Captures the entire Stage 7a-Max hybrid decode step (`Dense FFN + 3x SWA + 1x FullAttn + MXFP8 MoE`)
    inside a single `torch.npu.NPUGraph` with optional `super_kernel_optimize()`.
  - Uses CANN 9.3 Updatable ACLGraph (`ExternalEvent` + `graph_task_group_begin/end` +
    `graph_task_update_begin/end` on an async `update_stream`) to update per-sequence
    `actual_seq_kvlen` of `npu_fused_infer_attention_score_v2.out` without graph recapture.
  - Native SWA (`W=512`, asymmetric `head_dim=192, v_head_dim=128`, `learnable_sink` bf16) via
    `sparse_mode=4, pre_tokens=sliding_window - 1, next_tokens=0` (verified `cos=1.000000` at S<=512
    and `cos>=0.999866`, `top1_match=True` across S=521 > 512 in heterogeneous multi-batch decode).
  - Shares ONE single max-size `FIA_v2` workspace tensor across all layers (`32.0 MB`, saving 80%
    workspace HBM on 5 layers and 97.6% / ~1.31 GB on full 42 layers).
  - Multi-batch (`B=1..16`) zero-copy Strided-QKV Triton BSND KV-cache scatter (`batch_seq_stride`):
    up to `466.0 tok/s` (`B=1`, 50.7x over Stage 0) and `3,249.1 tok/s` (`B=16`) on 5 layers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch_npu

from vllm_ascend.models.infix_v1.ops import (
    get_fia_causal_mask,
    infix_v1_add_rms_norm_dynamic_mx_quant,
    infix_v1_strided_qkv_qknorm_rope_kvcache,
)


@dataclass(slots=True)
class InfixV1UpdatableFIATask:
    """Handle & mutable kwargs for a captured updatable `FIA_v2.out` node."""

    layer_idx: int
    handle: Any
    event: Any
    kwargs: dict[str, Any]


class InfixV1StaticBSNDKVCache:
    """Pre-allocated static BSND KV-cache supporting asymmetric SWA (`192/128`) & FullAttn (`128/128`)."""

    def __init__(self, max_cache_len: int = 2048) -> None:
        self.max_cache_len = int(max_cache_len)
        self.k_bufs: dict[int, torch.Tensor] = {}
        self.v_bufs: dict[int, torch.Tensor] = {}

    def get_or_alloc(
        self,
        layer_idx: int,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        v_head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx not in self.k_bufs:
            self.k_bufs[layer_idx] = torch.zeros(
                (batch_size, self.max_cache_len, num_kv_heads, head_dim),
                dtype=dtype,
                device=device,
            )
            self.v_bufs[layer_idx] = torch.zeros(
                (batch_size, self.max_cache_len, num_kv_heads, v_head_dim),
                dtype=dtype,
                device=device,
            )
        return self.k_bufs[layer_idx], self.v_bufs[layer_idx]


def allocate_shared_fia_v2_workspace(
    layer_specs: Sequence[dict[str, Any]],
    *,
    batch_size: int,
    max_cache_len: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Allocate ONE shared max-size `FIA_v2` workspace tensor across all hybrid attention layers.

    Each entry in `layer_specs` must specify:
      `num_heads`, `num_kv_heads`, `head_dim`, `v_head_dim`, `scaling`,
      `sliding_window` (int or None), `softmax_offset` (bf16 Tensor or None).
    """
    cmask = get_fia_causal_mask(device)
    max_ws_bytes = 1
    shared_ws: torch.Tensor | None = None

    for spec in layer_specs:
        nq = int(spec["num_heads"])
        nkv = int(spec["num_kv_heads"])
        hd = int(spec["head_dim"])
        vd = int(spec["v_head_dim"])
        sw = spec.get("sliding_window")
        is_sliding = sw is not None

        q_dummy = torch.empty((batch_size, 1, nq, hd), dtype=dtype, device=device)
        k_dummy = torch.empty((batch_size, max_cache_len, nkv, hd), dtype=dtype, device=device)
        v_dummy = torch.empty((batch_size, max_cache_len, nkv, vd), dtype=dtype, device=device)
        sink = spec.get("softmax_offset")
        if sink is not None and sink.dtype != dtype:
            sink = sink.to(dtype)

        ws_ret = torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(
            query=q_dummy,
            key=k_dummy,
            value=v_dummy,
            atten_mask=cmask if is_sliding else None,
            actual_seq_kvlen=[max_cache_len] * batch_size,
            learnable_sink=sink,
            num_query_heads=nq,
            num_key_value_heads=nkv,
            softmax_scale=float(spec["scaling"]),
            pre_tokens=(int(sw) - 1) if is_sliding else 2147483647,
            next_tokens=0,
            input_layout="BSND",
            sparse_mode=4 if is_sliding else 0,
        )
        if isinstance(ws_ret, torch.Tensor):
            sz = ws_ret.numel() * ws_ret.element_size()
            if sz > max_ws_bytes:
                max_ws_bytes = sz
                shared_ws = ws_ret
        else:
            max_ws_bytes = max(max_ws_bytes, int(ws_ret))

    if shared_ws is not None and shared_ws.numel() * shared_ws.element_size() >= max_ws_bytes:
        return shared_ws
    return torch.empty((max_ws_bytes,), dtype=torch.uint8, device=device)


def capture_fia_v2_updatable(
    fia_kwargs: dict[str, Any],
    *,
    layer_idx: int,
    stream: torch.npu.Stream | None = None,
) -> InfixV1UpdatableFIATask:
    """Record an updatable `FIA_v2.out` task guarded by an `ExternalEvent` inside an active NPUGraph."""
    active_stream = stream if stream is not None else torch.npu.current_stream()
    event = torch.npu.ExternalEvent()
    event.wait(active_stream)
    event.reset(active_stream)
    torch.npu.graph_task_group_begin(active_stream)
    torch_npu.npu_fused_infer_attention_score_v2.out(**fia_kwargs)
    handle = torch.npu.graph_task_group_end(active_stream)
    return InfixV1UpdatableFIATask(
        layer_idx=layer_idx,
        handle=handle,
        event=event,
        kwargs=fia_kwargs,
    )


def update_fia_v2_tasks(
    tasks: Sequence[InfixV1UpdatableFIATask],
    actual_seq_kvlen: list[int],
    update_stream: torch.npu.Stream,
) -> None:
    """Asynchronously update `actual_seq_kvlen` for all captured `FIA_v2.out` tasks on `update_stream`.

    Must be invoked right after `graph.replay()` (matching `vllm_ascend/compilation/acl_graph.py`)
    so Layer 1..N updates execute on CPU in parallel with NPU running preceding layers.
    Ensure the previous replay on `current_stream` has finished before starting the next step.
    """
    with torch.npu.stream(update_stream):
        for task in tasks:
            task.kwargs["actual_seq_kvlen"] = actual_seq_kvlen
            torch.npu.graph_task_update_begin(update_stream, task.handle)
            torch_npu.npu_fused_infer_attention_score_v2.out(**task.kwargs)
            torch.npu.graph_task_update_end(update_stream)
            task.event.record(update_stream)


class InfixV1ACLGraphRunner:
    """Standalone multi-batch (`B >= 1`) Updatable ACLGraph Decode Runner for `AscendInfixV1ForCausalLM`.

    Complements vLLM's `@support_torch_compile` / `FULL_DECODE_ONLY` path when running single-rank
    Stage 7a-Max BSND decode (e.g., asymmetric SWA 192/128 without V zero-padding or truncated
    layer bring-up benchmarks).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        batch_size: int = 1,
        max_cache_len: int = 2048,
        enable_super_kernel: bool = False,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.bs = int(batch_size)
        self.max_cache_len = int(max_cache_len)
        self.enable_super_kernel = bool(enable_super_kernel)

        backbone = model.model
        self.layers = list(backbone.layers[backbone.start_layer : backbone.end_layer])
        self.num_layers = len(self.layers)
        self.hidden_size = int(model.config.hidden_size)
        self.device = device if device is not None else next(model.parameters()).device
        self.cmask = get_fia_causal_mask(self.device)

        if hasattr(backbone, "ensure_rope_capacity"):
            backbone.ensure_rope_capacity(max_cache_len)

        self.kv_cache = InfixV1StaticBSNDKVCache(max_cache_len=max_cache_len)
        self.fia_outs: list[torch.Tensor] = []
        self.fia_lses: list[torch.Tensor] = []
        specs: list[dict[str, Any]] = []

        for li, layer in enumerate(self.layers):
            attn = layer.self_attn
            assert attn.qkv_mx is not None, "Call `model.enable_stage7_mxfp8()` before creating InfixV1ACLGraphRunner"
            self.kv_cache.get_or_alloc(
                li,
                self.bs,
                attn.num_kv_heads,
                attn.head_dim,
                attn.v_head_dim,
                torch.bfloat16,
                self.device,
            )
            self.fia_outs.append(
                torch.empty((self.bs, 1, attn.num_heads, attn.v_head_dim), dtype=torch.bfloat16, device=self.device)
            )
            self.fia_lses.append(torch.empty((1,), dtype=torch.bfloat16, device=self.device))
            specs.append(
                {
                    "num_heads": attn.num_heads,
                    "num_kv_heads": attn.num_kv_heads,
                    "head_dim": attn.head_dim,
                    "v_head_dim": attn.v_head_dim,
                    "scaling": attn.scaling,
                    "sliding_window": attn.sliding_window,
                    "softmax_offset": attn.softmax_offset,
                }
            )

        self.shared_workspace = allocate_shared_fia_v2_workspace(
            specs,
            batch_size=self.bs,
            max_cache_len=self.max_cache_len,
            device=self.device,
            dtype=torch.bfloat16,
        )

        vocab_size = int(model.config.vocab_size)
        self.static_input_ids = torch.zeros((self.bs,), dtype=torch.long, device=self.device)
        self.static_positions = torch.zeros((self.bs,), dtype=torch.long, device=self.device)
        self.static_logits = torch.empty((self.bs, vocab_size), dtype=torch.bfloat16, device=self.device)
        self.static_next_tokens = torch.zeros((self.bs,), dtype=torch.long, device=self.device)

        self.update_tasks: list[InfixV1UpdatableFIATask] = []
        self.update_stream = torch.npu.Stream()
        self.graph = torch.npu.NPUGraph()
        self._capture()

    def _decode_body(self, capture_mode: bool, kvlen_list: list[int]) -> None:
        bs, hd = self.bs, self.hidden_size
        backbone = self.model.model
        hidden_states = backbone.embed_tokens(self.static_input_ids)
        residual: torch.Tensor | None = None

        for li, layer in enumerate(self.layers):
            x_q, x_s, residual = infix_v1_add_rms_norm_dynamic_mx_quant(
                hidden_states,
                layer.input_layernorm.weight,
                residual,
                eps=layer.rms_norm_eps,
            )
            attn = layer.self_attn
            qkv = attn.qkv_mx.forward_prequant(x_q, x_s, (bs, hd))
            k_buf, v_buf = self.kv_cache.k_bufs[li], self.kv_cache.v_bufs[li]
            q_3d, _, _ = infix_v1_strided_qkv_qknorm_rope_kvcache(
                qkv,
                attn.q_norm_weight,
                attn.k_norm_weight,
                attn.rope_cache,
                self.static_positions,
                num_q_heads=attn.num_heads,
                num_kv_heads=attn.num_kv_heads,
                head_dim=attn.head_dim,
                v_head_dim=attn.v_head_dim,
                eps=attn.rms_norm_eps,
                k_cache=k_buf,
                v_cache=v_buf,
                batch_seq_stride=self.max_cache_len,
            )
            q_bsnd = q_3d.view(bs, 1, attn.num_heads, attn.head_dim)
            fia_kwargs: dict[str, Any] = {
                "query": q_bsnd,
                "key": k_buf,
                "value": v_buf,
                "atten_mask": self.cmask if attn.is_sliding else None,
                "actual_seq_kvlen": list(kvlen_list),
                "learnable_sink": attn.softmax_offset,
                "num_query_heads": attn.num_heads,
                "num_key_value_heads": attn.num_kv_heads,
                "softmax_scale": attn.scaling,
                "pre_tokens": (attn.sliding_window - 1) if attn.is_sliding else 2147483647,
                "next_tokens": 0,
                "input_layout": "BSND",
                "sparse_mode": 4 if attn.is_sliding else 0,
                "workspace": self.shared_workspace,
                "out": [self.fia_outs[li], self.fia_lses[li]],
            }
            if capture_mode:
                self.update_tasks.append(capture_fia_v2_updatable(fia_kwargs, layer_idx=li))
            else:
                torch_npu.npu_fused_infer_attention_score_v2.out(**fia_kwargs)

            attn_flat = self.fia_outs[li].reshape(bs, attn.num_heads * attn.v_head_dim)
            if attn.o_proj_adaptive is not None:
                attn_out = attn.o_proj_adaptive(attn_flat)
            else:
                attn_out, _ = attn.o_proj(attn_flat)

            if layer.is_moe_layer:
                assert layer.moe is not None
                hidden_states, residual = layer.post_attention_layernorm(attn_out, residual)
                hidden_states = layer.moe(hidden_states)
            else:
                assert layer.mlp is not None
                n2_q, n2_s, residual = infix_v1_add_rms_norm_dynamic_mx_quant(
                    attn_out,
                    layer.post_attention_layernorm.weight,
                    residual,
                    eps=layer.rms_norm_eps,
                )
                hidden_states = layer.mlp.forward_prequant(n2_q, n2_s, (bs, hd))

        if self.model.lm_head_mx is not None:
            fin_q, fin_s, _ = infix_v1_add_rms_norm_dynamic_mx_quant(
                hidden_states,
                backbone.norm.weight,
                residual,
                eps=float(self.model.config.rms_norm_eps),
            )
            logits = self.model.lm_head_mx.forward_prequant(fin_q, fin_s, (bs, hd))
        else:
            hidden_states, _ = backbone.norm(hidden_states, residual)
            logits = self.model.compute_logits(hidden_states)
        self.static_logits.copy_(logits)
        self.static_next_tokens.copy_(torch.argmax(logits, dim=-1))

    def _capture(self) -> None:
        cap_stream = torch.npu.Stream()
        cap_stream.wait_stream(torch.npu.current_stream())
        init_kvlen = [1] * self.bs
        with torch.no_grad(), torch.npu.stream(cap_stream):
            for _ in range(3):
                self.static_positions.zero_()
                self._decode_body(capture_mode=False, kvlen_list=init_kvlen)
        torch.npu.current_stream().wait_stream(cap_stream)
        torch.npu.synchronize()

        self.update_tasks.clear()
        self.static_positions.zero_()
        with torch.no_grad(), torch.npu.graph(self.graph):
            self._decode_body(capture_mode=True, kvlen_list=init_kvlen)
        if self.enable_super_kernel and hasattr(self.graph, "super_kernel_optimize"):
            self.graph.super_kernel_optimize()
        torch.npu.synchronize()

    def step(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        actual_seq_kvlen: list[int],
        *,
        sync_before: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one Updatable ACLGraph decode step for `batch_size` sequences.

        Returns `(static_logits [B, vocab], static_next_tokens [B])`.
        """
        if sync_before:
            torch.npu.current_stream().synchronize()
        self.static_input_ids.copy_(input_ids.reshape(self.bs))
        self.static_positions.copy_(positions.reshape(self.bs))
        self.graph.replay()
        update_fia_v2_tasks(self.update_tasks, actual_seq_kvlen, self.update_stream)
        return self.static_logits, self.static_next_tokens
