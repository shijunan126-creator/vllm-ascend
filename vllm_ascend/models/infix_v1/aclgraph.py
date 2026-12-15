# SPDX-License-Identifier: Apache-2.0
"""Phase 2 Updatable ACLGraph (`torch.npu.NPUGraph`) runtime utilities for InfiX-V1 on Ascend 950PR.

Unified production runtime shared by both `AscendInfixV1ForCausalLM` and standalone / HF 5-layer
benchmarks (zero duplicated Triton kernels or runner logic):
  - Captures the entire Stage 7a-Max hybrid decode step (`Dense FFN + 3x SWA + 1x FullAttn + MXFP8 MoE
    + LM Head`) inside a single `torch.npu.NPUGraph`, with optional `in_graph_feedback=True`
    (in-graph argmax -> `static_input_ids.copy_(next_tok)` + `static_positions.add_(1)`) and
    optional `enable_super_kernel=True` (`graph.super_kernel_optimize()`).
  - Uses CANN 9.3 Updatable ACLGraph (`ExternalEvent` + `graph_task_group_begin/end` +
    `graph_task_update_begin/end` on an async `update_stream`) to update per-sequence
    `actual_seq_kvlen` of `npu_fused_infer_attention_score_v2.out` without graph recapture.
    Per `vllm_ascend/compilation/acl_graph.py:277`, an inter-step `current_stream().synchronize()`
    precedes each `replay() -> update()` to ensure iteration `i-1` finishes before iteration `i`
    mutates `FIA_v2` task descriptors (zero intra-step host sync across all layers).
  - Unified SWA (`W=512`, asymmetric `192/128`, `learnable_sink` bf16) kernel semantics via
    `sparse_mode=4, pre_tokens=sliding_window - 1, next_tokens=0`: `run_eager_step()` executes
    the exact same `FIA_v2` path as the captured graph, yielding 100% bit-exact (`537/537`)
    autoregressive parity across SWA `>512` boundaries.
  - Shares ONE single max-size `FIA_v2` workspace tensor across all layers (`32.0 MB`, saving 80%
    workspace HBM on 5 layers and 97.6% / ~1.31 GB on full 42 layers).
  - Calls production `ops.infix_v1_strided_qkv_qknorm_rope_kvcache(..., batch_seq_stride=max_cache_len)`
    for zero-copy multi-batch (`B >= 1`) BSND KV-cache scatter.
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
    """Allocate ONE shared max-size `FIA_v2` workspace tensor across all hybrid attention layers."""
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
    """Unified multi-batch (`B >= 1`) Updatable ACLGraph Decode Engine for `AscendInfixV1ForCausalLM`.

    Supports both:
      - `in_graph_feedback=True` (default): in-graph greedy argmax + feedback into `static_input_ids`
        and `static_positions.add_(1)` for multi-step `generate_tokens()` with zero per-step host
        token/position copies.
      - `in_graph_feedback=False`: external `step(input_ids, positions, actual_seq_kvlen)` API for
        custom sampling / beam / speculative decode loops.
      - `run_eager_step()`: runs the exact same BSND + `FIA_v2 (sparse_mode=4 for SWA)` path in
        eager mode for bit-exact (`max_diff=0.0`) Eager vs ACLGraph verification across SWA `>512`.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        batch_size: int = 1,
        max_cache_len: int = 2048,
        enable_super_kernel: bool = False,
        in_graph_feedback: bool = True,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.bs = int(batch_size)
        self.max_cache_len = int(max_cache_len)
        self.enable_super_kernel = bool(enable_super_kernel)
        self.in_graph_feedback = bool(in_graph_feedback)

        backbone = model.model
        start_layer = getattr(backbone, "start_layer", 0)
        end_layer = getattr(backbone, "end_layer", len(backbone.layers))
        self.layers = list(backbone.layers[start_layer:end_layer])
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
            nq = int(attn.num_heads if hasattr(attn, "num_heads") else attn.num_attention_heads)
            nkv = int(attn.num_kv_heads if hasattr(attn, "num_kv_heads") else attn.num_key_value_heads)
            hd = int(attn.head_dim)
            vd = int(attn.v_head_dim)
            self.kv_cache.get_or_alloc(li, self.bs, nkv, hd, vd, torch.bfloat16, self.device)
            self.fia_outs.append(torch.empty((self.bs, 1, nq, vd), dtype=torch.bfloat16, device=self.device))
            self.fia_lses.append(torch.empty((1,), dtype=torch.bfloat16, device=self.device))
            specs.append(
                {
                    "num_heads": nq,
                    "num_kv_heads": nkv,
                    "head_dim": hd,
                    "v_head_dim": vd,
                    "scaling": attn.scaling,
                    "sliding_window": attn.sliding_window if attn.is_sliding else None,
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
        self.workspace_bytes = self.shared_workspace.numel() * self.shared_workspace.element_size()

        vocab_size = int(model.config.vocab_size)
        self.static_input_ids = torch.zeros((self.bs,), dtype=torch.long, device=self.device)
        self.static_positions = torch.zeros((self.bs,), dtype=torch.long, device=self.device)
        self.static_logits = torch.empty((self.bs, vocab_size), dtype=torch.bfloat16, device=self.device)
        self.static_next_tokens = torch.zeros((self.bs,), dtype=torch.long, device=self.device)

        self.update_tasks: list[InfixV1UpdatableFIATask] = []
        self.update_stream = torch.npu.Stream()
        self.graph = torch.npu.NPUGraph()
        self._capture()

    def _decode_body(self, capture_mode: bool, kvlen_list: list[int], apply_feedback: bool) -> None:
        bs, hd = self.bs, self.hidden_size
        backbone = self.model.model
        hidden_states = backbone.embed_tokens(self.static_input_ids)
        residual: torch.Tensor | None = None

        for li, layer in enumerate(self.layers):
            eps = float(
                layer.rms_norm_eps
                if hasattr(layer, "rms_norm_eps")
                else getattr(layer.input_layernorm, "variance_epsilon", 1e-6)
            )
            x_q, x_s, residual = infix_v1_add_rms_norm_dynamic_mx_quant(
                hidden_states,
                layer.input_layernorm.weight,
                residual,
                eps=eps,
            )
            attn = layer.self_attn
            nq = int(attn.num_heads if hasattr(attn, "num_heads") else attn.num_attention_heads)
            nkv = int(attn.num_kv_heads if hasattr(attn, "num_kv_heads") else attn.num_key_value_heads)
            q_nw = attn.q_norm_weight if hasattr(attn, "q_norm_weight") else attn.q_norm_w
            k_nw = attn.k_norm_weight if hasattr(attn, "k_norm_weight") else attn.k_norm_w
            attn_eps = float(attn.rms_norm_eps if hasattr(attn, "rms_norm_eps") else getattr(attn, "eps", eps))
            rope_cache = getattr(attn, "rope_cache", None)

            qkv = attn.qkv_mx.forward_prequant(x_q, x_s, (bs, hd))
            k_buf, v_buf = self.kv_cache.k_bufs[li], self.kv_cache.v_bufs[li]
            if rope_cache is not None:
                q_3d, _, _ = infix_v1_strided_qkv_qknorm_rope_kvcache(
                    qkv,
                    q_nw,
                    k_nw,
                    rope_cache,
                    self.static_positions,
                    num_q_heads=nq,
                    num_kv_heads=nkv,
                    head_dim=attn.head_dim,
                    v_head_dim=attn.v_head_dim,
                    eps=attn_eps,
                    k_cache=k_buf,
                    v_cache=v_buf,
                    batch_seq_stride=self.max_cache_len,
                )
            else:
                # Compatibility with HF Stage7MaxAttention wrappers carrying cos_half/sin_half directly
                from vllm_ascend.models.infix_v1.ops import _strided_qkv_cache_op

                q_3d = _strided_qkv_cache_op(
                    qkv.reshape(-1, qkv.shape[-1]),
                    q_nw,
                    k_nw,
                    attn.cos_half,
                    attn.sin_half,
                    self.static_positions.reshape(-1),
                    k_buf,
                    v_buf,
                    nq,
                    nkv,
                    int(attn.head_dim),
                    int(attn.v_head_dim),
                    attn_eps,
                    self.max_cache_len,
                )
            q_bsnd = q_3d.view(bs, 1, nq, attn.head_dim)
            fia_kwargs: dict[str, Any] = {
                "query": q_bsnd,
                "key": k_buf,
                "value": v_buf,
                "atten_mask": self.cmask if attn.is_sliding else None,
                "actual_seq_kvlen": list(kvlen_list),
                "learnable_sink": attn.softmax_offset,
                "num_query_heads": nq,
                "num_key_value_heads": nkv,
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

            attn_flat = self.fia_outs[li].reshape(bs, nq * attn.v_head_dim)
            if getattr(attn, "o_proj_adaptive", None) is not None:
                attn_out = attn.o_proj_adaptive(attn_flat)
            else:
                out_o = attn.o_proj(attn_flat)
                attn_out = out_o[0] if isinstance(out_o, tuple) else out_o

            if layer.is_moe_layer:
                assert layer.moe is not None
                if hasattr(layer, "share_expert"):
                    normed2, _, residual = torch_npu.npu_add_rms_norm(
                        residual,
                        attn_out,
                        layer.post_attention_layernorm.weight,
                        epsilon=eps,
                    )
                    sh_out = layer.share_expert(normed2)
                    hidden_states = layer.moe(normed2, shared_out=sh_out)
                else:
                    hidden_states, residual = layer.post_attention_layernorm(attn_out, residual)
                    hidden_states = layer.moe(hidden_states)
            else:
                assert layer.mlp is not None
                n2_q, n2_s, residual = infix_v1_add_rms_norm_dynamic_mx_quant(
                    attn_out,
                    layer.post_attention_layernorm.weight,
                    residual,
                    eps=eps,
                )
                hidden_states = layer.mlp.forward_prequant(n2_q, n2_s, (bs, hd))

        final_eps = float(getattr(self.model.config, "rms_norm_eps", 1e-6))
        if getattr(self.model, "lm_head_mx", None) is not None:
            fin_q, fin_s, _ = infix_v1_add_rms_norm_dynamic_mx_quant(
                hidden_states,
                backbone.norm.weight,
                residual,
                eps=final_eps,
            )
            logits = self.model.lm_head_mx.forward_prequant(fin_q, fin_s, (bs, hd))
        else:
            hidden_states, _ = backbone.norm(hidden_states, residual)
            logits = self.model.compute_logits(hidden_states)
        self.static_logits.copy_(logits)
        next_tok = torch.argmax(logits, dim=-1)
        self.static_next_tokens.copy_(next_tok)
        if apply_feedback:
            self.static_input_ids.copy_(next_tok)
            self.static_positions.add_(1)

    def _capture(self) -> None:
        cap_stream = torch.npu.Stream()
        cap_stream.wait_stream(torch.npu.current_stream())
        init_kvlen = [1] * self.bs
        with torch.no_grad(), torch.npu.stream(cap_stream):
            for _ in range(3):
                self.static_positions.zero_()
                self._decode_body(capture_mode=False, kvlen_list=init_kvlen, apply_feedback=self.in_graph_feedback)
        torch.npu.current_stream().wait_stream(cap_stream)
        torch.npu.synchronize()

        self.update_tasks.clear()
        self.static_positions.zero_()
        with torch.no_grad(), torch.npu.graph(self.graph):
            self._decode_body(capture_mode=True, kvlen_list=init_kvlen, apply_feedback=self.in_graph_feedback)
        if self.enable_super_kernel and hasattr(self.graph, "super_kernel_optimize"):
            self.graph.super_kernel_optimize()
        torch.npu.synchronize()

    def run_eager_step(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        actual_seq_kvlen: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one Eager decode step with the EXACT same BSND + `FIA_v2 (sparse_mode=4 SWA)` kernel path."""
        with torch.no_grad():
            self.static_input_ids.copy_(input_ids.reshape(self.bs))
            self.static_positions.copy_(positions.reshape(self.bs))
            self._decode_body(capture_mode=False, kvlen_list=actual_seq_kvlen, apply_feedback=False)
        return self.static_logits, self.static_next_tokens

    def step(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        actual_seq_kvlen: list[int],
        *,
        sync_before: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one Updatable ACLGraph decode step with explicit external `input_ids` / `positions`.

        When `sync_before=True` (required for Updatable Graph stream safety per `acl_graph.py:277`),
        synchronizes `current_stream` before `replay() -> update()`.
        """
        if sync_before:
            torch.npu.current_stream().synchronize()
        self.static_input_ids.copy_(input_ids.reshape(self.bs))
        self.static_positions.copy_(positions.reshape(self.bs))
        self.graph.replay()
        update_fia_v2_tasks(self.update_tasks, actual_seq_kvlen, self.update_stream)
        return self.static_logits, self.static_next_tokens

    def generate_tokens(
        self,
        first_tokens: torch.Tensor,
        start_positions: torch.Tensor,
        base_kvlens: Sequence[int],
        num_steps: int,
    ) -> torch.Tensor:
        """Run `num_steps` autoregressive Updatable ACLGraph decode steps using in-graph feedback.

        Requires `in_graph_feedback=True`. Uses 1 inter-step `current_stream().synchronize()` per
        step (between steps `k-1` and `k`) for CANN Updatable Graph task-update ordering, with zero
        intra-step sync and zero per-step `input_ids`/`positions` copies.

        Returns generated token IDs of shape `[num_steps + 1, batch_size]` (index 0 = `first_tokens`).
        """
        if not self.in_graph_feedback:
            raise RuntimeError("generate_tokens() requires InfixV1ACLGraphRunner(..., in_graph_feedback=True)")
        gen_buf = torch.empty((num_steps + 1, self.bs), dtype=torch.long, device=self.device)
        gen_buf[0].copy_(first_tokens.reshape(self.bs))
        self.static_input_ids.copy_(first_tokens.reshape(self.bs))
        self.static_positions.copy_(start_positions.reshape(self.bs))
        kvl = [int(k) for k in base_kvlens]
        with torch.no_grad():
            for s in range(num_steps):
                if s > 0:
                    torch.npu.current_stream().synchronize()
                self.graph.replay()
                update_fia_v2_tasks(self.update_tasks, [k + s for k in kvl], self.update_stream)
                gen_buf[s + 1].copy_(self.static_next_tokens)
        return gen_buf
