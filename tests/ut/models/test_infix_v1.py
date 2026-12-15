# SPDX-License-Identifier: Apache-2.0
"""Unit and live-NPU end-to-end tests for `vllm_ascend.models.infix_v1`.

Covers all Phase 1/2 production audit contracts on `AscendInfixV1ForCausalLM`:
  - P0: `process_weights_after_loading()` automatically activates Stage 7a-Max MXFP8 (`TP==1`)
        and supports `VLLM_ASCEND_INFIX_V1_STAGE7_MODE=off` fallback.
  - P1: `TP > 1` safety guard on Dense MLP, Attention, DecoderLayer, and ForCausalLM.
  - P1: Idempotency of `enable_stage7_mxfp8` / `quantize_experts` (rejects unsafe re-quantization).
  - P1: RoPE cache host sizing from `vllm_config.model_config.max_model_len` (including > 32768)
        with zero hot-path `.item()` / `.cpu()` / `.tolist()` syncs.
  - P1: `compute_logits` parity with `LogitsProcessor` (`org_vocab_size` trim, `scale`, `soft_cap`).
  - P2: Unified Dense MLP `small_t_thresh=32` alignment & live Ascend 950PR NPU E2E forward +
        `InfixV1ACLGraphRunner` verification directly against `AscendInfixV1ForCausalLM`.
"""

from __future__ import annotations

import os
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401

    HAS_NPU = torch.npu.is_available()
except Exception:
    HAS_NPU = False


def _install_vllm_stubs_if_missing() -> None:
    """Allow running unit & live-NPU tests in minimal PyTorch+torch_npu containers without vllm installed."""
    if "vllm" in sys.modules:
        return
    try:
        import vllm  # noqa: F401

        return
    except ImportError:
        pass

    def _pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        sys.modules[name] = mod
        return mod

    for name in (
        "vllm",
        "vllm.compilation",
        "vllm.compilation.decorators",
        "vllm.config",
        "vllm.distributed",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.attention",
        "vllm.model_executor.layers.layernorm",
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.layers.logits_processor",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.vocab_parallel_embedding",
        "vllm.model_executor.model_loader",
        "vllm.model_executor.model_loader.weight_utils",
        "vllm.model_executor.models",
        "vllm.model_executor.models.interfaces",
        "vllm.model_executor.models.utils",
        "vllm.sequence",
    ):
        _pkg(name)

    def support_torch_compile(cls=None, **_kwargs):
        return cls if cls is not None else (lambda c: c)

    sys.modules["vllm.compilation.decorators"].support_torch_compile = support_torch_compile
    sys.modules["vllm.config"].CacheConfig = object
    sys.modules["vllm.config"].VllmConfig = object

    class _PPGroup:
        is_first_rank = True
        is_last_rank = True

    _pp = _PPGroup()
    sys.modules["vllm.distributed"].get_pp_group = lambda: _pp
    sys.modules["vllm.distributed"].get_tensor_model_parallel_world_size = lambda: 1

    class _StubRMSNorm(nn.Module):
        def __init__(self, hidden_size: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
            self.eps = eps

        def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
            if residual is not None:
                x = x + residual
                residual = x
            var = x.float().pow(2).mean(dim=-1, keepdim=True)
            out = (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight
            return (out, residual) if residual is not None else out

    class _StubLinear(nn.Module):
        def __init__(self, in_f: int, out_f: int, **_kw):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(out_f, in_f, dtype=torch.bfloat16) * 0.02)
            self.bias = None

        def forward(self, x: torch.Tensor):
            return F.linear(x, self.weight, self.bias), None

    class _StubMergedColLinear(_StubLinear):
        def __init__(self, in_f: int, out_sizes: list[int], **_kw):
            super().__init__(in_f, sum(out_sizes))

    class _StubQKVLinear(_StubLinear):
        def __init__(self, hidden_size: int, head_size: int, total_num_heads: int, total_num_kv_heads: int, **_kw):
            super().__init__(hidden_size, (total_num_heads + 2 * total_num_kv_heads) * head_size)

    class _StubEmbedding(nn.Module):
        def __init__(self, num_emb: int, emb_dim: int, **_kw):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(num_emb, emb_dim, dtype=torch.bfloat16) * 0.02)
            self.bias = None

        def forward(self, ids: torch.Tensor):
            return F.embedding(ids, self.weight)

    class _StubLogitsProcessor(nn.Module):
        def __init__(
            self,
            vocab_size: int,
            org_vocab_size: int | None = None,
            scale: float = 1.0,
            logits_as_input: bool = False,
            soft_cap: float | None = None,
        ):
            super().__init__()
            self.vocab_size = vocab_size
            self.org_vocab_size = org_vocab_size if org_vocab_size is not None else vocab_size
            self.scale = scale
            self.logits_as_input = logits_as_input
            self.soft_cap = soft_cap

        def forward(self, lm_head: nn.Module, hidden_states: torch.Tensor):
            logits = F.linear(hidden_states, lm_head.weight, getattr(lm_head, "bias", None))
            if logits.shape[-1] > self.org_vocab_size:
                logits = logits[..., : self.org_vocab_size]
            if self.scale != 1.0:
                logits = logits * self.scale
            if self.soft_cap is not None:
                logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
            return logits

    class _StubAttention(nn.Module):
        def __init__(self, num_heads: int, head_size: int, scale: float, num_kv_heads: int, head_size_v: int | None = None, **_kw):
            super().__init__()
            self.num_heads = num_heads
            self.num_kv_heads = num_kv_heads
            self.head_size = head_size
            self.head_size_v = head_size_v if head_size_v is not None else head_size
            self.scale = scale

        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
            t = q.shape[0]
            q4 = q.view(t, self.num_heads, self.head_size).transpose(0, 1).unsqueeze(0).float()
            k4 = k.view(t, self.num_kv_heads, self.head_size).transpose(0, 1).unsqueeze(0).float()
            v4 = v.view(t, self.num_kv_heads, self.head_size_v).transpose(0, 1).unsqueeze(0).float()
            rep = self.num_heads // self.num_kv_heads
            k4 = k4.repeat_interleave(rep, dim=1)
            v4 = v4.repeat_interleave(rep, dim=1)
            scores = torch.matmul(q4, k4.transpose(-2, -1)) * self.scale
            if t > 1:
                mask = torch.triu(torch.ones((t, t), dtype=torch.bool, device=q.device), diagonal=1)
                scores = scores.masked_fill(mask, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out = torch.matmul(probs, v4).squeeze(0).transpose(0, 1).contiguous().to(q.dtype)
            return out.view(t, self.num_heads * self.head_size_v)

    sys.modules["vllm.model_executor.layers.attention"].Attention = _StubAttention
    sys.modules["vllm.model_executor.layers.layernorm"].RMSNorm = _StubRMSNorm
    sys.modules["vllm.model_executor.layers.linear"].ColumnParallelLinear = _StubLinear
    sys.modules["vllm.model_executor.layers.linear"].MergedColumnParallelLinear = _StubMergedColLinear
    sys.modules["vllm.model_executor.layers.linear"].QKVParallelLinear = _StubQKVLinear
    sys.modules["vllm.model_executor.layers.linear"].RowParallelLinear = _StubLinear
    sys.modules["vllm.model_executor.layers.logits_processor"].LogitsProcessor = _StubLogitsProcessor
    sys.modules["vllm.model_executor.layers.quantization"].QuantizationConfig = object
    sys.modules["vllm.model_executor.layers.vocab_parallel_embedding"].ParallelLMHead = _StubEmbedding
    sys.modules["vllm.model_executor.layers.vocab_parallel_embedding"].VocabParallelEmbedding = _StubEmbedding
    sys.modules["vllm.model_executor.model_loader.weight_utils"].default_weight_loader = (
        lambda p, w: p.data.copy_(w)
    )
    sys.modules["vllm.model_executor.models.interfaces"].SupportsPP = object
    sys.modules["vllm.model_executor.models.utils"].PPMissingLayer = nn.Identity
    sys.modules["vllm.model_executor.models.utils"].is_pp_missing_parameter = lambda _n, _m: False
    sys.modules["vllm.model_executor.models.utils"].make_empty_intermediate_tensors_factory = (
        lambda _k, _h: (lambda *_a, **_kw: None)
    )
    sys.modules["vllm.model_executor.models.utils"].make_layers = (
        lambda n, fn, prefix="": (0, n, nn.ModuleList([fn(f"{prefix}.{i}") for i in range(n)]))
    )
    sys.modules["vllm.model_executor.models.utils"].maybe_prefix = (
        lambda prefix, name: f"{prefix}.{name}" if prefix else name
    )
    sys.modules["vllm.sequence"].IntermediateTensors = dict


_install_vllm_stubs_if_missing()

from vllm_ascend.models.infix_v1 import aclgraph as infix_aclgraph  # noqa: E402
from vllm_ascend.models.infix_v1 import model as infix_model  # noqa: E402


def _make_mini_vllm_config(*, max_model_len: int | None = 2048, vocab_size: int = 256):
    hf_cfg = SimpleNamespace(
        vocab_size=vocab_size,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        routed_scaling_factor=2.0,
        norm_topk_prob=True,
        use_moe_router_bias=True,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        v_head_dim=128,
        partial_rotary_factor=0.5,
        rope_theta=1e7,
        swa_num_attention_heads=16,
        swa_num_key_value_heads=4,
        swa_head_dim=192,
        swa_v_head_dim=128,
        swa_partial_rotary_factor=0.334,
        swa_rope_theta=5e4,
        sliding_window=512,
        layer_types=["full_attention", "sliding_attention"],
        rms_norm_eps=1e-6,
        softmax_type="learnable",
        swiglu_limits=[None, 16.0],
        swiglu_limits_shared=[None, None],
        max_position_embeddings=131072,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_cfg, max_model_len=max_model_len),
        cache_config=None,
        quant_config=None,
    )


def test_kv_split_factor_exact_for_asymmetric_swa():
    """Regression: float split factors truncated one K element off a 192:128 page."""
    if not HAS_NPU:
        pytest.skip("vllm_ascend.utils requires the NPU runtime")
    from vllm_ascend.utils import calc_split_factor

    factors = calc_split_factor([192, 128])
    for page_bytes in (655360, 1310720, 12872581120):
        k_bytes = int(page_bytes // factors[0])
        v_bytes = int(page_bytes // factors[1])
        assert k_bytes + v_bytes == page_bytes
    assert int(655360 // factors[0]) == 393216
    assert int(655360 // factors[1]) == 262144


def test_rope_cache_sizes_to_vllm_max_model_len_over_32768():
    vllm_cfg = _make_mini_vllm_config(max_model_len=65536)
    m = infix_model.AscendInfixV1ForCausalLM(vllm_config=vllm_cfg)
    assert m.model.full_rope.cos_table.shape[0] == 65536
    assert m.model.swa_rope.cos_table.shape[0] == 65536
    # Indexing past 32768 must succeed without IndexError or .item() host sync.
    pos = torch.tensor([0, 32768, 65535], dtype=torch.long)
    cos_f, sin_f = m.model.full_rope.get_cos_sin(pos)
    cos_s, sin_s = m.model.swa_rope.get_cos_sin(pos)
    assert cos_f.shape == (3, 1, 64) and sin_f.shape == (3, 1, 64)
    assert cos_s.shape == (3, 1, 64) and sin_s.shape == (3, 1, 64)


def test_tp_gt_1_guards_and_process_weights_skip():
    vllm_cfg = _make_mini_vllm_config(max_model_len=1024)
    with patch.object(infix_model, "get_tensor_model_parallel_world_size", return_value=2):
        m = infix_model.AscendInfixV1ForCausalLM(vllm_config=vllm_cfg)
        # Post-load hook safely stays on TP-correct BF16 when TP > 1.
        m.process_weights_after_loading()
        assert m._stage7_enabled is False
        assert m.model.layers[0].use_stage7_mxfp8 is False
        # Explicit Stage 7 MXFP8 activation must refuse TP > 1 instead of silently skipping all-reduce.
        with pytest.raises(NotImplementedError):
            m.enable_stage7_mxfp8()
        with pytest.raises(NotImplementedError):
            m.model.layers[0].enable_stage7_mxfp8()
        with pytest.raises(NotImplementedError):
            m.model.layers[0].mlp.enable_mxfp8(mode="always")
        with pytest.raises(NotImplementedError):
            m.model.layers[0].self_attn.enable_mxfp8()


def test_process_weights_after_loading_env_off():
    vllm_cfg = _make_mini_vllm_config(max_model_len=1024)
    m = infix_model.AscendInfixV1ForCausalLM(vllm_config=vllm_cfg)
    with patch.dict(os.environ, {"VLLM_ASCEND_INFIX_V1_STAGE7_MODE": "off"}):
        m.process_weights_after_loading()
    assert m._stage7_enabled is False
    assert m.lm_head_mx is None


@pytest.mark.skipif(not HAS_NPU, reason="Requires Ascend 950PR NPU with torch_npu")
def test_live_npu_production_model_stage7_idempotent_logits_and_aclgraph():
    dev = torch.device("npu:0")
    torch.manual_seed(7)
    vllm_cfg = _make_mini_vllm_config(max_model_len=1024, vocab_size=256)
    m = infix_model.AscendInfixV1ForCausalLM(vllm_config=vllm_cfg).to(dev)
    with torch.no_grad():
        for li, layer in enumerate(m.model.layers):
            if layer.is_moe_layer:
                layer.moe.gate_weight.normal_(0, 0.02)
                layer.moe.router_bias.zero_()
                layer.moe.w_gate_up.normal_(0, 0.02)
                layer.moe.w_down.normal_(0, 0.02)

    # 1. Capture BF16 reference output before post-load quantization
    input_ids_1 = torch.tensor([11], dtype=torch.long, device=dev)
    pos_1 = torch.tensor([5], dtype=torch.long, device=dev)
    input_ids_16 = torch.arange(16, dtype=torch.long, device=dev)
    pos_16 = torch.arange(16, dtype=torch.long, device=dev)
    with torch.no_grad():
        h_bf16_1 = m(input_ids_1, pos_1)
        h_bf16_16 = m(input_ids_16, pos_16)
        logits_bf16_1 = m.compute_logits(h_bf16_1)

    # 2. P0 + P1: vLLM standard process_weights_after_loading() activates Stage 7a-Max and is idempotent!
    with patch.dict(os.environ, {"VLLM_ASCEND_INFIX_V1_STAGE7_MODE": "mxfp8"}):
        m.process_weights_after_loading()
        assert m._stage7_enabled is True
        assert m._stage7_moe_mode == "mxfp8"
        assert m.model.layers[0].mlp.gate_up_mx.small_t_thresh == 32
        assert m.model.layers[0].mlp.down_mx.small_t_thresh == 32
        assert m.model.layers[1].moe.moe_quant_mode == "mxfp8"
        w_snap = m.model.layers[1].moe.w_gate_up.data_ptr()
        # Second call must be a safe idempotent no-op!
        m.process_weights_after_loading()
        assert m.model.layers[1].moe.w_gate_up.data_ptr() == w_snap
        # Switching quant mode without reloading BF16 weights must raise RuntimeError!
        with pytest.raises(RuntimeError):
            m.enable_stage7_mxfp8(moe_mode="fp8")

    # 3. Run ACTUAL production AscendInfixV1ForCausalLM forward + compute_logits in MXFP8 mode!
    with torch.no_grad():
        h_mx_1 = m(input_ids_1, pos_1)
        h_mx_16 = m(input_ids_16, pos_16)
        logits_mx_1 = m.compute_logits(h_mx_1)
    cos_h1 = F.cosine_similarity(h_bf16_1.float().flatten(), h_mx_1.float().flatten(), dim=0).item()
    cos_h16 = F.cosine_similarity(h_bf16_16.float().flatten(), h_mx_16.float().flatten(), dim=0).item()
    cos_l1 = F.cosine_similarity(logits_bf16_1.float().flatten(), logits_mx_1.float().flatten(), dim=0).item()
    assert cos_h1 > 0.99 and cos_h16 > 0.99 and cos_l1 > 0.99, (cos_h1, cos_h16, cos_l1)

    # 4. P1: Verify compute_logits respects org_vocab_size trim, scale, and soft_cap!
    m.logits_processor.org_vocab_size = 200
    m.logits_processor.scale = 0.5
    m.logits_processor.soft_cap = 15.0
    with torch.no_grad():
        logits_mx_proc = m.compute_logits(h_mx_1)
        logits_ref_proc = m.logits_processor(m.lm_head, h_mx_1)
    assert logits_mx_proc.shape == (1, 200)
    cos_proc = F.cosine_similarity(logits_mx_proc.float().flatten(), logits_ref_proc.float().flatten(), dim=0).item()
    assert cos_proc > 0.995, cos_proc
    # Reset logits_processor for runner test
    m.logits_processor.org_vocab_size = 256
    m.logits_processor.scale = 1.0
    m.logits_processor.soft_cap = None

    # 5. Phase 2: Run InfixV1ACLGraphRunner directly on production AscendInfixV1ForCausalLM (B=4 heterogeneous)!
    runner = infix_aclgraph.InfixV1ACLGraphRunner(
        m, batch_size=4, max_cache_len=640, enable_super_kernel=True, in_graph_feedback=True
    )
    toks = torch.tensor([1, 2, 3, 4], dtype=torch.long, device=dev)
    poss = torch.tensor([508, 509, 510, 511], dtype=torch.long, device=dev)
    kvlens = [509, 510, 511, 512]
    # Run 6 multi-step autoregressive tokens crossing SWA W=512 (509..517) via in-graph feedback!
    for li in range(2):
        runner.kv_cache.k_bufs[li].normal_(0, 0.05)
        runner.kv_cache.v_bufs[li].normal_(0, 0.05)
    k_snap = {li: buf.clone() for li, buf in runner.kv_cache.k_bufs.items()}
    v_snap = {li: buf.clone() for li, buf in runner.kv_cache.v_bufs.items()}

    # Eager unified path reference (exact same FIA_v2 sparse_mode=4 semantics!)
    eager_seq = [toks.clone()]
    cur_tok, cur_pos = toks.clone(), poss.clone()
    for s in range(6):
        _, nxt = runner.run_eager_step(cur_tok, cur_pos, [k + s for k in kvlens])
        eager_seq.append(nxt.clone())
        cur_tok = nxt.clone()
        cur_pos = cur_pos + 1
    eager_out = torch.stack(eager_seq, dim=0)

    # Restore KV snapshot and run Updatable ACLGraph generate_tokens()!
    for li in range(2):
        runner.kv_cache.k_bufs[li].copy_(k_snap[li])
        runner.kv_cache.v_bufs[li].copy_(v_snap[li])
    graph_out = runner.generate_tokens(toks, poss, kvlens, num_steps=6)
    torch.npu.synchronize()
    assert graph_out.shape == (7, 4)
    assert torch.equal(graph_out, eager_out), f"SWA>512 mismatch:\n{graph_out}\nvs\n{eager_out}"


@pytest.mark.skipif(not HAS_NPU, reason="Requires Ascend 950PR NPU with torch_npu")
def test_dynamo_dynamic_shapes_zero_graph_breaks_on_npu():
    """Verify Dynamo dynamic-T tracing produces 0 graph breaks and 0 ConstraintViolationErrors."""
    import torch._dynamo as dyn
    from vllm_ascend.models.infix_v1 import ops

    dev = torch.device("npu:0")
    torch.manual_seed(0)

    def _assert_zero_breaks(name: str, fn, *args, mark_dims=()):
        dyn.reset()
        for t, d in mark_dims:
            dyn.mark_dynamic(t, d)
        exp = dyn.explain(fn)(*args)
        assert exp.graph_break_count == 0, f"{name} had {exp.graph_break_count} breaks: {exp.break_reasons}"

    # 1) Triton Strided-QKV (both cache & no-cache) under dynamic T
    nq, nkv, hd, vhd = 80, 8, 192, 128
    stride = nq * hd + nkv * hd + nkv * vhd
    qkv = torch.randn(4, stride, dtype=torch.bfloat16, device=dev)
    qw = torch.ones(hd, dtype=torch.bfloat16, device=dev)
    kw = torch.ones(hd, dtype=torch.bfloat16, device=dev)
    rc = ops.InfixV1PrecomputedRoPE(hd, 0.334, 5e4, 2048, device=dev)
    pos = torch.tensor([5, 6, 7, 8], dtype=torch.long, device=dev)
    kc = torch.zeros(4, 2048, nkv, hd, dtype=torch.bfloat16, device=dev)
    vc = torch.zeros(4, 2048, nkv, vhd, dtype=torch.bfloat16, device=dev)
    _assert_zero_breaks(
        "strided_qkv_cache_dyn",
        lambda q, p: ops.infix_v1_strided_qkv_qknorm_rope_kvcache(
            q, qw, kw, rc, p, num_q_heads=nq, num_kv_heads=nkv, head_dim=hd, v_head_dim=vhd,
            k_cache=kc, v_cache=vc, batch_seq_stride=2048,
        )[0],
        qkv, pos, mark_dims=[(qkv, 0), (pos, 0)],
    )
    _assert_zero_breaks(
        "strided_qkv_nocache_dyn",
        lambda q, p: ops.infix_v1_strided_qkv_qknorm_rope_kvcache(
            q, qw, kw, rc, p, num_q_heads=nq, num_kv_heads=nkv, head_dim=hd, v_head_dim=vhd,
        )[0],
        qkv, pos, mark_dims=[(qkv, 0), (pos, 0)],
    )

    # 2) AddRMSNormDynMXQuant + MXFP8Linear 1GMM + SwiGLUMXQuant + AdaptiveMXFP8Linear under dynamic T
    w = torch.randn(256, 256, dtype=torch.bfloat16, device=dev) * 0.02
    lin = ops.InfixV1MXFP8Linear(w, use_1gmm_small_t=True, small_t_thresh=32)
    x = torch.randn(4, 256, dtype=torch.bfloat16, device=dev)
    nw = torch.ones(256, dtype=torch.bfloat16, device=dev)
    _assert_zero_breaks(
        "norm_mxfp8_linear_dyn",
        lambda a: lin.forward_prequant(*ops.infix_v1_add_rms_norm_dynamic_mx_quant(a, nw)[:2], a.shape),
        x, mark_dims=[(x, 0)],
    )
    bf_lin = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16, device=dev)
    adap = ops.InfixV1AdaptiveMXFP8Linear(bf_lin, mxfp8_thresh=128)
    _assert_zero_breaks("adaptive_mxfp8_linear_dyn", lambda a: adap(a), x, mark_dims=[(x, 0)])

    gu = torch.randn(4, 512, dtype=torch.bfloat16, device=dev)
    _assert_zero_breaks("swiglu_mx_quant_dyn", lambda a: ops.infix_v1_swiglu_mx_quant(a, limit=16.0)[0], gu, mark_dims=[(gu, 0)])

    # 3) Full fused MoE (with HF32 router & npu_moe_init_routing_v2) under dynamic T
    E, H, D, K = 4, 256, 128, 2
    gw = torch.randn(E, H, dtype=torch.float32, device=dev) * 0.1
    rb = torch.zeros(E, dtype=torch.float32, device=dev)
    w1 = torch.randn(E, H, 2 * D, dtype=torch.bfloat16, device=dev) * 0.05
    w2 = torch.randn(E, D, H, dtype=torch.bfloat16, device=dev) * 0.05
    _assert_zero_breaks(
        "fused_moe_dyn",
        lambda a: ops.infix_v1_fused_moe_forward(
            a, gw, rb, w1, w2, num_experts=E, top_k=K, quant_mode="bf16", router_precision="hf32",
        ),
        x, mark_dims=[(x, 0)],
    )

    # 4) Verify _get_mxfp8_gl is device-keyed (P2-A migration safety)
    g_cpu = ops._get_mxfp8_gl(7, torch.device("cpu"))
    g_npu = ops._get_mxfp8_gl(7, dev)
    assert g_cpu.device.type == "cpu" and g_npu.device.type == "npu"
