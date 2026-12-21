# InfiX-V1-base Adaptation for Ascend 950PR (`vllm-ascend`)

This module adapts [`InfiX-ai/InfiX-V1-base`](https://huggingface.co/InfiX-ai/InfiX-V1-base) (209B total / 14B active hybrid-attention MoE) to Huawei **Ascend 950PR** under **CANN 9.3.0-beta.2+**, covering **Phase 1: Roofline-Saturated Operator Fusion (BF16 / MXFP8)** and **Phase 2: Updatable ACLGraph (`torch.npu.NPUGraph`) & `@support_torch_compile` Graph-Mode Adaptation**.

## 1. Adjacent-Operator Fusion Audit (Verified on `Ascend950PR_9579`, CANN `9.3.0-beta.2`)

Every adjacent operator pair in `InfiX-V1-base` was empirically benchmarked on 950PR before inclusion:

| Adjacent Pair | Decision | Empirical 950PR Result | Notes |
| :--- | :---: | :--- | :--- |
| `Residual Add + RMSNorm` (intra- & cross-layer) | **Adopted** | `0.010 ms`, `cos=0.999996` | `npu_add_rms_norm` threaded across layers + final `model.norm` |
| FullAttn `q_proj + k_proj + v_proj` | **Adopted** | **1.33x–1.58x** (`0.036→0.024 ms`) | Single `QKVParallelLinear` (`N=9216`) |
| SWA `q_proj + k_proj + v_proj` | **BF16: `Q + KV` / MXFP8: 3-in-1 `1GMM`** | BF16 3-in-1 regressed **0.74x** (`0.096 ms`); **MXFP8 3-in-1 `1GMM` hits 2.75x–2.82x** (`70.6→25.7 us` at `T=1/11`, `283→131 us` at `T=640`) | MXFP8 + single-group GMM completely breaks the BF16 `N=17920` Cube tiling wall |
| `Add + RMSNorm + Dynamic MXFP8 Quant` | **Adopted** | **2.14x–2.20x** (`24.3→11.1 us`, bit-exact `1.000000`) | Faster than BF16 `npu_add_rms_norm` alone (`12.6 us`); eliminates downstream act-quant |
| `Strided-QKV + QKNorm + fp32 Partial RoPE + Static KV-Cache` | **Adopted** | Single Persistent Triton kernel eliminates 3x `.contiguous()` + 100% of `torch.cat` KV reallocs (`-0.76 ms` at `S=640`) | Inspired by `deepseek-ai/DeepInfer` `fused_transform.py` & `step5/fused_qknorm_rope.py` |
| `SwiGLU (+ limit=16.0) + MXFP8 Quant` | **Adopted** | `14.0–15.0 us` (`npu_swiglu_mx_quant(dst_type=292)`) | Natively supports both standard (`swiglu_mode=0`) and L39..41 clamp (`swiglu_mode=2, clamp_limit=16.0`) |
| `Dense MLP (4096->15488->4096)` + `lm_head (4096->129280)` MXFP8 | **Adopted** | Dense `gate_up` **2.66x**, `down` **2.86x** (`1GMM`); `lm_head` **1.99x** (`669→336 us`) | Adaptive `1GMM` (`T<=32`) + `npu_quant_matmul` (`T>32`) |
| `W4A8-MXFP4 NZ` MoE (`float4_e2m1fn_x2` + MXFP8 act) | **Adopted** | Real L1 MoE **2.78x–3.23x** (`0.329→0.118 ms` at `T=1`, `1.424→0.441 ms` at `T=11`), **-73.4% MoE HBM** (`9.97→2.65 GB`) | Full 42-layer 209B InfiX-V1 (~114 GiB) fits on a **single 128 GiB Ascend 950PR card** |
| `BNSD` 4x transposes + Attention | **Adopted (`BSND`)** | **1.22x–3.34x** (`0.083→0.025 ms`, `max_diff=0.0`) | Native `BSND` `npu_fused_infer_attention_score_v2` |
| Attention + `learnable_sink` + `192/128` SWA (`W=512`) | **Adopted** | Prefill `0.027–0.055 ms`, Decode `0.025 ms`, `cos=0.99999` | Requires `learnable_sink` in `bf16` and `sparse_mode=4, pre_tokens=511` |
| Dense & Shared `gate_proj + up_proj + SwiGLU` | **Adopted** | `0.010–0.017 ms`, `cos=1.0000` | `npu_swiglu` & `npu_clipped_swiglu(alpha=1.0, limit=16.0, bias=0.0, interleaved=False)` |
| Router Gate (`fp32`) + Shared `gate_up` (`bf16`) | **Rejected** | `bf16` gate flips **1.4%–2.3%** of top-13 expert rows on real weights | Kept `fp32` router gate for 100% routing fidelity |
| MoE `Gating + Permute + GMM1 + SwiGLU + GMM2 + Finalize(skip1)` | **Adopted** | Single layer `42.5→2.7 ms` (**15.7x**) & `36.4→1.8 ms` (**20.5x**) | `npu_moe_gating_top_k(norm_type=1)` + `init_routing_v2` + `grouped_matmul` + `finalize_routing` |
| Fold Shared Expert into 289th GMM Expert | **Rejected** | `0.95x–1.00x` (no speedup) | Kept separate `share_expert` fused via `finalize_routing(skip1)` |
| `FRACTAL_NZ` on `bf16` GMM weights | **Rejected** | `0.99x–1.03x` (already HBM-bound at ~1.5–1.8 TB/s) | Breaking the `bf16` HBM wall requires W8A8/FP8/MXFP8 quantization |

## 2. End-to-End Real-Weight Verification on Ascend 950PR (`CANN 9.3.0-beta.2`)

### 2.1 Full 5-Layer Hybrid Repeating Unit (`[0, 1, 2, 3, 4]`: `Dense FFN + 3×SWA + 1×FullAttn`, 17 shards / 83 tensors)

| Stage | Prefill `S=11` | Prefill `S=640 (>512)` | Decode `32 tok` (KV Cache) | HBM | `cos(fp64)` (`S=11` / `S=640`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 0** (PyTorch Eager BF16) | `214.92 ms` (`1.0x`) | `366.19 ms` (`1.0x`) | `9.2 tok/s` (`1.0x`) | `40.68 GiB` | Reference |
| **Stage 5** (CANN Adj-Op Fusion, BF16) | `10.43 ms` (`20.6x`) | `27.07 ms` (`13.5x`) | `238.3 tok/s` (`25.9x`) | `40.68 GiB` | `0.999936` / `0.999934` (`top1=True`) |
| **Stage 6b** (FP8 E4M3 MoE + Triton QKNorm+RoPE) | `6.39 ms` (`33.6x`) | `18.03 ms` (`20.3x`) | `229.8 tok/s` (`25.0x`) | `22.16 GiB` (-45.5%) | `0.999859` / `0.999924` (`top1=True`) |
| **Stage 7a+** (Full MXFP8 + Strided-QKV Triton KVCache) | `5.88 ms` (`36.5x`) | `15.15 ms` (`24.2x`) | `372.9 tok/s` (`40.5x`) | `21.83 GiB` (-46.3%) | `0.999039` / `0.999392` (`top1=True`) |
| **Stage 7a-Max** (Roofline-Saturated MXFP8 + P0 Audit Fixes: 0-sync RoPE, 56c Triton, HF32/FP32 Router, PreRouteMX, Adaptive `T≥128` MXFP8 `o_proj`+Shared) | **`5.83 ms` (`36.9x`)** | **`14.43 ms` (`25.4x`)** | **`444.4 tok/s` (1-step `2.25 ms`) / `372.7` (`gen`)** | `22.08 GiB` (-45.7%) | `0.998978` / `0.999342` (`top1=True`, Greedy `24/27`) |
| **Stage 7b+** (W4A8-MXFP4 MoE + Full MXFP8 + Strided-QKV KVCache) | **`3.96 ms` (`54.3x`)** | **`11.53 ms` (`31.8x`)** | **`433.3 tok/s` (`47.1x`)** | **`12.54 GiB` (-69.2%)** | **`0.998250` / `0.999115` (`top1=True`)** |

### 2.1.1 Ascend `950PR_9579` Per-Operator Hardware Roofline Saturation Audit (BF16 / MXFP8)
Empirical chip ceiling (`Ascend950PR_9579`): **28 Cube / 56 Vector / 128 MB L2**, **1,451 GB/s HBM**, **373.3 TFLOPS (BF16)**, **745.0 TFLOPS (MXFP8)**, **4.57 µs** minimum kernel floor.
- **Saturated at 91%–100% Roofline**: `Full/SWA QKV MXFP8` (`680–721 / 745 TFLOPS`), `Dense FFN MXFP8` (`728 TFLOPS`), `MoE GMM1/GMSQv2/GMM2 MXFP8 NZ` (`1,460–1,619 GB/s` = **100% HBM** across `T=1/11/640`), `LM Head MXFP8` (`1,593 GB/s` / `574 TFLOPS`), `Add+RMSNorm(+DynMXQuant)`, `npu_swiglu_mx_quant`, `finalize_routing`.
- **3 Low-Utilization Gaps Closed in Stage 7a-Max**:
  1. `Strided-QKV Triton`: 48c 3-branch (`68.3 / 104.0 µs`, 7.9% / 31.9% Eff) → 56c unmasked Token-Parallel + Small-T (**`15.7 / 37.7 µs`**, **4.35× / 2.76×**, **`1,216 GB/s` = 83.8% Peak HBM**).
  2. `Router fp32 GEMM`: `83.2 µs` (14.2% Eff) → scoped `HF32` **`24.0 µs`** (**3.47×**, `99.84%–100%` real top-13 parity).
  3. `MoE InitRouting + DynMXQuant`: adaptive pre-routing MXFP8 (`T>=128`, 56c scale scatter) **`107.4 → 66.6 µs`** (**1.61×**, bit-exact `1.000000`).
- **Phase 1 vs Phase 2 Quantitative Boundary (`Decode T=1`, 5 layers)**: Sum of on-device kernels = **`1.90 ms`** (80.6% already at 95%–100% Roofline); Eager stream = **`2.25 ms`** (**`0.35 ms` = 15.6% pure eager launch bubbles**); `model.generate()` = **`2.69 ms/tok`** (**`+0.43 ms` Python loop**). Prefill `T=640`: on-device sum = `14.45 ms` vs Eager `14.85 ms` (**97.3%** efficiency). Phase 1 operator layer is saturated; remaining gains require Phase 2 ACLGraph / serving runtime.

### 2.2 3-Layer Archetype Verification (`[0, 1, 4]`, 11.51B params)

Layers `[0, 1, 4]` cover all 3 layer archetypes (Dense+FullAttn, MoE+SWA `192/128`, MoE+FullAttn `128/128`) using official pretrained weights from `InfiX-ai/InfiX-V1-base`:

| Stage | Prefill `S=11` | Prefill `S=640 (>512)` | Decode `32 tok` (KV Cache) | HBM | `cos(fp64)` vs Stage 0 (`S=11` / `S=640`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 0** (PyTorch Eager) | `78.11 ms` (`1.0x`) | `112.24 ms` (`1.0x`) | `22.2 tok/s` (`1.0x`) | `21.61 GiB` | Reference |
| **Stage 4** (CANN Fused Ops, BNSD) | `7.00 ms` (`11.3x`) | `15.93 ms` (`8.4x`) | `172.7 tok/s` (`8.3x`) | `21.63 GiB` | `0.999988` / `0.999976` (`top1=True`) |
| **Stage 5** (Adjacent-Op Fusion, BF16) | `5.09 ms` (`15.3x`) | `14.01 ms` (`8.0x`) | `359.5 tok/s` (`16.2x`) | `21.62 GiB` | `0.999987` / `0.999977` (`top1=True`) |
| **Stage 6a** (+Persistent Triton QKNorm+RoPE, BF16) | `4.97 ms` (`15.7x`) | `13.85 ms` (`8.1x`) | `368.6 tok/s` (`16.6x`) | `21.62 GiB` | `0.999986` / `0.999975` (`top1=True`) |
| **Stage 6b** (+FP8 E4M3 MoE + Triton SwiGLU+FP8Q) | **`3.36 ms` (`23.2x`)** | **`9.83 ms` (`11.4x`)** | **`424.4 tok/s` (`19.1x`)** | **`12.35 GiB` (-43%)** | **`0.999917` / `0.999968` (`top1=True`)** |

### Custom Triton-Ascend 3.6 Kernel Benchmarks on Ascend 950PR
- **Persistent-Core 2D `QKNorm + fp32 Partial RoPE`** (`_infix_v1_qknorm_rope_persistent_kernel`): wins **10/10** sequence lengths (`S=1..2048`) by **1.44x–7.46x** over CANN Stage 5 (`0.108→0.018 ms` FullAttn, `0.121→0.018 ms` SWA, `cos=1.000000`, bit-exact `max=0.0` at `S=1`).
- **Fused `SwiGLU (+ limit=16.0) + FP8 E4M3 Quant`** (`_infix_v1_swiglu_fp8_quant_kernel`): **1.52x** faster at `S=11` (`0.021→0.014 ms`, `deq_cos=0.999923`), with adaptive dispatch to CANN `npu_swiglu + npu_dynamic_quant` for `T > 512, limit == 0`.
- **FP8 E4M3 MoE** empirically beat `npu_grouped_matmul_swiglu_quant_v2` by 6%–12% on CANN 9.3.0-beta.2 (`0.189/0.950/2.791 ms` vs `0.201/1.008/3.135 ms`, **1.70x–1.86x** over BF16) while natively supporting `swiglu_limits=16.0`.

## 3. Phase 2: Updatable ACLGraph (`torch.npu.NPUGraph`) Adaptation (Verified on `Ascend950PR_9579`)

### 3.1 Architecture & Implementation
- **`vllm-ascend` Native Graph Mode & Auto Post-Load Hook (`model.py` + `ops.py`)**:
  - `AscendInfixV1ForCausalLM.process_weights_after_loading()` activates Stage 7a-Max after checkpoint loading when `tensor_parallel_size == 1` and `quant_config is None` (controlled via `VLLM_ASCEND_INFIX_V1_STAGE7_MODE=mxfp8|fp8|w4a8_mxfp4|off`; idempotent; guarded against `TP > 1`). **Single-card HBM note**: full 42-layer 209B in `mxfp8` requires ~219 GiB total weights (exceeds 1×128 GiB card — use multi-card `TP > 1` or explicitly set `VLLM_ASCEND_INFIX_V1_STAGE7_MODE=w4a8_mxfp4` [~114 GiB] for single-card full-model runs).
  - `InfixV1Model` is decorated with `@support_torch_compile`, sizes RoPE tables from `vllm_config.model_config.max_model_len` (verified `65536` with 0 `.item()`/`.cpu()`/`.tolist()` syncs), and aligns `compute_logits()` with `LogitsProcessor` (`org_vocab_size` trim, `scale`, `soft_cap`).
  - **Dynamo Dynamic-Shape Safety (`ops.py`)**: `Strided-QKV Triton`, `AddRMSNormDynMXQuant`, `InfixV1MXFP8Linear` (`1GMM`/`QMM`, device-keyed `_MXFP8_GL_CACHE`), `InfixV1AdaptiveMXFP8Linear`, `InfixV1AdaptiveMXFP8MLP`, `SwiGLUMXQuant`, and `infix_v1_fused_moe_forward` (including scoped HF32 router & `npu_moe_init_routing_v2`) are all wrapped via `torch.library.custom_op` + `@register_fake`. Verified `graph_break_count == 0` and `0` `ConstraintViolationError` under `torch._dynamo.mark_dynamic(..., 0)` on Ascend 950PR (note: real `vllm serve` E2E verification still requires a `vllm`-installed 950PR image).
  - **Path Boundary / KV Cache Note**: `AscendInfixV1ForCausalLM.forward()` uses `vllm.Attention` with the true `head_size_v=128` (no `PadV3`/`Slice`/`ViewCopy` at the SWA boundary). The KV cache is also allocated at 128-wide V: `vllm_ascend.utils.calc_split_factor` now returns exact `Fraction`s (the old float factor `320/192` truncated one K element off each page and tripped the reshape divisibility assert), and InfiX's `get_kv_cache_spec` hook doubles only the SWA block size (128->256) so the SWA page (1,310,720 B) is 5x the FullAttn page (262,144 B); vLLM then raises the FullAttn block size to 640 with zero page padding. Result: group block sizes `[640, 256, 256]`, scheduler LCM 1280, and **917,597 KV-cache tokens in 24.07 GiB** (vs 841,164 with the old 192-wide V padding, **+9.1%**). Benchmarks below additionally invoke the standalone BSND runtime `vllm_ascend.models.infix_v1.aclgraph.InfixV1ACLGraphRunner`.
- **Unified Standalone / BSND Updatable ACLGraph Runtime (`aclgraph.py`)**:
  - Captures the entire Stage 7a-Max hybrid decode step (`Dense FFN + 3×SWA + 1×FullAttn + MXFP8 MoE + LM Head + in-graph argmax/feedback & pos+1`) in ONE `torch.npu.NPUGraph`.
  - Updates per-sequence `actual_seq_kvlen` dynamically without recapture via CANN 9.3 `ExternalEvent` + `graph_task_group_begin/end` + `graph_task_update_begin/end` on an async `update_stream` (`replay() -> update()` with 1 inter-step `current_stream().synchronize()` per token in the standalone runner; the real vLLM `acl_graph.py` path now waits only on the previous replay event and streams task updates; zero intra-step host sync across layers).
  - **Unified SWA `W=512` Semantics**: `InfixV1ACLGraphRunner.run_eager_step()` and captured `NPUGraph` both execute `FIA_v2 (sparse_mode=4, pre_tokens=511, next_tokens=0)` on the static BSND buffer, yielding **100% bit-exact (`537/537`)** 32-token autoregressive parity across `S=505→537`. *(Transparency note: comparing `FIA_v2 sparse_mode=4` against legacy sliced eager `k[:, -512:] + sparse_mode=0` has `~1.2e-4` BF16 reduction-order ULP diff; single-step logits match at `cos >= 0.9993`, `13/14` top-1, while 5-layer greedy flips a near-tie at `kvlen=509` and cascades to `510/537`.)*
  - **Shared FIA Workspace**: ONE `32.0 MB` workspace tensor shared across all hybrid layers (`-80%` on 5L; `-97.6%` / `~1.31 GB` saved on 42L).

### 3.2 5-Layer Real-Weight `[0, 1, 2, 3, 4]` Benchmarks (Directly via Production `InfixV1ACLGraphRunner` + `ops.py`)

Reproducible script on 950PR: `/workspace/infix-v1-dev/bench_phase2_unified_5layer.py` (multi-run medians, timing includes inter-step stream sync + `update_fia_v2_tasks` + output token copy):

| Mode (`B=1`, 32-tok decode) | Wall Median (`ms/tok`) | NPU Event (`ms/tok`) | Throughput (`tok/s`) | Speedup vs HF / Stage 0 | 32-tok Autoregressive Parity |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Stage 0 HF Eager BF16 | `108.75 ms` | — | `9.2 tok/s` | `1.0×` | Ref |
| Stage 7a-Max Unified Eager (`run_eager_step`) | `2.864–2.878 ms` | `2.860–2.873 ms` | `347.4–349.1 tok/s` | `37.8×` | Ref (same `FIA_v2 sparse_mode=4`) |
| Stage 7a-Max HF `model.generate()` | `2.584–2.592 ms` | — | `385.9–387.1 tok/s` | `1.00×` / `42.0×` | `match_hf=True` |
| **Phase 2 Prod `InfixV1ACLGraphRunner` (`S=11`)** | **`2.154–2.187 ms`** | **`2.153–2.185 ms`** | **`457.3–464.3 tok/s`** | **`1.20×` / `50.5×`** | **`43/43` (100% bit-exact)** |
| **Phase 2 Prod `InfixV1ACLGraphRunner` (`S=505→537`, SWA `>512`)** | **`2.200 ms`** | **`2.198 ms`** | **`454.5 tok/s`** | **`1.18×` / `49.4×`** | **`537/537` (100% bit-exact vs Unified Eager)** |

> **SuperKernel & Static Floor Note**: Calling `graph.super_kernel_optimize()` on the Updatable ACLGraph measured `2.159–2.163 ms` (`462–463 tok/s`, no measurable gain over standard Updatable ACLGraph on 5 layers). The `2.070 ms` (`483.1 tok/s`) figure measured earlier is a **fixed-`kvlen` pure static graph back-to-back replay diagnostic** (excluding inter-step `sync` and `ExternalEvent` updates) isolating the on-device execution floor (`~0.08 ms` below the Updatable ACLGraph).

#### Multi-Batch Scaling via Production `InfixV1ACLGraphRunner` (Shared `32.0 MB` WS, `ops.py` `batch_seq_stride`)

| Batch `B` | Shared FIA WS | Median (`ms/step`) | NPU Event (`ms`) | Total Throughput (`tok/s`) | HBM (`GiB`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `32.0 MB` | `2.154 ms` | `2.153 ms` | **`464.3 tok/s`** | `21.94 GiB` |
| `2` | `32.0 MB` | `2.651 ms` | `2.649 ms` | **`754.3 tok/s`** | `21.96 GiB` |
| `4` | `32.0 MB` | `3.383 ms` | `3.381 ms` | **`1,182.4 tok/s`** | `22.00 GiB` |
| `8` | `32.0 MB` | `4.243 ms` | `4.240 ms` | **`1,885.4 tok/s`** | `22.07 GiB` |
| `16` | `32.0 MB` | `5.185 ms` | `5.184 ms` | **`3,085.8 tok/s`** | `22.23 GiB` |

### 3.3 Real `vllm` (`v0.30.0`) + `vllm-ascend` End-to-End Verification & NPU Bubble Profile

Verified end-to-end on Ascend 950PR (`/workspace/venv-vllm`, `vllm==0.30.0`, `vllm-ascend` A5, 5-layer real-weight HF checkpoint `/workspace/infix-v1-5layer-ckpt`):
- **Auto-Activation**: `process_weights_after_loading()` auto-enables Stage 7a-Max MXFP8 (`Loading model weights took 23.7741 GB` vs `40.51 GiB` BF16).
- **Dynamo / `AscendCompiler`**: entire `InfixV1Model` backbone compiles into **1 single subgraph (`subgraph_0`) with 0 graph breaks** (`enable_npugraph_ex=True`), capturing all `FULL_DECODE_ONLY` ACLGraphs `[1, 2, 4, 8]` in `1 s` (`0.17 GiB`).
- **Attention Backend Fixes (`attention_v1.py`)**:
  - Native asymmetric `head_size_v=128` (`Attention(head_size_v=128, v_head_size=128)`): `_asymmetric_reshape_and_cache_triton`, contiguous `D_v=128` view for `FIA_v2`, `pre_tokens=sliding_window-1`, `self.sinks is None` guard before `forward_paged_attention`. Eager/ACLGraph output paths now reuse the already-128-wide `output` buffer instead of allocating and copying a padded `fia_out` every SWA layer.
  - Fixed an upstream Eager `sinks is not None` bug where `key.contiguous()`/`value.contiguous()` copied the entire `49104×256×512` paged KV cache every FullAttn layer (`37.06 ms/tok → 3.81–3.88 ms/tok`, `9.7×` Eager fix). The non-copy fast path (`key if block_table is not None`) must be preserved in any deployment patch.
  - **True 128-wide SWA V cache (no 192 padding)**: exact K/V split via `calc_split_factor` + SWA block size 128->256 alignment (vLLM lifts FullAttn block 128->640 through integer page unification). Cache V shape is `(blocks, 256 or 640, nkv, 128)` for SWA/Full instead of `(..., 8, 192)`; per-token KV footprint drops from 22,528 to 19,456 bytes. Verified Eager/ACLGraph **32/32 parity on S=11 and on a 921-token prompt crossing SWA W=512**, plus 64-token parity 64/64.
- **Decode Bubble Removal (`acl_graph.py` + `updatable_graph.py` + `model.py`)**:
  - **Streaming task update**: `UpdatableGraph.update_from_source()` resolves and applies the Layer-0 `FIA_v2` task update immediately, then resolves the remaining layers while the graph is already executing (previously `resolve_tasks()` materialized all layers before the first `graph_task_update_begin`, leaving Layer 0 waiting on the host).
  - **Event-scoped replay sync**: wait only on the previous ACLGraph replay event instead of `torch.npu.current_stream().synchronize()`, so next-step H2D / slot-mapping / input-prep kernels are not drained before replay (inter-step host gap `106.0 µs → 45.5 µs` in the profile window).
  - **SWA boundary copies removed** via `head_size_v=128` above (`~14 µs/SWA layer`).
  - **Always-on MXFP8 `o_proj` for wide matrices (`K >= 8192`)**: with L2-cold MoE streaming in real vLLM decode, `MatMulV3` drops `438.7 → 166.7 µs` while `QuantBatchMatmulV3` rises `354.1 → 496.3 µs` for a net **−128 µs/step** (5L). This trades ~0.07 ms in L2-warm Eager for ~0.13 ms in graph decode.

| Mode (Real `vllm.LLM`, 5L `[0..4]`) | Unprofiled Pure Decode (`(T64-T16)/48`) | Profiled Period (`with_stack=False`) | NPU Busy / Util | L0 `FIA_v2` `MEM_WAIT` Bubble | Rest-of-5L (~95 ops) Bubble | Inter-Step Host/vLLM Gap | 64-tok Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Real vLLM Eager (`B=1`) | `3.511 ms` (`284.8 tok/s`) | `5.432 ms` | `2.026 ms` (**37.3%**) | `124.5 ?s` | `2,099.0 ?s` | `1,147.8 ?s` | Ref |
| **Real vLLM ACLGraph `FULL_DECODE_ONLY` (`B=1`)** | **`2.033 ms` (`491.9 tok/s`, `1.73?` Eager)** | **`2.226 ms`** | **`2.0308 ms` (91.2%)** | **`122.0 ?s`** | **`13.0 ?s`** | **`72.8 ?s`** | **`64/64` (100%)** |
| **Real vLLM ACLGraph `FULL_DECODE_ONLY` (`B=8`)** | `2.421 ms/step` (`3,304 tok/s`)* | `3.830 ms` (`2,089 tok/s`) | **`3.771 ms` (98.5%)** | **`2.0 ?s`** | **`13.8 ?s`** | **`33.2 ?s`** | ? |

*\*On the 5-layer slice, steps 16?64 converge to a repetitive token loop where all 8 sequences route to the same 13 experts, so the unprofiled B=8 step depends on the collapsed routing (`1.94?2.46 ms/step`), whereas the profiled window (steps 2?23 across 8 distinct prompts) reflects diverse MoE routing (`3.830 ms/step`, `3.771 ms` NPU busy).*

**Bubble note**: In the final post-true-V profile (v6), unprofiled ACLGraph TPOT (`2.033 ms`) is within `~2.5 ?s` (`0.1%`) of the profiled NPU busy time (`2.0308 ms`). The `122 ?s` Layer-0 `FIA_v2` `MEM_WAIT` and `72.8 ?s` inter-step gaps appear only while torch.profiler is active (it slows the host-side async task-update/engine steps); vLLM's async scheduling hides them in the unprofiled steady state. Profiler-exposed host gaps vary run-to-run (earlier true-V runs measured `141.5 ?s` / `177.2 ?s`); the unprofiled TPOT stays `2.03 ms`. At 42 layers (~15?20 ms/step) even the profiled values are `<1%` of the period.

> **Post true-V-cache note**: the table above is from the final profile (v6) with the 128-wide SWA V cache / aligned-block change (`3ef701f`); the KV-cache layout change did not alter the bubble picture.

**Graph-mode bubble ratio (v6)**: in the profiler window the total free fraction is `8.8%` (B=1) / `1.5%` (B=8). With profiler off, B=1 TPOT is only `2.2 us` above device busy, i.e. `~0.1%` real bubble. Inside the 5-layer graph, `135 us` (`7.6%` of the backbone span) is reported as bubble, but `122 us` is the L0 `FIA_v2` `MEM_WAIT` host artifact; the remaining ~95 kernels add only `13 us`. For B=1 the profile-window components are `5.5%` L0 + `0.6%` rest-of-backbone + `3.3%` inter-step host gap (per-component medians do not add exactly to the `8.8%` total). B=8 unprofiled TPOT is confounded by 5L token-collapse routing, so its graph bubble is quoted from the profiler window.

**Eager note**: The Eager row's `37.3%` utilization / `62.7%` bubble are profiler-period numbers. Unprofiled Eager TPOT is `3.511 ms` vs `2.026 ms` device busy, i.e. a real bubble of `~42.3%`; decode is CPU-dispatch-bound (~19 short kernels per layer). Production decode should run `FULL_DECODE_ONLY` ACLGraph; Eager is only needed for prefill, debugging, and graph fallback. Prefill Eager is already `97.3%` efficient at `T=640`. See `infix_v1_phase2_bubble_review.md` section 7.

**W4A8 serving-path known issue (2026-12-16)**: with `VLLM_ASCEND_INFIX_V1_STAGE7_MODE=w4a8_mxfp4`, real vLLM graph-mode initialization currently fails in `profile_run` with `KeyError: '_w_gate_up_view'` (the transposed FP4 views are exposed as plain module attributes to Dynamo). The standalone Stage 7b+ harness works; the graph path needs this fixed and re-validated (TPOT + 64-token parity) before w4a8 can be used for serving.

## 4. Phase 3 Single-Card Sharding Pre-Study (S2, 2026-12-16)

Rank-0 component ACLGraph benchmark on the 5-layer slice, no collectives:
- At global batch `G=2048/4096` (`DP8` local `b=256/512`), **Plan B (DP8-attention + EP8-MoE)** is `1.17/2.80 ms/step` cheaper than **Plan A (TP8-attention + EP8-MoE)** before communication; Plan B is the correct main path for multi-request large-batch serving.
- At `G=1..64`, Plan A compute is `0.48-0.55 ms/step` cheaper, but it needs 5 attention all-reduces + 1 dense all-reduce + 1 lm_head all-gather; break-even is `~68-78 us` per extra collective (or `~95-109 us` if only attention ARs are counted). Real 8-rank AR latency is still required before considering Plan A / hybrid C.
- EP8 local 36-expert MoE core (GMM1 + SwiGLU-MX quant + GMM2) is already near its weight-read floor at `~1.6-1.7 ms / 4 layers` for `G=256..1024` (`b=32..128`), then grows to `2.1/2.8 ms` at `G=2048/4096`. Routing on 4096 real hidden states shows max/avg rank load `1.2-1.6x` at `G>=64` (hot ranks 3/7).
- No HCCL was measured; Plan A's TP attention/dense/lm_head sharding and Plan B's EP-only refactor are not implemented yet.

## 5. Phase 3 Plan B Single-Card Development (D1 / D4 / D6, 2026-12-16)

Single-card, no-HCCL follow-up on the 5-layer real-weight slice (`torch_npu 2.10.0.post7`):
- **D1 (single 5-layer NPUGraph for Plan B rank 0)**: assembled DP8 attention/dense/shared/LM head (replicated) + EP8 local 36-expert MoE, with real router, dispatch-side MXFP8 quant, `npu_moe_init_routing_v2`, activation-scale scatter, GMM1/SwiGLU-MX/GMM2 and `npu_moe_finalize_routing`, all in one `torch.npu.NPUGraph`. Cross-rank dispatch/combine is not executed; the routed output is timing-only and does not re-enter the residual stream. Absolute 5L single-graph time (`kvlen=512`): `G=8/64/512/2048/4096` = `1.80/2.64/3.92/6.81/11.16 ms/step` at global batch, i.e. Plan B local `b=1/8/64/256/512`; using the highest-total-load physical EP rank per G gives `1.82/2.70/3.90/6.93/11.50 ms`.
- **MoE routing cost is now accounted**: complete local 4-layer MoE (init + scatter + core + finalize) is `1.71/1.79/1.93/2.35/3.16 ms` at `b=32/64/128/256/512`. The `b=128 -> 256` step adds `0.42 ms` and `b=256 -> 512` adds `0.82 ms`, so the bandwidth plateau ends around `b=128..256`; at `b=256` splitting into two 128-token micro-batches would raise MoE compute from `2.35` to `~3.86 ms`, which is the quantified reason TBO must not be enabled unconditionally. init/finalize/scatter add `~0.14 ms` at `b=64` and `~0.67 ms` at `b=512` (4 layers) over the S2 MoE core.
- **D4 negative results**: merging the shared expert as GMM group 0 of the 37-group local GMM was `0.01/0.07/0.18 ms` slower at `G=1024/2048/4096`; reusing the dispatch-side quantization for the separate shared QMM was also `0.02/0.05/0.11 ms` slower. Neither is adopted. Router+shared single-GEMM is not viable because the router must remain FP32/HF32 while shared expert runs MXFP8. GMM tiling and routing fusion remain open.
- **D6 capacity (42-layer Plan B, MXFP8)**: per-card weights are `31.21 GiB` (`33.51 GB`), including E8M0 scales, BF16 embedding, FP32 router gates and replicated attention/dense/shared/LM head. With an 80 GiB KV budget the ideal token-level maximum concurrency is `941/827/666/479/306/178/97/50` at contexts `512/1024/2048/4096/8192/16384/32768/65536`; `b*=256` is supported up to `L~10,453`, while 16k context allows only `~178` requests. A single-card allocation probe (31.21 GiB weight placeholder + 4 GiB workspace + 80 GiB KV) succeeded with `7.40 GiB` free. This is a capacity check, not a vLLM cache-manager profile; the real vLLM KV-manager correction is in §6.1.

## 6. Phase 3 P0: 42-Layer KV/Attention Model and MoE Routing Overhead (2026-12-16)

- **Real paged-KV FIA_v2 sweep** (`phase3_p0_paged_fia_bench.py`): production decode modes (`sparse_mode=3` Full / `sparse_mode=4` SWA with mask, TND + block_table + workspace/`.out`) achieve only **43-60% of the 1.45 TB/s HBM peak** for the 42-layer KV traffic. The 42-layer component-sum model (validated against the D1 5L single graph at `b=256` within `+1.07%`) gives per-card `b=256`: `L=512/2048/4096/8192` = `60.65/75.33/95.10/134.86 ms/step` (`4221/3398/2692/1898 tok/s`), with the top component at `b=256` switching from MoE at `L=512` to attention KV reads at `L>=2048`.
- **Decode no-mask FIA optimization**: for `Q_S=1`, using `sparse_mode=0` + no `atten_mask` is operator-level bit-exact (`max_abs_diff=0.0` on all 17 legal `(b,L)` cells) and **1.18-2.53x faster** for Full layers. SWA is more subtle: the simple two-block windowed block table with `actual_seq_kvlen=512` is exact only when `L` is a multiple of the 256-token block size; arbitrary-length and mixed-length batches require a 2-block ring cache (see §6.1). The 42-layer model drops to `b=256,L=2048 = 57.84 ms/step (4426 tok/s)` and `b=256,L=8192 = 81.62 ms/step (3136 tok/s)`; Full no-mask has since landed, while SWA waits for the ring-cache decision.
- **P0-2 MoE split**: at `G=4096`, GMM core is `~592 µs/layer` (`L1`, 6267 rows) and `~653 µs/layer` (`L3`, 7980 rows); `init_routing + scale scatter + finalize` adds `~106-131 µs/layer`, so the 4-layer full path remains `~3.16 ms` vs `~2.49 ms` core. GMM core is near the HBM weight-read roof at `b=256` (89-99% of the 642 MB/layer lower bound) and 68-75% at `b=512`.
- **P0-2 candidate results**: single-rank HCCL initializes, but `npu_moe_distribute_dispatch_v2` with `ep_world_size=1` fails with `empty pointer` (aclnn error 2) in all tested variants; MC2 must therefore be re-validated with `ep>=2` / multi-card. `npu_grouped_matmul_finalize_routing` does not support MXFP8 E4M3/E8M0 (float scale only); reorder-then-quant is `81.2/118.8 us` vs `56.7/69.3 us` at G=4096 (1.43x/1.72x slower); cumsum `group_list` is bit-exact but no faster; fused GMM1+SwiGLU (correct group list) is slower at `b=256` and only 1.6% faster at `b=512` with `0.025-0.051` max abs diff (not adopted). The single-card P0-2 target is therefore not met; routing removal requires multi-card MC2 or a new fused operator.
- **P1 open**: FP8 KV cache needs explicit user approval (8-bit, doubles KV capacity and halves KV read time; A5 FIA support/parity not yet tested). SWA ring-cache design and real vLLM cache-manager concurrency were measured in this round (see §6.1).

### 6.1 Decode no-mask landing, SWA ring cache, and real vLLM KV-manager correction (2026-12-16)

- **Full no-mask FIA landed**: commit `a2a9837` (`vllm_ascend/attention/attention_v1.py`) lets `FIAV2ParamProvider` switch a Full layer to `sparse_mode=0, atten_mask=None` only for genuine `Q_S=1` decode batches; multi-token/prefill and SWA layers keep the masked path. The same patch was applied to the installed `vllm_ascend` package for real-vLLM validation.
- **Real vLLM parity/throughput (5-layer slice)**: token IDs were exact in all three cases; step time `2.0469 -> 2.0364 ms` (B=1 short), `2.0768 -> 2.0708 ms` (B=1, L=1024), `3.1534 -> 3.1405 ms` (B=8, 512 tokens each). The small gain is expected because only 2 of 5 layers are Full; 42-layer operator/model potential remains `1.18-2.53x` Full and `75.33 -> 57.84 ms` at `b=256,L=2048` (pending the corresponding SWA integration).
- **SWA non-256 / mixed-length**: `sparse_mode=4` requires the 2048x2048 mask, so SWA cannot be maskless on that path. A fixed 2-block ring per request (512 tokens; token `p` written to slot `p % 512`) with `sparse_mode=0, atten_mask=None, actual_seq_kvlen=min(L,512)` is exact up to BF16 reduction order because decode attention is invariant to key order. Operator results: `L=300/512/513/600/768/1000/1024/2048` max diff `0.000244/0.0/0.000977/0.001953/0.001953/0.001953/0.0/0.0` vs production; mixed `b=64` max diff `0.001953`. SWA FIA `b=64` production->ring: `204.3->120.5 us` (L=512, 1.70x), `265.1->120.6 us` (L=600, 2.20x), `203.5->119.4 us` (L=1024, 1.70x), `203.1->121.9 us` (L=2048, 1.67x), mixed `216.1->104.6 us` (2.07x). **Not merged**; it needs a custom SWA KV-manager ring/write path and awaits confirmation.
- **Real vLLM cache-manager concurrency correction**: 42L Plan B groups are `[Full: 12 layers, block 640] + 3 x [SWA: 10 layers, block 256]`; each layer page is `1,310,720 B`, so the Ascend multi-group scale is `2/7` (not the ideal D6 token sum). With `async_scheduling=True`, `max_in_flight_tokens=2*8192=16384` (confirmed from the live vLLM config), the SWA admission cap is `ceil(min(511+16384, max_model_len)/256)+1` blocks per group (67 at long context), and Full blocks are `ceil(L/640)`. At an 80 GiB raw KV budget (70/86 GiB similar), real 5L runs validate the formula; the table below compares the vLLM startup metric (`cap+1` blocks), the real `KVCacheManager.allocate_slots(full_sequence_must_fit=True)` admission gate (`min(ceil(L/256), cap)`), and D6's ideal count:

| L | Full blocks | SWA blocks/group (gate) | total blocks (gate) | KVCacheManager gate max b | vLLM startup metric max b | D6 ideal max b |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 2 | 7 | 222 | 156 | 941 |
| 1024 | 2 | 4 | 14 | 111 | 91 | 827 |
| 2048 | 4 | 8 | 28 | 55 | 50 | 666 |
| 4096 | 7 | 16 | 55 | 28 | 26 | 479 |
| 8192 | 13 | 32 | 109 | 14 | 13 | 306 |
| 16384 | 26 | 64 | 218 | 7 | 7 | 178 |
| 32768 | 52 | 67 | 253 | 6 | 6 | 97 |
| 65536 | 103 | 67 | 304 | 5 | 5 | 50 |

  At `gpu_memory_utilization=0.7` the 5L real run gives a raw KV target of about `59.8 GiB`; after subtracting the 42L weight increase this is only `~52.3 GiB` raw for 42L, so the concurrency would be lower still. The single-card `b*=256` target is **not reachable** at 80 GiB raw even at L=512: the startup metric gives 156, the admission gate gives 222, and the gate alone needs `~91.9 GiB` raw (the 5L full-free budget minus the 42L weight delta is only `~88.7 GiB`). This is the key correction to D6; details and all 5L measurements are in `infix_v1_phase3_nomask_swa_kvmanager_results.md`.

### 6.1.1 Route-2 strided shared pool, opt-in ring reuse, and P1/P2 probes (2026-12-17)

- **Default is unchanged**: all InfiX shared/ring behavior is opt-in via `INFIX_ENABLE_SHARED_KV=1` plus `INFIX_ENABLE_RING_SWA=1`. With either flag unset, InfiX keeps the per-layer `2/7` KV budget, the standard `SlidingWindowManager`, and kernel block `128`. Only the group budget, the page-strided K/V layout, and the ring manager are activated by the flags.
- **Route 2 layout**: Full (`nkv=4`, K/V=`128/128`, block `640`) and SWA (`nkv=8`, K/V=`192/128`, block `256`) pages are both `1,310,720 B`. Inside each page K starts at offset 0 and V starts at that layer's K-page boundary; K/V are block-strided views. The kernel block is forced to the scheduler block (`640/256`, supported list `[128,256,640]`) when the shared path is on. `FIA_v2` reads these strided views bit-exactly (`max_abs_diff=0`); `npu_scatter_pa_kv_cache` writes them correctly; `_npu_reshape_and_cache` rejects non-contiguous caches, so the shared path uses `DeviceOperator`/scatter and bypasses the asymmetric Triton writer. The earlier layer-plane split was invalid (Full block 2 and SWA block 1 overlapped physically) and is not used.
- **Ring manager (pre-ring-prefix history)**: `InfiXRingSWASpec` caps admission at 2 blocks per request. After prefill, when decode needs a new logical block, `InfiXRingSWAManager` reuses the page two logical indices back and appends it to the worker block table, yielding append-only `[A,B,A,...]`; the manager ends up holding two pages per SWA group. Prefill stays linear. SWA prefix-cache lookup was forced to `0` and `cache_blocks` was a no-op in this earlier design, so the hybrid coordinator could not use a Full-only hit that would skip recomputation of overwritten SWA pages; `prefix_cacheable` stayed `True` so the group still participated in the hit cap. The 0.34 updates below replace this forced-zero path: first with the standard-manager fallback, then (default) with ring-aware window snapshots plus the inherited standard SWA lookup.
- **Not yet done (P0-B blocker)**: reuse only starts at a logical-block boundary. Before the next boundary a 512-token window still spans three logical 256-token blocks, so a maskless two-block SWA decode is not valid from the first decode for unaligned prompts (for example 1025 tokens). The experimental graph no-mask provider produced a token mismatch and was reverted. A true ring requires prefill-end scratch/transition handling, a custom ring slot mapping, and a manager that holds two blocks from the start of decode; this is required for the expected 15-25% 42-layer speedup.
- **Capacity (opt-in path)**: 42L synthetic `KVCacheManager` at `b=256, L=8192` with 5461 shared blocks: active 256, used 4865, free 596, SWA held `[[2],[2],[2]]`. 5L real vLLM at `b=256, L=8192`: 256 outputs, 20.47 s, 102,469.5 tok/s; startup maximum concurrency at 8,193 tokens/request is 1,449.35x. The 42L steady-state ring target (80 GiB raw, `b=256`) is 780/682/546/420/287/170/94/50 at L=512/1024/2048/4096/8192/16384/32768/65536 (`floor(5461/(ceil(L/640)+6))`). These are synthetic/analytical, not a real 42L run. The 596 free blocks at L=8192 are not enough for 256 simultaneous long prefills because prefill SWA pages are still linear (no prefill scratch), so concurrent prefill remains a live risk.
- **Precision gate**: full-vocabulary next-token logprobs from the real 5L weights are bit-identical between the default and opt-in paths: `max |Δlogprob|=0`, `max |Δp|=0`, cosine `1.0`, top-1 `100%`, KL `0` for L=300/512/513/600/1000/2048 x 4 steps, both single-request and mixed-length batches, with prefix caching off and on. The baseline is the default per-layer path (kernel block 128); the candidate is the shared/ring path (kernel blocks 640/256).
- **Performance gate (not met)**: 5L step times (V1, ACLGraph `FULL_DECODE_ONLY`, prefix cache off): B1 short `2.0364 -> 2.0387 ms`; B1 L=1024 `2.0708 -> 2.0738 ms`; B8 512 each `3.1405 -> 3.1182 ms`. The capacity target is reached at `b=256` but the expected compute speedup is not, because maskless SWA decode is still missing.
- **P1 MXFP8 KV**: QFA MXFP8 pair read (PA_NZ) accepts FP32 per-head `sinks` of shape `[N]`; BF16 sinks are rejected with an explicit dtype error. With K=0/V=1, sink=5 gives mean 0.7734375 versus expected 0.77527; zero sinks equals `sinks=None` exactly. The sink capability blocker is therefore cleared. Full-layer net performance and 5L accuracy with Full-only MXFP8 KV are not measured: `--kv-cache-dtype mxfp8` currently activates C8 for all attention (InfiX SWA would raise on sliding window), the checkpoint has no static per-channel V scale for `v_cache_scale`, and the shared pool gate requires BF16. Do not enable FP8 KV by default.
- **P2 prefill**: 5L real prefill wall time for a one-token request (`max_model_len=8196`): at `max_num_batched_tokens=8192`, L=2048/4096/8192 = 28.474/43.406/81.774 ms; at 2048 = 29.381/57.656/123.054 ms. Startup peak activation is 2.23 GiB at btok=8192 and 0.56 GiB at btok=2048. Detailed operator decomposition and bubble analysis were not run.
- **Errata (`sim_kv_42l_1560.log`)**: the 1560-block log is the old `2/7`-budget simulation. Its L=32768/65536 lines report `admitted 3/1` because the script allocates the full sequence in one call; the earlier table's `6/5` uses the cap-corrected `min(ceil(L/256), cap)` admission. The opt-in shared pool uses 5461 blocks (full 80 GiB raw), which is the basis of the new 42L target table.

## 7. Next Steps (Phase 3)
1. **Decode no-mask FIA integration**: Full no-mask landed (`a2a9837`) and passed real-vLLM token parity; keep the masked path for multi-token/verification. The opt-in swa ring/shared manager is merged behind flags, but the true two-block ring from prompt start (prefill scratch + custom slot mapping) and maskless SWA decode remain open; without them the 42-layer model cannot realize the advertised SWA speedup.
2. **Multi-Card TP=8 / EP=8 Scaling** on full 42-layer 209B InfiX-V1-base weights (quantized `w4a8_mxfp4` or TP=8 MXFP8), including the `ep>=2` MC2 dispatch/combine validation that P0-2 could not run on one card.
3. **Scheduler granularity trade-off**: the aligned SWA/Full block sizes `[640, 256, 256]` raise the scheduler LCM block from 384 to 1280. V-cache V padding is gone; for many short concurrent requests consider vLLM's block-outermost packed layout (heterogeneous pages without padding) or a model with less extreme page ratios.
4. **Training-Side Operators**: resolve `npu_fusion_attention(..., sink=...)` `cos=0.983` parity gap and validate 5-layer real-weight forward+backward+AdamW training.
5. **Single-card b=256 target**: the opt-in shared pool reaches `b=256, L=8192` in the 42L synthetic manager and the 5L real run, with the 42L target table in §6.1.1; the default `2/7` path still cannot. Enabling it by default needs the true ring/prefill scratch and a real 42L validation.
6. **P1 MXFP8 KV**: the QFA sink capability gate is Go (FP32 sinks), but Full-only MXFP8 KV still needs a calibrated per-channel V scale, mixed Full-MXFP8/SWA-BF16 cache-group integration, and the net-performance/5L-accuracy measurements.


### Phase 3 Update — V2 ModelRunner True 2-Block SWA Ring + Page-Local Shared KV

- **V2 Adaptation (`VLLM_USE_V2_MODEL_RUNNER=1`)**:
  - `vllm_ascend/models/infix_v1/ring_swa.py`: `InfiXRingSWASpec` (`max_num_blocks_per_req() -> 2`) and `InfiXRingSWAManager` enforce a fixed 2-block ring (`<= 2` physical blocks per request across both prefill and decode) when `INFIX_ENABLE_SHARED_KV=1` + `INFIX_ENABLE_RING_SWA=1`.
  - `vllm_ascend/ops/triton/block_table/compute_slot_mappings.py` & `worker/v2/block_table.py` & `worker/v2/model_runner.py`: Triton `HAS_RING` wraps `block_indices` modulo `ring_blocks=2` (`x - (x // m) * m`) and masks prefill slots `pos <= last_pos - 512` to `PAD_ID = -1`.
  - `vllm_ascend/attention/attention_v1.py`: `FIAV2ParamProvider` + `full_graph_fia_v2` + eager `DecodeOnly` execute SWA single-token decode masklessly (`atten_mask=None, sparse_mode=0, actual_seq_kvlen=min(seq_len, 512)`); `_forward_ring_swa_chunked` defers cache writes on ChunkedPrefill/PrefillCacheHit until after reading `[P - prev_len, P)`.
  - **Prefix-cache fallback**: with `cache_config.enable_prefix_caching=True`, `to_ring_swa_spec()` leaves a standard `SlidingWindowSpec` and the attention module does not enter the ring maskless path. The standard `SlidingWindowManager` is used (the shared physical pool can remain enabled if `INFIX_ENABLE_SHARED_KV=1`), so prefix caching works. On 9L, a 3840-token repeated prompt reports hits after the first request: 2560/3840 tokens for BF16 and 3072/3840 for P1 MXFP8; capacity drops from the ring path's 981x/959x @4K to 263x/284x, which is the expected tradeoff. Ring remains enabled when `enable_prefix_caching=False`.
  - **Ring-aware prefix cache (0.34, default; rollback with `INFIX_RING_PREFIX_CACHE=0`)**: `InfiXRingSWAManager` keeps the two active ring pages per SWA group and now snapshots the window at every scheduler-aligned completed boundary. It allocates two shadow blocks, copies the last two logical blocks into them through vLLM's existing KV CoW plan, and registers the shadow blocks with the normal cumulative block hashes at their logical positions. `find_longest_cache_hit` is inherited unchanged from `SlidingWindowManager` (the standard right-to-left contiguous-window lookup). On a hit, `add_local_computed_blocks` copies the cached window into two fresh private ring blocks, so ring writes cannot mutate shared prefix-cache pages.
    - **Lifetime**: snapshot blocks stay pinned in `req_to_blocks` until the request is freed. Releasing the request reference at the next scheduling step is not safe with `AsyncScheduler` because that step can run ahead of the worker CoW copy; at `free` the snapshots become ordinary evictable prefix-cache entries. `max_num_blocks_per_req` raises the ring group table width when caching is on to hold these shadow entries; slot mapping still reads only the first two ring entries.
    - **Chunk boundary**: snapshots are taken between steps, so the scheduler patch (`install_ring_prefix_scheduler_patch`, installed by `to_ring_swa_spec` only for ring groups with caching) caps long prefills to the coordinator's `scheduler_block_size` (1280 tokens on 9L BF16; 1024 on P1 MXFP8). A single lone request needs this because upstream ignores `long_prefill_token_threshold` when only one request is eligible; the wrapper temporarily tightens the step budget for that case. The step budget must be at least the alignment; a warning is logged when it is smaller. With `max_num_batched_tokens=8192` the wrapper still enforces aligned chunks and BF16 hit = 2560/3840; P1 MXFP8 hit = 3072/3840.
    - **Verification (9L, 0.34)**: repeated 3840-token prompt gives BF16 hit 2560/3840 and P1 MXFP8 hit 3072/3840 while `InfiXRingSWASpec` is active. A shared-prefix prompt sweep (`1024,1280,1536,2048,2560,3072,3840,3841`, 8 generated tokens each) is token-for-token identical between prefix-on ring and prefix-off ring at the same forced chunk size for both BF16 and P1 MXFP8; a two-prompt identical batch returns the same tokens for both requests. Startup capacity metric is unchanged by snapshots at the measured `gpu_memory_utilization=0.7`: BF16 `39.54 GiB / 4,020,037 tokens / 981.45x @4096`; P1 MXFP8 `39.54 GiB / 5,527,040 tokens / 1349.38x @4096`.
    - **Caveat**: forcing aligned chunks changes BF16 attention reduction order relative to a single-step full prefill. On long random prompts greedy tokens can differ from whole-prompt ring prefill even without prefix hits; exact parity above is against recomputation with the same chunking. Whole-prompt ring vs standard SWA already has the same BF16 top-1 sensitivity. The scheduler alignment patch is required for automatic hits; without the compiled ring-prefix path (`INFIX_RING_PREFIX_CACHE=0`) the prior standard `SlidingWindowManager` fallback and its 263x/284x capacity are restored.
  - Page-local `[K_b | V_b]` shared pool (`worker/v2/attn_utils.py`): eliminates Full (1:1 K:V) vs SWA (3:2 K:V) cross-plane overlap (`stride[0] = 655360` elems for both Full and SWA).

- **Verified 950PR V2 Gates (`vllm 0.30.0`, 5L BF16, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `FULL_DECODE_ONLY`)**:
  - **Capacity**: 5L real V2 KV budget expands `24.06 GiB / 984,338 tok (240.32x @ 4K)` -> `60.15 GiB / 9,173,178 tok (2239.55x @ 4K)`; `b=256, L=8192` runs end-to-end (`elapsed=20.82s, 100,747.2 tok/s`). 42L sim (`num_blocks=5461`): `b=256, L=8192` simultaneous prefill admits `256/256` (`4864/5460` blocks); sweep `L=512..65536 -> max_b = 780, 682, 546, 420, 287, 170, 94, 50`.
  - **Parity / Determinism**: `B=8, L=256` 3-trial internal determinism `True`, `BASE == RING` bit-exact (`0/128` token diff). Layer 1..3 FP32 golden SWA checks pass (`cos >= 0.99999917`, `max_abs <= 1.25e-4` across single, `B=7` mixed, and `btok=512` chunked prefill).
  - **Decode TPOT (`cudagraph_capture_sizes=[1, 8, 64]`, median of 3)**:
    - Standalone `FIA_v2.out` page-local vs contiguous (`5 GiB`): `120.0 -> 99.7 us` (`scatter_pa`: `22.1 -> 5.5 us`); SWA `sparse_mode=0` vs `4`: `B=8: 34.0 -> 26.1 us/layer`, `B=64: 200.0 -> 99.8 us/layer` (2.00x).
    - 5L V2 `B=1, L=1024`: `2.0901 -> 2.0763 ms` (`-0.66%`); `B=8, L=256`: `4.0491 -> 4.0254 ms` (`-0.59%`); `B=64, L=256`: `7.2434 -> 7.1196 ms` (`-1.71%`); `B=64, L=512`: `8.2865 -> 8.1030 ms` (`-2.21%`); `B=64, L=2048`: `9.2639 -> 9.1239 ms` (`-1.51%`).

### Phase 3 Update — FullAttn-Only MXFP8 KV Cache (`P1`) & Prefill Optimization (`P2`)

- **Opt-In FullAttn-Only MXFP8 KV Cache (`INFIX_ENABLE_FULL_MXFP8_KV=1`, optional `INFIX_V_SCALE_PATH`)**:
  - `models/infix_v1/model.py` + `models/infix_v1/ring_swa.py` + `attention/attention_c8_mxfp.py`: switches FullAttn layers (`not is_sliding`) to `AscendC8MXFPAttentionBackendImpl` (`quant_flash_attn`, `block_size=1024, page_size_padded=1_310_720` when shared with SWA `256` BF16 ring, else `block_size=512`), caches FP32 `sinks`, passes `head_dim_v`, and loads per-channel E8M0 V scales into non-persistent buffers (`v_cache_scale`, `v_cache_scale_float_reciprocal`). SWA stays BF16 2-block ring (`can_share_full_and_sliding_kv_cache` & `worker/v2/attn_utils.py`, `worker/v2/utils.py`).
  - **950PR V2 Gates (`VLLM_USE_V2_MODEL_RUNNER=1`, 5L real weights)**:
    - **Capacity**: 42L `KVCacheManager` (`num_blocks=5461`, `L=512..65536`) expands `780/682/546/420/287/170/94/50` -> `780/780/682/546/390 (+35.9%)/248 (+45.9%)/143 (+52.1%)/78 (+56.0%)`; 5L real V2 KV budget expands `12,744,746` (`1508.61x`) -> `17,645,922` (`2088.77x`, `+38.46%`).
    - **E2E Decode TPOT (`FULL_DECODE_ONLY`, `[1, 8, 64, 128]`)**: `B=64 L=2048: 9.4518 -> 9.6855 ms`; `B=64 L=4096: 15.3526 -> 14.8463 ms (-3.3%)`; `B=64 L=8192: 32.3011 -> 21.1678 ms (-34.5%, 1.53x)`; `B=128 L=4096: 33.7237 -> 29.1576 ms (-13.5%, 1.16x)`; `B=128 L=8192: 64.4373 -> 37.4631 ms (-41.9%, 1.72x)`.
    - **Accuracy (`L=512..8192`)**: Layer 0 calibrated `cos = 0.99975..0.99996`, E2E `top1_match = 4/4` (`s0_pcos = 0.949..0.977`).
- **Prefill Optimization (`P2`) & FIA_v2 Short-Prompt Guard**:
  - `models/infix_v1/ops.py` & `models/infix_v1/model.py`: Dynamo-safe `infix_v1::moe_block_shared_quant` custom op shares a single `npu_dynamic_mx_quant(x)` between `share_expert` and routed MoE at `T >= 128`, and updates `use_mxfp8_gmsqv2` to `<= 64 or 512..1024` from real Layer 1 MoE sweeps under router skew.
  - `attention/attention_v1.py`: `_pad_short_asymmetric_tnd` guards CANN `FIA_v2` `TND` asymmetric SWA (`192/128`) alignment failures at `T < 8`; `_forward_ring_swa_chunked` adds zero-prefix fast path and batched `block_tables` D2H + pre-allocated copy.
  - **5L V2 Prefill (`FULL_DECODE_ONLY`, `[1, 8]`, `L=8192`)**: `btok=8192`: `80.481 ms` (BF16-Full) / `79.092 ms` (MXFP8-Full, `103.6k tok/s`); `btok=2048`: `119.444 -> 118.038 ms` (BF16-Full) / `117.042 ms` (MXFP8-Full).

### Phase 3 Update — 9-Layer Slice Scaling (2026-12-17)

- **Model**: `/workspace/infix-v1-9layer-ckpt` extends the 5-layer slice with layers 5–8 (layers 0–8: 3×FullAttn `0,4,8` + 6×SWA, 1 Dense + 8 MoE). 151 weights, 30 pruned shards, `78.56 GiB` checkpoint, `44.33 GiB` loaded weights (5L: `23.78 GiB`). Full shards are layer-interleaved; the new 13 shards were downloaded from the ModelScope mirror (HF mirror was egress-throttled), SHA256-checked and pruned to layers 5–8. V scale is calibrated per Full layer (`infix_9l_v_scale.pt`, layers 0/4/8).
- **Capacity**: 9L default `2/7` = `13.18 GiB / 87.78x @4K`; opt-in shared+ring = `39.54 GiB / 981.45x @4K` (`11.18x`; 5L was `9.32x`). At `0.75/8448`: BF16 `5,855,402` tokens (`693.11x`), Full MXFP8 `8,106,830` (`959.62x`, `+38.45%`). The full optimised stack ran `b=256, L=8192` in `38.56 s` (`54,400.2 tok/s`, startup `959.69x`). 42L weights project to about `214 GiB`, so single-card 42L is not possible; 9L is the largest tested single-card slice.
- **P0 ring (9L)**: same-route `B8_L256 -0.67%`, `B64_L256 -1.42%`; medium-L gains (`B8_L512/2048 -7.87%/-4.72%`) are confounded by changed token sets, and `B64_L2048 +10.31%` is a token/MoE-routing artifact. Token parity is `128/128` at `B8,L256`, but only `91/128` across a mixed-length batch (BF16 online-softmax reduction-order ties). The ring's main value at 9L remains capacity, not decode TPOT.
- **P1 Full MXFP8 (9L)**: `B128_L8192 119.823 -> 79.7805 ms` (`-33.4%`); absolute saving `40.04 ms` vs `26.97 ms` at 5L (~`1.48x`, matching the 3/2 Full-layer ratio). Relative gain shrinks because 9L is MoE/weight-dominated (total time `1.86x`). Capacity gain stays `+38.45%`; prefill improves `-5.0%` (5L `-1.3%`). Accuracy: layers 0/4 reproduce 5L; layer 8 prefill cos falls to `0.955` at L=8192; E2E first-token top1 is `3/4` (L=4096 near-tie flip). P1 remains opt-in.
- **P2 / MoE**: 9L prefill at `L=8192`: `btok=8192` `148.67 ms`, `btok=2048` `214.98 ms` (`1.446x`, `+66.3 ms`; 5L penalty `+37.6 ms`). MoE weights dominate at 9L; keep `max_num_batched_tokens >= 8192` and prioritise MoE/P2 plus multi-card MC2 over further single-card attention/KV tuning.
- **V-scale guard (landed)**: `models/infix_v1/model.py` now warns when a FullAttn layer has no calibrated V scale in `INFIX_V_SCALE_PATH`; `INFIX_REQUIRE_V_SCALE=1` makes this a hard error. This prevents a 5L-only scale file from silently using E8M0 `127` on newly added layers. Verified on the 9L model with the 5L scale file (Layer 8 warning).
- **Not landed — per-layer Full BF16/MXFP8 mixing**: an opt-in `INFIX_FULL_MXFP8_SKIP_LAYERS` experiment (layer 8 BF16, layers 0/4 MXFP8, shared+ring) initialised KV but failed on the first forward in `npu_scatter_pa_kv_cache` with `key.dim1=4 vs key_cache.dim2=8`. The installed `vllm-ascend 0.30.0.post2` shared-pool/hybrid-group path does not support mixed Full BF16/MXFP8 groups; the patch was reverted. 9L P1 is currently all-Full MXFP8 or all-Full BF16; a per-layer precision policy needs KV-manager/group work.
- **Environment note**: these 9L measurements used the installed `vllm-ascend 0.30.0.post2` / vLLM 0.30.0 V2 runtime. The local repo's `worker/v2/attn_utils.py`, `model_runner.py` and `utils.py` are newer than that package (upstream vLLM API differences), so exact reproduction requires aligning the deployed package first. Detailed tables, parity/accuracy artifacts and the failed-attempt log are in `infix_v1_phase3_9layer_scale_results.md` (`dsh-work`).

### Phase 3 Update — 0.34.0 P1 MXFP8 Regression Root-Cause Fixes & True FULL-Graph Decode Benchmark (2026-12-21)

- **Root causes of `0.34.0` vs `0.30.0` `nt=8192` mixed-step regression (`140.390 -> 148.409 ms/step`, `+8.019 ms`, `+5.71%`)**:
  1. **FP32 Router GEMM (`MatMulV3`, `+6.224 ms/step`, 77.6%)**: `vllm_ascend/worker/worker.py:642-646` in `0.34.0` sets `CubeMathType.KEEP_DTYPE` on A5 for non-expert FP32 linears (Step-3.7-Flash workaround), slowing InfiX-V1's 8 MoE router matmuls (`[8192, 4096] @ [4096, 288]`, FP32) from `~138 us` to `~887 us` each (`1.114 -> 7.338 ms/step`).
     - **Fix**: `AscendInfixV1ForCausalLM.__init__` in `models/infix_v1/model.py` explicitly enables `allow_hf32 = True` + `CubeMathType.USE_HF32` on A5 (override with `INFIX_ROUTER_KEEP_DTYPE=1`), leaving `worker.py` untouched for other models. Standalone microbench: `883.3 -> 127.4 us` (`cos=0.9999999`, Top-13 routing overlap `99.96%`).
  2. **`C8KVBlockZeroer.zero_block_ids()` advanced indexing (`Slice + ViewCopy`, `+1.654 ms/step`, 20.6%)**: on packet-strided C8 `value_scale_cache` views, `value_scale_cache[page_indices] = ...` fell back to ACLNN `IndexPut` `Slice` + `ViewCopy` scanning the full cache (`~285 + 293 us` per FullAttn layer).
     - **Fix**: `worker/v2/utils.py` coalesces contiguous physical block runs and calls `self.fill(value_scale, value_scale_cache[start*ratio : end*ratio])`.
  3. **`QuantFlashAttn` (P1 MXFP8 FullAttn)**: `11.730 -> 11.757 ms/step` (`+0.2%`) — no regression in P1 attention itself.
- **Profiler verification (`kernel_details.csv`, 3 steady mixed steps `idx=16..18`, `nt=8192`)**:
  - `MatMulV3`: `7.338 -> 1.105 ms/step` (`-6.233 ms`); `Slice`: `0.858 -> 0.000 ms/step`; `ViewCopy`: `0.880 -> 0.012 ms/step`.
  - **Total**: `148.409 -> 139.763 ms/step` (`-8.646 ms / -5.83%`, faster than `0.30.0`'s `140.390 ms`).
- **`p1_perf_9l.py` recovery (9L P1 MXFP8, median)**:
  - `B64_L2048`: `20.83 -> 18.70 ms` (`0.30.0`: `19.84 ms`); `B64_L4096`: `30.82 -> 30.07 ms` (`30.90 ms`); `B64_L8192`: `43.92 -> 40.98 ms` (`42.65 ms`).
  - `B128_L4096`: `63.67 -> 66.43 ms` (`64.39 ms`); `B128_L8192`: `89.29 -> 79.46 ms` (`79.78 ms`, `-11.0%`).
  - `Prefill L8192`: `165.11 -> 156.80 ms` (`157.66 ms`, `-5.0%`).
- **Accuracy parity (`p1_accuracy_gate_9l.py mx9`)**: fixed `mx9` vs pre-fix `mx9` matches `16/16` greedy tokens (`4/4` at `L=512/2048/4096/8192`), `s0_pcos = 0.9990..0.9997`, layer `cos >= 0.999999 / 0.9980 / 0.9911` (L0/L4/L8).
- **Benchmark note & true `B=64 / B=128` FULL-graph decode (`0.34.0`, `bench_true_fullgraph_decode_9l.py`)**: in `p1_perf_9l.py` (`max_num_batched_tokens=8192`, default `enable_chunked_prefill=True`), `max_tokens=8/32` causes early requests to finish before the `B`-th prompt finishes prefill, so `nt == 128` never occurs (`(t32 - t8)/24` amplifies mixed-step deltas by `128/24 = 5.333×`). Setting `max_tokens = ceil(B*L/8192) + 30` yields `100.0%` `CUDAGraphMode.FULL` replay (`steady=26` steps per case):

  | Case | BF16 Pipelined TPOT | P1 MXFP8 Pipelined TPOT | Δ | BF16 tok/s | P1 MXFP8 tok/s | BF16 `npu_exec` (`fg + prep`) | P1 MXFP8 `npu_exec` (`fg + prep`) |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `B64_L2048` | `16.15 ms` | `15.39 ms` | `-4.7%` | `3,962.4` | `4,158.1` | `17.19 ms` (`16.24+0.85`) | `16.18 ms` (`15.27+0.91`) |
  | `B64_L4096` | `16.54 ms` | `16.16 ms` | `-2.3%` | `3,869.1` | `3,960.2` | `17.60 ms` (`16.73+0.86`) | `16.83 ms` (`15.94+0.89`) |
  | `B64_L8192` | `16.90 ms` | `15.75 ms` | `-6.8%` | `3,787.2` | `4,063.0` | `17.92 ms` (`17.05+0.87`) | `16.63 ms` (`15.71+0.89`) |
  | `B128_L2048` | `19.75 ms` | `19.54 ms` | `-1.0%` | `6,481.6` | `6,549.3` | `21.16 ms` (`20.08+1.08`) | `20.85 ms` (`19.69+1.14`) |
  | `B128_L4096` | `20.62 ms` | `19.97 ms` | `-3.2%` | `6,208.3` | `6,411.1` | `21.87 ms` (`20.76+1.11`) | `21.20 ms` (`20.08+1.12`) |
  | `B128_L8192` | `21.49 ms` | `19.99 ms` | `-7.0%` | `5,954.9` | `6,401.9` | `23.07 ms` (`21.81+1.24`) | `21.38 ms` (`20.16+1.13`) |

### Phase 3 Update — MoE Fused Routing/Quant & Attention `TensorMove` / Ring-SWA Gather Optimization (2026-12-21)

- **Optimizations landed** (`vllm_ascend/models/infix_v1/ops.py`, `vllm_ascend/attention/attention_v1.py`):
  1. **Fused MoE Routing + MXFP8 Quant (`npu_moe_init_routing_v2(..., quant_mode=3)`)**: eliminates both `npu_dynamic_mx_quant` and `_infix_v1_scatter_mx_scale_kernel` for BF16 `mxfp8`/`w4a8_mxfp4` inputs (`1.36x-1.55x` faster across `T=1..8192`; `INFIX_DISABLE_FUSED_MOE_INIT_QUANT=1` reverts to pre-routing quant + Triton scale scatter). `ex_s` (`float8_e8m0fnu`, reshaped to `(T*K, hd//64, 2)`) feeds `npu_grouped_matmul` and `GMSQv2` directly.
  2. **Ultra-low-BS fused `GMM2 + FinalizeRouting` (`T <= 2`, `mxfp8`)**: uses `npu_grouped_matmul_finalize_routing` (`row_idx_type=1`, `dtype=torch.float32`, `orig_t=row_idx//top_k`, `sorted_w=topk_weights.reshape(-1)[row_idx]`, fused `shared_input`), saving `18.2 us` at `T=1` (`1.46x`) and `24.0 us` at `T=2` (`1.31x`). `T >= 4` stays on `GMM2 + npu_moe_finalize_routing` (measured faster on 950PR).
  3. **Zero-copy `FIA.out` & self-copy elimination**: `AscendAttentionBackendImpl._forward_ring_swa_chunked` writes directly into `output[:num_tokens]` via `torch.ops.npu.npu_fused_infer_attention_score_v2.out` when contiguous 3D `[T, H, Dv]`, and `AscendAttentionBackendImpl.forward` guards all three `output[:num_tokens] = attn_output[:num_tokens]` lines with `if attn_output is not output:`.
  4. **Strided Triton Ring-SWA Chunked KV Gather (`_ring_swa_gather_kv_tiled_kernel`)**: replaces the per-request Python `.copy_()` loop and `.cpu()` `block_tables` D2H sync with a single load-balanced tiled Triton kernel supporting explicit page/token strides (`INFIX_ENABLE_SHARED_KV=1` shared pools) and per-step `tile_meta` caching on `attn_metadata`.
- **Unit & `NPUGraph` parity** (950PR):
  - `_routed_moe_impl` (`mxfp8`, `T=1..2048`): `cos = 0.999962..0.999971`; `NPUGraph` replay (`T=1, 2, 64, 128`): `cos = 1.000000` (exact).
  - `_ring_swa_gather_kv_tiled_kernel` + `FIA.out`: bit-exact (`torch.equal` True).
- **Profiler verification (`prof_mix_034_opt*.txt`, 3 steady mixed steps `nt=8192`)**:
  - `_infix_v1_scatter_mx_scale_kernel`: `3.631 -> 0.000 ms/step` (eliminated).
  - `TensorMove`: `4.525 ms/step (399 calls/step) -> 0.462 ms/step (3 calls/step)` (only `QuantFlashAttn` output copies remain).
  - `_ring_swa_gather_kv_tiled_kernel`: `1.092 ms/step` (replaces `1.808 ms/step` of `TensorMove`s + removes `.cpu()` D2H sync; `0` fallback hits).
  - Total mixed step: `139.763 -> 134.614 ms/step` (opt1, MoE+FIA+self-copy) / `138.291 ms/step` (opt2, strided Triton gather, under ~3-5% slower run-to-run NPU clock).
- **End-to-end 9L P1 MXFP8 perf (`p1_perf_9l.py mxfp8_9l`, median)**:

  | Case | Pre-opt `0.34.0` (`fixed`) | Post-opt `0.34.0` | Speedup |
  | :--- | ---: | ---: | ---: |
  | `B64_L2048` | `18.70 ms` | `17.14 ms` | `1.09x` (`-8.3%`) |
  | `B64_L4096` | `30.07 ms` | `21.26 ms` | `1.41x` (`-29.3%`) |
  | `B64_L8192` | `40.98 ms` | `30.21 ms` | `1.36x` (`-26.3%`) |
  | `B128_L4096` | `66.43 ms` | `35.38 ms` | `1.88x` (`-46.7%`) |
  | `B128_L8192` | `79.46 ms` | `52.32 ms` | `1.52x` (`-34.1%`) |
  | `Prefill L8192` | `156.80 ms` | `154.38 ms` | `-2.42 ms` (`-1.5%`) |

- **True `B=64 / B=128` FULL-graph decode (`100.0%` `CUDAGraphMode.FULL`, `bench_true_fullgraph_decode_9l.py mxfp8`)**:
  - `B64_L2048/4096/8192`: `15.39 / 16.16 / 15.75 ms` -> `16.11 / 15.94 / 15.92 ms`.
  - `B128_L2048/4096/8192`: `19.54 / 19.97 / 19.99 ms` -> `19.39 / 19.84 / 19.98 ms`.
- **Accuracy gate (`p1_accuracy_gate_9l.py mx9`)**:
  - `opt` vs `fix` (pre-opt MXFP8): `12/12` exact greedy tokens on `L=2048/4096/8192` (`s0_pcos = 0.9650 / 0.9870 / 0.9983`; `layer0_prefill_last = 1.0000`, `layer4/8_prefill_last = 0.9840..0.9989 / 0.9909..0.9978`). On `L=512`, `opt` flipped a flat near-tie at step 0 (`679: -7.98` vs `1094: -8.06`), raising `s0_pcos` vs BF16 `base9` from `0.8978 -> 0.9389` (`layer0/4/8_prefill_last` vs `base9`: `1.0000 / 0.9929 / 0.9857`).
  - 4-prompt mean `s0_pcos` vs BF16 `base9`: `0.9412` (`opt`) vs `0.9373` (`fix`).
