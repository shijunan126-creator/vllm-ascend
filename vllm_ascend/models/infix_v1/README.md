# InfiX-V1-base Adaptation for Ascend 950PR (`vllm-ascend`)

This module adapts [`InfiX-ai/InfiX-V1-base`](https://huggingface.co/InfiX-ai/InfiX-V1-base) (209B total / 14B active hybrid-attention MoE) to Huawei **Ascend 950PR** under **CANN 9.3.0-beta.2+**, focusing on **Phase 1: Operator-Level Fusion** (prior to Phase 2 ACLGraph / scheduling optimizations).

## 1. Adjacent-Operator Fusion Audit (Verified on `Ascend950PR_9579`, CANN `9.3.0-beta.2`)

Every adjacent operator pair in `InfiX-V1-base` was empirically benchmarked on 950PR before inclusion:

| Adjacent Pair | Decision | Empirical 950PR Result | Notes |
| :--- | :---: | :--- | :--- |
| `Residual Add + RMSNorm` (intra- & cross-layer) | **Adopted** | `0.010 ms`, `cos=0.999996` | `npu_add_rms_norm` threaded across layers + final `model.norm` |
| FullAttn `q_proj + k_proj + v_proj` | **Adopted** | **1.33x–1.58x** (`0.036→0.024 ms`) | Single `QKVParallelLinear` (`N=9216`) |
| SWA `q_proj + k_proj + v_proj` | **Split `Q + KV`** | 3-in-1 regressed **0.74x** (`0.096 ms`); `Q + merged KV` **1.16x–1.20x** (`0.061 ms`) | Avoids `N=17920` (`35x512`) Cube tiling drop at small batch |
| `Q_norm + K_norm + fp32 Partial RoPE (64)` | **Adopted** | Merged Q+K `npu_rotary_mul` + precomputed `cos/sin` (`0.138→0.028 ms`, `max_abs=0.0`); Triton single-kernel variant provided | Inspired by `deepseek-ai/DeepInfer` `fused_transform.py` & `step5/fused_qknorm_rope.py` |
| `BNSD` 4x transposes + Attention | **Adopted (`BSND`)** | **1.22x–3.34x** (`0.083→0.025 ms`, `max_diff=0.0`) | Native `BSND` `npu_fused_infer_attention_score_v2` |
| Attention + `learnable_sink` + `192/128` SWA (`W=512`) | **Adopted** | Prefill `0.027–0.055 ms`, Decode `0.025 ms`, `cos=0.99999` | Requires `learnable_sink` in `bf16` and `sparse_mode=4, pre_tokens=511` |
| Dense & Shared `gate_proj + up_proj + SwiGLU` | **Adopted** | `0.010–0.017 ms`, `cos=1.0000` | `npu_swiglu` & `npu_clipped_swiglu(alpha=1.0, limit=16.0, bias=0.0, interleaved=False)` |
| Router Gate (`fp32`) + Shared `gate_up` (`bf16`) | **Rejected** | `bf16` gate flips **1.4%–2.3%** of top-13 expert rows on real weights | Kept `fp32` router gate for 100% routing fidelity |
| MoE `Gating + Permute + GMM1 + SwiGLU + GMM2 + Finalize(skip1)` | **Adopted** | Single layer `42.5→2.7 ms` (**15.7x**) & `36.4→1.8 ms` (**20.5x**) | `npu_moe_gating_top_k(norm_type=1)` + `init_routing_v2` + `grouped_matmul` + `finalize_routing` |
| Fold Shared Expert into 289th GMM Expert | **Rejected** | `0.95x–1.00x` (no speedup) | Kept separate `share_expert` fused via `finalize_routing(skip1)` |
| `FRACTAL_NZ` on `bf16` GMM weights | **Rejected** | `0.99x–1.03x` (already HBM-bound at ~1.5–1.8 TB/s) | Breaking the `bf16` HBM wall requires W8A8/FP8/MXFP8 quantization |

## 2. End-to-End 3-Layer Real-Weight Verification (`[0, 1, 4]`, 11.51B params, `bf16`)

Layers `[0, 1, 4]` cover all 3 layer archetypes (Dense+FullAttn, MoE+SWA `192/128`, MoE+FullAttn `128/128`) using official pretrained weights from `InfiX-ai/InfiX-V1-base`:

| Stage | Prefill `S=11` | Prefill `S=640 (>512)` | Decode `32 tok` (KV Cache) | `cos(fp64)` vs Stage 0 (`S=11` / `S=640`) |
| :--- | :---: | :---: | :---: | :---: |
| **Stage 0** (PyTorch Eager) | `79.29 ms` (`1.0x`) | `133.39 ms` (`1.0x`) | `20.85 tok/s` (`1.0x`) | Reference |
| **Stage 4** (CANN Fused Ops, BNSD) | `7.00 ms` (`11.3x`) | `15.93 ms` (`8.4x`) | `172.68 tok/s` (`8.3x`) | `0.999988` / `0.999976` (`top1=True`) |
| **Stage 5** (Deep Adjacent-Op Fusion) | **`5.10 ms` (`15.5x`)** | **`13.99 ms` (`9.5x`)** | **`360.82 tok/s` (`17.3x`)** | **`0.999987` / `0.999977` (`top1=True`)** |

## 3. Phase 2 Roadmap (Next)
1. **Quantized MoE Fusions (W8A8 / FP8 / MXFP8 on 950PR)** using `npu_grouped_matmul_swiglu_quant_v2` and `npu_grouped_matmul_finalize_routing` to break the ~1.7 TB/s `bf16` HBM bandwidth roofline of `GMM1 + GMM2`.
2. **ACLGraph / `torch.compile`** capture + asynchronous scheduling once operator layer is finalized.
3. **Native Asymmetric V-Cache (`v_head_dim=128`)** in `AscendAttentionBackendImpl` to eliminate the 64-lane V zero-pad on SWA layers (saving 33% SWA V-cache HBM).
