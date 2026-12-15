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

## 3. Phase 2 Roadmap (Next)
1. **Quantized MoE Fusions (W8A8 / FP8 / MXFP8 on 950PR)** using `npu_grouped_matmul_swiglu_quant_v2` and `npu_grouped_matmul_finalize_routing` to break the ~1.7 TB/s `bf16` HBM bandwidth roofline of `GMM1 + GMM2`.
2. **ACLGraph / `torch.compile`** capture + asynchronous scheduling once operator layer is finalized.
3. **Native Asymmetric V-Cache (`v_head_dim=128`)** in `AscendAttentionBackendImpl` to eliminate the 64-lane V zero-pad on SWA layers (saving 33% SWA V-cache HBM).
