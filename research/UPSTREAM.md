# Upstream work relevant to Qwen4 SM120 Batch Invariance

Local project update (2026-12-06): the technical references below are preserved as dated observations. No new upstream search or merge-status verification was performed for this documentation maintenance. The originally proposed QSA/GDN hypotheses have since been tested in the local V3/V4/V5 gates; see [current results](../docs/RESULTS.md). Short-context exact indexer selections do not establish competitive Top-K invariance.

Checked: 2026-12-05. These are active references, not claims that the changes have merged.

## vLLM #69488 — Qwen GDN Batch Invariance

https://github.com/vllm-project/vllm/pull/69488 (open at review time).

Implements BI for the shared Qwen GatedDeltaNet layer used by Qwen3.5/3.6/3.8. The PR is a strong porting reference because the pinned Qwen4 model imports the same `QwenGatedDeltaNetAttention` implementation. It is not a complete Qwen4 BI implementation: Qwen4 adds QSA/PLE/HyperConnection integration, and the PR explicitly rejects speculative decoding and ReplaySSM under BI.

Key changes: a Qwen-only GDN backend subclass that declares BI support; force the per-request FLA/Triton prefill path under BI; disable packed recurrent decode and fused prefill-conv paths; separate decode convolution from prefill convolution in mixed steps; align non-final prefill chunks to 64 tokens; protect prefix-cache boundaries; reject configurations that can stall; add GDN regression tests. The PR reports a 33% throughput reduction on its H100 NVL workload (5.82 vs 8.66 req/s). It documents preemption and KV-connector single-token edge cases as unsupported. Validation is on H100 NVL, not SM120.

## FlashInfer #10239 — CuTe DSL synchronization fixes

https://github.com/flashinfer-ai/flashinfer/pull/10239 (open at review time).

Seven synchronization fixes cover attention, MoE, GDN and batched GEMM. One directly targets an experimental SM120 GDN V=128 consumer kernel: `sn` aliases `sv[buf]`, which other warps still read for the delta GEMM; a named barrier is added before the overwrite. Injected-delay tests reproduced wrong state in 10/10 baseline runs and passed 10/10 with the fix. This is an important adjacent correctness item, but the pinned vLLM Qwen4 default GDN prefill path calls FlashInfer `chunk_gated_delta_rule`; do not assume the experimental `gdn_sm120_cute/consumer_v128.py` path is used by our configuration without a runtime dispatch trace.

## vLLM #66550 — Zero-Mismatch RL recipes

https://github.com/vllm-project/vllm/pull/66550 (open at review time). Points users to Inferact/zero-mismatch-rl and notes that recipe changes are being upstreamed gradually. This is evidence of active upstream work, not a Qwen4 SM120 solution.

## FlashInfer #10339 / #10266 — BI MoE

https://github.com/flashinfer-ai/flashinfer/pull/10339 and https://github.com/flashinfer-ai/flashinfer/pull/10266. These concern W4A16 / pre-quantized FP8 and FP4 MoE weights. Our initial target uses BF16 unquantized MoE weights, so they are useful architectural references but not direct dependencies.

## Pinned Qwen4 source observations

- `qwen4_exp/nvidia/hyperconnection.py` already disables several token-count-dependent fused kernels when `VLLM_BATCH_INVARIANT=1`.
- `qwen4_exp/nvidia/low_latency_gemm.py` disables its specialized low-latency GEMM path under BI and falls back to the generic linear path.
- Generic `linear.py` and `fused_moe.py` already route through vLLM BI implementations; router paths also have BI-specific handling.
- Qwen4 GDN still returns the default `GDNAttentionBackend`, whose `supports_batch_invariance()` is false in the pinned wheel.
- Qwen4 QSA's `_select_config` chooses `block_n`, `num_warps` and target split count from `num_rows * num_kv_heads`. The QSA split-K output is then merged in a fixed kernel. The QSA module has no BI-specific dispatch in the pinned source.
- PLE's Triton kernels use fixed warp counts per operation mode (prefill/decode), and the existing synthetic PLE/cache-state probes passed. This is not yet a full-model proof.

## Our QSA evidence

The saved synthetic QSA audit used the actual pinned SM120 Triton kernels. Single-request config tuples differed by query-row count, while the four-request batch used `[64, 2, 33, 4]`. For the same logical sequences, three of four outputs differed from their single-request references; the largest relative L2 error was `5.72e-4`. FP8 Indexer selections were exact in the tested cases. This motivates the small QSA dispatch prototype in `patches/vllm/0001-qsa-fixed-split-dispatch-under-bi.patch`. It is a hypothesis to validate, not yet an accepted fix.

## Upstream recheck — 2026-12-05

- https://docs.vllm.ai/en/stable/features/batch_invariance/ — BI remains beta and Qwen4 is not in the retrieved tested-model list.
- https://github.com/vllm-project/vllm/issues/27433 — open feature tracker; model validation and performance work remain relevant.
- https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b — GB200 rollout/trainer parity is a different experiment; the report also advertises SM12x NVFP4 serving support, which must be checked separately against our pinned wheel.
- https://github.com/flashinfer-ai/flashinfer/pull/9417 — merged BF16 MegaMoE BI change explicitly covers SM100/103/107, not SM120.
- https://github.com/vllm-project/vllm/issues/59181 — an earlier SM120 pooling-model BI report, not evidence of the same Qwen4 cause.
- https://github.com/Inferact/zero-mismatch-rl/tree/vllm/qwen4-35b-a3b — linked by the official report, but branch contents unavailable through the public retrieval path used for this recheck. Direct pages for vLLM #69488 and FlashInfer #10239 likewise could not be retrieved in this recheck; their earlier local notes are not treated as newly verified.
