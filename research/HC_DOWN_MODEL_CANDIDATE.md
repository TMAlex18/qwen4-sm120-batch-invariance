# Scoped HC down-only model candidate — 2026-12-10

Status: [full-model Eager numerical gate PASS](../benchmarks/performance-sm120/hc-down-regression-v1/README.md) on the same physical G4; 583/583 calls, 1162/1162 exact Top-20 comparisons, 579636 actual HC helper calls across all 81 module identities. The [warmed performance gate](../benchmarks/performance-sm120/hc-down-performance-v1/README.md) passed 70/70 timed calls and 217/217 exact sequences. Median per-profile throughput ratios versus accepted BI258 are 1.06575 overall, 1.10407 prefill and 1.02916 generation/mixed. Same-device sequential measurement, not causal kernel attribution.

## Implementation

The prior isolated down-projection gate passed 1548/1548 Eager comparisons and 60/60 real CUDA Graph replays. The new overlay is built from frozen V4, not V5, and uses the already accepted 258-token Eager configuration. The only new model feature is `additional_config["qwen4_sm120_bi_hc_down"]=True`. The opt-in guard requires the existing BI/long-context policy, SM120, BF16 unquantized model, single-device configuration, HC geometry 4 x 2048 with rank 256, static cap 128, effective budget 258, four requests, and Eager. Graph stays disabled.

Patch `patches/vllm/0009-qwen4-sm120-bi-hc-down.patch` modifies the V4 policy and the pinned NVIDIA HyperConnection module only. The down/injection and final-down projections use the existing persistent matmul kernel with M16/N64/K64, 4 warps, 3 stages, group size 8. The original SiLU and split boundaries, gate mix, up projection and BF16 output dtype remain unchanged. The runtime helper requires exact unquantized layer type, bias-free single-device contiguous BF16 geometry; it does not replace the global Linear dispatcher or tuning table. Non-opt-in dispatch remains on its original path.

Build the isolated overlay and archive using:

```
python tools/build_qwen4_bi_hc_down_candidate.py artifacts/qwen4-hc-down-overlay-v1 --patch patches/vllm/0009-qwen4-sm120-bi-hc-down.patch --zip artifacts/qwen4-hc-down-overlay-v1.zip
```

The launched ZIP SHA-256 is `306c286480d3bbe60f7f5e7a56c143dd483edd0f23f0aeba9bc79247687ea85e`; source, patch, manifest and archive reproduction are checked by CPU tests. This is a separate candidate, not a replacement for V4/V5.

## Acceptance gates

1. The foreground numerical regression reuses the exact frozen 583-call plan and accepted 258 schedule. It compares all 1162 outputs against the actual archived 258 regression, requires the original V4 numerical and accounting gates, and independently checks scheduler identity, 80 merged and one final HC down call per step and all 81 loaded module identities. It checks padding is zero for all 80 merged weights and compares three loaded weight digests to the isolated probe fixtures. The candidate regression instruments its own actual helper; the installed runtime and reference overlays remain unchanged.
2. Only after the complete numerical gate passes, a separate warmed arm reuses the 14 profiles, two warmups and five timing rounds (70 timed calls). It requires 14 exact scheduler traces, actual HC calls in untimed audit, exact reference sequences in all 23 groups, and no timed JIT warnings. All diagnostic wrappers are restored before timing. Compare to the previous accepted 258 reference, on the same physical GPU and boot but not contemporaneously; do not claim causal kernel attribution or tail-latency statistics.
3. If any gate fails, preserve the partial or negative evidence and stop the dependent arm. No inference retry or reference modification. V5 Graph and upstream/general shape tuning remain separate work.

Local controllers: `tools/run_qwen4_hc_down_regression.py` and `tools/run_qwen4_hc_down_performance.py`. Artifact directories: `artifacts/hc-down-regression-v1/`, `artifacts/hc-down-performance-v1/`. The conditional controller waits only for the actual passing numerical status and independently recomputes validation before starting the second GPU worker under the same lock.

The separate [decode-only Graph preparation](HC_DOWN_GRAPH_PREPARATION.md) now has a CPU-tested policy-only overlay and exact expected 258 replay targets. Both HC Eager gates passed. The [HC Graph numerical gate](../benchmarks/performance-sm120/hc-down-graph-regression-v1/README.md) passed 583/583 calls, 1162/1162 exact outputs and 5037 actual replays on the same GPU/boot. Its [separate warmed performance arm](../benchmarks/performance-sm120/hc-down-graph-performance-v1/README.md) passed after independent validation. Bounded HC Graph 258 is accepted, with generation/mixed median throughput ratio 1.4501 versus HC Eager258 and 1.1474 versus original Off256 Eager (different execution modes).
