# Opt-in MoE narrow gates — model candidate V1

Status: built and full-checkpoint Eager regression submitted, not accepted.

Prerequisites: [actual shared/router projection gate](../benchmarks/performance-sm120/moe-projection-probe-v1/README.md), 3672 exact, and [expanded narrow-gate gate](../benchmarks/performance-sm120/moe-gate-exhaustive-v1/README.md), 3096 exact Eager and 120 exact paired Graph replay cases. Isolated Eager median speedups 2.3525x shared gate / 2.3020x router gate; direct Graph replay envelopes 4.7380x/4.7352x. These are not whole-model speedups.

## Candidate

Patch 0014 on the accepted strict Eager258 overlay. Explicit flag `qwen4_sm120_bi_moe_gate=True` requires the main BI, long-context, HC-down and strict-threshold opt-ins, all existing bounded scope guards and exact unquantized Qwen4 MoE geometry (H2048, E256, top8, routed/shared intermediate512, SiLU). No EP, EPLB or ubatching. SM120 and actual two gate instances checked at construction. In Qwen4ExpSparseMoeBlock, only the original GateLinear and ReplicatedLinear instances for router and shared expert gate receive an explicit private marker. Shared gate identity must be the actual shared MLP gate. Weight shape/dtype/layout, exact unquantized method and TP1 checked. The existing UnquantizedLinearMethod.apply branches only on this marker, then invokes the same pinned persistent BF16 kernel with M16/N32/K64, group8, four warps and three stages. Fail closed for marked unsupported geometry. Other linears use the unchanged previous dispatch (plus the marker lookup); no global tuning-table, router, routed expert, shared up/down, stream policy, activation, reduction, weight, or loader change. Existing accepted overlays are frozen.

Two pinned vendor dependencies (model.py and linear.py) become overlay files; policy changes, 14 other inherited files unchanged. Extra six MoE/router dependencies pinned. Installed wheel unmodified.

```
python tools/build_qwen4_moe_gate_candidate.py artifacts/qwen4-moe-gate-overlay-v1 --patch patches/vllm/0014-qwen4-sm120-moe-gates.patch --zip artifacts/qwen4-moe-gate-overlay-v1.zip
```

ZIP SHA-256 `1240de138f4aa8378979b7908e4bc867092d96a2d446952f440ea9e7475a0d64`. Policy `5c11c8f9004a81fd490da47c2abaef84848380627f3a60da5029159e1917973c`, model `e1423ce858b75d2a40f49d7ec851265684bcfe743bdeab0006b1da949f57b8c5`, linear `d90273bf372b4ff5b586f4536bf6ad666aa85be118815f8a69d2542c34ffd8d9`.

## Full model gate

Frozen 583-call/1162-output exact strict Eager258 workload, full original V4 gate, exact 7156 scheduler steps, HC weights/routes, strict Top-K routes. In recorded inference, audit each actual gate output against the same-input original linear_batch_invariant reference (with actual reference config verified); compare bytes. Independently recompute actual same-logits top8 routing via the pinned FusedTopKRouter computation and compare both FP32 weights and integer IDs byte-for-byte. This is not a comparison against archived prior per-route activations, which are unavailable. Audit all 80 distinct gate identities (40 layers times two gates) and exact prior six sampled weight hashes. Require 286240 calls per gate and 14866000 rows per gate, and the same actual route counts. Diagnostic recomputation/synchronization is intentionally excluded from future warmed timing. All original numerical/route checks remain. No Graph candidate or warmed model arm accepted yet.

Worker `experiments/qwen4_moe_gate_regression_v1.py`, checker `tools/check_qwen4_moe_gate_regression.py`, controller `tools/run_qwen4_moe_gate_regression.py`. Independent prior gates and remote hashes checked under the existing exclusive GPU lock, stage distinct candidate bytes. Output `artifacts/moe-gate-regression-v1/`. No duplicate retry or reference overwrite. After a passing real Eager gate, run warmed Eager against strict Eager258, then separately build/validate exact-shape decode Graph and warmed Graph, accounting for any marker lookup overhead on other linear paths.

## Actual numerical PASS; warmed Eager submitted

The [full-checkpoint numerical gate](../benchmarks/performance-sm120/moe-gate-regression-v1/README.md) passed 583 calls, 1162 exact outputs, 7156 exact steps, 80 loaded gate identities, 286240 exact calls and 14866000 rows per gate, and 286240 same-logits routing recomputations. All strict/HC checks retained, zero strict fallback. The raw evidence is archived. The separate warmed arm uses `experiments/qwen4_moe_gate_performance_v1.py`, `tools/check_qwen4_moe_gate_performance.py` and `tools/run_qwen4_moe_gate_performance.py` with the same accepted numerical overlay, 14 profiles/28 warmups/70 timed calls. First warmup audits HC, threshold and actual gate/router call counts; all hooks restored before timed calls, no gate or routing recomputation in timed trials. Compare 217 generated sequences and exact first-warmup schedule against the frozen strict Eager258 arm. Same GPU/boot, sequential measurements, not clock-locked or interleaved. No end-to-end speedup claimed yet; Graph candidate remains pending.
