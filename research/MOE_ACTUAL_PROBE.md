# Actual-checkpoint MoE isolation — V1

Status: submitted. Based on the [completed current-reference reprofile](../benchmarks/performance-sm120/component-reprofile-v2/README.md), prioritize MoE. The exact 18 prefill pairs show a +6.5058 ms median MoE envelope and positive differences in all pairs. Shared-expert auxiliary-stream envelopes also differ, but these measurements do not establish causality.

## Source observations and hypotheses

The pinned checkpoint text configuration has H=2048, 256 routed experts, 8 experts per token, routed/shared intermediate width 512, SiLU. The pinned unquantized Triton expert path uses fixed batch-invariant tiles; no shape entry for this SM120 geometry occurs in the inspected tuning table. The expected default is M64/N64/K32, GROUP_SIZE_M=8, SPLIT_K=1. This expected configuration must be observed in the real loaded expert calls before any candidate test. Assignment can choose naive per-route blocks when M*8*4 <=256, or expert-grouped alignment otherwise. Holding K and reduction fixed while changing the M/N tile is a hypothesis for reducing wasted work, not an invariance guarantee.

The Qwen4 MoE path defers the shared addition and can launch the shared expert on an auxiliary stream while routing and routed experts run on the main stream. Its shared gate/up and down projections use unquantized linear paths under BI. The original reprofile measured inclusive intervals, including launch gaps. Isolate these before choosing a candidate; do not add auxiliary-stream time directly to the main critical path.

## Frozen real fixtures

Use the actual accepted strict Eager 258 overlay with the original frozen generation workload. Capture hidden states, router logits, route weights/IDs, actual Triton expert output, and ungated shared output/gate from layers 0, 19 and 39, on nine previously profiled scheduler steps. Four actual workload calls must preserve exact accepted schedule and generated IDs.

| Workload | Selected step indices | Scheduled rows |
|---|---|---|
| generate_128_b1 | 0, 1 | 128, 1 |
| generate_128_b4 | 0, 1, 2, 64 | 256, 258, 4, 2 |
| mixed_128_8193 | 1, 64 | 129, 65 |
| prefill_16320_b1 | 63 | 192 |

Total 27 fixtures. Record hashes of actual loaded routed and shared weights and actual tensor inputs/outputs, and retain raw route IDs. Validate real class and source identities, single-device TP/EP1, BF16 weights, no quantization, LoRA, deferred expert finalize, remapping or other unsupported path. Live capture hooks are removed before isolated calls. No production backend switch or accepted overlay changes.

## Candidate matrix

Reference M64/N64/K32; candidate M32/N64, M16/N64, M32/N128, M16/N128, all K32, GROUP_SIZE_M=8 and SPLIT_K=1. Config override is scoped to isolated direct calls and restored immediately; actual full-model fixture capture is unmodified. Keep captured route IDs and weights fixed, use actual same-layer tensors, compare bytes to the captured full-batch reference on full batch, first/last singleton, reversed order, and selected subsets spanning 7/8/9 tokens when applicable. Check actual naive/grouped assignment and padded row count against CPU histogram. A tile must pass every partition of a fixture to enter its warmed measurements. Retain all failures and require complete baseline partition coverage. This is a sampled component gate, not full-model or general batch-invariance proof.

For eligible variants measure four shuffled blocks of ten calls with preallocated routed workspaces and CUDA event envelopes. Also compare exact-input routing, shared path, direct routed path, and explicit serial versus two-stream overlap. Split an untimed diagnostic call into assignment, two expert GEMMs, activation and reduce; separately record three shared projections. No Graph or whole-model performance claim. Repeated same-layer measurements can benefit from cache residency. The explicit overlap reconstruction bypasses modular runner overhead; it is not a serving patch.

## Run and acceptance

Worker `experiments/qwen4_moe_actual_probe_v1.py`, supervisor `experiments/qwen4_moe_actual_probe_foreground_v1.py`, controller `tools/run_qwen4_moe_actual_probe.py`, validator `tools/check_qwen4_moe_actual_probe.py`. The controller independently revalidates the completed three-arm reprofile; the foreground worker checks the same device/boot, original raw reports and logs, source pins, exact workload plan and accepted overlay under the exclusive GPU lock. Output in `artifacts/moe-actual-probe-v1/`. No duplicate inference retry; inspect partial evidence after any failure.

Only a candidate that is exact across all sampled fixtures is eligible for a subsequent extended numerical and warmed performance gate. No accepted new candidate yet.

## Actual result

[Completed archive](../benchmarks/performance-sm120/moe-actual-probe-v1/README.md): 27 actual fixtures, 765/765 exact across all five tiles and all same-input routing/shared/serial/overlap checks exact. All four candidate median reference/candidate latency ratios are below one (0.984855/0.959678/0.958042/0.958496). Despite substantial padded-row reductions, no overall routed tile optimization accepted. The [shared/router projection isolation](MOE_PROJECTION_PROBE.md) is separately submitted. Preserve all references.
