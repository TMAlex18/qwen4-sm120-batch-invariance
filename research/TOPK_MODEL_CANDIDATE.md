# Scoped strict threshold full-model candidate — Eager 258

Status: candidate built, CPU contract tests passed. The first real Eager runner failed before inference (0 completed calls) because the newly added helper had not been imported before the full overlay provenance assertion. The [startup failure](../benchmarks/performance-sm120/threshold-regression-v1-startup-failure/README.md) is retained. The corrected V2 runner is submitted with the exact same overlay and configuration; no numerical claim yet. All existing accepted V4/V5 and HC Eager/Graph references remain frozen.

Patch 0011 extends accepted HC Eager 258 with three scoped source changes (policy, NVIDIA indexer, NVIDIA indexer ops) and the byte-exact strict threshold helper from the accepted isolated probes. The explicit `qwen4_sm120_bi_threshold=True` flag requires the main BI flag, the long-context flag, HC down enabled, static 128-token cap, effective budget 258 and all inherited Eager/single-device/precision/feature guards. Non-opt-in uses canonical stable sort as before; no global top-k replacement. The indexer carries the explicit flag into prefill/decode selection. Strict selection requires canonical geometry and at most 258 input rows; invalid domain aborts the experimental CUDA context.

Build into a new directory:
```
python tools/build_qwen4_threshold_candidate.py artifacts/qwen4-strict-threshold-overlay-v1 --patch patches/vllm/0011-qwen4-sm120-strict-threshold.patch --zip artifacts/qwen4-strict-threshold-overlay-v1.zip
```
Archive SHA-256 a33d5b3204fd4f80423685507f181ec731923385de100e4e05154da2b81ebd5b. Actual runtime installed source is not changed.

Prerequisites: the [joint gate](../benchmarks/qsa-indexer-sm120/threshold-joint-probe-v1/README.md), [strict selector timing](../benchmarks/qsa-indexer-sm120/threshold-strict-benchmark-v1/README.md) and accepted HC Eager full-model regression are independently recomputed before launch. Full real checkpoint workload reuses frozen 583 calls and exact 258 schedule. Require 1162/1162 token/finish/returned Top-20 parity versus HC Eager, preserve original V4/V3 numerical/accounting gates and 81 loaded HC module identities/weights, verify actual strict selector invocation counts and fast/recovery row counts against ten indexer layers and actual scheduled tokens; reject any legacy stable-sort path during recording. Report and raw records must match the actual journal hashes. No startup success or microbenchmark result substitutes for this gate.

Worker `experiments/qwen4_threshold_regression_v1.py`, checker `tools/check_qwen4_threshold_regression.py`, controller `tools/run_qwen4_threshold_regression.py`. Real output under artifacts/threshold-regression-v1. Foreground controller shares existing GPU lock. No Graph candidate or whole-model timing submitted yet. After the passing Eager gate, separately test warmed Eager and then exact-shape decode Graph (including actual strict capture/replay) before warmed Graph measurements.

V2 recovery worker `experiments/qwen4_threshold_regression_v2.py`, checker `tools/check_qwen4_threshold_regression_v2.py`, controller `tools/run_qwen4_threshold_regression_v2.py`. Distinct local `artifacts/threshold-regression-v2` and remote output directory. Only the new helper import order and traceback compile filename change; full provenance, route and numerical gates remain unchanged.


## V3 integration recovery

V2 passed the overlay import-provenance assertion, but the new indexer constructor referenced an unimported `envs` name and failed before any inference. The [second startup failure](../benchmarks/performance-sm120/threshold-regression-v2-startup-failure/README.md) is preserved separately. The V2 launcher also initially stopped at the existing ZIP filename guard; its resume verified exact staged bytes before execution. Neither failed run is a numerical measurement.

Patch 0012 adds only `import vllm.envs as envs` to the strict indexer source, changing no selector algorithm, kernel, config policy, or accepted reference. The V2 overlay builder checks the new global-name references with the Python symbol table against freshly reconstructed accepted HC sources; the negative control catches the original missing import. This is not a complete runtime verification. Rebuild with:

```
python tools/build_qwen4_threshold_candidate_v2.py artifacts/rebuild-threshold-v2 --patch artifacts/rebuild-threshold-v2.patch --zip artifacts/rebuild-threshold-v2.zip
```

Expected ZIP SHA-256 `34246f5f0f903c83c052cebbdb1850e8cde4f7f39657d5fae81fa197913d81d6`. V3 runner/checker/controller have their own output directory `artifacts/threshold-regression-v3/`, use the fixed overlay, and preserve all original gates. The full-model gate is not yet passed. No Graph or warmed model candidate launched in this recovery.

## Accepted V3 Eager numerical gate

The [actual complete V3 regression](../benchmarks/performance-sm120/threshold-regression-v3/README.md) passed 583 calls, 1162/1162 exact HC Eager outputs, all 7156 scheduler steps, 79160 actual strict helper calls and 3716500 certified rows with zero recovery and no legacy dispatch. HC weights and route coverage are unchanged. The separate warmed Eager arm is submitted through `tools/run_qwen4_threshold_performance.py`, using the frozen 14-profile plan and HC Eager 258 reference. Only the first warmup audits strict and HC routes; all hooks are restored before timed calls. Compare all 217 sequences across 23 groups, exact schedule, 70 samples, zero timed JIT and actual source/overlay identities. Sequential same-device measurement, no claim of a whole-model speedup yet. Graph remains a separate gate.

## Strict Eager warmed acceptance

The [warmed Eager report](../benchmarks/performance-sm120/threshold-performance-v1/README.md) passed 70/70 timed calls, 217/217 generated sequences, zero timed JIT and 1545420 actual audited strict rows with zero recovery. All 14 observed throughput ratios versus HC Eager258 exceed one, median 1.01557; no causal attribution under sequential clock/thermal drift. Bounded strict Eager accepted. The [strict Graph candidate](TOPK_GRAPH_CANDIDATE.md) is separately submitted; no new Graph acceptance or timing yet.

## Final bounded acceptance

Both strict Eager and strict Graph full-model numerical and warmed gates passed. The [latest warmed Graph result](../benchmarks/performance-sm120/threshold-graph-performance-v1/README.md) records 70/70 timed calls, 217/217 exact sequences, zero timed JIT, 504 actual first-warmup replays and 1536010 certified Eager audit rows, zero recovery. Latest Graph median observed throughput 102.23% versus HC Graph and 117.39% versus original Off Eager for generation/mixed. Sequential clocks differ; no causal attribution. All previous references are frozen. No subsequent GPU job submitted by the final archival step.
