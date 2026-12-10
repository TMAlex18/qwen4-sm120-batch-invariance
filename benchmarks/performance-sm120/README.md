# Warmed performance — recovered partial baseline (2026-12-06)

**Historical status: interrupted, not a complete three-mode benchmark.** The later [December 10 same-device suite](g4-r2-20261210/README.md) completed and passed all three arms. This December 6 report remains separate evidence.

The first arm, pristine BI-off Eager, completed normally and passed the individual-mode validator. The last observed remote supervisor status showed V4 BI Eager loading and V5 BI Graph not started. The G4 session was subsequently absent from the service's active-session list. No later BI-on results were recovered; the cause of reclamation is unknown.

## Archived evidence

- `off_eager.json`: original complete raw mode report, 28 warmup and 70 timed calls, SHA-256 identical to the supervisor-recorded digest.
- `off_eager_validation.json`: independently recomputed statistics and route audits, native request metrics, GPU telemetry and log-check summary; provenance explicitly identifies the incomplete suite.
- `SHA256SUMS`: both files.
- Frozen plan: [qwen4_warmed_performance_plan_v1.json](../full-model-bi/qwen4_warmed_performance_plan_v1.json).

The original worker log is preserved locally in `artifacts/performance-v1/off_eager.log`, not committed as a raw operational log. Its SHA-256 is `e029cb1bfd06f7cc6bc0e6ffd9658b00d522151b3b0d7601bb642e266398b355`; the validator found zero timed JIT warnings. The report digest is `bd37b313a939e3c439a15d2db97cde2b6a8bcb4de7fc6f890199ddef67cba81a`. The last supervisor observation remains local; no synthetic completed supervisor is substituted.

## Method

Same pinned BF16/FP8-indexer model and 16K engine scope as V4. Fourteen profiles, five timed trials per profile, two full warmup rounds; fixed randomized trial order, no extra audit hooks during timing. Input IDs are synthetic and generation length is forced. Native TTFT and TPOT use vLLM request statistics. Wall timings cover offline generation including prefill, not loading, network or detokenization/logprob work. Temperature and clock values are sparse round-boundary samples (44–48 C and 2422 MHz SM at all timed-round samples), not continuous clock control.

Selected results (medians; output TPS is aggregate output tokens / whole-call seconds):

| Input / concurrency / generation | Output TPS | TTFT (ms) | TPOT (ms) |
|---|---:|---:|---:|
| 128 / 1 / 64 | 30.863 | 47.076 | 32.168 |
| 128 / 2 / 64 | 59.251 | 47.945 | 33.527 |
| 128 / 4 / 64 | 112.384 | 76.418 | 33.909 |
| 4096 / 1 / 64 | 23.002 | 744.333 | 32.311 |
| 4096 / 4 / 64 | 47.689 | 2314.015 | 38.463 |
| 16320 / 1 / 64 | 12.741 | 2968.591 | 32.430 |
| 16320 / 4 / 64 | 17.641 | 9030.471 | 43.256 |
| 128 + 8193 / 2 / 64 | 23.617 | 1678.068 | 41.932 |

For one-output-token prefill-dominant profiles, the reported input throughput is input tokens divided by whole-call elapsed time, not isolated kernel throughput. Request-level latency medians and per-trial aggregate throughput medians are different statistics. Full 14-profile metrics, ranges and raw observations are in the archive. BI-off output sequence repeatability across prompt/length groups was 12/23, including variation across companion workloads; not a task-accuracy result.

## Recovery and continuation

Repeat the complete three-arm benchmark on the same replacement instance for a comparable result. Keep this recovered report as cross-instance reference evidence; do not combine it with two new-device arms and call the result controlled. Use active foreground notebook computation and retrieve completed reports after each arm. A detached process running on the GPU may not keep the notebook kernel busy; this is a hypothesis, not an established explanation of reclamation. Use the existing bounded worker, plan generator and validator, with new unique output paths and explicit source checks.

The complete-suite validator intentionally requires a completed supervisor and all three reports. The individual-mode validation may be rerun from the repository root with the archived report, the V4 builder and (when available) the original local worker log; see [regression gate](../../docs/REGRESSION_GATE.md). No BI cost, Graph speedup or performance gate is claimed here.
