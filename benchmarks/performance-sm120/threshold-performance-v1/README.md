# Strict threshold HC Eager 258 warmed performance — PASS

Same physical SM120 G4 GPU and boot as the accepted HC Eager 258 reference. The separate full-model numerical gate already passed 583 calls, 1162/1162 exact returned Top-20 outputs and 3716500 actual strict selector rows. This warmed experiment reuses the 14-profile workload, 28 warmups and 70 timed calls. All 217 generated sequences across 23 groups match, zero timed JIT warnings, and all first-warmup scheduler traces match the prior HC Eager arm. Untimed audit: 12980 actual strict calls, 1545420 certified rows, zero recovery and no legacy dispatch. Diagnostic hooks removed before timed trials.

| Generation/mixed profile | HC Eager258 | Strict threshold Eager258 | Ratio |
|---|---:|---:|---:|
| generate_128_b1 | 23.372 | 23.733 | 1.01546 |
| generate_128_b2 | 44.889 | 45.921 | 1.02299 |
| generate_128_b4 | 87.645 | 89.588 | 1.02216 |
| generate_4096_b1 | 17.821 | 18.220 | 1.02239 |
| generate_4096_b4 | 38.027 | 38.674 | 1.01701 |
| generate_16320_b1 | 10.221 | 10.383 | 1.01582 |
| generate_16320_b4 | 14.391 | 14.554 | 1.01135 |
| mixed_128_8193 | 19.092 | 19.304 | 1.01109 |

Median aggregate output tokens/s over five calls per profile. Unweighted median of per-profile ratios to accepted HC Eager258: 1.015570 overall, 1.011082 prefill, 1.016416 generation/mixed. All 14 observed throughput ratios exceed 1, but the magnitude is small and may partly reflect sequential measurement drift. Relative to original Off256 Eager, medians are 0.814565 overall, 0.836810 prefill and 0.804839 generation/mixed. This is not an isolated BI penalty or a causal estimate of Top-K gains. Round-boundary sampled SM clocks 2332–2422 MHz and temperatures 39–44 C versus 2332 MHz and 38–44 C for HC Eager258; not locked or contemporaneous. No rare-fallback latency, production latency or task-quality claim.

The bounded strict Eager 258 numerical and warmed gates are accepted. The Graph candidate is separately submitted; no Graph correctness/performance claim from this arm. Original HC Graph remains the accepted Graph reference. The strict CUDA assertion still invalidates the context on unsupported input; not recoverable serving semantics.

Raw journal, report and validation archived. Original log retained in artifacts/threshold-performance-v1. Revalidate with `python tools/check_qwen4_threshold_performance.py artifacts/threshold-performance-v1 artifacts/threshold-regression-v3`. See [numerical gate](../threshold-regression-v3/README.md) and [HC Eager reference](../hc-down-performance-v1/README.md).
