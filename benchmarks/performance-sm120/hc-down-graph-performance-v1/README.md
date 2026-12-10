# HC down + 258-token decode-only Graph performance — PASS, 2026-12-10

Same physical SM120 G4 GPU and boot as the original December 10 benchmark. The complete HC Graph numerical gate previously passed 583 calls, all 1162 returned Top-20 comparisons and 5037 actual replays. This warmed run has 28 warmups, 70 timed calls, 217/217 exact generated sequences across 23/23 groups, zero timed JIT warnings, no cached tokens or preemptions. All 14 first-warmup scheduler traces match HC Eager 258, with 504 actual decode graph replays and 51354 HC down calls in the Eager path. Four exact capture widths. Diagnostic hooks are removed before timing.

| Profile | Off256 | V5 Graph256 | HC Eager258 | HC Graph258 |
|---|---:|---:|---:|---:|
| generate_128_b1 | 30.467 | 34.445 | 23.372 | 47.984 |
| generate_128_b2 | 59.362 | 64.950 | 44.889 | 87.527 |
| generate_128_b4 | 112.744 | 110.238 | 87.645 | 146.012 |
| generate_4096_b1 | 22.829 | 22.708 | 17.821 | 28.979 |
| generate_4096_b4 | 47.653 | 35.386 | 38.027 | 46.529 |
| generate_16320_b1 | 12.700 | 11.149 | 10.221 | 13.022 |
| generate_16320_b4 | 17.613 | 12.775 | 14.391 | 15.527 |
| mixed_128_8193 | 23.585 | 21.569 | 19.092 | 23.676 |

Values are median aggregate output tokens/s over five timed calls, same forced-length workload. Unweighted median of per-profile output-throughput ratios:

| Scope | HC Graph / HC Eager258 | HC Graph / V5 Graph256 | HC Graph / Off256 Eager |
|---|---:|---:|---:|
| All 14 | 115.13% | 114.22% | 92.90% |
| Generation/mixed (8) | 145.01% | 129.55% | 114.74% |
| Prefill (6) | 99.51% | 109.18% | 82.20% |

Six of eight generation/mixed profiles exceed the original off Eager throughput; 4K and 16K four-way remain below it. Prefill still costs approximately 18% relative to off Eager by median ratio. Graph-vs-Eager same HC config improves generation/mixed TPOT in every sampled profile (ratios 0.4758–0.8043). TTFT is essentially unchanged/slightly higher in the generation/mixed samples (0.9996–1.0235). Round-boundary SM clock samples 2332–2400 MHz and 42–44 C (Graph) vs 2332 MHz and 38–44 C (HC Eager). Not clock-locked or contemporaneous. Comparisons to Off256 combine graph, batch-invariance, arithmetic and scheduling differences; not proof that BI itself is faster. Five repetitions per profile do not establish tail-latency or causal attribution. No Off Graph control was run.

Bounded HC Graph 258 accepted within the frozen tested geometry, not arbitrary serving or full-vocabulary equality. Original V4/V5 unchanged. Next, isolate canonical Top-K optimization; preserve accepted HC Graph and Eager as reference. No change to existing arithmetic or installed runtime.

Archive contains actual journal, raw report and independent validation; original log retained locally under artifacts/hc-down-graph-performance-v1 and its digest is bound in journal. Reproduce:

```
python tools/check_qwen4_hc_down_graph_performance.py artifacts/hc-down-graph-performance-v1 artifacts/hc-down-graph-regression-v1 artifacts/hc-down-performance-v1
```

See [numerical gate](../hc-down-graph-regression-v1/README.md), [HC Eager performance](../hc-down-performance-v1/README.md), [original baseline](../g4-r2-20261210/README.md).
