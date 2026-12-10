# Strict threshold HC258 warmed Graph — PASS, 2026-12-10

The complete bounded numerical and warmed gates pass. Same physical SM120 G4 and boot as the prior accepted HC Graph and strict Eager arms, with the frozen 14 profiles, 28 warmups and 70 timed calls. All 217 generated sequences across 23 groups exact, zero timed JIT warnings. The first warmup audits 504 actual decode replays and 7940 actual Eager strict calls covering 1536010 rows, all fast-valid, zero recovery. All original scheduler and cache checks pass. No retained diagnostic status buffers, replay certificate reads or diagnostic hooks during timed calls. The independent full Graph regression already verified 5037 actual replay steps and 95400 actual replay certificate rows.

Median aggregate output tokens/s over five timed calls per profile:

| Generation/mixed profile | HC Graph258 | Strict Eager258 | Strict Graph258 |
|---|---:|---:|---:|
| generate_128_b1 | 47.984 | 23.733 | 49.118 |
| generate_128_b2 | 87.527 | 45.921 | 90.582 |
| generate_128_b4 | 146.012 | 89.588 | 150.055 |
| generate_4096_b1 | 28.979 | 18.220 | 29.660 |
| generate_4096_b4 | 46.529 | 38.674 | 47.921 |
| generate_16320_b1 | 13.022 | 10.383 | 13.317 |
| generate_16320_b4 | 15.527 | 14.554 | 15.806 |
| mixed_128_8193 | 23.676 | 19.304 | 24.164 |

Unweighted median of per-profile output throughput ratios:

| Comparison | All 14 | Prefill 6 | Generation/mixed 8 |
|---|---:|---:|---:|
| Strict Graph / HC Graph | 102.23% | 102.06% | 102.36% |
| Strict Graph / Strict Eager | 116.25% | 100.42% | 145.52% |
| Strict Graph / V5 Graph | 116.69% | 111.56% | 133.02% |
| Strict Graph / Off256 Eager | 95.15% | 84.03% | 117.39% |

All 14 observed ratios against HC Graph exceed 1. Seven of eight generation/mixed profiles exceed Off Eager (4K four-way by only 0.56%); 16K four-way remains at 89.74%. None of six prefill profiles exceeds Off Eager. The reference and candidate were measured sequentially, not interleaved or clock-locked. Round-boundary SM clocks 2332–2422 MHz, 43–46 C versus prior HC Graph 2332–2400 MHz, 42–44 C. The small additional gains may partly reflect measurement drift. Off uses Eager and FlashInferExperts, while BI uses TritonExperts and a different scheduler budget. No causal BI acceleration, full-vocabulary parity, task accuracy, rare-recovery latency or production tail-latency claim.

The current best measured accepted bounded configuration is strict threshold + HC down + budget 258 + exact-shape decode-only Graph; strict Eager is separately accepted. Frozen V4/V5 and HC references are retained. Context-aborting CUDA assertion is experimental fail-closed error handling, not production request recovery. No new GPU experiment submitted by this archive step.

Raw journal, report and independent validation archived byte-for-byte. Original log remains in artifacts/threshold-graph-performance-v1. Revalidate with:

```
python tools/check_qwen4_threshold_graph_performance.py artifacts/threshold-graph-performance-v1 artifacts/threshold-graph-regression-v1 artifacts/threshold-performance-v1
```

See [numerical gate](../threshold-graph-regression-v1/README.md), [strict Eager](../threshold-performance-v1/README.md), [HC Graph reference](../hc-down-graph-performance-v1/README.md) and [current consolidated status](../../../docs/CURRENT_STATUS.md).
