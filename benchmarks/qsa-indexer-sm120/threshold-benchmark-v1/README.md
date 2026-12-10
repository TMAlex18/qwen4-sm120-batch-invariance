# Threshold Top-K warmed selector benchmark — PASS, 2026-12-10

Same SM120 G4 GPU and boot as the accepted HC Graph and preceding threshold smoke. Actual score geometries reconstructed from the 390 observed canonical calls in the V4 component profiler (16 distinct shapes); score values and visibility distributions are synthetic. No actual scorer, model load or end-to-end performance in this experiment.

All 39/39 cases pass exact CPU-oracle and stable-sort output checks and all certificates, before/after timing. All 11/11 small-width graph cases pass. Five shuffled blocks of 30 complete calls or 50 fixed-input graph replays. The complete threshold selector is faster in 39/39 Eager cases and 11/11 Graph cases in the observed measurements.

| Scope | Cases | Median reference/threshold latency |
|---|---:|---:|
| All Eager | 39 | 2.1555x |
| Prefill | 28 | 2.1030x |
| Decode Eager | 11 | 2.7671x |
| Decode Graph | 11 | 2.6731x |

Representative full selector event envelopes (us):

| Shape / visibility | Reference | Threshold | Diagnostic compaction only |
|---|---:|---:|---:|
| Graph 1 x 4352, under-budget | 87.596 | 34.836 | 4.057 |
| Graph 4 x 4352, under-budget | 106.040 | 34.879 | 4.061 |
| Eager 256 x 64, under-budget | 70.607 | 16.108 | 13.283 |
| Eager 256 x 4096, competitive | 121.361 | 98.665 | 13.607 |

Peak incremental PyTorch allocated bytes for Eager 1 x 4352: 205824 -> 40960; 256 x 4096: 17891328 -> 6584832. Outputs preallocated, one warmed call, not reserved or total device memory. The diagnostic compaction-only path receives an already-computed cutoff and is **not** a complete selector speedup. These CUDA event envelopes include launch gaps; fixed-input graph timing is separate from the previous changing-input smoke. No contemporaneous full-model speedup estimate is established.

Next: actual paged FP8 scorer gate, reusing the frozen canonical audit plus exact same-score reference and certificate comparison for every actual selector invocation; eight separate plain canonical controls. The new isolated worker is submitted; it does not change accepted HC Eager/Graph. Fused prepare/attention, Graph-safe rejection/fallback and complete model regression remain separate gates.

Archive contains actual journal, report and validation; original log in artifacts/qsa-threshold-benchmark-v1. Run `python tools/check_qsa_threshold_benchmark.py artifacts/qsa-threshold-benchmark-v1`. See [frozen plan](../qsa_threshold_bench_plan_v1.json) and [preparation](../../../research/TOPK_THRESHOLD_PREPARATION.md).
