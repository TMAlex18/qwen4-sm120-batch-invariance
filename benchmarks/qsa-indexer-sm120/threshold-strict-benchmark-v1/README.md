# Paired strict threshold selector benchmark — PASS, 2026-12-10

Same physical GPU/boot as the joint gate. Reuse the frozen 39-case observed-shape/synthetic-score plan and 11 small-width Graph cases. Three interleaved arms: stable-sort reference, original threshold, and full strict threshold including integer-key certificate/recovery and CUDA assertion. Five shuffled timing blocks of 30 calls (50 Graph replays), preallocated outputs, actual CUDA events. All 39/39 Eager and 11/11 Graph cases pass before/after exact CPU-oracle comparisons. Normal sampled inputs trigger zero strict fallback rows; no forced-fallback latency is claimed.

| Scope | Cases | Median stable-sort / strict latency | Cases faster than reference |
|---|---:|---:|---:|
| All Eager | 39 | 1.6836x | 39 |
| Prefill | 28 | 1.6658x | 28 |
| Decode Eager | 11 | 2.1452x | 11 |
| Decode Graph | 11 | 2.1484x | 11 |

The same-round strict/original-threshold latency ratio median is 1.2819. Sampled under-budget 1x4352 Graph: reference 87.599 us, original 34.848 us, strict 43.034 us. For 256x64 Eager: 70.705 / 16.197 / 26.878 us; 256x4096 competitive Eager: 121.328 / 97.163 / 115.287 us. Strict 256x4096 peak incremental allocated bytes 6584832 versus 17891328 reference. Normal path speedups do not measure rare recovery overhead. Shapes originate in earlier V4 profiling and values are synthetic; these are repeated-call event envelopes including launch gaps, not kernel-only or model throughput. No model quality or production recovery claim.

The actual strict implementation is byte-pinned to the passed recovery/joint gates. These data justify submitting a separate full-model Eager candidate, not accepting it. The actual stable-sort and HC references remain unchanged.

Archive contains journal, report, independent validation and SHA256SUMS. Original worker log remains in artifacts/qsa-threshold-strict-benchmark-v1. Reproduce with `python tools/check_qsa_threshold_strict_benchmark.py artifacts/qsa-threshold-strict-benchmark-v1`.
