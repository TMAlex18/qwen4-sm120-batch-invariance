# Complete warmed performance suite — 2026-12-10

**PASS**: 84 warmup calls and 210 timed calls, three modes on the same physical RTX PRO 6000 Blackwell Server Edition (SM120), same boot and pinned checkpoint/runtime. All three completed reports and the actual supervisor journal were recovered. Independent validation was repeated locally and matched the archived summary exactly. The interrupted December 6 arm is separate evidence, never mixed into these ratios.

## Evidence

- `supervisor.json`: completed actual journal, GPU UUID, boot ID, mode order and report/log digests.
- `off_eager.json`, `bi_eager.json`, `bi_graph.json`: complete raw numerical reports.
- `validation.json`: independent per-profile statistics, route checks, output-group agreement and timed-JIT checks.
- `SHA256SUMS`: exact archived report and journal bytes.

The three original worker logs remain in `artifacts/qwen4-warmed-performance-g4-r2-20261210/` (not committed, as with the earlier operational log). Their exact hashes are in the actual supervisor and independent validation. To reproduce the complete checker, use that local directory, or copy the matching original logs beside these archived reports in a scratch directory. No synthetic supervisor or log is substituted. The model was rehashed against the pinned lock: 54 files, 33 safetensors, five tokenizer-compat files, 113675731939 bytes.

## Method and observed results

Frozen [14-profile plan](../../full-model-bi/qwen4_warmed_performance_plan_v1.json), 28 warmup and 70 timed calls per mode. Same ordered workload and forced output lengths; no detokenization or logprob collection. Median output TPS is total output tokens divided by whole-call elapsed seconds (includes prefill). TTFT and mean TPOT are native engine request statistics. Graph is exact-shape decode-only, not full prefill capture.

| Profile | Off Eager TPS | BI Eager TPS | BI Graph TPS | Graph / off |
|---|---:|---:|---:|---:|
| 128 / 1 / 64 | 30.467 | 23.560 | 34.445 | 113.05% |
| 128 / 2 / 64 | 59.362 | 45.156 | 64.950 | 109.41% |
| 128 / 4 / 64 | 112.744 | 86.466 | 110.238 | 97.78% |
| 4096 / 1 / 64 | 22.829 | 17.478 | 22.708 | 99.47% |
| 4096 / 4 / 64 | 47.653 | 31.996 | 35.386 | 74.26% |
| 16320 / 1 / 64 | 12.700 | 9.734 | 11.149 | 87.79% |
| 16320 / 4 / 64 | 17.613 | 12.295 | 12.775 | 72.53% |
| 128 + 8193 / 2 / 64 | 23.585 | 18.849 | 21.569 | 91.45% |

Profile labels give input length, concurrency, forced generation length. Displayed values are rounded; use the raw validation for exact ratios.

Unweighted medians of per-profile throughput ratios (not pooled throughput):
- All 14: BI Eager / off 76.28%; BI Graph / off 78.43%; Graph / BI Eager 107.25%.
- Six one-token prefill profiles: BI Eager / off 75.70%; Graph / off 75.33%; Graph / BI Eager 99.74%.
- Eight generation/mixed profiles: BI Eager / off 76.60%; Graph / off 94.62%; Graph / BI Eager 121.02%. Median per-profile Graph / BI Eager TPOT ratio is 73.18%.

Within-mode exact output sequence groups: off 11/23, BI Eager 23/23, BI Graph 23/23. Cross-mode Graph versus BI Eager 23/23; off versus BI Eager 10/23. These are sequence comparisons for this benchmark, not full-vocabulary or task-accuracy tests. The full 583-call correctness gates remain the logprob evidence.

## Interpretation and limits

The actual log identifies pristine off Eager using FlashInferExperts for all 40 MoE layers, versus TritonExperts in both BI modes. Thus BI/off comparisons include the actual backend changes; do not attribute the entire cost to Top-K, fixed norm, or any other individual kernel. BI Graph versus BI Eager keeps the BI computation path and changes decode execution mode. Graph capture reported approximately 1 s and 0.06 GiB; early warmup JIT compilation was observed in Graph mode, with zero timed-region JIT warnings in all three modes.

Ten round-boundary samples per mode: off SM clocks 2325–2332 MHz and 37–43 C; BI Eager 2332–2377 MHz and 40–44 C; Graph 2332–2385 MHz and 41–44 C. These are sparse observations, not locked clocks. Independent sequential engine loads took 602.33/499.85/506.79 s including initialization (excluded from timed calls). Five trials per profile do not establish tail latency. This is an offline engine benchmark, not network service throughput, and the 16K/four-request scope and disabled MTP/prefix caching remain unchanged.

Prioritize component-level profiling of long-context/large-batch overhead and prefill, including the existing deterministic Top-K candidates and BI MoE backend. Keep V5 as the frozen correctness reference. Do not claim the small-batch Graph speedup versus off Eager generalizes to BI-off Graph or all serving workloads.
