# Budget 258 Eager performance — completed 2026-12-10

**PASS** for the declared scheduler/sequence/performance gate. The same physical G4 GPU and boot were used as the earlier three-mode baseline. The explicit V4 Eager configuration changes only `max_num_batched_tokens=256` to 258; the original V4 overlay and accepted worker are unchanged.

- 14/14 actual warmup scheduler traces exactly match the static-cap CPU counterfactual; resolved adaptive flag is false and max scheduled-token override is None (effective 258 verified in the real scheduler).
- 28 warmups, 70 timed calls; all 217/217 generated sequences match the 256 BI reference, spanning 23/23 groups. Zero timed-region JIT warnings, no cache hits or preemption.
- Results are independently recomputed from the complete report and original log; the journal's hashes match those bytes.

| Profile | 256 steps | 258 steps | 256 TPS | 258 TPS | Candidate/reference |
|---|---:|---:|---:|---:|---:|
| 128 / 4 / 64 | 66 | 65 | 86.466 | 86.182 | 99.67% |
| 4096 / 4 / 64 | 143 | 127 | 31.996 | 35.522 | 111.02% |
| 16320 / 4 / 64 | 350 | 319 | 12.295 | 13.202 | 107.38% |

The remaining profiles are near the earlier baseline; across all 14 profile ratios the unweighted output-throughput median is 99.08%. This is a targeted long-context four-request improvement, not an overall speedup. TTFT rises by approximately 3.57% and 2.27% in the 4K and 16K four-request profiles, while TPOT decreases by approximately 6.97% and 2.92%. Same-device sequential measurements are separated in time: clock and temperature are not controlled. Candidate round-boundary SM samples are 2332 MHz, 39–44 C; reference BI samples were 2332–2377 MHz, 40–44 C. Do not claim causality from this single noncontemporaneous comparison or tail-latency guarantees from five repetitions.

The full 583-call Top-20 regression is a separate gate, with direct comparison of all 1162 outputs to frozen V4 and the original internal invariance and route accounting checks. The [complete numerical regression](../budget258-regression-v1/README.md) subsequently passed all 583 calls and 1162 comparisons, with 183 actual steps above 256; the bounded Eager configuration is accepted. V5 Graph still requires 256; no Graph change or result is claimed.

## Evidence and reproduction

`journal.json`, `bi_eager.json`, `validation.json`, and `SHA256SUMS` are archived here. The original worker log remains under `artifacts/budget258-performance-v1/` and its digest is in the journal. Run `python tools/check_qwen4_budget258_performance.py artifacts/budget258-performance-v1` for independent validation. The complete numerical gate uses `tools/check_qwen4_budget258_regression.py` and the original frozen V4 plan. See [CPU replay](../SCHEDULER_BUDGET.md).
