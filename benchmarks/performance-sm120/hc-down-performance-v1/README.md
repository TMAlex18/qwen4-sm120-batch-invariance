# HC down-only Eager performance — PASS, 2026-12-10

Same SM120 physical GPU and boot as all prior December 10 performance arms. The bounded V4 Eager 258 numerical gate had already passed 583 calls and 1162 exact returned Top-20 outputs. This warmed arm uses the identical configuration except the explicit scoped HC down-only tile opt-in. No up-projection, scheduler, cache, Top-K, GDN or MoE change.

- 14 profiles, 28 warmups, 70 timed calls, 217/217 exact sequences across 23/23 groups; zero timed JIT warnings and no cached tokens or preemptions. All actual scheduler audit rows match accepted Eager 258. Untimed audits observe 92178 HC down calls (91040 merged, 1138 final), covering 12517902 rows.
- Independent checker rerun reproduced the recorded validation; report and original log hashes match the actual foreground journal.
- Sampled round-boundary SM clocks are 2332 MHz in both arms. Temperatures 38–44 C (HC) versus 39–44 C (reference). Clock and temperature are not controlled; arms are sequential, not contemporaneous.

| Profile | Off 256 | BI 256 | BI 258 | HC 258 | HC / BI 258 |
|---|---:|---:|---:|---:|---:|
| generate_128_b1 | 30.467 | 23.560 | 23.050 | 23.372 | 1.0140 |
| generate_128_b2 | 59.362 | 45.156 | 44.536 | 44.889 | 1.0079 |
| generate_128_b4 | 112.744 | 86.466 | 86.182 | 87.645 | 1.0170 |
| generate_4096_b1 | 22.829 | 17.478 | 17.293 | 17.821 | 1.0306 |
| generate_4096_b4 | 47.653 | 31.996 | 35.522 | 38.027 | 1.0705 |
| generate_16320_b1 | 12.700 | 9.734 | 9.634 | 10.221 | 1.0610 |
| generate_16320_b4 | 17.613 | 12.295 | 13.202 | 14.391 | 1.0901 |
| mixed_128_8193 | 23.585 | 18.849 | 18.576 | 19.092 | 1.0278 |

Values are median aggregate output tokens/s over five timed calls per profile, with the original forced generation protocol. Off256 comparisons combine configuration and numerical-path differences, so they are context, not isolated HC attribution.

Median of the per-profile HC/BI258 throughput ratios: 1.06575 (14 profiles), 1.10407 (six one-token prefill profiles), 1.02916 (eight generation/mixed profiles). All 14 observed ratios exceed 1; the smallest increases are below 1% and may reflect measurement noise. Against pristine Off256 the analogous medians are 0.80278, 0.82611 and 0.78931. The 4K/16K four-request cases reach 79.80%/81.71% of Off256. The 258 budget and HC improvements do not eliminate all BI cost. TTFT ratios improve in all 14 profiles versus BI258 (0.8935–0.9672); generation/mixed TPOT ratios are 0.9359–0.9959. The five-sample design does not support tail-latency or causal kernel guarantees.

The bounded HC Eager 258 variant is accepted within the frozen regression and performance scope. No claim for broader serving geometry, full-vocabulary equality or task accuracy. The separate HC Graph 258 numerical arm has started after successful independent validation of both Eager gates; the subsequent Graph warmed arm remains conditional. Original V4/V5 and installed runtime are unchanged.

## Evidence

Archived raw `bi_eager.json`, `journal.json`, `validation.json` and SHA256SUMS; original log remains in `artifacts/hc-down-performance-v1/` and is bound to the actual journal. Reproduce with:

```
python tools/check_qwen4_hc_down_performance.py artifacts/hc-down-performance-v1 artifacts/hc-down-regression-v1
```

See [full-model numerical gate](../hc-down-regression-v1/README.md), [prior 258 Eager gate](../budget258-performance-v1/README.md), and [original three-mode benchmark](../g4-r2-20261210/README.md).
