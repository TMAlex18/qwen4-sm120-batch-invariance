# Scheduler budget replay — 2026-12-10

CPU-only scheduling counterfactual, derived from the completed same-device warmed benchmark. This does not measure GPU performance or establish a new accepted serving configuration.

## Reproduction

Run from the repository root:

```powershell
python tools/audit_qwen4_scheduler_budget.py artifacts/scheduler-budget-replay-check.json
python -m unittest discover -s tests -p 'test_qwen4_scheduler_budget.py' -v
```

The tool reconstructs V4 from the pinned source, verifies the two original Eager reports against their actual journal and reproduces every archived warmup-0 scheduler step (14 profiles per mode). Both static and adaptive prefill-cap abstractions match all 28 original traces, or 56 exact replay checks. These two cases are not independent GPU experiments; the archive does not record the resolved adaptive flag. Counterfactuals use the existing unmodified V4 `limit_prefill` policy.

The abstraction covers at most four simultaneous requests with synchronous, uniform forced-length generation, no cache hits, speculation, preemption, transfer, allocation failures or external arrivals. It does not replace vLLM's full scheduler. The raw [replay report](qwen4_scheduler_budget_replay_v1.json) contains the observed and modeled phase counts, token-budget occupancy, histograms and trace digests. The source policy hash is recorded.

## Observed overhead and smallest modeled intervention

| Profile | Off total steps (actual) | BI 256 total (actual) | BI 258 total (modeled) | BI 256 mixed (actual) | BI 258 mixed (modeled) |
|---|---:|---:|---:|---:|---:|
| generate_128_b4 | 66 | 66 | 65 | 2 | 1 |
| generate_4096_b4 | 128 | 143 | 127 | 48 | 32 |
| generate_16320_b4 | 320 | 350 | 319 | 95 | 64 |

In the 4K four-way case, BI 256 mixed-step token-budget occupancy is 67.58%; in the 16K four-way case it is 67.23%. Under the 258 counterfactual these become 100.00% and 98.83%, respectively. These numbers describe scheduled tokens divided by available scheduler slots, **not GPU utilization or measured throughput**. The same total token counts are preserved across the counterfactuals, although the distribution across phases changes. Both cap models predict identical traces for these three profiles. The heterogeneous 128/8193 profile can differ between cap models when the budget increases, even though the total step counts match. Budget 257 does not improve any of the three four-way profiles; 260 gives the same step counts as 258 for them.

When two decoding requests consume two slots, the 256 budget cannot also accommodate two full 128-token prefill chunks. The 64-token alignment rule clips the second chunk. Budget 258 can accommodate all four pieces without changing that rule. Larger budget increases such as 320 or 384 alter more pure-prefill shapes; they are not the first controlled intervention.

## Next GPU gate

Start with V4 Eager, changing only `max_num_batched_tokens` from 256 to 258. Record the actual resolved scheduled-token budget and adaptive cap flag. Use the same device, frozen checkpoint/overlay, benchmark plan, warmup and trial protocol, and compare actual scheduler traces against the replay. Require no preemption or cache hits, all 23 repeated sequence groups exact and matching the archived 256 BI reference, zero timed-JIT warnings, actual route audit and comparable telemetry. If the sequence/shape/performance smoke passes, a separate complete returned-Top-20 regression is required before accepting the new configuration. No full-vocabulary or accuracy claim follows from sequence parity alone.

V5 Graph deliberately requires a 256-token budget; do not change its policy or use the 258 result as Graph evidence. A later Graph candidate must separately validate its capture/replay and numerical parity. The profiling suite has completed and validated both arms. The budget-258 Eager experiment has now been launched (worker `experiments/qwen4_budget258_performance_v1.py`, launcher `experiments/qwen4_budget258_foreground_v1.py`, controller `tools/run_qwen4_budget258_performance.py`, checker `tools/check_qwen4_budget258_performance.py`). It reuses the original 14-profile benchmark, changes only the explicit 256-to-258 budget, audits the resolved effective budget and cap mode, and checks all candidate sequences against the 23 archived BI sequence groups. It uses the earlier same-device 256 control, not a contemporaneous paired arm; disclose clock/thermal/time drift. Original workers and overlays are unchanged. Reports will be recovered under `artifacts/budget258-performance-v1/`. The [completed 258 performance gate](budget258-performance-v1/README.md) now matches the 14 predicted static-cap traces and all 217 generated sequences, with +11.02%/+7.38% observed throughput for the 4K/16K four-request profiles. The [separate full numerical regression](budget258-regression-v1/README.md) passed all 583 calls and 1162 exact comparisons. The bounded Eager configuration is accepted; V5 Graph remains at 256.
