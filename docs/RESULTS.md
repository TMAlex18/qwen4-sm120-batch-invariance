# Results and evidence — 2026-12-10

## Executive summary

V5 is the frozen correctness reference lineage; HC Down 258 Eager/Graph now pass all bounded numerical and warmed performance gates. See [current project status](CURRENT_STATUS.md). The original V5 reference uses: Qwen4-35B-A3B, pinned SM120 runtime, BF16 weights/main KV, FP8 indexer, non-speculative synchronous chunked prefill, at most four requests and 16,384 context tokens. V4 Eager and V5 exact-shape decode-only Graph each pass the expanded 583-call regression. This is observed batch invariance for the declared workloads, not proof for arbitrary inputs or production settings.

## Versioned engineering results

| Version / experiment | Result |
|---|---|
| V1 startup | Engine rejected PLE BI capability; no inference |
| V2 short smoke | 50/50 non-reference outputs exact; no actual mixed GDN steps |
| V2 full gate | Frozen pass; mixed failed (23/32 token sequences, 18/32 complete outputs) |
| V3 fixed gated norm | 532-call pass; real mixed 32/32 complete outputs |
| Pristine short BI-off control | 532 calls, valid negative control |
| V4 long-context joint probe | 481/481 tensor checks; isolated synthetic projected inputs |
| V4 real-model smoke | 18 calls, 32/32 comparisons |
| V4 expanded gate | 583 calls, all declared comparisons; 1059/1059 V3 parity |
| V5 decode-only Graph smoke | 28 calls, 62/62 Eager parity, 1512 actual replays |
| V5 complete gate | 583 calls, 1162/1162 Eager parity, 5037 actual replays |

Historical launch records remain unchanged.

## End-to-end correctness

| Comparison or coverage | Result |
|---|---:|
| V4 frozen first-token comparisons | 909/909 |
| V4 frozen multi-token comparisons | 112/112 |
| V4 repeated conditions | 140/140 |
| V4 original mixed-step comparisons | 32/32 |
| V4 new long-context comparisons | 88/88 |
| V4 versus all V3 outputs | 1059/1059 |
| V5 versus all V4 outputs | 1162/1162 (1021 frozen, 38 original mixed, 103 new long) |
| V4 / V5 scheduler phases (each) | 1364 prefill, 5037 decode, 830 mixed |
| V4 canonical selection rows summed across ten indexer layers | 3716500 |
| V4 competitive logical query rows | 191405 |
| V4 fixed norm invocations | 216930 |
| V5 decode graph replay widths 1/2/3/4 | 2154 / 2126 / 10 / 747 |
| V5 competitive graph query rows | 2809 |
| V5 graph page-opening / budget-boundary rows | 16 / 13 |
| Maximum visible compressed groups (V4/V5) | 4095 |
| Requests reaching prompt + output length 16384 (per mode) | 9 |
| Actual route checks (per mode) | 583/583 |
| Accounting failures | 0 |

These denominators describe different, sometimes overlapping comparisons; do not sum them as independent tests. The final token of a generation need not be fed back through the model, so the maximum visible groups at the final executed step can be 4095 even when prompt + output length is 16384. Graph replay is observed at the real graph manager, not inferred from configuration. Eager-only Python counters are not counted as replayed kernel invocations.

## Mechanism-level evidence

**GDN:** aligned FLA partitions passed 7/7, while unaligned negative controls passed 0/14. Actual split core and patched metadata integration passed 43/43 rows. A V2 mixed-step activation trace identified first observed differences at zero-based GDN layers 37 and 12 in the gated norm. A separate actual-weight synthetic experiment reproduced the tile-dependent difference: original dynamic norm 12/32 versus fixed-one-row 32/32 exact against singleton. The fixed-one-row candidate passed V3 full regression. This is stronger evidence than a startup or text-level check, but does not establish full-vocabulary equality.

**QSA:** fixed-2 BF16 split-K passed synthetic multipage and cross-configuration comparisons, with actual kernel graph replay tests. Competitive FP8 indexer scoring matched 3096/3096 same-mode rows, while original selected sets matched only 2677/3096 and order 1217/3096. All selections were score-optimal; capture-vs-uninstrumented selection controls also failed, so original selection is not an invariant oracle. Canonical stable sort passed 3096/3096 set/order comparisons and 32/32 cross-mode rows, checked by an independent lexicographic reference. The fused metadata/prepare/selection/attention integration passed 51/51 batch, 5/5 final partition and 3/3 history partition comparisons (481/481 tensors; 59/59 legal-write isolation checks); six sampled attention references had maximum relative L2 0.0028452356.

**PLE:** actual synthetic metadata/gate/conv integration passed 43/43 batch rows, 7/7 partition/mode-switch comparisons and 4/4 independent state-window references. The scoped backend is exercised by the full-model gate.

## Negative controls and numerical compatibility

The same-configuration pristine short-context control (532 calls) is distinct from the original Phase 0 baseline, which used different MTP/prefix-cache settings.

| Comparison against each mode's own singleton reference | BI-off | V3 |
|---|---:|---:|
| First-token IDs | 871/909 | 909/909 |
| First-token complete Top-20 outputs | 183/909 | 909/909 |
| Multi-token sequences | 64/112 | 112/112 |
| Multi-token complete outputs | 16/112 | 112/112 |
| Mixed sequences | 9/32 | 32/32 |
| Mixed complete outputs | 0/32 | 32/32 |

Cross-mode V3 vs pristine: 868/909 first-token IDs, 174/183 singleton first-token IDs, 58/112 longer sequences, and 13/38 mixed sequences match. Invariance is not numerical equivalence to the pristine path and is not task-accuracy evidence. V3 also changes some V2 singleton outputs. Do not report these differences as either quality improvement or degradation without an accuracy study.

## Performance status

The December 10 foreground restart completed all three arms on one G4 (84 warmup calls, 210 timed calls), and the complete suite passed independent validation twice. All 23 generation groups are internally exact for each BI mode and exact across BI Eager/Graph; pristine off Eager is exact in 11/23 groups. Zero timed-region JIT warnings. Across the 14 profiles, the median BI Eager/off throughput ratio is 76.28%; across eight generation/mixed profiles the median Graph/off ratio is 94.62%, Graph/BI Eager ratio 121.02%, and Graph/BI Eager TPOT ratio 73.18%. Six prefill-only profiles show essentially unchanged Graph versus BI Eager throughput (median ratio 99.74%). Off Eager uses FlashInferExperts; both BI modes use TritonExperts, so BI/off includes backend differences. These are unweighted medians of profile ratios, not pooled throughput; no claim of isolated kernel cost or task accuracy. See [complete performance archive](../benchmarks/performance-sm120/g4-r2-20261210/README.md). The earlier interrupted off-only arm remains separate evidence.

## Diagnostic profiling status

The same-device component profiling gate completed on December 10: 60 observed steps and 23 exact pairs, independently validated. HyperConnection combine-and-mix shows median paired interval ratios of 3.33x prefill and 2.10x decode, with median absolute deltas of +9.23/+8.66 ms. Top-K is also a relative hotspot, whereas the fixed gated norm and MoE are not the largest positive deltas in these samples. Inclusive event intervals can nest and include launch gaps; no isolated kernel cost is established. The CPU replay motivated the [completed 258-token Eager performance gate](../benchmarks/performance-sm120/budget258-performance-v1/README.md): exact 14/14 traces and 217/217 sequences; targeted 4K/16K four-request throughput improvement +11.02%/+7.38% versus an earlier same-device 256 control. The [full Top-20 regression](../benchmarks/performance-sm120/budget258-regression-v1/README.md) completed 583/583 calls, 1162/1162 exact V4 outputs, 183 actual expanded-budget steps; 258 is accepted within the bounded Eager scope only. The [HC tile probe](../benchmarks/performance-sm120/hc-tile-probe-v1/README.md) passed all 1092 exact comparisons. Fixed M16/N64/K64 down projection offers at least 3.14x/4.51x observed isolated speedups (merged/final); this is not full-model performance or tile integration acceptance. See [profiling evidence](../benchmarks/performance-sm120/component-profile-v1/README.md) and [budget replay](../benchmarks/performance-sm120/SCHEDULER_BUDGET.md).

The [HC down-only full-model Eager gate](../benchmarks/performance-sm120/hc-down-regression-v1/README.md) passed 583/583 calls and all 1162 returned Top-20 output comparisons against accepted 258 Eager. Actual 579636 helper invocations cover all 81 HC modules, with matching loaded fixture weights and zero padding. The [HC Eager warmed gate](../benchmarks/performance-sm120/hc-down-performance-v1/README.md) also passed, with median per-profile throughput ratios +6.57% overall, +10.41% prefill and +2.92% generation/mixed versus accepted BI258. All 217 generated sequences match. Sequential same-device measurement limits apply. The bounded HC Eager scope is accepted. The [HC Graph numerical gate](../benchmarks/performance-sm120/hc-down-graph-regression-v1/README.md) passed 583 calls, 1162 exact outputs, four exact capture widths and 5037 actual replays, with no accounting failures. The [warmed HC Graph performance gate](../benchmarks/performance-sm120/hc-down-graph-performance-v1/README.md) passed: 70/70 timed calls, 217 exact sequences and zero timed JIT. Relative median throughput 115.13% of HC Eager258 overall and 145.01% for generation/mixed; 92.90% and 114.74% respectively of original BI-off Eager256. The off control is Eager, not Graph; no claim that BI itself is faster. Bounded HC Graph accepted.

The strict threshold selector subsequently passed both complete [Eager](../benchmarks/performance-sm120/threshold-regression-v3/README.md) and [Graph](../benchmarks/performance-sm120/threshold-graph-regression-v1/README.md) numerical gates, each 583 calls and 1162/1162 exact returned outputs. Actual 95400 Graph replay certificate rows and 3621100 Eager certificate rows are fast-valid, zero recovery. Both warmed arms pass 70/70 timed and 217/217 exact sequences. The [latest strict Graph performance](../benchmarks/performance-sm120/threshold-graph-performance-v1/README.md) reaches median 102.23% versus HC Graph overall and 117.39% versus original Off Eager generation/mixed. All eight performance arms and limits are consolidated in [current status](CURRENT_STATUS.md). Strict Graph 258 is now the latest measured accepted bounded configuration, not a production readiness or task-accuracy claim.

## Evidence map

| Evidence | Archive |
|---|---|
| Original baseline and external file hashes | [baseline](../benchmarks/baseline/) |
| QSA kernels, fixed dispatch and replay | [qsa-sm120](../benchmarks/qsa-sm120/README.md) |
| GDN recurrence, mixed core and norm | [gdn-sm120](../benchmarks/gdn-sm120/README.md) |
| PLE state and partition checks | [ple-sm120](../benchmarks/ple-sm120/README.md) |
| Indexer competitive selection and joint integration | [qsa-indexer-sm120](../benchmarks/qsa-indexer-sm120/README.md) |
| Full-model reports, raw numerical JSONL, validators, plans | [full-model-bi](../benchmarks/full-model-bi/README.md) |
| Complete warmed three-mode suite and earlier interrupted baseline | [performance-sm120](../benchmarks/performance-sm120/README.md) |

All 49 prior in-repository benchmark SHA-256 entries were reverified before this documentation update. The two Phase 0 JSONL files and runtime archive are stored outside this repository, and their three pinned digests were separately verified in the external private archive workspace. The new performance report and validation summary have their own manifest. The vendor snapshot's 32 listed Python files and byte count match the local snapshot manifest. See [reproduction](REGRESSION_GATE.md).

## Boundaries

No universal guarantee over all batch sizes, every internal activation, full-vocabulary logits, task accuracy, MTP, prefix cache, preemption, contexts above 16K, or production serving. All real-model evidence uses the pinned checkpoint, hardware and configuration. Synthetic tests isolate mechanisms; they do not replace real-checkpoint tests. Source guards intentionally fail closed, and results should not be generalized to other architectures or precisions.
