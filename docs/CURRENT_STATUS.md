# Current project state — 2026-12-10

## Status and scope

An independent inference-engineering and numerical reproducibility project, not a new model or a weight modification. Qwen4-35B-A3B on pinned vLLM 0.35.0rc1.dev273+g020d3b0e4 (torch 2.14.0+cu132), RTX PRO 6000 Blackwell SM120, checkpoint revision 849378c8db0d4537b7c6731738147378729d8920. BF16 weights/main KV, FP8 indexer KV, BF16 GDN convolution and FP32 recurrent state. Single device, TP/PP/DP=1, up to four requests and 16384 total context tokens, static 128-token prefill cap, nonfinal 64-token alignment, synchronous non-speculative execution. No prefix caching or preemption.

**Current best measured accepted bounded configuration:** strict threshold Top-K + HC down-only + scheduler budget 258 + FULL_DECODE_ONLY Graph. Strict Eager 258 separately passes both numerical and warmed gates. V3, V4/V5 and HC Eager/Graph are frozen historical references. No checkpoint weight or installed wheel changes.

The strict selector passed the [isolated recovery gate](../benchmarks/qsa-indexer-sm120/threshold-safe-probe-v1/README.md), [actual paged scorer gate](../benchmarks/qsa-indexer-sm120/threshold-paged-probe-v1/README.md), [joint fused prepare/attention gate](../benchmarks/qsa-indexer-sm120/threshold-joint-probe-v1/README.md) and [paired strict timing](../benchmarks/qsa-indexer-sm120/threshold-strict-benchmark-v1/README.md). The original threshold prototype's isolated median speedup was 2.16x Eager / 2.67x Graph; the strict implementation measured 1.68x / 2.15x against canonical stable sort. Two startup failures (import order and missing envs import) are preserved; neither executed inference. Corrected strict Eager and strict Graph each passed 583 calls and 1162/1162 exact outputs; their warmed gates each passed 70 timed calls and 217/217 sequences. The latest strict Graph observed median throughput is 102.23% of HC Graph and 117.39% of original Off Eager for generation/mixed. Small incremental gains are not causally established under sequential clock/thermal drift. All accepted scope guards remain, including no prefill/mixed graph capture or recoverable production error semantics.

## Milestones and evidence

| Stage | Verified result | Evidence |
|---|---|---|
| Initial negative controls | Original selection order 1217/3096 and set 2677/3096 exact despite 3096/3096 identical same-mode score rows; V2 mixed complete outputs only 18/32 | [Results](RESULTS.md) |
| GDN fixed gated norm | Actual-weight dynamic norm 12/32 vs fixed-one-row 32/32 exact, V3 532-call pass | [GDN](../benchmarks/gdn-sm120/README.md) |
| QSA and PLE integration | Fixed-2 attention, canonical selection 3096/3096 same-mode + 32/32 cross-mode; long joint 481/481 tensors and 59/59 legal-write checks; PLE 43/43 | [QSA indexer](../benchmarks/qsa-indexer-sm120/README.md), [PLE](../benchmarks/ple-sm120/README.md) |
| V4 Eager 256 | 583 calls, 1059/1059 exact V3 outputs | [Results](RESULTS.md) |
| V5 Graph 256 | 583 calls, 1162/1162 exact V4 outputs, 5037 real replays | [Results](RESULTS.md) |
| Component profiling | 60 observed steps, 23 exact pairs; HC combine-and-mix largest positive sampled interval delta | [Profile](../benchmarks/performance-sm120/component-profile-v1/README.md) |
| Budget 258 Eager | 14 exact traces, 217/217 sequences; 4K/16K four-way +11.02%/+7.38% throughput; 583-call 1162/1162 regression, 183 expanded-budget steps | [Performance](../benchmarks/performance-sm120/budget258-performance-v1/README.md), [Numerical](../benchmarks/performance-sm120/budget258-regression-v1/README.md) |
| HC down tile isolation | 1092 exact comparisons, then 1548/1548 integer-M sampled Eager and 60/60 real graph comparisons | [Tile](../benchmarks/performance-sm120/hc-tile-probe-v1/README.md), [Expanded](../benchmarks/performance-sm120/hc-down-exhaustive-v1/README.md) |
| HC Eager 258 | 583/583 calls, 1162/1162 exact, 579636 actual helper calls across 81 loaded modules; 70 timed, 217 exact | [Numerical](../benchmarks/performance-sm120/hc-down-regression-v1/README.md), [Performance](../benchmarks/performance-sm120/hc-down-performance-v1/README.md) |
| HC Graph 258 | 583/583, 1162/1162, 5037 actual replays, four real capture widths; 70 timed, 217 exact | [Numerical](../benchmarks/performance-sm120/hc-down-graph-regression-v1/README.md), [Performance](../benchmarks/performance-sm120/hc-down-graph-performance-v1/README.md) |
| Threshold Top-K | Isolated smoke and original selector timing PASS; strict recovery, 4064 paged rows, 45576 joint rows, 481 tensors and paired strict benchmark PASS | [Joint](../benchmarks/qsa-indexer-sm120/threshold-joint-probe-v1/README.md), [Strict timing](../benchmarks/qsa-indexer-sm120/threshold-strict-benchmark-v1/README.md) |
| Strict Eager 258 | 583 calls, 1162 exact, 79160 actual selector calls and 3716500 certified rows; 70 timed, 217 exact | [Numerical](../benchmarks/performance-sm120/threshold-regression-v3/README.md), [Performance](../benchmarks/performance-sm120/threshold-performance-v1/README.md) |
| Strict Graph 258 | 583 calls, 1162 exact against both references, 5037 real replays, 95400 replay certificate rows, zero recovery; 70 timed, 217 exact | [Numerical](../benchmarks/performance-sm120/threshold-graph-regression-v1/README.md), [Performance](../benchmarks/performance-sm120/threshold-graph-performance-v1/README.md) |

These denominators overlap and are not independent statistical trials. The full numerical gates compare generated IDs, finish reason and returned Top-20 finite binary64 logprobs, not every vocabulary logit. The original BI-off control is a valid negative control, not a quality ground truth: 183/909 first-token complete outputs and 0/32 mixed complete outputs match its own singleton reference. The observed BI/non-BI output differences must not be interpreted as improved or degraded accuracy without a task-quality study.

## Current accepted numerical coverage

The latest strict Eager and strict Graph retain the exact accepted 258 schedule: 7156 steps (1359 prefill, 760 mixed, 5037 decode), 183 steps exceeding budget 256, all 81 HC weight identities. Strict Eager observes 79160 selector calls and 3716500 certified fast rows, zero recovery and no legacy dispatch. Strict Graph captures ten actual strict selector calls and 81 HC helper calls at each width 1/2/3/4; all 5037 actual replays (2119/2090/71/757 by width) have 95400 valid replay-produced certificate rows, and Eager portions have 3621100 certified rows. Zero recovery or accounting failures. Nine maximum-context requests, 9540 replay query rows, 2863 competitive, 16 page-opening and 14 competitive-boundary rows. Only pure decode is captured; prefill and mixed remain Eager.

## Performance: eight same-device arms

All eight arms use the same December 10 physical G4 and boot, 14 profiles, two warmups and five timed repetitions each. Across all eight: 224 warmup calls and 560 timed calls. All BI arms have 23/23 invariant sequence groups; five later BI performance arms plus the original V4/V5 references are distinct measurements, not independent task trials. Zero timed JIT warnings. The original interrupted December 6 off-only result is separate, not pooled.

Aggregate output tokens/s, 64 forced output tokens per request:

| Profile | Off Eager 256 | V4 Eager 256 | V5 Graph 256 | V4 Eager 258 | HC Eager 258 | HC Graph 258 | Strict Eager 258 | Strict Graph 258 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| generate_128_b1 | 30.467 | 23.560 | 34.445 | 23.050 | 23.372 | 47.984 | 23.733 | 49.118 |
| generate_128_b2 | 59.362 | 45.156 | 64.950 | 44.536 | 44.889 | 87.527 | 45.921 | 90.582 |
| generate_128_b4 | 112.744 | 86.466 | 110.238 | 86.182 | 87.645 | 146.012 | 89.588 | 150.055 |
| generate_4096_b1 | 22.829 | 17.478 | 22.708 | 17.293 | 17.821 | 28.979 | 18.220 | 29.660 |
| generate_4096_b4 | 47.653 | 31.996 | 35.386 | 35.522 | 38.027 | 46.529 | 38.674 | 47.921 |
| generate_16320_b1 | 12.700 | 9.734 | 11.149 | 9.634 | 10.221 | 13.022 | 10.383 | 13.317 |
| generate_16320_b4 | 17.613 | 12.295 | 12.775 | 13.202 | 14.391 | 15.527 | 14.554 | 15.806 |
| mixed_128_8193 | 23.585 | 18.849 | 21.569 | 18.576 | 19.092 | 23.676 | 19.304 | 24.164 |

Unweighted median of per-profile throughput ratios to Off Eager 256:

| Mode | All 14 | Prefill 6 | Generation/mixed 8 |
|---|---:|---:|---:|
| Off Eager 256 | 100.00% | 100.00% | 100.00% |
| V4 Eager 256 | 76.28% | 75.70% | 76.60% |
| V5 Graph 256 | 78.43% | 75.33% | 94.62% |
| V4 Eager 258 | 75.37% | 74.82% | 75.70% |
| HC Eager 258 | 80.28% | 82.61% | 78.93% |
| HC Graph 258 | 92.90% | 82.20% | 114.74% |
| Strict Eager 258 | 81.46% | 83.68% | 80.48% |
| Strict Graph 258 | 95.15% | 84.03% | 117.39% |

One-output-token prefill profiles, aggregate input tokens / whole-call seconds (not isolated prefill kernel throughput):

| Prefill profile | Off Eager 256 input TPS | HC Graph 258 input TPS | Strict Graph 258 input TPS |
|---|---:|---:|---:|
| prefill_128_b1 | 2634.0 | 2193.4 | 2235.2 |
| prefill_1024_b1 | 5428.3 | 4279.0 | 4368.6 |
| prefill_1024_b4 | 5463.0 | 4383.8 | 4457.7 |
| prefill_4096_b1 | 5474.5 | 4495.0 | 4596.9 |
| prefill_4096_b4 | 5471.4 | 4502.8 | 4601.3 |
| prefill_16320_b1 | 5453.1 | 4520.3 | 4611.9 |

Strict Eager / HC Eager: median 101.56% overall, 101.11% prefill, 101.64% generation/mixed. Strict Graph / HC Graph: 102.23%, 102.06%, 102.36%. Strict Graph / strict Eager: 116.25%, 100.42%, 145.52%. Strict Graph / V5 Graph: 116.69%, 111.56%, 133.02%.

Seven of eight generation/mixed profiles exceed original Off Eager (4K four-way only 0.56%); 16K four-way remains below (89.74%). Prefill median 84.03% of original Off Eager. Off uses Eager (FlashInferExperts), BI uses TritonExperts. No Off Graph control, clock lock or interleaved measurements. No causal claim that BI alone accelerates the model, no tail guarantees or task accuracy, no logprobs/network/detokenization in timed trials. The strict error path is context-aborting, not recoverable per request. The ratio medians summarize different workload distributions, not pooled throughput.

## Remaining work and release readiness

1. Freeze both strict Eager and strict Graph accepted overlays and all historical references. Top-K phase complete within the declared bounded scope. Do not conflate error-triggered exact cutoff recovery with ordinary valid-input execution (zero recovery in full-model runs). If production recovery is needed, design a separate contract and test it.
2. The [current-reference reprofile](../benchmarks/performance-sm120/component-reprofile-v2/README.md) passed all 298 observations. In 31 strict/off exact pairs, MoE has the largest prefill/mixed positive interval delta (+6.51/+7.03 ms); HC down/up and GDN remain relevant in singleton Eager decode. The [actual-checkpoint MoE isolation](../benchmarks/performance-sm120/moe-actual-probe-v1/README.md) passed 27 real fixtures and 765/765 exact comparisons, but all four alternative routed tiles had median speedups below one. No routed tile replacement accepted. The [shared/router projection isolation](../benchmarks/performance-sm120/moe-projection-probe-v1/README.md) passed 108 actual projections and 3672/3672 exact comparisons. Both narrow gates select M16/N32/K64 (2.3525x/2.3020x median isolated speedup; every sampled fixture faster), other projection/routed tiles unchanged. The [expanded sampled-geometry and Graph gate](../benchmarks/performance-sm120/moe-gate-exhaustive-v1/README.md) passed 3096 Eager and 120 paired Graph replay comparisons; median isolated Graph speedups 4.7380x/4.7352x. The [scoped gate-only Eager numerical gate](../benchmarks/performance-sm120/moe-gate-regression-v1/README.md) passed all 583 calls, 1162 exact outputs, 80 actual gate identities, 572480 exact gate calls and 286240 same-logits routing recomputations. Warmed Eager arm completed and passed sequence/log gates; no demonstrated end-to-end speedup or Graph acceptance. Inclusive envelopes are not causal kernel timings. Add same-execution-mode BI-off Graph and alternating controls; measure task accuracy independently of invariance.
3. Expand unsupported features only through independent gates: MTP/speculation, prefix caching, preemption, longer contexts, padded/prefill/mixed graphs, higher concurrency and additional hardware/precisions. Keep fail-closed guards.
4. Public reproducibility: selected pinned vendor sources and patches, local source-overlay builders, raw numerical records, benchmark hashes, negative controls and independent validators are present. There is no configured CI workflow or standalone packaging/installer as of this inspection. Review upstream licensing/NOTICE and checkpoint terms, confirm current upstream overlap, add a clean-environment reproducibility path and review privacy/secrets before any publication. This is a release-readiness observation, not a legal compliance or security audit.
5. Operational reproducibility: raw logs and the original Phase 0 external records/runtime archive are not all committed; their digests are retained. Many recent full validators need the local artifacts and original logs. A fresh checkout does not reproduce all log checks alone. Current execution uses environment-specific remote controllers and pinned Linux paths. Model remains on the active G4 (33 safetensors), but cloud runtime is ephemeral. Drive backup remains deferred, so loss of the instance may require restore. The strict Eager/Graph numerical and warmed gates are complete. The separate current-reference reprofile is complete: 298 observations, 32/32 strict diagnostic output samples, 31 fresh strict/off exact pairs and 18 actual Graph replay pairs. Prior transport failure was recovered from an independently verified ready prefix. Three large raw reports losslessly gzip-archived, original digests and byte counts retained; local raw reports/logs remain available. The actual MoE probe is archived (numerical pass, tile performance negative); the shared/router projection probe passed and is archived; expanded narrow-gate isolation passed and is archived. The gate-only Eager numerical gate passed and is archived. Its separate warmed Eager arm is completed and archived in this release candidate; accepted strict Eager/Graph overlays remain frozen.

## Integrity

184 standard-library CPU unit tests currently pass (historical pytest/vLLM-dependent module is excluded; not a GPU substitute). 149 benchmark file digests (including the gate-only full-checkpoint Eager evidence) checked against both working bytes and Git evidence before finalization. Preserve the three external baseline digests separately. Repository contains the 32-source pinned vendor snapshot, reviewable overlays and negative evidence. See [reproduction](REGRESSION_GATE.md) and [test strategy](../tests/README.md). The documented scope, not an unrestricted production support assertion, defines the accepted gate.

## Alpha release boundary

The release candidate freezes strict Eager/Graph 258. The [MoE gate warmed result](../benchmarks/performance-sm120/moe-gate-performance-v1/README.md) is archived as a numerical pass without demonstrated end-to-end performance gain; it is not enabled in the recommended release. See [release reproduction](ALPHA_RELEASE.md) for the offline verification entry point and limitations.
