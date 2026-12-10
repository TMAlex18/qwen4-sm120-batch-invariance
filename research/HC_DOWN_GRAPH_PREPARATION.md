# HC down + budget 258 decode-only CUDA Graph — provisional preparation

The [full-model Graph numerical gate](../benchmarks/performance-sm120/hc-down-graph-regression-v1/README.md) passed 583 calls, all 1162 exact outputs and 5037 actual graph replays. The [warmed Graph performance gate](../benchmarks/performance-sm120/hc-down-graph-performance-v1/README.md) passed 70 timed calls, 217 exact sequences and zero timed JIT warnings. The bounded Graph variant is accepted. Keep frozen V4/V5 and the numerically accepted HC Eager candidate unchanged. The [independent HC Eager 583-call numerical gate](../benchmarks/performance-sm120/hc-down-regression-v1/README.md) and [warmed Eager performance gate](../benchmarks/performance-sm120/hc-down-performance-v1/README.md) have passed; the actual Graph numerical worker completed on the same G4.

## Controlled candidate

The builder `tools/build_qwen4_hc_down_graph_candidate.py` reconstructs the HC Eager overlay and changes only its policy. The pinned HC implementation and six source dependencies stay identical. A separate explicit Graph opt-in requires HC down enabled, main BI/long context flags, Eager disabled, compilation NONE, FULL_DECODE_ONLY, no prefill captures, exact decode request capture sizes [1,2,3,4], maximum four requests, budget 258, static cap 128, and existing single-device/cache/quantization/geometry constraints. Non-Graph Eager remains supported within the previous scope. This overlay is deliberately not a replacement for the original V5 256 policy.

```
python tools/build_qwen4_hc_down_graph_candidate.py artifacts/qwen4-hc-down-graph-overlay-v1 --patch patches/vllm/0010-qwen4-sm120-hc-down-graph258.patch --zip artifacts/qwen4-hc-down-graph-overlay-v1.zip
```

Provisional archive SHA-256: `cb06699d5a8ab7b953030f69648ccac240b82c9f8471aee9068712fb412cfc84`. Policy SHA-256: `a4ed2542636ade6835bab28e117f7798f44c9990f092e34d7aae312283a0597c`.

## Reference workload and expected coverage

The frozen 583-call plan retains all 1162 binary output fingerprints, derived from the completed budget-258 Eager report and records, and independently checked against V4. The builder `tools/build_qwen4_hc_down_graph_plan.py` checks source hashes, actual journal status, accepted numerical summary and complete output comparisons before generating:
- [Graph workload](../benchmarks/full-model-bi/qwen4_hc_down_graph258_plan_v1.json)
- [Exact expected replay coverage](../benchmarks/full-model-bi/qwen4_hc_down_graph258_expected_v1.json)

The expected replay coverage is computed from **actual Eager 258 scheduler rows**. It is not measured Graph data. The actual candidate Eager result must match the entire frozen schedule and all returned outputs before these targets may be used.

| Expected step kind | Count |
|---|---:|
| Eager prefill | 1359 |
| Eager mixed | 760 |
| Pure decode graph replay | 5037 |
| Width 1 replay | 2119 |
| Width 2 replay | 2090 |
| Width 3 replay | 71 |
| Width 4 replay | 757 |

Expected graph rows 9540, competitive rows 2863, page-opening rows 16, competitive boundary rows 14, max visible groups 4095. The 183 expanded-budget steps must remain in the appropriate Eager phase. In particular, the old V5 256 replay-width distribution is not the expected distribution at 258.

## Remaining execution work

The pinned wheel graph manager source was reviewed at its original digest (cudagraph_utils.py SHA-256 ea3a11353d004baa278570a4bebb9d9ed543d867df9a8d0bba1610500a0c457d). It warms each descriptor, prepares fresh attention state, captures a real FULL graph, then replays the stored graph via run_fullgraph. Python model/helper counters do not run during replay.

The separate full-model graph worker and independent checker have been prepared. The controller submitted the GPU worker only after independent validation of the warmed Eager gate. The graph gate must preserve all original output/route/cache/maximum-context checks and verify the same 81 actual HC module identities and weight digests. Count HC helper calls during actual CUDA capture (not merely dummy warmup), separately from eager execution. Verify per-width capture coverage in the final retained graphs, without introducing tensor reads or synchronization in capture. Compare every actual run_fullgraph descriptor and step against the archived Eager 258 trace, including the per-call expected replay list; do not synthesize replay counters from the schedule. The 2119 Eager steps require 81 actual HC calls per step. Verify exact returned Top-20 for all 1162 outputs versus the passing HC Eager arm as well as the accepted budget-258 reference. A separate warmed Graph performance arm is prepared and queued conditionally on the actual passing Graph regression. It compares identical 258 HC configurations, one Eager and one decode-only Graph, on the same physical GPU/boot; disclose sequential measurement drift. The worker `experiments/qwen4_hc_down_graph_performance_v1.py` reuses the frozen 14-profile, two-warmup, five-round protocol. The first warmup audits the real graph descriptors, exact scheduler trace and actual replay list; HC helper counters must cover only Eager steps. All audit hooks are restored before the timed trials. The independent checker `tools/check_qwen4_hc_down_graph_performance.py` verifies both prerequisite reports and journal hashes, candidate source identities, actual resolved configuration, all 217 generated sequences across 23 groups, 70 timed calls and zero timed JIT warnings. The controller `tools/run_qwen4_hc_down_graph_performance.py` waits for the independent numerical gate, uses the same GPU lock, and writes evidence to `artifacts/hc-down-graph-performance-v1/`. No measured Graph performance or speedup is claimed until completion.

Current tests check policy scope, reproducibility, archive identity, expected coverage, the worker/checker source transforms, complete synthetic accounting fixture, and rejection of missing captured/eager HC routes. The fixture is CPU-only, not GPU evidence. The new worker `experiments/qwen4_hc_down_graph_regression_v1.py` instruments the actual FULL capture forward through the pinned base graph manager and asserts that CUDA stream capture is active; its metadata counts all 81 HC modules per retained width without tensor reads or synchronization during capture. Real Eager execution separately verifies actual loaded module hashes and route counts. The checker `tools/check_qwen4_hc_down_graph_regression.py` requires exact 258 schedules, actual replay lists and all original output/route checks. The conditional controller `tools/run_qwen4_hc_down_graph_regression.py` has launched the GPU worker; report directory `artifacts/hc-down-graph-regression-v1/`. The numerical gate passed. The separate warmed Graph arm passed after fixing a local JSON replay-width key representation mismatch; all numerical and coverage checks remain strict.
