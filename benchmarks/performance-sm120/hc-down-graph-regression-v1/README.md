# HC down + 258-token decode-only CUDA Graph numerical regression — PASS

The actual full-model Graph worker completed on the same SM120 GPU UUID and boot as the original December 10 benchmark. All 583 calls, 1162/1162 exact token IDs, finish reasons and returned Top-20 dictionaries against both accepted HC Eager and budget-258 Eager; zero route/accounting failures. All 7156 scheduler steps match the accepted HC Eager schedule. The 183 expanded-budget steps are covered.

- One retained capture group with actual capture events at each exact width 1/2/3/4. Each captured forward observed 80 merged HC projections and one final projection, with all 81 real module identities. No weight reads or synchronization in captured forward; separate real Eager execution verifies the same loaded weight digests.
- Actual 5037 Graph manager replays: width 1: 2119; width 2: 2090; width 3: 71; width 4: 757. 9540 replay rows, including 2863 competitive rows, 16 page-opening rows, 14 competitive-boundary rows and max visible groups 4095. Every per-call replay list matches the frozen 258 schedule.
- All 1359 prefill and 760 mixed steps execute Eager; 171639 real Eager HC calls cover 29330910 rows. 466 single-iteration calls, nine requests at the 16384 context boundary. All original checks pass.

This accepts the bounded Graph numerical gate only. The separate warmed Graph performance arm is running; no new measured end-to-end Graph performance is claimed here. No change to V4/V5 references or installed runtime.

The first local warmed-Graph controller stopped before submission because the Python base checker's replay-width keys were integers while JSON reload uses string keys. Actual independent recomputation matched the complete original serialized summary. The outer Graph validator now checks the exact measured integer-key counts and normalizes only the key representation before returning; the regression test rejects altered counts. No numerical or coverage requirement was relaxed. The original failed local preflight status is preserved privately under local artifacts. A new controller submitted one actual performance arm after strict revalidation; no numerical regression was rerun.

Raw journal, report, complete records, independent validation and SHA256SUMS are archived byte-for-byte. Original worker log remains under artifacts/hc-down-graph-regression-v1/; its digest is in the journal. Reproduce:
```
python tools/check_qwen4_hc_down_graph_regression.py artifacts/hc-down-graph-regression-v1 artifacts/hc-down-performance-v1
```
See [HC Eager performance gate](../hc-down-performance-v1/README.md) and [Graph contract](../../../research/HC_DOWN_GRAPH_PREPARATION.md).

The subsequent [warmed Graph performance gate](../hc-down-graph-performance-v1/README.md) passed all 70 timed calls and 217 exact generated sequences, completing bounded Graph acceptance.
