# Strict threshold HC258 decode-only Graph full-checkpoint gate — PASS

Actual same-device SM120 G4 numerical regression using the frozen 583-call workload. All 1162 generated IDs, finish reasons and returned Top-20 outputs are exact against both accepted strict Eager and accepted HC Graph. All 7156 scheduler steps and 5037 actual replay descriptors match the frozen 258 schedule. Zero accounting failures. The same 81 HC module identities and loaded weight digests match the reference.

The four actual capture widths 1/2/3/4 each execute ten strict selector calls and produce distinct retained status buffers. No host tensor reads during capture. On each recorded actual replay, the worker reads those real buffers after replay; 95400/95400 status rows are fast-valid, zero recovery. Eager portions observe 28790 actual strict calls and 3621100/3621100 fast-valid rows, zero recovery. No legacy canonical dispatch in recorded Eager or capture. Replay widths 2119/2090/71/757, respectively; 9540 replay query rows, 2863 competitive rows, max visible groups 4095. 1359 prefill and 760 mixed steps remain Eager.

This is the bounded Graph numerical gate, not a performance or full-vocabulary/quality proof. Retained status buffers and post-replay diagnostic synchronization deliberately make this an untimed correctness run. The separate warmed Graph benchmark uses the identical overlay but no such retained diagnostic buffers or replay status reads. Strict assertion invalidates the context for unsupported score or metadata domains; not a recoverable production error contract.

Raw report, journal, records and independent validation archived byte-for-byte. Original log retained under artifacts/threshold-graph-regression-v1, with digest in the journal. Revalidate:

```
python tools/check_qwen4_threshold_graph_regression.py artifacts/threshold-graph-regression-v1 artifacts/threshold-performance-v1
```

See [candidate contract](../../../research/TOPK_GRAPH_CANDIDATE.md) and [strict Eager warmed gate](../threshold-performance-v1/README.md).
