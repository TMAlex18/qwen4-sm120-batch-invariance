# Budget-258 Eager numerical regression — completed 2026-12-10

**PASS.** The foreground regression completed on the original December 10 G4 after the independently validated budget-258 performance arm. The only engine configuration change relative to frozen V4 is max_num_batched_tokens 256 -> 258. This accepts the bounded Eager configuration, not any new kernel or Graph configuration.

- 583/583 calls, all original accounting and route gates pass; 466 single-iteration calls.
- 1162/1162 exact generated token sequences, finish reasons and returned Top-20 logprob dictionaries versus frozen V4 (103 long, 38 mixed, 1021 frozen).
- Actual scheduler maximum 258 and 183 steps above 256, so the new token geometry is genuinely exercised. 1359 prefill, 5037 decode and 760 mixed steps; 214680 fixed norm calls, 3716500 canonical query rows, 191405 competitive logical rows. Maximum visible groups 4095; nine maximum-context requests.
- Existing V3 compatibility, long singleton reference parity, mixed and frozen gates also pass, as independently recomputed by the pinned V4 checker with the explicit expected budget delta.

Archive contains the actual journal, raw report and records, independent validation, and SHA256SUMS. Original worker log is local under `artifacts/budget258-regression-v1/`; its hash is in the journal. Full reproduction uses:

```
python tools/check_qwen4_budget258_regression.py artifacts/budget258-regression-v1 artifacts/budget258-performance-v1
```

The prerequisite [performance gate](../budget258-performance-v1/README.md) measured targeted long-context 4-way gains, not an overall speedup. V5 Graph remains frozen at 256. Returned Top-20 exactness is not full-vocabulary tensor equality, task accuracy or a production guarantee.
