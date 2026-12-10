# Scoped HC down-only Eager full-model regression — completed 2026-12-10

**PASS** on the same December 10 G4. The sole engine/model feature change relative to the accepted 258 Eager configuration is the opt-in HC down projection tile M16/N64/K64, 4 warps, 3 stages.

- 583/583 calls and original V4 route/invariance/accounting gates pass; 1162/1162 exact returned token sequences, finish reasons and Top-20 logprob dictionaries against the accepted 258 Eager reference (103 long, 38 mixed, 1021 frozen).
- All 583 scheduler traces equal the accepted 258 traces; 7156 steps and 371650 scheduled tokens.
- Actual HC helper dispatch: 579636 calls, consisting of 572480 merged down/injection calls and 7156 final-down calls; 30103650 projection rows. All expected 81 module identities observed. BF16 loaded weight geometry and zero padding in all 80 merged weights verified; three real weight digests agree with the isolated probes.
- The accepted V4/V5 references and installed wheel remain unmodified. This is bounded Eager numerical acceptance of a separate candidate, not full-vocabulary parity, task accuracy or Graph evidence.

The complete warmed arm is running under a separate controller. Do not infer end-to-end performance from isolated GEMM speedups. The provisional Graph configuration has its own conditional numerical gate.

Archive contains the actual journal, report, records and independent validation. Exact original log remains local at `artifacts/hc-down-regression-v1/worker.log`. To revalidate the complete local evidence:
```
python tools/check_qwen4_hc_down_regression.py artifacts/hc-down-regression-v1
```

See [candidate implementation](../../../research/HC_DOWN_MODEL_CANDIDATE.md) and [expanded isolated gate](../hc-down-exhaustive-v1/README.md).

The subsequent [warmed Eager gate](../hc-down-performance-v1/README.md) passed 70 timed calls, 217 exact sequences and zero timed JIT warnings; bounded Eager acceptance is complete. Graph remains a separate gate.
