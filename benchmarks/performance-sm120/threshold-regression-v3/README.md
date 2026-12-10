# Strict threshold HC Eager 258 full-checkpoint numerical gate — PASS

V3 runner and the import-only repaired strict overlay passed on the original December 10 SM120 G4 GPU and boot. All 583 calls and all 1162 token/finish/returned Top-20 comparisons against accepted HC Eager 258 are exact. Original V4/V3 checks and all 7156 exact scheduler steps pass; all 81 loaded HC weight identities are unchanged, with 579636 actual HC down calls.

Actual strict selection: 79160 helper calls, 3716500 certified rows, all fast status, zero recovery rows and no legacy canonical dispatch during audited inference. All original competitive, mixed, max-context and cache/route requirements pass. This is the full-checkpoint numerical acceptance for bounded Eager 258, not a full-vocabulary or accuracy proof. Strict assertion still aborts the CUDA context for unsupported valid-score/geometry domains.

Two earlier startup failures remain archived separately: [V1 import-provenance order](../threshold-regression-v1-startup-failure/README.md) and [V2 missing envs import](../threshold-regression-v2-startup-failure/README.md). Neither completed inference. The V3 candidate changes only the import relative to the original strict overlay, not selection arithmetic or accepted references.

The actual journal, report, raw records and independent validation are archived byte-for-byte; original worker log remains in artifacts/threshold-regression-v3 with digest in journal. Revalidate with `python tools/check_qwen4_threshold_regression_v3.py artifacts/threshold-regression-v3`. The separate warmed Eager arm is submitted and must pass before further Graph integration. See [candidate contract](../../../research/TOPK_MODEL_CANDIDATE.md).
