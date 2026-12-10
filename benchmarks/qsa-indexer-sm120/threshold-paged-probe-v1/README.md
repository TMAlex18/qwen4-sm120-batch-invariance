# Actual paged FP8 scorer + threshold selection — PASS

The same physical SM120 G4 ran the frozen canonical selection audit using the installed paged FP8 scorer, with synthetic Q/K at checkpoint geometry. Each actual candidate selection call compares against the pinned stable-sort helper on the same score tensor and validates its certificate. The original independent CPU lexicographic selection and FP64 score-reference checks remain enabled.

- 104 scorer runs (96 candidate runs, eight plain canonical controls).
- 98 actual candidate dispatch chunks; 4064/4064 exact selected rows and valid certificates.
- All 3096 same-mode and 32 cross-mode comparison rows exact, 536 and eight boundary tie rows respectively.
- All 64 independent sampled FP64 score reference checks pass the original tolerance; eight plain canonical controls agree.
- Changed companions, reordering, relocation, duplicate target, padded widths and bounded-workspace chunking are exercised.

This gate uses the original threshold probe, not the later strict recovery helper. Synthetic projected Q/K, diagnostic synchronization and explicit certificate reads; no fused prepare, whole-checkpoint integration, serving or performance claim here. Raw evidence, journal and validation archived. Original log remains in artifacts/qsa-threshold-paged-probe-v1. Revalidate with `python tools/check_qsa_threshold_paged_probe.py artifacts/qsa-threshold-paged-probe-v1`. See [selector benchmark](../threshold-benchmark-v1/README.md).
