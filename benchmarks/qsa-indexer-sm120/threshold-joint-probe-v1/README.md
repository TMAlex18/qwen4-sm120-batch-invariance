# Strict threshold joint fused prepare/attention gate — PASS, 2026-12-10

Same SM120 physical GPU/boot as the strict recovery and preceding HC gates. The pinned original long-context metadata/fused-prepare/fixed-2 attention audit runs with the strict threshold selector. Every actual selector invocation, including history construction, is compared to the same-score canonical stable-sort reference; every certificate is checked. The original CPU lexicographic reference and attention-reference tolerance are retained.

- 104 actual steps, 221 actual selector chunks, 45576/45576 exact score rows; 41924 history rows, 32167 competitive rows. All statuses are 1; no normal-input recovery.
- 51/51 batch comparisons, 5/5 final partition comparisons, 3/3 history partition comparisons, 481/481 tensor comparisons and 59/59 legal-write checks.
- Six attention reference samples pass, maximum relative L2 0.0028452356345951557.
- Historical 1024/511-token history fixture partitions are unchanged. Only selector calls in this isolated diagnostic are split at 258 rows; the actual runtime bound is still 258.

The inputs are synthetic projected activations; this is real metadata, fused prepare, scorer and sparse-attention integration, not a whole-checkpoint or timed serving experiment. Host audit synchronization is deliberately outside the production candidate contract. The strict error aborts a CUDA context for unsupported score/geometry, not a recoverable request error.

The initial upload failed before any GPU execution; the resume verified staged hashes and completed the missing files. Original raw journal, report and validation are archived. Original worker log is retained locally. Reproduce with `python tools/check_qsa_threshold_joint_probe.py artifacts/qsa-threshold-joint-probe-v1`. See [strict recovery](../threshold-safe-probe-v1/README.md).
