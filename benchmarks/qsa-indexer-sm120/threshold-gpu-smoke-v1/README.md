# Certified threshold Top-K isolated GPU smoke — PASS, 2026-12-10

Actual same-device SM120 GPU experiment after the accepted HC Graph gates, with the pinned stable-sort helper as a GPU reference and an independent CPU lexicographic oracle.

- 518/518 Eager rows and 90/90 actual graph-replay rows exact against both references; all 608 finite-valid rows certified.
- 12 graph captures (score widths 544/2176/4896, request widths 1/2/3/4) and 36 actual replays with changing inputs.
- 8/8 malformed cutoff or valid-input cases rejected, with diagnostic all-minus-one outputs.
- The worker ran without loading the full checkpoint. No timing or allocation benchmark, actual paged FP8 scorer integration, or full-model candidate was executed.
- The first transport attempt stopped during staging with TLS EOF. The second verified existing remote file hashes and completed missing staging; no prior inference was rerun. All report and log digests match the actual journal.

The diagnostic rejection value is not an approved serving fallback. The accepted HC Eager/Graph implementations still use canonical stable sort. Revalidate with `python tools/check_qsa_threshold_gpu_smoke.py artifacts/qsa-threshold-gpu-smoke-v1` and the original local worker log (digest in journal). See [contract and next gates](../../../research/TOPK_THRESHOLD_PREPARATION.md).
