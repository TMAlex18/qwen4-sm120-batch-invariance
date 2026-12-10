# Deterministic Top-K upstream evaluation gate (2026-12-08)

This is a source/contract review, not a GPU result. V4/V5 and their existing stable-sort helper remain the reference.

## Candidate selection

- vLLM [#67044](https://github.com/vllm-project/vllm/pull/67044) (Draft, retrieved 2026-12-08): the proposed Triton post-pass reconstructs canonical membership from an existing selection threshold, then writes indices in logical order. It is the first candidate to evaluate because the intended finite-score semantics agree with the V4 reference. The PR discusses signed-zero normalization and relies on an initially valid exact top-k. Its H100 comment dated December 5 reports serial-repeat improvements, not batch-composition invariance. Do not infer SM120 performance or end-to-end compatibility from those results.
- vLLM [#55122](https://github.com/vllm-project/vllm/pull/55122): deterministic native persistent selection. The author reports tests on SM121, A100 and H100; the filtered path's shared-memory requirement excludes some tested GB10 shapes. The thread also discusses candidate-drop defects. This is a separate backend/rebuild candidate, not a drop-in validated SM120 path.
- vLLM [#55872](https://github.com/vllm-project/vllm/pull/55872): deterministic FlashInfer selection. Its thread describes version- and architecture-dependent support, with newer FlashInfer working on GB10 where older releases did not. Our pinned FlashInfer is 0.7.6.post1, but SM121 applicability does not establish SM120 applicability. Test real signatures and launch constraints in the pinned environment.
- vLLM [#69488](https://github.com/vllm-project/vllm/pull/69488) could not be reopened on this retrieval attempt. Do not assume its current head matches the earlier porting reference.

Only public descriptions and discussion were accessible in sufficient detail here. No upstream patch has been imported, built, or executed. Pin the exact candidate commit and review its actual source before running an adaptation. Existing public reports are independent evidence, not our test results.

## Required contract

Given finite FP32 valid scores over logical compressed IDs [0, visible), rank by decreasing numeric score and then increasing logical ID, select min(visible, 512), order those IDs ascending, and fill the remaining output slots with -1. Signed zeros tie numerically; invalid columns do not participate regardless of their contents. Preserve the V4 short/under-budget behavior when companion queries increase physical score width. This scope does not establish a NaN/Inf policy for valid scores.

A threshold-based post-pass assumes the input backend supplies a correct cutoff. Check that separately: input selection cardinality, uniqueness, range, and score optimality. If a kernel misses a higher-scoring candidate, sorting its selected IDs or deriving a cutoff from that invalid set does not establish exactness. Test adversarial missing-maximum, duplicate, out-of-range, and underfilled selections, and ensure rejection or a verified exact fallback. Preserve the distinction between valid-score contract and unsupported malformed inputs; do not claim the current upstream patch handles invalid input without inspecting its implementation.

## Evaluation sequence

1. Reuse the pinned 3096 same-mode and 32 cross-mode score/selection comparisons, plus the 64 independent score-reference samples. Keep the exact installed scorer unchanged.
2. Compare each candidate to the V4 stable-sort reference and a separate lexicographic CPU oracle, not merely to its own repeated output. Add signed-zero, all-equal, ties crossing k, noncompetitive rows, invalid-tail poison, narrowly clustered scores, and the 512/513 visible boundary.
3. Use actual paged metadata/FP8 scorer, mixed batches, page relocation, differing physical score width, and all supported shapes. Verify cache write isolation and final attention parity against V4.
4. Verify real CUDA Graph replay on exact widths 1/2/3/4 with changing metadata and score values. No host synchronization inside capture.
5. Measure warmed kernel latency and peak incremental allocations separately by row count and score width; record backend availability, architecture and memory limits.
6. Only after isolated and integration gates pass, create a separate opt-in candidate and execute the complete V4/V5 regression, with raw output parity and actual replay accounting. Never replace the frozen reference by an unvalidated upstream change.

Both HC Graph gates passed. The separate [threshold + compaction preparation](TOPK_THRESHOLD_PREPARATION.md) passes finite-score CPU semantic checks and [isolated GPU smoke](../benchmarks/qsa-indexer-sm120/threshold-gpu-smoke-v1/README.md); no upstream patch has been imported. Actual paged score/fused prepare integration, expanded Graph coverage, runtime rejection/fallback and performance remain pending. No novelty or performance claim is made.
