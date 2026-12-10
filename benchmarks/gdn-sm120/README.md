# SM120 GDN synthetic FLA/Triton evidence (2026-12-06)

Historical component evidence. The fixed-one-row norm subsequently passed V3 and later V4/V5 real-model regression. Pending statements below record the original experiment stage. See [current results](../../docs/RESULTS.md).

The first GDN probe ran on RTX PRO 6000 Blackwell Server Edition with torch 2.14.0+cu132. Fixture: BF16 Q/K/V, FP32 recurrent state and log-space gate; 16 key heads, 32 value heads, head dimensions 128, chunk size 64. The seven sequence lengths were 63, 64, 65, 127, 128, 129 and 193. No installed runtime source or model serving configuration was changed.

- 35/35 standalone versus ragged-batch comparisons were bitwise exact for output and recurrent state, including reversal, duplicate sequences, changed companions, repeated execution and zero-state inputs.
- 7/7 aligned two-part partitions were bitwise exact. 0/14 non-aligned partitions were bitwise exact, establishing an observed negative control, not a universal proof of scheduler sufficiency.
- Independent FP32 recurrence reference maximum relative L2 errors: 0.003727433504536748 (output) and 0.00293533387593925 (state). Both below the predeclared 0.025 threshold.

The report was recovered inline, hash-verified and independently checked by tools/check_gdn_fla_bi.py. This is synthetic kernel evidence only. Convolution, post-conv prep, recurrent decode, mixed-step metadata, cache lifecycle, scheduler integration, CUDA Graph and full-model parity remain unvalidated.

## GDN core route comparison (2026-12-06)

The second synthetic probe ran BF16 input/convolution state and FP32 recurrent state, 16 key/32 value heads, dimension 128, width-4 convolution, lengths 1/1/65/129, seed 20261207. The split candidate calls causal_conv1d_update for decode, causal_conv1d_fn and fused_post_conv_prep for prefill, then the unpacked recurrent update and FLA respectively. It uses standalone metadata, not the engine metadata builder.

- Candidate: 43/43 rows exact across all checked tensors and untouched cache slots (decode 11/11, prefill 11/11, mixed 21/21). Covers repeat, reorder, slot relocation, DS/SD layout and companion changes.
- Independent FP32 convolution reference: max relative L2 0.0029175428207963705, all four cache-state checks exact.
- Shared-convolution route control: 4/4 rows exact in this fixture; this is not evidence that shared convolution is universally equivalent.
- Packed recurrent decode control: 0/2 rows exact, both recurrent states differ (relative L2 around 4e-8).
- Fused prefill convolution control: 0/2 rows exact; Q/K/V/g/beta/output/recurrent state differ, output relative L2 up to 0.00637860875576735, recurrent state up to 0.00448191678151488; convolution state remains exact.

The raw report passed hash and independent coverage checks. Candidate dispatch, scheduler alignment, actual engine metadata and model-level invariance are still pending. No installed source was changed.

## Experimental source overlay integration (2026-12-06)

The first hash-pinned overlay modifies the Qwen GDN layer, GDN metadata builder, backend selector and scheduler, and adds a pure scheduling-policy module. It is opt-in through additional_config.qwen4_sm120_bi together with VLLM_BATCH_INVARIANT=1. It is restricted to the tested Qwen4 BF16 GDN geometry on SM120, Eager mode, single-device parallelism, no prefix caching, speculation, ReplaySSM, KV/EC transfer, LoRA, streaming input or preemption. It enforces 64-token non-final prefill boundaries and avoids one-token resumed prefills. A minimum effective token budget and nonzero prefill cap of 65 are required for progress.

The integration probe loaded the actual patched modules via a process-local import overlay after checking all installed and candidate source hashes. Using a minimal synthetic configuration fixture and real GDNAttentionMetadataBuilder.build plus QwenGatedDeltaNetAttention._forward_core, all 43 rows and 129 output/state comparisons were bitwise exact; five explicit guards passed. The independently implemented split core fixture provides the reference. The test also verified that installed source bytes were unchanged. CPU policy tests cover 14,336 full-budget prompt/budget combinations and partial-budget deferral. The full vLLM configuration, engine scheduler execution, model loading, other Qwen4 backends and end-to-end parity remain unvalidated. This candidate is not production-ready. In particular, preemption deliberately raises rather than silently resume an untested route.

Reproduce the candidate with python tools/build_gdn_bi_candidate.py <output-directory> --patch <patch-path>. The reviewable patch is patches/vllm/0002-qwen4-experimental-gdn-bi.patch. The independent report checker is tools/check_gdn_bi_overlay.py. No installed runtime files were modified.

## Gated RMSNorm dynamic tiling counterexample

A real-model trace identified the first observed differences in the GDN output norm at zero-based layers 37 and 12. A separate pinned-kernel test with actual BF16 checkpoint norm weights and synthetic BF16 x/z reproduced the dynamic tiling discrepancy: 12/32 original dispatch rows exact against singleton, 32/32 fixed-one-row exact, 0/32 fixed-four-row exact. For each weight, changing the tile from one to four rows changes 1352/8192 FP32 reciprocal standard deviations and two BF16 output elements out of 1048576. The maximum relative L2 versus an independent FP32 arithmetic reference rounded to BF16 was 2.489919279469177e-5 for fixed-one-row. All report and probe hashes are verified by tools/check_gdn_gated_norm_bi.py. This is evidence for a batch-shape-dependent norm reduction, not a full-model repair result.

The narrow V3 overlay candidate calls the same pinned FLA kernel with ROWS_PER_BLOCK=1 and num_warps=1 only in the Qwen4 experimental GDN output projection. Ordinary non-BI code retains the original norm. Config guards enforce the tested sigmoid, BF16, 32x128 geometry and non-spec route. The V3 end-to-end regression is pending. Fixed-one-row may affect performance and need not reproduce V2 large-prefill rounding.
