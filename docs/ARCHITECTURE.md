# Qwen4 SM120 batch-invariant execution

Status: V4/V5 frozen correctness lineage; HC down-only budget 258 Eager/Graph both accepted on 2026-12-10 within the declared bounded workload. See [current status](CURRENT_STATUS.md), [results](RESULTS.md) and [regression gate](REGRESSION_GATE.md).

## Pinned environment and accepted configuration

| Parameter | Accepted setting |
|---|---|
| Device | NVIDIA RTX PRO 6000 Blackwell Server Edition, SM120 (12.0) |
| Runtime | vLLM 0.35.0rc1.dev273+g020d3b0e4, torch 2.14.0+cu132 |
| Model | Qwen/Qwen4-35B-A3B, revision 849378c8db0d4537b7c6731738147378729d8920 |
| Weights / main KV / indexer KV | BF16 / BF16 / FP8 E4M3 |
| GDN convolution / recurrent state | BF16 / FP32 |
| Parallelism | One device; TP=PP=DP=1, no context parallelism |
| Tested engine limits | Context 16384 (1024 without long-context opt-in); four sequences; frozen V4/V5 budget 256, accepted HC budget 258; static 128-token prefill cap |
| Scheduling | Chunked prefill; synchronous scheduling; no speculation, prefix caching or preemption |
| V5 and HC Graph | FULL_DECODE_ONLY, exact widths 1/2/3/4, uniform decode query length 1, compilation NONE, no breakable graph |

Some source guards permit a broader scheduling-budget range in Eager mode. The actual full-model acceptance evidence is for the limits above; guard acceptance is not evidence of validation for every permitted setting.

## Execution surface

| Subsystem | Accepted candidate and evidence |
|---|---|
| Linear, MoE, HyperConnection, low-latency GEMM | Reuse pinned vLLM BI dispatch. HC down-only opt-in uses M16/N64/K64, 4 warps, 3 stages, for N=256 or 272 and K=8192; actual 81 loaded modules and full-model gates pass. Up projection unchanged. Not every operation independently proved invariant. |
| GDN core | Scoped Qwen4 backend, Triton/FLA prefill, unpacked recurrent decode, separate mixed-step conv paths; avoid unvalidated fused prefill and packed decode. Actual metadata/core synthetic gate 43/43. |
| GDN output norm | Fixed one-row, one-warp gated RMSNorm using the pinned FLA kernel. Actual layer 12/37 checkpoint norm weights reproduce the original tiling discrepancy; 32/32 fixed-one-row comparisons exact. |
| Scheduler | Nonfinal prefill chunks aligned to 64; avoid resumed one-token tails; explicit rejection of unsupported preemption and modes. Minimum effective prefill budget 65 for the bounded policy. |
| QSA attention | Fixed-2 split-K in the experimental BF16 route; no FlashInfer prefill bypass. Multi-page and cross-configuration synthetic evidence, then real-model regression. |
| QSA indexer | Scoped key-only backend, raw BF16 four-token ring, compressed FP8 272-group page, actual fused prepare. For long-context opt-in, canonical Top-K selects descending score with ascending logical ID as tie-breaker; returns ascending selected IDs and -1 padding. |
| PLE | Scoped short-conv capability, BF16 state, 8192 channels, width 4, dilation 3, state width 9. Synthetic metadata/core/partition tests, then whole-model coverage. |
| CUDA Graph | V5 changes only the execution-mode guard relative to V4. Pure decode uses exact-width FULL graphs; prefill and mixed steps remain Eager. Verified actual replay separately from Python-layer traces. |

QSA checkpoint geometry: 16 main query heads, two main KV heads, dimension 256; four indexer query heads, one compressed-key head, dimension 128; compression ratio four, page length 1088, selection budget 2048 logical tokens = 512 compressed groups. A raw ring uses its own physical block table. Long-context metadata, selection and main attention use paged layouts; real fused-prepare integration compared both BLNHC and head-major storage.

## Opt-in and version boundaries

All experimental routes require `VLLM_BATCH_INVARIANT=1` and `additional_config.qwen4_sm120_bi=True`. V4 requires the separate `qwen4_sm120_bi_long_context=True` flag for the 16K scope and canonical selection. V5 adds `qwen4_sm120_bi_decode_graph=True`, requiring the long-context flag and exact decode-graph configuration. Keep `gdn_prefill_backend="triton"`. The ordinary non-BI route remains outside these explicit changes.

The builders compose source overlays and check baseline/candidate hashes. The installed wheel is never patched in place. V3 adds the norm helper, V4 adds canonical selection plus scoped metadata limits, V5 modifies only the policy module. The HC Eager candidate modifies V4 policy and NVIDIA HC only (patch 0009); HC Graph adds a policy-only delta (0010). Enable HC through the separate qwen4_sm120_bi_hc_down=True flag with budget 258, static cap 128, and the original BI/long-context opt-ins. For Graph also use the exact decode-only Graph flag/configuration, widths 1/2/3/4. Keep the reference overlays separate. Threshold Top-K smoke is not an accepted runtime dispatch. See [versioned results](RESULTS.md).

## Unsupported or unverified surfaces

MTP/speculative acceptance and rollback, prefix-cache hit/miss, state restore under preemption, ReplaySSM/RecoverSSM, KV/EC transfer, LoRA, asynchronous scheduling, multi-device execution, quantized weights, non-BF16 main KV, padded or prefill/mixed graph capture, context beyond 16K, task-accuracy equivalence, and production performance are not accepted. Preserve fail-closed guards until separate evidence exists. Canonical stable sort and fixed-row norm are correctness references, not presumed optimal kernels.
