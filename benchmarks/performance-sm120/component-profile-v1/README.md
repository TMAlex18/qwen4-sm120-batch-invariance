# Component profile V1 — completed 2026-12-10

Both diagnostic Eager arms completed on the same GPU UUID/boot as the warmed baseline. The independent checker was rerun and reproduced the original validation exactly.

- 6 profiles per mode, 12 warmups per mode, 30 instrumented steps per mode.
- 23 exact step pairs (9 prefill, 2 mixed, 12 decode); seven unmatched mixed steps per mode retained separately.
- All six BI diagnostic sequences match their archived counterparts; pristine off Eager matches three of six, which is recorded as control divergence.
- Each mode observed 1,200 MoE, 900 GDN, 900 gated-norm, 300 QSA, 300 indexer and 390 Top-K calls across the selected steps. Actual call counts and raw intervals are retained.

## Diagnostic results

Median of per-pair ratios, computed from each step's summed inclusive CUDA stream event intervals for the named component. This is not a kernel-time decomposition.

| Component | Prefill BI/off (9 pairs) | Mixed BI/off (2 pairs) | Decode BI/off (12 pairs) |
|---|---:|---:|---:|
| Model forward | 1.2622 | 1.1999 | 1.2603 |
| HyperConnection combine-and-mix | 3.3306 | 3.0278 | 2.0973 |
| Top-K | 7.8206 | 16.8393 | 5.3087 |
| Indexer | 3.1364 | 5.3120 | 0.8779 |
| QSA | 1.8570 | 2.5312 | 1.3923 |
| GDN | 1.4064 | 0.9604 | 1.1003 |
| GDN core | 1.0740 | 0.5297 | 0.6095 |
| Gated RMSNorm | 0.6787 | 0.2142 | 0.5979 |
| MoE | 1.0326 | 0.9766 | 0.8847 |

Median absolute differences (BI minus off) across the same paired samples:

| Component | Prefill (ms) | Mixed (ms) | Decode (ms) |
|---|---:|---:|---:|
| Model forward | +13.9951 | +11.1495 | +9.2485 |
| HyperConnection combine-and-mix | +9.2262 | +9.6667 | +8.6621 |
| Top-K | +0.4491 | +1.8083 | +1.1655 |
| GDN | +2.6067 | -0.8359 | +0.8582 |
| Gated RMSNorm | -0.2257 | -1.7950 | -0.8297 |
| MoE | +1.1330 | -0.7655 | -1.5108 |

These are distinct medians of paired differences, not differences of medians. They cannot be summed or interpreted as percentages of causally attributable overhead. The hooks measure inclusive intervals, can introduce launch gaps, and may encounter auxiliary streams. No kernel-level regression or speedup is established by these data.

## Interpretation and next gate

HyperConnection is the largest observed positive component interval delta among the measured components. Pinned NVIDIA HyperConnection source disables several fused down/SiLU and up/gate/mix paths under global BI; profile those subpaths with the actual geometry and reference outputs before proposing new kernels. The source observations identify hypotheses, not measured causality. Top-K remains a worthwhile isolated optimization, especially competitive/mixed rows. Fixed-one-row norm is not a priority based on these sampled intervals. The observed MoE intervals alone do not establish that its backend change is free or beneficial in production.

First evaluate the minimal 258-token V4 Eager budget, a configuration-only change motivated by the exact scheduler replay. Keep V5 Graph frozen at 256. A passing performance/sequence gate is not acceptance of the changed budget for returned logprobs: full 583-call regression is still required.

## Evidence

The actual `journal.json`, both raw mode reports, `validation.json` and `SHA256SUMS` are archived here. Original worker logs remain local under `artifacts/component-profile-v1/`, with their digests retained in the journal. Reproduce the full validator on that local directory (or an exact scratch copy with original logs) using `python tools/check_qwen4_component_profile.py artifacts/component-profile-v1`. No synthetic logs or journal have been substituted. See [plan and method](../COMPONENT_PROFILE.md).
