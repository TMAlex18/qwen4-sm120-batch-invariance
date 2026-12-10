# Narrow MoE gate expanded geometry and Graph — PASS, 2026-12-10

Six actual checkpoint tensors for layers 0/19/39, two gate shapes N1/K2048 and N256/K2048. Weight bytes match the real loaded tensors in the prior projection gate. All 3096 comparisons across M1..258 and two companion layouts pass including singleton anchors. All 120 changing-input replay pairs from 24 width/weight cases (48 actual reference/candidate captures) are exact versus Eager, with stable output pointers.

Reference fixed M128/N128/K64, group8, eight warps, three stages; candidate M16/N32/K64, group8, four warps, three stages. Both use the pinned persistent GEMM. Five shuffled blocks of 50 direct Graph replays per eligible arm.

| Gate | Median reference/candidate ratio | Minimum ratio | Faster cases |
|---|---:|---:|---:|
| Shared expert gate | 4.73800 | 4.68344 | 12/12 |
| Router gate | 4.73524 | 4.72431 | 12/12 |

M1 median reference/candidate microseconds: shared 38.7379/8.2189, router 38.9286/8.2278. All timing measurements are isolated direct Graph GEMM replay envelopes, not whole-model acceleration. Real checkpoint weights and independent synthetic inputs complement the preceding actual activation probe; no exhaustive proof over all input values. No accepted overlay changed.

Next: scope the candidate to the actual two gate instances in Qwen4 MoE only, verify routing and shared output bytes, full 583-call Eager and Graph numerical gates, then warmed performance. Preserve all frozen references and leave other projection/routed expert configurations unchanged.

Original raw report, journal and validation retained byte-for-byte; worker log remains in artifacts/moe-gate-exhaustive-v1 with digest in the journal. Revalidate: `python tools/check_qwen4_moe_gate_exhaustive.py artifacts/moe-gate-exhaustive-v1`.
