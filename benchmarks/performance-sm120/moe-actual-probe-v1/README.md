# Real-input MoE tile and stream isolation — numerical PASS, tile speedup rejected

The actual frozen strict Eager 258 checkpoint captured 27 fixtures (nine scheduler steps × layers 0/19/39). All four generation workload outputs and exact schedules match the frozen strict reference. All actual routed/reference replays and same-input shared/routing/serial/overlap checks pass. The actual unquantized TritonExperts path used M64/N64/K32, GROUP_SIZE_M=8, SPLIT_K=1 throughout. 153 sampled partition comparisons per tile, 765/765 exact across five arms. Route IDs and actual loaded weights are pinned.

| Tile | Exact checks | Median reference / candidate latency | Minimum ratio |
|---|---:|---:|---:|
| M64/N64 reference | 153/153 | 1.0000 | 1.0000 |
| M32/N64 | 153/153 | 0.984855 | 0.946658 |
| M16/N64 | 153/153 | 0.959678 | 0.939431 |
| M32/N128 | 153/153 | 0.958042 | 0.942867 |
| M16/N128 | 153/153 | 0.958496 | 0.932964 |

All four alternatives are numerically eligible within this sampled gate but rejected as overall optimization targets. At M256 the median padded rows drop from 11392 to 3888 with M16; measured reference/candidate median per-fixture ratio is 0.9475. This does not establish a causal memory-bandwidth explanation; lower padding is insufficient to guarantee speedup. M4 shows a small isolated favorable subgroup for M32/N64 and M16/N64, but no blanket tile replacement is justified.

Representative per-layer medians in microseconds (three captured layer fixtures at each M, except multiple M256 fixtures):

| M | Routing | Shared expert | Routed path | Serial / overlap |
|---:|---:|---:|---:|---:|
| 1 | 45.238 | 93.440 | 90.354 | 0.8957 |
| 2 | 44.190 | 91.584 | 90.701 | 0.8936 |
| 4 | 45.053 | 92.094 | 179.678 | 1.0727 |
| 128 | 47.128 | 93.795 | 904.638 | 1.0543 |
| 256 | 46.840 | 94.325 | 1102.445 | 1.0503 |
| 258 | 47.018 | 94.454 | 1129.870 | 1.0590 |

Serial/overlap uses the explicit reconstructed schedule with fixed actual input and same outputs, not production MoERunner timing. Both paths pass exactness. Overlap is slower at singleton/two-row fixtures and faster at most larger sampled shapes; a stream-policy change requires separate integrated Graph and whole-model gates. The isolated repeated single-layer timings may benefit from weight residency; inclusive event envelopes include launch gaps. No causal kernel attribution, Graph or model speedup claim.

The next targeted [projection experiment](../../../research/MOE_PROJECTION_PROBE.md) will recapture these identical fixtures and measure actual shared gate/up, down, shared gate and router gate projections with the pinned persistent kernel. No accepted runtime path changed.

Raw report, journal and validation archived byte-for-byte with SHA256SUMS. Original worker log remains under artifacts/moe-actual-probe-v1 with its digest in the journal. Revalidate using `python tools/check_qwen4_moe_actual_probe.py artifacts/moe-actual-probe-v1`.
