# Narrow MoE gate expansion — submitted

Prerequisite: [real-input projection gate](../benchmarks/performance-sm120/moe-projection-probe-v1/README.md), 3672 exact comparisons. Both narrow gates (N1/K2048 and N256/K2048) favor fixed M16/N32/K64, group8, four warps, three stages in every sampled fixture (median 2.353x / 2.302x versus reference). Keep other projections and routed tile unchanged.

Use the same pinned persistent GEMM kernel, no bias, BF16, contiguous activations and weights. The separate exhaustive sampled geometry probe loads just the six real checkpoint weights for layers 0,19,39, hashing them against actual loaded-weight records from the preceding complete full-model projection report. Verify checkpoint lock and metadata hashes and source pins. New synthetic scaled BF16 activation banks; for all integer M1..258 compare full output and singleton anchors in prefix and changed-companion layouts. Require actual reference configuration M128/N128/K64, group8, 8 warps/3 stages at every M. No arithmetic or reduction-order change assumed safe without actual comparisons. 3096 expected Eager comparisons.

For each weight and width1..4, perform actual independent reference and candidate Graph captures after warmup. Compare each replay output to Eager reference on five changing inputs; check stable output pointers and exact byte digests, including reference Graph versus Eager. 24 capture pairs (48 Graph captures), 120 replay pairs. Only exact replay cases enter five shuffled blocks of 50 replays for both arms. All timings are isolated GEMM event envelopes, not model replay throughput.

Worker `experiments/qwen4_moe_gate_exhaustive_v1.py`, foreground supervisor `experiments/qwen4_moe_gate_exhaustive_foreground_v1.py`, controller `tools/run_qwen4_moe_gate_exhaustive.py`, independent checker `tools/check_qwen4_moe_gate_exhaustive.py`. Revalidate prior actual projection gate before launch; hold the existing exclusive GPU lock, preserve GPU/boot identity, and verify original remote report/log and exact staged source hashes. Results under artifacts/moe-gate-exhaustive-v1. No full checkpoint engine reload. This is not a proof of all input values, full-model numerical acceptance, or model timing. After PASS, separately design an explicit opt-in gate-only overlay with exact routing and whole-model numerical/warmed Eager/Graph checks; preserve existing accepted references.

## Actual result

[Expanded isolation PASS](../benchmarks/performance-sm120/moe-gate-exhaustive-v1/README.md): 3096/3096 Eager, 120/120 paired Graph replays exact; all 24 Graph timing cases faster, median ratios 4.73800x shared gate / 4.73524x router gate. Model integration remains pending.

The [scoped gate-only model candidate](MOE_GATE_MODEL_CANDIDATE.md) is now submitted. Existing accepted overlays unchanged; full-model result pending.
