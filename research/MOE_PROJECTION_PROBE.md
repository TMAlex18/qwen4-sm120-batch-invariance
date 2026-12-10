# Actual shared/router projection isolation — submitted

The [actual routed-tile gate](../benchmarks/performance-sm120/moe-actual-probe-v1/README.md) passed 765 exact comparisons but all four alternative M/N tile choices had median latency speedup below 1. Do not integrate them. Shared and routing path latencies remain nearly constant across M. Inspect the four real unquantized projections:

| Projection | N | K | SM120 reference config |
|---|---:|---:|---|
| Shared gate/up | 1024 | 2048 | Tuned M buckets, fixed K64 |
| Shared down | 2048 | 512 | Tuned M buckets, fixed K64 |
| Shared expert gate | 1 | 2048 | Default M128/N128/K64 |
| Router gate | 256 | 2048 | Default M128/N128/K64 |

The independent checker reconstructs the pinned source tuning table via Python AST. Do not infer the actual chosen configuration from shape names alone: capture the actual config resolver result inside each real projection call.

Re-capture the same 27 actual strict Eager fixtures from the same selected workload and layer set. Require all previously archived input/output tensor hashes, raw routed expert IDs and actual weight records to match exactly. Capture each actual projection input/output via the unquantized linear method and the actual resolved GEMM config. Require all original full-model workload schedules and generated IDs to match. Remove hooks before isolated measurements.

Use the same pinned persistent kernel and exact dispatch geometry/strides/allocation as the reference for direct repeated measurements. Five alternatives M16/N32, M16/N64, M32/N64, M32/N128, M64/N64 (four warps, three stages), keeping actual fixed K64 and group size 8. Each of 108 projection fixtures compares the full and original sampled partition/permutation matrix with the actual captured reference output; use the same pinned configuration selection for each reference subset. Verify the reference full replay matches the captured original bytes. Only candidates exact on every sampled partition of a fixture enter its four shuffled blocks of ten calls; independently check eligibility, digests and timing samples. No globally patched tuning table, K/rounding/reduction changes, serving backend or accepted overlay changes.

This is isolated Eager timing only, not a full shared/MoE path, actual CUDA Graph or production speedup claim. Later require selected configurations to pass extended row geometry, actual changing-input Graph replays and full-model numerical/warmed gates. No new candidate accepted.

Worker `experiments/qwen4_moe_projection_probe_v1.py`, foreground supervisor `experiments/qwen4_moe_projection_probe_foreground_v1.py`, controller `tools/run_qwen4_moe_projection_probe.py`, checker `tools/check_qwen4_moe_projection_probe.py`. The controller independently verifies the actual MoE gate and remote original report/log digests before launch on the same GPU/boot, under the existing exclusive GPU lock. Results under `artifacts/moe-projection-probe-v1/`. Prior worker source is hash-pinned and transformed without altering accepted runtime sources.

## Actual result

[Complete archived gate](../benchmarks/performance-sm120/moe-projection-probe-v1/README.md): 108 actual projection fixtures; 3672/3672 exact comparisons, all prior input/output and loaded-weight hashes match. Both narrow gates select M16/N32/K64, group8, four warps/three stages (27/27 faster each, median 2.3525x/2.3020x); shared gate/up and down have only small median benefits and no blanket replacement. The [expanded geometry and Graph probe](MOE_GATE_EXHAUSTIVE.md) is submitted. No accepted model overlay changes.
