# Batch-Invariant Inference for Qwen4-35B-A3B on NVIDIA Blackwell

Independent reproducibility and inference-engineering project for Qwen4-35B-A3B on NVIDIA RTX PRO 6000 Blackwell (SM120), using the pinned vLLM runtime without changing checkpoint weights.

## Current status — 2026-12-10

**Strict threshold Top-K + HC Down + budget 258 + exact-shape decode-only Graph is the current best measured accepted bounded configuration.** Strict Eager is separately accepted. V4/V5 and HC references remain frozen. See [consolidated current status](docs/CURRENT_STATUS.md) for all eight performance arms, scope and remaining work.

| Gate | Result |
|---|---|
| V3 short-context Eager | 532/532 calls; all declared frozen and mixed comparisons exact |
| V4 expanded 16K Eager | 583/583 calls; 1,059/1,059 archived V3 outputs exact |
| V5 decode-only Graph | 583/583 calls; 1,162/1,162 archived V4 outputs exact; 5,037 actual graph replays |
| Warmed three-mode performance | PASS: 210/210 timed calls on one G4; exact BI Graph/Eager sequence groups 23/23; generation-profile median Graph/off throughput ratio 94.62% |
| HC Eager 258 | 583/583 calls, 1162/1162 exact outputs; 70 timed and 217/217 sequences |
| HC Graph 258 | 583/583 calls, 1162/1162 exact outputs, 5037 actual replays; 70 timed, 217/217 exact; generation/mixed median 114.74% of Off Eager 256 |
| Strict Top-K isolated and joint | 45576/45576 actual scorer rows, 481/481 tensor comparisons; strict timing 1.68x Eager / 2.15x Graph median vs stable sort |
| Strict Eager 258 | 583/583 calls, 1162/1162 exact, 3716500 fast-valid rows; 70 timed and 217/217 sequences |
| Strict Graph 258 | 583/583 calls, 1162/1162 exact vs both references, 5037 real replays, 95400 replay certificate rows; 70 timed, 217/217 exact; generation/mixed median 117.39% of Off Eager256 |
| Task accuracy, MTP, prefix caching, preemption, longer contexts | Not accepted |

Here, exact output means generated token IDs, finish reason, and returned Top-20 logprob dictionaries (exact finite binary64 values), not full-vocabulary tensor equality. The tests establish observed invariance over the declared workloads, not a universal mathematical guarantee.

## Verify the research snapshot

```sh
python tools/verify_alpha_release.py
```

CPU-only, from a clean checkout. See [alpha release and reproduction](docs/ALPHA_RELEASE.md) for exact scope and external GPU prerequisites.

## Read the documentation

- [Current project status](docs/CURRENT_STATUS.md): consolidated current acceptance, complete performance comparison, readiness and next gates.
- [Results and evidence](docs/RESULTS.md): quantitative results, negative controls, provenance and limitations.
- [Architecture](docs/ARCHITECTURE.md): accepted calculation paths and configuration boundaries.
- [Implementation plan](docs/IMPLEMENTATION_PLAN.md): current milestones and remaining work.
- [Regression gate and reproduction](docs/REGRESSION_GATE.md): build and independently verify archived experiments.
- [Performance evidence](benchmarks/performance-sm120/README.md): completed same-device three-mode benchmark and preserved interrupted baseline.
- [Diagnostic component profiling](benchmarks/performance-sm120/COMPONENT_PROFILE.md): completed paired-step diagnostic and separate attribution gate.
- [258-token Eager performance](benchmarks/performance-sm120/budget258-performance-v1/README.md): completed targeted performance gate and [full numerical acceptance](benchmarks/performance-sm120/budget258-regression-v1/README.md) for bounded Eager.
- [HC projection tile evaluation](research/HC_TILE_EVALUATION.md): pinned source review, isolated comparisons and [completed full-model HC down Eager numerical gate](benchmarks/performance-sm120/hc-down-regression-v1/README.md) and [completed warmed performance gate](benchmarks/performance-sm120/hc-down-performance-v1/README.md), plus [completed HC Graph numerical gate](benchmarks/performance-sm120/hc-down-graph-regression-v1/README.md) and [warmed Graph performance](benchmarks/performance-sm120/hc-down-graph-performance-v1/README.md).
- [Foreground restart procedure](docs/PERFORMANCE_RESTART.md): same-device performance recovery.
- [Top-K evaluation gate](research/TOPK_EVALUATION.md): upstream candidate contracts and comparison plan.
- [Upstream references](research/UPSTREAM.md): dated research notes, not a current upstream status claim.
- [Test strategy](tests/README.md): local CPU tests and GPU acceptance gates.

## Repository organization

- `vendor-reference/`: 32 selected, pinned vLLM Python sources; not a complete vLLM checkout.
- `patches/vllm/` and `prototypes/`: reviewable changes and helper implementations.
- `tools/`: reproducible overlay builders, frozen workload generators and independent report checkers.
- `experiments/`: GPU probe and full-model runners.
- `benchmarks/`: archived reports, selected raw numerical records, workload plans and SHA-256 manifests.
- `artifacts/`: local working files and recovered runtime outputs (ignored by Git).

The pinned runtime is vLLM `0.35.0rc1.dev273+g020d3b0e4`; the checkpoint revision is `849378c8db0d4537b7c6731738147378729d8920`. Overlay imports are process-local; installed source bytes and checkpoint weights are not modified. This remains an experimental SM120-specific candidate, not a general production-support claim.

The public repository contains a standalone, sanitized research snapshot. Model weights, credentials, runtime binaries, raw operational logs and ordinary transient JSONL files are excluded. Explicitly selected numerical evidence is archived.

## Alpha release boundary

The release candidate freezes strict Eager/Graph 258. The [MoE gate warmed result](benchmarks/performance-sm120/moe-gate-performance-v1/README.md) is archived as a numerical pass without demonstrated end-to-end performance gain; it is not enabled in the recommended release. See [release reproduction](docs/ALPHA_RELEASE.md) for the offline verification entry point and limitations.

## Public evidence provenance

This public snapshot uses consistent pseudonyms for physical GPU and boot identifiers. Dependent file digests have been recomputed, and the private originals are retained without modification. See [public evidence provenance](docs/PUBLIC_EVIDENCE.md) and the [derivation manifest](reproducibility/public-derivation.json). The archived data and CPU verifier support offline checks; no claim is made that this snapshot includes all original operational logs or a verified GPU installation.
