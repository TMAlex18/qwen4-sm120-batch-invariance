# Research alpha: v0.1.0-alpha candidate

## What is released

Independent, bounded batch-invariant inference engineering for Qwen4-35B-A3B on RTX PRO 6000 Blackwell (SM120). The recommended configuration is the accepted strict threshold Top-K, HC down-only tiling, scheduler budget 258, and exact-shape decode-only CUDA Graph. The Eager variant is accepted separately. No model weights are changed. This is a research snapshot, not a general-purpose production serving release.

### Offline reproducibility (Python 3.11+)

From a fresh checkout with LF bytes preserved, run:

```sh
python tools/verify_alpha_release.py
```

This verifies the archive manifests (154 entries in this snapshot), reconstructs the accepted Eager and Graph source overlays, independently rechecks the frozen numerical records against the existing regression logic and HC reference, and runs 184 standard-library CPU tests. Both numerical records contain 583 calls and 1,162 exact outputs; Graph contains 5,037 actual replays. This verification does not execute GPU kernels, independently repeat the timed-JIT log audit, or verify the external Phase 0 assets. The archived worker reports retain the historical evidence and the original local log hashes; full log-based gate validation requires those original logs. The historical pytest/vLLM test module is separately excluded from the standard-library suite.

### Rebuild overlays

```sh
python tools/build_qwen4_threshold_candidate_v2.py artifacts/alpha-eager
python tools/build_qwen4_threshold_graph_candidate.py artifacts/alpha-graph
```

Choose new output directories; these are process-local source overlay artifacts, not wheel installations. Follow the actual GPU worker prerequisites in [REGRESSION_GATE.md](REGRESSION_GATE.md) and the [architecture scope](ARCHITECTURE.md). Do not use these overlays on an arbitrary vLLM version.

The pinned checkpoint file lock is now shipped at `reproducibility/model-lock.json`. It lists 54 files including 33 safetensors. Obtain the exact revision separately:

```sh
hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir /content/Qwen4-35B-A3B
```

This is a model download command, not a complete GPU environment bootstrap. Check the bytes and SHA-256 of all locked files before running. The original worker also expects the model lock at `/content/g4-restore-stage/g4-sm120-runtime/model-lock.json`. The exact pinned vLLM wheel, Torch/CUDA environment and tokenizer compatibility files are required. The original runtime archive is external and is not redistributed; a fresh machine GPU installation has not yet been validated. A compatible public runtime acquisition recipe remains a separate reproducibility task.

### Claims and limitations

The recommended Graph path has a median of 95.15% of original Off Eager throughput over 14 profiles (84.03% prefill, 117.39% generation/mixed); these are medians of per-profile ratios, not pooled throughput. Off and BI use different execution modes and MoE backends; there is no matched Off Graph result and the runs were sequential. No causal performance improvement from BI alone is claimed. Task-quality equivalence has not been established. Exactness is for returned token IDs, finish reason, and finite returned Top-20 logprobs, not all logits. Scope: single GPU, up to four requests, 16K total context per request, synchronous non-speculative execution; no MTP, prefix caching, preemption, or prefill/mixed Graph. The strict error path can abort the CUDA context.

The latest MoE gate-only experiment is a negative performance result, retained for transparency; it is not enabled in the recommended configuration. See [MoE warmed result](../benchmarks/performance-sm120/moe-gate-performance-v1/README.md).

### Related work

- [vLLM Qwen4 day-0 support, December 4, 2026](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b): upstream GB200 rollout/trainer parity is a different hardware, precision and workload configuration, not the same experiment.
- [vLLM batch invariance](https://docs.vllm.ai/en/latest/features/batch_invariance/): upstream BI is under active development. No novelty priority or upstream merge-readiness claim is made.
- [Pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920).

## Maintenance boundary

Freeze the accepted strict configuration. Research improvements are developed separately and require independent numerical and performance gates before inclusion. The next research priorities are matched Off Graph and task quality, then deeper MoE/prefill optimization and expanded serving features. Preserve negative controls and do not reinterpret historical results.

## Public snapshot provenance

The public snapshot uses pseudonymized hardware/run identity fields and re-pinned dependent file digests. The original data are retained privately. See [PUBLIC_EVIDENCE.md](PUBLIC_EVIDENCE.md) for the derivation method and explicit limits of the offline verification.
