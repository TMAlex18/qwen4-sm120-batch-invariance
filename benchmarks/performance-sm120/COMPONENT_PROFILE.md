# Diagnostic component profiling — 2026-12-10

Status: **PASS**. Both diagnostic arms completed, with 60 observed steps and 23 exact pairs, on the original warmed-suite GPU/boot. [Archived results](component-profile-v1/README.md) identify HyperConnection as the largest observed positive component interval delta. These are diagnostic intervals, not isolated kernel latencies.

## Motivation: scheduler difference is already measured

The original first-warmup route audits in [the completed suite](g4-r2-20261210/README.md) show the following exact step counts. Each cell gives pure prefill / mixed / pure decode steps. These are scheduler counts, not measured component latencies.

| Profile | Pristine Eager | V4 BI Eager |
|---|---:|---:|
| prefill_4096_b4 | 64 / 0 / 0 | 64 / 0 / 0 |
| generate_128_b1 | 1 / 0 / 63 | 1 / 0 / 63 |
| generate_128_b4 | 1 / 2 / 63 | 1 / 2 / 63 |
| generate_4096_b4 | 32 / 33 / 63 | 32 / 48 / 63 |
| generate_16320_b4 | 192 / 65 / 63 | 192 / 95 / 63 |
| mixed_128_8193 | 2 / 63 / 63 | 2 / 63 / 63 |

The bounded BI scheduler preserves 64-token alignment for nonfinal prefill chunks and avoids a resumed one-token tail. This alters actual mixed-step geometry. The two long four-request cases require 15 and 30 extra mixed steps respectively; their larger wall-time penalty is not automatically attributable to stable sorting or any single kernel.

The companion [scheduler budget replay](SCHEDULER_BUDGET.md) exactly reproduces the 28 archived Eager traces and models a minimal 258-token Eager configuration. It is CPU evidence only and does not alter this already launched 256-budget profiling suite.

## Diagnostic design

- [Frozen profile plan](qwen4_component_profile_plan_v1.json), reconstructed from the exact accepted raw warmup traces by `tools/build_qwen4_component_profile_plan.py`.
- Six original profiles, two warmups per mode, and 30 instrumented steps per mode. Twenty-three paired steps match the complete scheduler row lists, including request identities, positions, prompt lengths and scheduled-token counts. Seven unmatched mixed steps per mode are retained separately.
- Both arms are Eager; use the pristine path and frozen V4 overlay. The profile worker reuses the byte-pinned accepted benchmark initialization and route audit. Additional model, layernorm and hyperconnection source hashes are checked. The original benchmark worker is not modified.
- Record inclusive CUDA current-stream event envelopes for full model, MoE, GDN, GDN core/output projection/gated RMSNorm, QSA, indexer, paged selection, Top-K, attention implementation, PLE and hyperconnection calls. Preinitialize event handles outside the observed ranges, synchronize only at the existing call boundary and verify same-stream recording. Record the actual Top-K row/width and selection branch.
- These ranges include Python/launch gaps and can overlap or nest; they must not be added to produce a kernel-time breakdown. MoE may use auxiliary streams. One observation per matched step is diagnostic, not a replacement for the five-trial warmed benchmark. A dedicated kernel profiler or isolated microbenchmark is required for causal attribution.
- The independent checker requires all expected step identities, model-layer call counts, BI output parity against the archived same-device reference, exact overlay/configuration, original report/log hashes and matching GPU UUID/boot ID. BI-off output divergence is recorded rather than treated as a failure of the control.
- Four new CPU tests cover plan reconstruction, complete pairing and unmatched coverage, rejection of shape drift and source transformation compilation. Total standard-library tests: 95/95.

## Run and recover

The foreground arm launcher is `experiments/qwen4_component_profile_foreground_v1.py`. The local controller `tools/run_qwen4_component_profile.py` stages the new files, verifies the existing same-device runtime, runs one arm at a time under the existing GPU lock, and recovers/validates each completed report before continuing. It never retries a partially executed inference. The local output directory is `artifacts/component-profile-v1/`. The paired checker is `python tools/check_qwen4_component_profile.py artifacts/component-profile-v1`. The current suite is bound to the December 10 GPU and boot; if the instance disappears, a fresh matched baseline/diagnostic plan is needed rather than merging across devices.

Next: first evaluate the 258-token Eager budget, then isolate HyperConnection down/up and combine paths and evaluate deterministic Top-K candidates. Preserve the accepted V4/V5 reference and require full regression for any new configuration or kernel.
