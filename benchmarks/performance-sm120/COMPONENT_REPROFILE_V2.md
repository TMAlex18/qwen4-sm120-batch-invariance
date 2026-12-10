# Current-reference component reprofile V2 — submitted 2026-12-10

The latest accepted strict threshold + HC down + budget258 Eager/Graph is frozen. This is a separate diagnostic, not a modification or warmed throughput trial.

## Plan

Reuse the original six component workloads and add 16K singleton prefill and generation. The [frozen plan](qwen4_reprofile_plan_v2.json) reconstructs exact current scheduler rows, actual replay descriptors and output IDs from the three archived warmed reference arms. Preserve old profiling observations wherever the complete scheduler row still exists, then select evenly distributed representatives for each phase and include exact counterparts in the fresh control. Do not pair by token count alone.

| Actual arm | Budget | Distinct selected steps | Eager prefill/mixed/decode | Graph replay steps | Repetitions |
|---|---:|---:|---|---:|---:|
| Strict Eager | 258 | 49 | 20 / 11 / 18 | 0 | 2 |
| Strict Graph | 258 | 49 | 20 / 11 / 0 | 18 | 2 |
| Fresh BI-off Eager | 256 | 51 | 20 / 12 / 19 | 0 | 2 |

Eight profiles, two warmups per profile per arm; two diagnostic passes (second in reverse profile order). 298 planned selected-step observations. Thirty-one exact strict/off step pairs; all 49 strict steps have strict Eager/Graph counterparts, of which 31 are Eager and 18 pure-decode actual replay. Unmatched mixed rows remain separately characterized. Historical V4 and off observations are compared only at exact overlapping scheduler rows. Fresh off may differ numerically from the archived off outputs; record the verdict without treating this negative control as a quality reference. Strict outputs must match the accepted archived reference.

## Measurements

Record the original model/MoE/GDN/QSA/indexer/Top-K/PLE/HC inclusive intervals and additionally HC down path, actual strict down GEMM, up GEMM (prefix-scoped ReplicatedLinear call), up/gate/mix, combine norm, grouped norm, gate mix and SiLU; also fused QSA prepare, prefill score and MoE shared-expert ranges. Track actual topk rows/width and flags, HC projection shape, event parent, main/aux stream role and same-stream offsets from root start. Validate 81 HC down/up paths, actual 81 strict down/up GEMMs, 40 MoE, 30 GDN, 10 QSA/indexer, one PLE per selected strict Eager step. Verify that direct main-stream root children do not overlap beyond event resolution; compute their union and explicit uncovered interval. Nested and auxiliary intervals remain separate. These are instrumented current-stream envelopes, not additive kernel attribution.

Graph is captured normally before installing hooks; record actual selected Graph replay root envelopes only. Do not infer captured layer/kernel times from Python calls that only run during capture. The exact-step Strict Eager components are diagnostic context, not a decomposition of Graph replay. Graph replay and Eager model-forward root boundaries differ. Fresh off is Eager256, not a same-mode non-BI Graph control. Modes are sequential on the same GPU/boot; clock/thermal drift and deeper instrumentation limit comparisons with older single observations.

## Run

Worker `experiments/qwen4_component_reprofile_v2.py`, foreground supervisor `experiments/qwen4_component_reprofile_foreground_v2.py`, controller `tools/run_qwen4_component_reprofile.py`, independent checker `tools/check_qwen4_component_reprofile.py`. Revalidate the accepted strict Graph gate before staging. Controller executes strict Eager -> strict Graph -> fresh off Eager sequentially under the existing exclusive GPU lock, recovering and independently checking each arm before proceeding. Original source overlays and runtime remain unchanged; no duplicate inference retry. Raw outputs in `artifacts/component-reprofile-v2/`. Only after complete validated reports, rank remaining component interval deltas and choose the next isolated optimization. No fresh profiling result claimed at submission.

## First arm accepted; transport recovery (2026-12-10)

Strict Eager completed, independently validated 98/98 observations, all 16/16 profiled output sequences and 16 warmups matching frozen strict reference. The raw report digest is `72afcb95861df4f9181ff2192700e0b0702d855df20cc7909c0b1c2b12ceccc6`, original log digest `5545072bf4ad76be1b9731dadd1e1b721b9b9a1024a33a65f895c1c6b77bb768`. Raw evidence and validation remain under artifacts until full suite archival. A subsequent Graph CLI attempt failed with TLS EOF before a Graph journal entry or arm file existed. The controller originally stopped with StopIteration. Remote journal and file listing confirmed the identical completed Eager prefix and ready state, not a running or failed GPU arm. The new `--resume-ready` option requires matching local/remote ready journals, proper completed prefix, prior exact report/log digests and independent validation, no unexpected remote arm files, and exact staged source hashes before executing only the remaining modes. The supervisor independently rechecks the prior remote files under its lock. Preserve the previous stopped status locally. Remaining arms resubmitted; no Eager rerun.

Preliminary Strict Eager component medians (ms, selected step medians over two repeats then phase medians):

| Component | Prefill (20 steps) | Mixed (11) | Decode Eager (18) |
|---|---:|---:|---:|
| Model | 66.5391 | 72.9869 | 53.4267 |
| MoE | 44.4826 | 41.4518 | 17.4156 |
| GDN | 9.1249 | 13.0801 | 12.5526 |
| HC down GEMM | 4.6078 | 4.6151 | 5.2892 |
| HC up GEMM | 1.1722 | 2.6779 | 4.5898 |
| QSA | 4.0764 | 6.0032 | 6.0363 |
| Top-K | 0.5496 | 1.2350 | 1.2954 |

These are inclusive instrumented intervals, not additive kernel durations. Historical V4 overlap has 19 exact step pairs (9 prefill, 3 mixed, 7 decode), but deeper instrumentation and temporal drift prohibit causal attribution. No fresh off or Graph interval comparison yet. MoE is the largest observed prefill envelope, not necessarily the largest excess over the fresh off control.

## Completed three-arm gate

[Archived validated results](component-reprofile-v2/README.md): all 298 observations, 31 strict/off Eager exact step pairs, 31 strict Graph Eager/strict Eager pairs and 18 pure-decode Graph replay pairs passed. Both strict arms match 16/16 diagnostic samples; the off negative control matches 7/16 archived samples. MoE is the largest measured positive prefill/mixed interval delta (+6.51/+7.03 ms); HC down/up and GDN remain priorities for Eager decode. Main and aux stream measurements cannot be summed. Next isolate shared/routed MoE and stream dependencies on actual identical fixtures, not switch backend based on inclusive profiling alone. Original reports losslessly gzip-archived with raw hashes; accepted overlays unchanged.
