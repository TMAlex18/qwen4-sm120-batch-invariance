# HC projection tiles — isolated probe completed 2026-12-10

**PASS** for the declared isolated reference and candidate comparisons. Six real-checkpoint projection fixtures, 13 row counts, seven configurations including reference, two activation layouts: 1092 comparisons, all byte-exact and finite. Each fixture has 91/91 eligible configuration/shape pairs. All 39 shape/row groups are exact across their available fixtures for each configuration. Reference singleton-anchor gate passes.

| N x K | Fixed tile M16/N64/K64, 4 warps, 3 stages: minimum observed speedup | Median across per-M worst-fixture ratios |
|---|---:|---:|
| 272 x 8192 | 3.1412x | 4.5115x |
| 256 x 8192 | 4.5132x | 4.5392x |
| 8192 x 256 | 0.8919x | 1.6054x |

For merged down N=272, M=2–4, reference median event envelopes are approximately 142.2–142.4 us, candidate approximately 31.5 us. This is an isolated repeated-call CUDA event envelope (includes launch/allocation gaps), with warm synthetic activations and selected real checkpoint weights. It is not an end-to-end latency estimate.

Prioritize **only down projection** with one fixed candidate M16/N64/K64, 4 warps, 3 stages. This has the most robust improvement across the observed down fixtures; M32/N64 is faster at some larger merged M but is not the first intervention. Keep the up projection unchanged because its improvement is inconsistent (some sampled shapes regress). Preserve K order, BF16 boundaries, and original operation structure. The existing probe uses explicit zero padding for merged fixtures and does not establish the actual loaded model padding contents. No candidate is integrated or accepted into the model yet.

Expanded gate: cover every integer M=1..258 with independent synthetic activations and changed-companion layouts, require exact agreement against actual installed BI linear and singleton anchors, then capture/replay real CUDA Graphs at widths 1/2/3/4 with changing inputs. After passing, a narrowly scoped opt-in down-projection candidate must pass actual full-model numerical and warmed performance gates. Preserve V4/V5 references.

Evidence: actual journal, report, validation and SHA256SUMS. The original worker log is local under `artifacts/hc-tile-probe-v1/` and its exact hash is in the journal. Revalidate with `python tools/check_qwen4_hc_tile_probe.py artifacts/hc-tile-probe-v1`. See [source findings and plan](../../../research/HC_TILE_EVALUATION.md).

The [expanded isolated gate](../hc-down-exhaustive-v1/README.md) subsequently passed 1548/1548 Eager and 60/60 real graph-replay comparisons.
