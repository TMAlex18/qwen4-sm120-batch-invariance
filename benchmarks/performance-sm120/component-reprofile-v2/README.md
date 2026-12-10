# Current-reference component reprofile V2 — PASS, 2026-12-10

All three arms and 298 selected-step observations pass the independent checker on the same SM120 GPU/boot. Strict Eager: 98 observations, 16/16 diagnostic output samples exact. Strict Graph: 98 observations, 16/16 exact, including 36 actual selected Graph replay envelopes. Fresh off Eager: 102 observations, 7/16 diagnostic output samples match archived off (negative control divergence, not a numerical gate failure). Earlier TLS EOF was recovered from the independently verified completed Eager prefix, without repeating it.

## Exact step comparisons

31 full-scheduler-row strict/off Eager pairs (18 prefill, 3 mixed, 10 decode). Each step has two observations per arm; compare their medians and then take phase medians of the paired differences. Positive means the strict BI path is slower.

| Component | Prefill delta ms | Mixed delta ms | Decode delta ms |
|---|---:|---:|---:|
| Model forward | +9.0558 | +10.4235 | +11.1629 |
| MoE | +6.5058 | +7.0348 | +3.0709 |
| HC down path | +2.4176 | +2.5401 | +3.9065 |
| HC up GEMM | +0.0172 | +1.9721 | +2.8025 |
| HC combine-and-mix | +0.4193 | +1.8706 | +2.2377 |
| GDN | +1.3649 | -0.0907 | +3.6616 |
| GDN output projection | +0.2210 | +1.0348 | +1.6241 |
| QSA | +0.7632 | +1.8167 | +1.9392 |
| Top-K | +0.2291 | +0.9649 | +1.0322 |
| Gated norm | -0.8466 | -0.9899 | -0.7693 |

All 18 prefill pairs have positive MoE differences. MoE is the largest observed positive prefill/mixed component delta. Strict/off prefill auxiliary-stream shared expert median sums are 5.3171/2.4739 ms over 40 observations each (unpaired medians, not main-stream attribution). This motivates separating routed experts, shared experts, router/dispatch and stream waits before proposing changes. The mixed pairs are only three, and the ten exact decode pairs are singleton decode. HC down/up and GDN remain relevant there, but the actual Graph internals have not been decomposed.

31 strict Graph Eager/strict Eager pairs (20 prefill, 11 mixed): median forward ratios 1.0016/1.0019. 18 exact pure-decode pairs, Eager forward vs actual Graph replay: median ratio 0.3401, median paired delta -35.0701 ms. Unpaired root medians 53.4267/17.7722 ms. These different root boundaries and heavily instrumented Eager measurements do not estimate real serving acceleration.

## Interpretation limits

Nested main-stream intervals overlap; auxiliary-stream intervals are separate and cannot be added to the main critical path. Direct-root union and uncovered intervals are retained in validation. No causal kernel attribution. Two observations per step, sequential arms with sampled clocks: strict Eager 2332–2392 MHz, 37–44 C; strict Graph 2332–2422 MHz, 39–44 C; off Eager 2325–2332 MHz, 36–44 C. Fresh off vs old off model interval medians are 1.1441/1.1239/1.1632 for prefill/mixed/decode on exact overlapping rows; changed instrumentation alone precludes attributing historical deltas to kernel speedups. Off is Eager256, strict is 258; different numerical paths and MoE backends. Same-mode BI-off Graph and task quality are still separate pending controls. Do not change accepted overlays based on this diagnostic alone.

## Evidence and reproducibility

Three original large raw JSON reports are stored as lossless gzip files to avoid giant text artifacts. `raw-index.json` records original SHA-256 and byte count, plus archive names. The journal and validation are preserved byte-for-byte. `SHA256SUMS` covers archived bytes; decompression of each report was verified against original raw bytes. Original worker logs remain in local `artifacts/component-reprofile-v2/` and their digests in the journal. Run the existing checker against that directory:

```
python tools/check_qwen4_component_reprofile.py artifacts/component-reprofile-v2
```

For a scratch copy, decompress the three gzip files to their original names, copy journal/validation and the original three log files, check original raw digests, then run the same checker. No synthetic logs or observations. See [design and recovery](../COMPONENT_REPROFILE_V2.md).

**Next:** isolate MoE component paths and actual routed expert workloads on frozen same-input fixtures, retain strict numerical invariance, then decide candidate. HC down/up and GDN are secondary targets. No new GPU experiment submitted by this archival step.
