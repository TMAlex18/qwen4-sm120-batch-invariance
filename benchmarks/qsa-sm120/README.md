# SM120 synthetic QSA evidence (2026-12-05)

Historical component evidence. Fixed-2 QSA was subsequently integrated into the passing V4/V5 real-model gates; the synthetic scope limitations below still apply to these individual reports. See [current results](../../docs/RESULTS.md).

Original and candidate source hashes are recorded in the probe reports and overlay. These tests used synthetic tensors only; no checkpoint was loaded in the measurement process. They do not establish full-model batch invariance.

- Short-context smoke: BI on 13/13 value-equal comparisons; BI off 0/13. This probe used `torch.equal`, not a raw-bit comparison.
- Multi-page BF16: 46/46 BI-on raw-bit comparisons, 60/60 original versus candidate BI-off raw-bit comparisons. Tested lengths 63, 1089, 2051 and 4097, with separate prefill and decode configurations. Maximum sampled FP32-reference relative L2 error: 0.296996% (candidate on), 0.291392% (off).
- Synthetic cost: 23/23 within-shape repeat and target-row invariance checks. Decode ratio 0.986–1.009; prefill ratio 0.983–2.433. At 256 query rows, measured peak allocation increment with BI on is 134.516 MiB, including output and temporary allocations, not an independently isolated workspace measurement. CUDA-event measurements do not establish end-to-end service throughput.

The recorded results do not validate FP8 main KV, full model integration, cross-prefill/decode equivalence, long-context scheduling or CUDA Graph replay. The installed runtime source remained unchanged.

## Cross-config comparison

The fourth probe compares the same final logical query in prefill and decode configurations. Original and candidate-off: 5/21 exact BF16 bit patterns each. Candidate-on: 21/21, with maximum sampled FP32-reference relative L2 error 0.291392%. Tested synthetic inputs only; this is not an end-to-end model prefill/decode equivalence result.

## Fixed-topology cost comparison

The fifth probe compares four fixed Split-K configurations on synthetic BF16 inputs. Each passed 14/14 target-row, repeatability and finite-output checks; maximum sampled FP32-reference relative L2 error was below 0.3%. Fixed-2 used 10.03125 MiB peak allocation increment compared with 134.515625 MiB for fixed-33. These are observed allocation increments, including output and temporary tensors, not a complete serving-memory model. Timing was measured on an idle shared device with a resident model; results are preliminary and do not establish an end-to-end speedup. No production configuration was selected.

## Independent retest

A new seed (20261206), four context lengths (127, 1088, 1089, 8193), up to 512 query rows, and five randomized paired timing blocks produced 108 records, all passing the sampled target-row, repetition and reference-error gates. Each configuration has 27 records. Fixed-2 achieved a median prefill ratio of 0.985 and a worst measured ratio of 1.189 (8193 tokens, 512 rows), with peak allocation increment 20.0625 MiB. Fixed-33 peaked at 270 MiB and 4.798 times the original-path latency. Across these configurations the reference relative L2 error remained below 0.3%. This is evidence from one GPU and synthetic BF16 selected-KV inputs, not full-model throughput or whole-model batch invariance. No installed source or serving configuration was changed.

## Fixed-2 CUDA Graph replay (2026-12-06)

On a fresh G4 RTX PRO 6000 Blackwell Server Edition runtime, all 30 replay cases (15 prefill and 15 decode) and all 64 standalone reference comparisons passed raw-bit equality. Six separately captured graphs were replayed with in-place metadata and input changes. Eager parity, repeated replay, finite outputs, stale-output controls, and source-integrity checks all passed. The report was recovered inline, hash-verified and independently validated. A previous G4 run emitted the same report SHA-256 but its raw report was lost during session reclamation; only the recovered report is archived as independently checked evidence. Scope remains synthetic BF16 selected-KV QSA; neither full-model graphs nor GDN BI is established.
