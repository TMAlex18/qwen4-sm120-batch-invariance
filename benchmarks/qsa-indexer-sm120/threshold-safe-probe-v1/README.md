# Strict GPU threshold recovery — PASS

A separate experimental candidate implements exact finite-binary32 cutoff recovery inside the Triton row program. Numeric order is mapped to unsigned integer keys, normalizing signed zeros. An invalid cutoff in a finite valid competitive row triggers a monotonic 32-bit rank search; ties are selected by ascending logical ID. Status 1 is a certified fast path, 2 exact recovery, and 0 unsupported geometry or nonfinite valid score. The strict caller enqueues torch._assert_async over the status tensor, before any consumer, without host synchronization.

| Gate | Result |
|---|---:|
| Normal Eager rows | 518/518 exact; 0 fallback |
| Deliberately injected NaN cutoff | 518/518 exact; 133 competitive fallback rows |
| Changing-input CUDA Graph replay with injected cutoff | 90/90 exact; 66 fallback rows |
| Malformed cases | 8/8 expected outcomes (4 recovered, 4 rejected) |
| Separate invalid-input CUDA contexts | Eager and actual Graph replay both trigger expected device assertion |

The negative checks run in disposable subprocess contexts; an unsupported valid-score/metadata domain invalidates the context, not merely one request. This is an experimental fail-closed contract, not a recoverable production serving error. The exact recovery path is tested, but its latency and the strict wrapper's normal-path overhead are **not** measured by the earlier selector benchmark. No claim that the previous 2.16x/2.67x speedup applies to this version.

Raw report, journal and independent validation archived. Original log in artifacts/qsa-threshold-safe-probe-v1. Revalidate with `python tools/check_qsa_threshold_safe_probe.py artifacts/qsa-threshold-safe-probe-v1`. The next joint probe exercises actual fused prepare, fixed-2 attention and strict selection with the original synthetic long-context metadata and history fixtures. Selector input is split only for historical >258-row fixtures; the actual accepted runtime scope remains unchanged.
