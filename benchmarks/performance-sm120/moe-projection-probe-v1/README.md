# Actual shared/router projection isolation — PASS, 2026-12-10

Same accepted strict Eager 258 checkpoint and same SM120 physical GPU/boot. Re-captured all 27 fixtures with exact previously archived activation, routing, output and loaded weight hashes. All four workload schedules and generated IDs match. The 108 actual projection fixtures (four projections per fixture) each compare six configurations across the original sampled partition matrix. All 3672/3672 comparisons are byte-exact. The actual reference configuration resolver is independently reconstructed from the pinned SM120 source table.

## Results

| Projection | Selected alternative | Median reference/candidate latency ratio | Minimum ratio | Faster fixtures |
|---|---|---:|---:|---:|
| Shared gate/up (N1024 K2048) | M32/N64 | 1.0028 | 0.9496 | 15/27 |
| Shared down (N2048 K512) | M32/N128 | 1.0209 | 0.9819 | 23/27 |
| Shared expert gate (N1 K2048) | M16/N32 | 2.3525 | 2.2367 | 27/27 |
| Router gate (N256 K2048) | M16/N32 | 2.3020 | 2.2123 | 27/27 |

All alternatives use the original fixed K64 and group 8; tested M16/N32 uses four warps, three stages. The two narrow gate reference shapes have no SM120 tuned entry and use M128/N128/K64, eight warps, three stages. Shared gate/up and down already have tuned M buckets; no blanket replacement is justified. Preserve both up/down and routed expert configurations. Example M256 median direct projection microseconds: shared gate 40.598 -> 17.480, router 40.590 -> 17.624. M1: shared gate 39.680 -> 17.200, router 40.637 -> 17.328. Same-kernel CUDA-event envelopes include allocation/launch gaps; isolated repeated projection timing is not whole-path or model throughput.

Only select the two gate configurations for expanded numerical and real Graph replay validation. The new probe uses six actual locked checkpoint weight tensors matching this report's loaded-weight digests, independent synthetic activation banks, all M1..258 and two companion layouts (3096 comparisons), widths1..4, paired reference/candidate captures (24 width/weight cases, 48 actual captures), five changing-input replay pairs each (120), and shuffled Graph timing blocks. No accepted overlay or kernel change, no production readiness or model-level acceleration claim.

Raw report, journal and independent validation archived byte-for-byte. Original worker log remains in artifacts/moe-projection-probe-v1, with digest in the journal. Revalidate with `python tools/check_qwen4_moe_projection_probe.py artifacts/moe-projection-probe-v1`. See [design](../../../research/MOE_PROJECTION_PROBE.md).
