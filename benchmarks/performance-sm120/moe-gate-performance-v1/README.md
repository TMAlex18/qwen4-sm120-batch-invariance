# MoE gate-only Eager 258: numerical pass, no demonstrated end-to-end speedup

The full-model numerical prerequisite passed 583 calls and 1,162 exact returned outputs. This separate warmed run completed 28 warmups and 70 timed calls, with 217/217 exact generated sequences across 23/23 groups and zero timed JIT warnings. The existing full validator was rerun against the original local reports and logs before archiving.

| Workload | Strict Eager tokens/s | Gate Eager tokens/s | Ratio |
|---|---:|---:|---:|
| generate_128_b1 | 23.733 | 23.490 | 0.98973 |
| generate_128_b2 | 45.921 | 45.331 | 0.98715 |
| generate_128_b4 | 89.588 | 88.908 | 0.99242 |
| generate_16320_b1 | 10.383 | 10.242 | 0.98646 |
| generate_16320_b4 | 14.554 | 14.546 | 0.99946 |
| generate_4096_b1 | 18.220 | 17.962 | 0.98584 |
| generate_4096_b4 | 38.674 | 38.830 | 1.00404 |
| mixed_128_8193 | 19.304 | 19.174 | 0.99328 |

Median per-profile throughput ratios: 0.994159 overall, 0.996874 prefill, 0.991074 generation/mixed. Same physical device and boot, noncontemporaneous runs; small differences are not established causal effects. The isolated gate speedups do not establish an end-to-end improvement. This candidate is **not** part of the recommended alpha configuration.

Original report, journal and validation bytes are retained. Original worker log remains in the private research artifacts directory. Graph integration and Graph performance remain untested.
