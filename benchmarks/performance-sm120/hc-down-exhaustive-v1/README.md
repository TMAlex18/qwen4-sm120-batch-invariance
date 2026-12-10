# Fixed HC down-projection tile — exhaustive sampled-shape and CUDA Graph gate

**PASS**, 2026-12-10, same SM120 G4 identity as the warmed baseline and the completed HC tile probe.

Selected tile: M16/N64/K64, group size 8, 4 warps, 3 stages. Down projection only, with N/K restricted to 272/8192 or 256/8192. All source and checkpoint identities are locked; the selected real weight digests match the previous probe.

- Three real checkpoint weight fixtures (layer 0 attention, layer 37 MLP, final mixer).
- All integer M=1..258 and two independent synthetic activation layouts per fixture: 1548/1548 comparisons exact, including finite-output and singleton-anchor gates.
- Actual CUDA Graph capture at widths 1, 2, 3, 4, five distinct input replays per width and fixture: 60/60 comparisons exact, stable output addresses.
- No source modifications, no fused arithmetic, no runtime integration, no performance claim from this numerical probe.

This is isolated direct persistent GEMM evidence, not whole-engine Graph or full-model Top-20 parity. Explicit zero padding in the merged fixtures is not proof about installed model padding. Integer-shape coverage is not exhaustive over all activation values.

Next gate: construct a narrowly scoped opt-in HC down-projection candidate, preserve the pinned reference and non-opt-in dispatch, audit actual weight geometry and route usage, then require full-model regression and warmed performance. Leave the up projection and accepted V4/V5 untouched.

Archive contains the actual report, journal, independent validation and SHA256SUMS. Original log is in `artifacts/hc-down-exhaustive-v1/worker.log`, digest recorded in the journal. Reproduce using `python tools/check_qwen4_hc_down_exhaustive.py artifacts/hc-down-exhaustive-v1`. See [prior measured tile probe](../hc-tile-probe-v1/README.md).
