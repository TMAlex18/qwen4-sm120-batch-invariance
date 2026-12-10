# Scoped narrow MoE gate full-checkpoint Eager numerical gate — PASS

Same accepted SM120 G4 GPU and boot, strict Eager258 parent, explicit gate-only flag. The actual frozen 583-call regression passes all 1162 generated token/finish/returned Top-20 exact comparisons against strict Eager, all original V4 checks and 7156 exact scheduler steps. All 81 HC identities/weights and route accounting remain exact. Strict Top-K observed 79160 helper calls and 3716500 fast-valid rows, zero recovery.

80 actual marked gate modules (40 layers, router and shared gates), including all six weight hashes from the prior real projection gate. Router gate: 286240 actual calls, 14866000 rows; shared gate: 286240 calls, 14866000 rows. Each output is byte-exact to the original same-input BF16 persistent linear reference. 286240 actual routing calls and 14866000 route rows match independent recomputation on the same logits using the pinned FusedTopKRouter. This is not a comparison to archived prior per-route traces. No accounting failures. Installed source unchanged.

The audited Eager run intentionally recomputes projections and routing and synchronizes for numerical checks; elapsed time is not performance evidence. Bounded returned Top-20 exactness is not full-vocabulary or task-quality proof. The separate warmed Eager arm is submitted, not yet accepted; strict Graph and other prior overlays remain frozen.

Raw report, records, journal and independent validation archived byte-for-byte. Original worker log remains in artifacts/moe-gate-regression-v1 with digest in journal. Revalidate with `python tools/check_qwen4_moe_gate_regression.py artifacts/moe-gate-regression-v1`. See [candidate contract](../../../research/MOE_GATE_MODEL_CANDIDATE.md).
