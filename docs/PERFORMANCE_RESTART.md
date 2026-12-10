# Foreground restart procedure (2026-12-08)

The previous warmed suite lost its G4 instance after completing the pristine arm. The preserved old report is cross-instance reference only. The v1 workload and numerical worker are unchanged.

The new controller invokes a single actual benchmark arm as a normal foreground notebook execution and retrieves its completed report and log before starting another. It binds a suite to the GPU UUID and boot ID, holds an exclusive performance-worker lock, refuses wrong mode order, checks all earlier arm hashes, uses bounded execution, and never retries an existing incomplete arm automatically. A new attempt requires a fresh run ID. This is normal execution of requested computation, not a guarantee against runtime reclamation.

## Preconditions

1. Reauthorize the remote execution CLI interactively if requested; do not copy authorization codes or credentials into the project.
2. Allocate a G4 and restore the pinned runtime, checkpoint and tokenizer files using the existing recovery workflow. Do not start a benchmark before the restored files pass their checks.
3. Confirm the current session endpoint with your remote execution CLI. The controller does not allocate a runtime or automate authentication.
4. Preserve the original verified V4 and V5 overlay ZIP files in the local artifact paths used by the controller. The worker and frozen performance plan are hash-pinned.

From the repository root, using a configured remote controller Python environment:

```powershell
$py = '<path-to-controller-python>'
$endpoint = '<actual-current-g4-endpoint>'
$run = 'g4-r2'
& $py tools/run_qwen4_warmed_performance_foreground.py --endpoint $endpoint --run-id $run --mode off_eager
& $py tools/run_qwen4_warmed_performance_foreground.py --endpoint $endpoint --run-id $run --mode bi_eager
& $py tools/run_qwen4_warmed_performance_foreground.py --endpoint $endpoint --run-id $run --mode bi_graph
```

Run these sequentially, only after each arm succeeds. On CLI disconnect, inspect the actual journal first, without restarting inference:

```powershell
& $py tools/run_qwen4_warmed_performance_foreground.py --endpoint $endpoint --run-id $run --recover-only
```

A completed arm is recovered and independently checked, not rerun. Running, failed or missing evidence must be investigated. If the instance disappeared, use a new suite on a replacement instance; never splice two GPU instances into a controlled result. Local completed reports and logs are stored under `artifacts/qwen4-warmed-performance-<run-id>/`. Full-suite validation uses the existing independent checker; all three modes must complete.

An earlier December 8 restart attempt did not obtain an active instance. On December 10 the restored G4 successfully completed all three arms using this foreground controller, and independent validation passed. The original model restore encountered an already-existing tokenizer-compat directory after downloading all weights; finalization rehashed all 54 files and checked the five existing tokenizer files against the pinned lock without redownloading. See [complete performance evidence](../benchmarks/performance-sm120/g4-r2-20261210/README.md).
