# Regression gates and reproducibility

Updated 2026-12-10. All commands run from the repository root with Python 3.11+ and PowerShell unless otherwise indicated. Offline validators and source-overlay builders do not require a GPU. The GPU runners require the pinned Linux runtime and model files.

## 1. Reproduce source overlays without modifying the installed wheel

Build into new local directories. These are review/reproduction artifacts, not a replacement of installed vLLM sources.

```powershell
python tools/build_qwen4_bi_norm_candidate.py artifacts/rebuild-v3
python tools/build_qwen4_bi_long_candidate.py artifacts/rebuild-v4
python tools/build_qwen4_bi_decode_graph_candidate.py artifacts/rebuild-v5
```

The builders compose verified baseline sources and emit a manifest of baseline/candidate hashes. Patch 0006 extends V2, 0007 extends V3 plus the pristine indexer ops source, and 0008 extends V4. Do not apply these as unrelated independent patches to an arbitrary upstream checkout. V5 has 13 overlay files; only its policy module differs from V4. GPU probes install a process-local import finder after checking the installed-source and overlay hashes.

The exact accepted engine parameters and resolved configuration are in the archived V4/V5 reports. See [architecture](ARCHITECTURE.md) for the scope and opt-in flags. The default non-opt-in execution paths remain separate.

## 2. Verify the archived full-model results

```powershell
$b = 'benchmarks/full-model-bi'
python tools/check_qwen4_full_bi_regression_v2.py "$b/qwen4_full_bi_regression_v2.json" "$b/qwen4_full_bi_regression_v2_records.jsonl"
python tools/check_qwen4_bi_off_control.py "$b/qwen4_full_bi_off_control_v1.json" "$b/qwen4_full_bi_off_control_v1_records.jsonl"
python tools/check_qwen4_full_bi_v4_regression.py "$b/qwen4_full_bi_v4_regression_v1.json" "$b/qwen4_full_bi_v4_regression_v1_records.jsonl"
python tools/check_qwen4_decode_graph_smoke.py "$b/qwen4_full_bi_decode_graph_smoke_v1.json" "$b/qwen4_full_bi_decode_graph_smoke_v1_records.jsonl"
python tools/check_qwen4_decode_graph_regression.py "$b/qwen4_full_bi_decode_graph_regression_v1.json" "$b/qwen4_full_bi_decode_graph_regression_v1_records.jsonl"
```

The accepted V3/V4/V5 correctness validators should exit 0. The pristine control checker exits 0 for a valid control report, not because it is batch invariant. The V2 regression checker should exit 2 for the valid archived mixed-step counterexample:

```powershell
python tools/check_qwen4_full_bi_regression.py "$b/qwen4_full_bi_regression_v1.json" "$b/qwen4_full_bi_regression_v1_records.jsonl"
```

For the correctness gates, exit 1 denotes malformed/incomplete evidence; exit 2 denotes valid evidence that fails the numerical or declared coverage gate. Read each checker's specific gate semantics.

The V4 and V5 regression checkers independently reconstruct workload identity from pinned inputs and prior archives, verify manifests and raw record digests, enforce scheduler continuity, budget and final request accounting, and check all output comparisons. The V4 checker additionally verifies exact canonical selection counts and fixed-norm coverage. The V5 checker requires actual graph replay for every pure decode step, exact graph width and no padding, and checks Python kernel-path counters only for Eager steps.

## 3. Component evidence and negative controls

```powershell
python tools/check_qsa_indexer_competitive.py benchmarks/qsa-indexer-sm120/qsa_indexer_competitive_v1.json
python tools/check_qsa_indexer_canonical.py benchmarks/qsa-indexer-sm120/qsa_indexer_canonical_v1.json
python tools/check_qsa_indexer_long_integration.py benchmarks/qsa-indexer-sm120/qsa_indexer_long_integration_v1.json
python tools/check_gdn_gated_norm_bi.py benchmarks/gdn-sm120/gdn_gated_norm_bi_v1.json
```

The original competitive selection audit is expected to return 2 (selection failure despite exact scores); the canonical and long integration checkers should return 0. See the component benchmark READMEs for other probe/checker pairs. Keep negative controls; do not edit a result to make a checker pass.

The archived activation trace is compressed. Extract to a new local artifact directory, then pass the extracted JSON and `benchmarks/full-model-bi/qwen4_mixed_trace_fixture_v1.json` to `tools/check_qwen4_mixed_activation_trace.py`. The full trace ZIP and its validation summary are hash-pinned.

## 4. Original Phase 0 baseline (external files)

The original 71-case, 514-call-per-mode records and runtime tarball are not committed. Their digests are listed in `benchmarks/baseline/SHA256SUMS`. On a machine holding the external Phase 0 archive:

```powershell
$raw = '<path-to-external-baseline-records>'
$runtime = '<path-to-external-runtime-archive>'
python tools/check_regression.py $raw --verify-baseline
python tools/check_regression.py $raw --verify-baseline --require-invariant
Get-FileHash $runtime -Algorithm SHA256
```

The first command validates the records; the second is expected to return 2 (not invariant). Eager and Graph each contain 514 calls and 1021 outputs; 466 single-iteration calls and 140 repeated conditions per mode are exact in their respective accounting/repeat checks. Long generation matches the same-mode serial reference in 50/112 token sequences and 16/112 full outputs; Eager/Graph cross-mode comparison is 112/112. This baseline used MTP/prefix caching, unlike the later same-configuration pristine control. The external files and tarball were re-hashed during the documentation update; a new checkout alone will not contain them.

## 5. Performance reproduction and archived evidence

The December 10 suite is **complete**. Its [reports and validation](../benchmarks/performance-sm120/g4-r2-20261210/README.md) are archived; full local logs are preserved in `artifacts/qwen4-warmed-performance-g4-r2-20261210/`. Revalidate with `python tools/check_qwen4_warmed_performance.py artifacts/qwen4-warmed-performance-g4-r2-20261210`. The earlier interrupted BI-off arm remains in `benchmarks/performance-sm120/` and must not be mixed into the completed suite. Do not manufacture a completed supervisor or log.

To revalidate only the recovered arm from the repository root, use the existing individual-mode validator:

```powershell
@'
from pathlib import Path
import sys, tempfile, json
sys.path.insert(0, "tools")
import check_qwen4_warmed_performance as c
with tempfile.TemporaryDirectory() as tmp:
    manifest = c.v4.build(Path(tmp) / "v4")
    result, _ = c.validate(
        Path("benchmarks/performance-sm120/off_eager.json"),
        c.build(), "off_eager", manifest,
        Path("artifacts/performance-v1/off_eager.log"),
    )
    print(json.dumps(result, indent=2, allow_nan=False))
'@ | python -
```

The optional local log is excluded from Git; without it the mode data and route checks remain reproducible, but the timed-JIT log check cannot be repeated. The archived validation records the original log digest and observation. The full-suite validator is used only after all three modes complete:

```powershell
python tools/check_qwen4_warmed_performance.py artifacts/performance-complete --output artifacts/performance-complete/validation.json
```

That directory must actually contain a completed supervisor, three mode reports and their worker logs. The output path must not exist. Generate a new frozen plan using `tools/build_qwen4_performance_plan.py` and compare its digest to the archived plan before a new experiment. Use the bounded worker in `experiments/qwen4_warmed_performance_v1.py`; repeat all modes on the same replacement instance, keeping the recovered arm separate. See [partial baseline](../benchmarks/performance-sm120/README.md).

## 6. GPU run provenance and acceptance

Use the pinned runtime archive, selected vendor sources, model lock (33 safetensors, 54 locked files), tokenizer-compat directory, exact overlay and workload plan. The source snapshot is not itself a complete runtime. Existing Linux runners expect the original paths under /content/Qwen4-35B-A3B and /content/g4-restore-stage; reconstruct those paths and verify the locked files rather than silently substituting another checkpoint.

The local controller and remote staging/restore scripts are environment-specific operational artifacts, not a portable installer. Run one bounded GPU worker at a time, use fresh output paths, verify actual device and free memory, and recover each completed report before starting the next mode. A disconnected CLI is not proof that the remote worker exited. Active GPU work should run in a normal foreground notebook cell; do not rely on a detached process to preserve the instance.

The accepted gate compares generated token IDs, finish reason and exact returned Top-20 logprobs, not unreturned vocabulary logits or every activation. Exact repeatability does not establish model quality. Record actual route/graph coverage rather than a configuration string, preserve evidence of failures, and disclose unsupported modes. See [results](RESULTS.md) and [test strategy](../tests/README.md).

## 7. Repository integrity and CPU tests

```powershell
@'
from pathlib import Path
import sys, unittest
loader = unittest.TestLoader()
suite = unittest.TestSuite()
for path in sorted(Path("tests").glob("test_*.py")):
    if path.name == "test_qsa_batch_invariant_dispatch.py":
        continue
    suite.addTests(loader.discover("tests", pattern=path.name))
sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
'@ | python -
```


The standard-library suite excludes the historical pytest-based `test_qsa_batch_invariant_dispatch.py`. That module imports vLLM QSA directly and must be run separately with pytest and the corresponding experimental QSA prototype in a compatible pinned runtime (not against an unmodified installed wheel). Its GPU-free dispatch assertions target the earlier prototype; the accepted fixed-2 overlay has its own source-level unit tests. On the current Windows environment, the 184 standard-library tests pass; the historical module cannot be imported because pytest/vLLM dependencies are absent. This is a local environment limitation, not a numerical test result.

The component and full-model directories each include SHA-256 manifests. Check the actual bytes of archived files. The baseline manifest is the exception: its raw records and runtime archive resolve to the external workspace described above. Archive digests should remain reproducible across environments; checkout line-ending conversion may change byte hashes, so preserve the pinned LF source/report bytes.

## 8. Current bounded HC Eager/Graph and threshold smoke

See [current project status](CURRENT_STATUS.md). Build the two HC overlays in fresh directories, then revalidate actual archived local evidence with the original logs:

```powershell
python tools/build_qwen4_bi_hc_down_candidate.py artifacts/rebuild-hc-eager
python tools/build_qwen4_hc_down_graph_candidate.py artifacts/rebuild-hc-graph
python tools/check_qwen4_budget258_regression.py artifacts/budget258-regression-v1 artifacts/budget258-performance-v1
python tools/check_qwen4_hc_down_regression.py artifacts/hc-down-regression-v1
python tools/check_qwen4_hc_down_performance.py artifacts/hc-down-performance-v1 artifacts/hc-down-regression-v1
python tools/check_qwen4_hc_down_graph_regression.py artifacts/hc-down-graph-regression-v1 artifacts/hc-down-performance-v1
python tools/check_qwen4_hc_down_graph_performance.py artifacts/hc-down-graph-performance-v1 artifacts/hc-down-graph-regression-v1 artifacts/hc-down-performance-v1
python tools/check_qsa_threshold_gpu_smoke.py artifacts/qsa-threshold-gpu-smoke-v1
```

All completed gates above should exit 0 on the original complete local evidence. The Top-K smoke is not a serving integration or speed measurement. The HC Graph gate depends on the actual earlier accepted Eager evidence and includes both real capture and real replay accounting. A clone lacks the original ignored logs and runtime assets; do not fabricate them.

## Alpha release boundary

The release candidate freezes strict Eager/Graph 258. The [MoE gate warmed result](../benchmarks/performance-sm120/moe-gate-performance-v1/README.md) is archived as a numerical pass without demonstrated end-to-end performance gain; it is not enabled in the recommended release. See [release reproduction](ALPHA_RELEASE.md) for the offline verification entry point and limitations.
