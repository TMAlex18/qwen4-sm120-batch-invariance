# Test strategy

Updated 2026-12-10. The repository distinguishes CPU-only source/accounting tests, isolated GPU component probes, and real-checkpoint regression gates. Synthetic accounting fixtures are test inputs for validators, not generated GPU results.

## Offline checks

Run all local tests from the project root:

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

| Test family | Coverage |
|---|---|
| GDN policy and overlay | Configuration guards, 64-token alignment and tail handling, scheduler deferral, reproducible patch composition |
| QSA dispatch and graph checker | Fixed dispatch, preserved legacy path, replay evidence schema |
| Indexer competitive/canonical/integration checkers | Exact coverage, tie cases, independent oracle requirement, legal-write and history checks |
| Full-model overlay / norm / long-context / graph tests | Narrow opt-in changes, manifest and patch reproducibility, original route guards |
| V3/V4/V5 regression checkers | Frozen workload identity, scheduler continuity, counters, actual replay shapes, exact output comparison, negative fixtures |
| Warmed performance checker | Frozen plan, route audits, BI boundary checks and statistics |

These tests validate the source and verifier logic. They are not a substitute for GPU experiments or the archived numerical records.

## GPU acceptance

1. Isolate the kernel or metadata mechanism and retain negative controls, standalone references and raw-bit comparisons where possible.
2. Integrate actual metadata builders and cache state; vary companions, order, pages and partition boundaries.
3. Run real-checkpoint smoke, then complete frozen/mixed/long regression.
4. For Graph, require actual capture descriptors and replay coverage, not simply an enabled graph setting. Decode-only V5 keeps all prefill/mixed steps Eager.
5. For performance, warm up separately; remove diagnostic hooks from timed regions, check actual routes outside timing and preserve raw request timings.

The current V4 and V5 acceptance workloads have 583 calls each. Full output comparison includes generated token IDs, finish reason and the returned Top-20 logprob dictionaries. The original 71-case plan remains frozen inside the expanded workload. See [regression gate](../docs/REGRESSION_GATE.md) for executable validation commands and [results](../docs/RESULTS.md) for exact counts and scope.
