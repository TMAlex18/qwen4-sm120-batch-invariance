"""CPU-only verification of the alpha snapshot; not a GPU rerun or log audit."""
import hashlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import check_qwen4_threshold_regression_v3 as eager
import check_qwen4_threshold_graph_regression as graph

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/performance-sm120"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def normalized(value):
    return json.loads(json.dumps(value, allow_nan=False))


def check_manifests():
    checked = 0
    external = []
    manifests = sorted((ROOT / "benchmarks").rglob("SHA256SUMS"))
    manifests.append(ROOT / "reproducibility/SHA256SUMS")
    for manifest in manifests:
        if manifest.parent == ROOT / "benchmarks/baseline":
            external.append(str(manifest.relative_to(ROOT)))
            continue
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            match = re.fullmatch(r"([a-fA-F0-9]{64})\s+\*?(.+)", line)
            require(match is not None, f"invalid manifest: {manifest}")
            path = (manifest.parent / match[2]).resolve()
            require(path.is_relative_to(ROOT) and path.is_file(), f"missing or external file: {path}")
            require(sha(path) == match[1].lower(), f"digest mismatch: {path}")
            checked += 1
    require(checked >= 153, "incomplete release manifest coverage")
    return {"verified_files": checked, "external_manifests_not_checked": external}


def check_numerical():
    ed = BENCH / "threshold-regression-v3"
    gd = BENCH / "threshold-graph-regression-v1"
    ev = load(ed / "validation.json")
    gv = load(gd / "validation.json")
    ep, er = ed / "report.json", ed / "report_records.jsonl"
    gp, gr = gd / "report.json", gd / "report_records.jsonl"
    with tempfile.TemporaryDirectory() as directory:
        manifest = eager.builder.build(Path(directory) / "eager")
        graph_manifest = graph.builder.build(Path(directory) / "graph")
        require(manifest == ev["manifest"], "Eager overlay mismatch")
        require(load(gp)["overlay"] == graph_manifest["files"], "Graph overlay mismatch")
        require(normalized(eager.base_checker(manifest)(ep, er)) == ev["original_v4_gate"], "Eager independent base regression differs")
    eager_rows = eager.hc.budget.v4.rows(er)
    prior_rows = eager.hc.budget.v4.rows(eager.REF / "report_records.jsonl")
    require(len(eager_rows) == 583, "Eager call coverage")
    require(eager.route_counts(eager_rows) == ev["actual_threshold_routes"], "Eager selector coverage")
    require(eager.hc.route_counts(eager_rows) == ev["actual_hc_routes"], "Eager HC coverage")
    require(eager.hc.budget.compare_v4(eager_rows, prior_rows) == ev["prior_hc_comparison"], "Eager prior comparison")
    graph_result = graph.base_checker()(gp, gr)
    require(normalized(graph_result) == gv["graph_gate"], "Graph independent base regression differs")
    require(graph_result["gate_pass"] and graph_result["graph_replay_steps"] == 5037, "Graph replay gate")
    graph_rows = graph.old.load_rows(gr)
    require(len(graph_rows) == 583, "Graph call coverage")
    prior_graph = graph.old.load_rows(BENCH / "hc-down-graph-regression-v1/report_records.jsonl")
    require(eager.hc.budget.compare_v4(graph_rows, prior_graph) == gv["prior_hc_graph_comparison"], "HC Graph prior comparison")
    require(graph_result["output_exact"] == 1162 and ev["prior_hc_comparison"]["output_exact"] == 1162, "complete output parity")
    return {"eager_calls": len(eager_rows), "graph_calls": len(graph_rows), "exact_outputs_per_mode": 1162, "graph_replays": graph_result["graph_replay_steps"]}


def check_cpu_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        if path.name != "test_qsa_batch_invariant_dispatch.py":
            suite.addTests(loader.discover(str(ROOT / "tests"), pattern=path.name))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    require(result.wasSuccessful(), "CPU test failure")
    return {"cpu_tests": result.testsRun, "excluded": ["test_qsa_batch_invariant_dispatch.py"]}


if __name__ == "__main__":
    try:
        result = {"manifest": check_manifests(), "numerical": check_numerical(), "cpu": check_cpu_tests(),
                  "limits": ["offline archived numerical evidence only", "no original operational logs", "no GPU execution", "no external Phase 0 verification"]}
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError, AssertionError) as exc:
        sys.exit(f"FAIL: {exc}")
