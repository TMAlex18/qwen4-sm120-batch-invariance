"""CPU-only report gate tests. Fixtures here are fabricated, not GPU evidence."""
import copy
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_qsa_cuda_graph import EXPECTED, ROWS, validate


def fixture():
    r = {
        "pass": True, "installed_source_unchanged": True, "capability": [12, 0],
        "config": [64, 2, 2],
        "source_sha256": "afe71a1a44760af50b7aea0fa4d7858805e24decea42919b889a6acc583a2ae4",
        "candidate_sha256": "14dabc0b04a4a99c3b0fb57b0ecfa275e28246869fd7b626b7bb533f06229d6b",
        "fixture_sha256": "43cb0a123c4524e3a150e1a7c2949b2ee40f38c2078ab40b00c374b7b4213694",
        "probe_sha256": "b0d690d971a10861339e6b79e8e8870d7150fd72e5b394efb3ea93ac07cfe330",
        "rows": [],
    }
    for mode in ("prefill", "decode"):
        for g, cs in EXPECTED.items():
            for condition, order in cs.items():
                n = 1 if condition == "companions_changed" else len(order) - int(condition == "target_changed")
                r["rows"].append(dict(mode=mode, capture_group=g, condition=condition,
                    order=order, query_rows=sum(ROWS[i] for i in order) if mode=="prefill" else len(order),
                    graph_eager_exact=True, replay_exact=True, finite=True,
                    static_pointers_unchanged=True, single_reference_checks=[True]*n,
                    changed_target_observed=True if condition=="target_changed" else None))
    return r


class GraphGateTests(unittest.TestCase):
    def test_complete_fabricated_report(self):
        self.assertEqual(validate(fixture())["replay_cases"], 30)

    def test_missing_duplicate_and_wrong_shape(self):
        for mutate in (lambda x: x["rows"].pop(),
                       lambda x: x["rows"].append(copy.deepcopy(x["rows"][0])),
                       lambda x: x["rows"][0].update(query_rows=99)):
            r = fixture()
            mutate(r)
            with self.assertRaises(ValueError):
                validate(r)

    def test_stale_output_and_false_parity(self):
        for field in ("graph_eager_exact", "replay_exact", "finite", "static_pointers_unchanged"):
            r = fixture()
            r["rows"][0][field] = False
            with self.assertRaises(ValueError):
                validate(r)
        r = fixture()
        next(row for row in r["rows"] if row["condition"] == "target_changed")["changed_target_observed"] = False
        with self.assertRaises(ValueError):
            validate(r)

    def test_missing_reference(self):
        r = fixture()
        r["rows"][0]["single_reference_checks"] = []
        with self.assertRaises(ValueError):
            validate(r)

    def test_invalid_hash(self):
        r = fixture()
        r["probe_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            validate(r)


if __name__ == "__main__":
    unittest.main()
