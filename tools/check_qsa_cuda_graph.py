"""Validate the synthetic fixed-2 CUDA Graph report without a GPU."""
import argparse
import json
from pathlib import Path

EXPECTED = {
    "single": {"single": [0], "relocation": [0], "target_changed": [0], "restored": [0]},
    "pair": {"pair": [0, 1], "reverse": [1, 0], "relocation": [0, 1],
             "companions_changed": [0, 1], "restored": [0, 1]},
    "mixed": {"mixed": [0, 1, 2, 3], "reverse": [3, 2, 1, 0],
              "relocation": [0, 1, 2, 3], "companions_changed": [0, 1, 2, 3],
              "target_changed": [0, 1, 2, 3], "restored": [0, 1, 2, 3]},
}
ROWS = (32, 45, 35, 40)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(report):
    require(report.get("pass") is True and report.get("installed_source_unchanged") is True,
            "probe did not pass")
    require("error" not in report and report["capability"] == [12, 0]
            and report["config"] == [64, 2, 2], "wrong hardware/config or probe error")
    for key, expected in {
        "source_sha256": "afe71a1a44760af50b7aea0fa4d7858805e24decea42919b889a6acc583a2ae4",
        "candidate_sha256": "14dabc0b04a4a99c3b0fb57b0ecfa275e28246869fd7b626b7bb533f06229d6b",
        "fixture_sha256": "43cb0a123c4524e3a150e1a7c2949b2ee40f38c2078ab40b00c374b7b4213694",
        "probe_sha256": "b0d690d971a10861339e6b79e8e8870d7150fd72e5b394efb3ea93ac07cfe330",
    }.items():
        require(report[key] == expected, "hash mismatch: " + key)
    expected_keys = {(m, g, c) for m in ("prefill", "decode")
                     for g, cs in EXPECTED.items() for c in cs}
    seen = set()
    n_checks = 0
    for row in report["rows"]:
        key = row["mode"], row["capture_group"], row["condition"]
        require(key in expected_keys and key not in seen, "invalid/duplicate row")
        seen.add(key)
        mode, group, condition = key
        order = EXPECTED[group][condition]
        require(row["order"] == order and row["query_rows"] ==
                (sum(ROWS[i] for i in order) if mode == "prefill" else len(order)),
                "invalid row shape or ordering")
        require(all(row[k] is True for k in ("graph_eager_exact", "replay_exact",
                "finite", "static_pointers_unchanged")), "graph correctness failure")
        n = (1 if condition == "companions_changed" else len(order) -
             int(condition == "target_changed"))
        checks = row["single_reference_checks"]
        require(len(checks) == n and all(c is True for c in checks),
                "missing or failed standalone reference")
        require(row["changed_target_observed"] is
                (True if condition == "target_changed" else None), "stale-output control failed")
        n_checks += n
    require(seen == expected_keys, "incomplete coverage")
    return {"pass": True, "replay_cases": len(seen), "single_reference_checks": n_checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(validate(json.loads(args.report.read_text())), indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"FAIL: {exc}\n")
