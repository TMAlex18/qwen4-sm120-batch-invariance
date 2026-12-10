"""Check the GDN FLA synthetic report offline; distinguish batch and partition gates."""
import argparse
import json
import math
from pathlib import Path

LENGTHS = [63, 64, 65, 127, 128, 129, 193]
ORDERS = {
    "ragged": list(range(7)), "reverse": list(reversed(range(7))),
    "duplicates": [2,2,2,2], "pair": [4,1], "changed_companions": [0],
    "repeat": list(range(7)), "zero_state": list(range(7)),
}
EXPECTED_PROBE = "e4e931296310eb0712665b201d9e7c48975432d69c7e8dcda2265dd398aa9b78"


def require(c, why):
    if not c:
        raise ValueError(why)


def check_metrics(row, exact=True):
    require(type(row["finite"]) is bool, "invalid finite flag")
    for k in ("output_rel_l2", "state_rel_l2"):
        v = row[k]
        require(type(v) in (int, float) and math.isfinite(v) and v >= 0, "invalid error: " + k)
    if exact:
        for b, e in (("output_exact", "output_rel_l2"), ("state_exact", "state_rel_l2")):
            require(type(row[b]) is bool and (not row[b] or row[e] == 0.0), "invalid equality flag")


def validate(doc):
    require("error" not in doc, "worker error")
    require(doc["capability"] == [12,0] and "RTX PRO 6000" in doc["device"], "unexpected GPU")
    require(doc["probe_sha256"] == EXPECTED_PROBE and doc["chunk_size"] == 64, "probe/contract mismatch")
    require(doc["seed"] == 20261206 and doc["shape"] == dict(key_heads=16,value_heads=32,key_dim=128,value_dim=128), "fixture mismatch")
    require(len(doc["source_sha256"]) == 2 and all(len(h) == 64 and all(c in "0123456789abcdef" for c in h) for h in doc["source_sha256"].values()), "missing source fingerprints")
    expected = [(c,i,LENGTHS[i]) for c,order in ORDERS.items() for i in order]
    actual = [(r["condition"],r["request"],r["length"]) for r in doc["rows"]]
    require(expected == actual and len(actual) == 35, "incomplete or reordered batch coverage")
    require([r["length"] for r in doc["reference"]] == LENGTHS, "reference coverage")
    partitions = [(n,cut,cut%64==0) for n in LENGTHS[2:] for cut in sorted({c for c in (1,63,64,65,128) if c<n})]
    require(partitions == [(r["length"],r["split"],r["aligned"]) for r in doc["partition"]], "partition coverage")
    for r in doc["rows"] + doc["partition"]: check_metrics(r)
    for r in doc["reference"]: check_metrics(r, exact=False)
    exact = lambda r:r["output_exact"] and r["state_exact"] and r["finite"]
    batch = all(exact(r) for r in doc["rows"])
    ref = all(r["finite"] and max(r["output_rel_l2"],r["state_rel_l2"]) <= .025 for r in doc["reference"])
    aligned = [r for r in doc["partition"] if r["aligned"]]
    unaligned = [r for r in doc["partition"] if not r["aligned"]]
    aligned_pass = all(exact(r) for r in aligned)
    require(doc["pass_gate"] is (batch and ref), "inconsistent batch verdict")
    require(doc["aligned_partition_exact"] is aligned_pass, "inconsistent aligned verdict")
    return dict(batch_exact=sum(exact(r) for r in doc["rows"]), batch_total=len(doc["rows"]),
                reference_max_output_rel_l2=max(r["output_rel_l2"] for r in doc["reference"]),
                reference_max_state_rel_l2=max(r["state_rel_l2"] for r in doc["reference"]),
                reference_pass=ref, aligned_exact=sum(exact(r) for r in aligned),aligned_total=len(aligned),
                unaligned_exact=sum(exact(r) for r in unaligned),unaligned_total=len(unaligned),
                gate_pass=batch and ref and aligned_pass)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    a=p.parse_args()
    try:
        print(json.dumps(validate(json.loads(a.report.read_bytes())),indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.exit(1,f"INVALID REPORT: {exc}\n")
