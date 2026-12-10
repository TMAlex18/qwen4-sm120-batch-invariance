"""Synthetic BF16 QSA fixed-split-2 CUDA Graph capture/replay gate.

Capture once per physical shape; replay after changing metadata and tensor
contents in place. This does not enable graphs in vLLM or modify installed code.
"""
import hashlib
import json
from pathlib import Path
import sys

import torch

setup, candidate_path, report_path = map(Path, sys.argv[1:4])
sha = lambda p: hashlib.file_digest(Path(p).open("rb"), "sha256").hexdigest()
assert not report_path.exists()
assert sha(setup) == "43cb0a123c4524e3a150e1a7c2949b2ee40f38c2078ab40b00c374b7b4213694"
assert torch.cuda.get_device_capability() == (12, 0)
assert torch.cuda.mem_get_info()[0] >= 3 * 2**30
torch.cuda.set_per_process_memory_fraction(.009)
text = setup.read_text(encoding="utf-8")
marker = "\nreport={'device':"
assert text.count(marker) == 1
argv = sys.argv[:]
sys.argv = [str(setup), str(candidate_path), str(report_path)]
ns = {"__name__": "qsa_graph_fixture", "__file__": str(setup)}
try:
    exec(compile(text.split(marker, 1)[0], str(setup), "exec"), ns)
finally:
    sys.argv = argv

candidate, original, envs = (ns[k] for k in ("candidate", "original", "envs"))
bits, ix, selected = (ns[k] for k in ("bits", "ix", "selected"))
ROWS, LENS, TOPK, RATIO = (ns[k] for k in ("ROWS", "LENS", "TOPK", "RATIO"))
dispatch = candidate._select_config
old_bi = envs.VLLM_BATCH_INVARIANT
report = {
    "device": torch.cuda.get_device_name(), "capability": [12, 0],
    "torch": str(torch.__version__), "cuda": torch.version.cuda,
    "source_sha256": ns["BASE_SHA"], "candidate_sha256": ns["CANDIDATE_SHA"],
    "fixture_sha256": sha(setup), "probe_sha256": sha(__file__),
    "scope": "synthetic BF16 selected K/V kernel only, not full-model CUDA Graph",
    "config": [64, 2, 2], "rows": [], "pass": False,
}


def save():
    p = report_path.with_suffix(".tmp")
    p.write_text(json.dumps(report, indent=2, allow_nan=False))
    p.replace(report_path)


def fixed(rows, kv, prefill, cols, is_fp8=False):
    assert not is_fp8
    tiles = (cols + 63) // 64
    return 64, 2, tiles, min(2, tiles)


def make_data(order, prefill, layout_kind="base", mutate=False):
    layout = ns["layout_b"] if layout_kind == "relocated" else ns["layout_a"]
    if layout_kind == "relocated":
        k, v = ns["kb"], ns["vb"]
    elif layout_kind == "companions":
        k, v = ns["kalter"], ns["valter"]
    else:
        k, v = ns["ka"], ns["va"]
    q, g, positions, req, indices, sizes = [], [], [], [], [], []
    for local, i in enumerate(order):
        offsets = list(range(ROWS[i])) if prefill else [ROWS[i] - 1]
        ps = [LENS[i] - ROWS[i] + j for j in offsets]
        sizes.append(len(ps))
        x = ns["Q"][i][offsets]
        if mutate and i == 0:
            x = -x
        q.append(x)
        g.append(ns["G"][i][offsets])
        positions.extend(ps)
        req.extend([local] * len(ps))
        for p in ps:
            s = selected(p)
            indices.append(s + [-1] * (TOPK - len(s)))
    inputs = (torch.cat(q), k, v, ix(indices), ix([layout[i] for i in order]),
              ix(req), torch.cat(g), ix(positions, torch.int64))
    return inputs, sizes


def call(inputs, prefill):
    return candidate.qsa_sparse_paged_attention(
        *inputs[:6], prefill, output_gate=inputs[6],
        positions=inputs[7], compress_ratio=RATIO)


def check_group(prefill, label, conditions, single):
    seed, _ = make_data(conditions[0][1], prefill)
    static = tuple(x.clone() for x in seed)
    del seed
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            out = call(static, prefill)
    torch.cuda.current_stream().wait_stream(warm)
    torch.cuda.synchronize()
    del out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call(static, prefill)
    torch.cuda.synchronize()
    pointers = tuple(x.data_ptr() for x in static)
    for name, order, layout, mutate in conditions:
        inputs, sizes = make_data(order, prefill, layout, mutate)
        for dst, src in zip(static, inputs):
            assert dst.shape == src.shape and dst.dtype == src.dtype
            dst.copy_(src)
        eager = call(inputs, prefill)
        torch.cuda.synchronize()
        # Poison the output, then ensure replay overwrites it, rather than
        # comparing stale output left from capture or a prior replay.
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        first = captured.clone()
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        start = 0
        comparisons = []
        for i, n in zip(order, sizes):
            eligible = (layout != "companions" or i == 0) and not (mutate and i == 0)
            if eligible:
                comparisons.append(bits(captured[start:start+n], single[i]))
            start += n
        changed_target = None
        if mutate:
            start = sum(sizes[:order.index(0)])
            end = start + sizes[order.index(0)]
            changed_target = not bits(captured[start:end], single[0])
        row = {
            "mode": "prefill" if prefill else "decode",
            "capture_group": label, "condition": name,
            "order": order, "query_rows": sum(sizes),
            "graph_eager_exact": bits(captured, eager),
            "replay_exact": bits(captured, first),
            "finite": bool(torch.isfinite(captured).all()),
            "single_reference_checks": comparisons,
            "changed_target_observed": changed_target,
            "static_pointers_unchanged": pointers == tuple(x.data_ptr() for x in static),
        }
        report["rows"].append(row)
        save()
        print("GRAPH_CASE", json.dumps(row), flush=True)
        del inputs, eager, first
    del captured, graph, static
    torch.cuda.synchronize()


save()
try:
    candidate._select_config = fixed
    envs.VLLM_BATCH_INVARIANT = True
    with torch.inference_mode():
        for prefill in (True, False):
            single = {}
            for i in range(4):
                data, _ = make_data([i], prefill)
                single[i] = call(data, prefill).clone()
            torch.cuda.synchronize()
            check_group(prefill, "single", [
                ("single", [0], "base", False),
                ("relocation", [0], "relocated", False),
                ("target_changed", [0], "base", True),
                ("restored", [0], "base", False),
            ], single)
            check_group(prefill, "pair", [
                ("pair", [0, 1], "base", False),
                ("reverse", [1, 0], "base", False),
                ("relocation", [0, 1], "relocated", False),
                ("companions_changed", [0, 1], "companions", False),
                ("restored", [0, 1], "base", False),
            ], single)
            check_group(prefill, "mixed", [
                ("mixed", [0, 1, 2, 3], "base", False),
                ("reverse", [3, 2, 1, 0], "base", False),
                ("relocation", [0, 1, 2, 3], "relocated", False),
                ("companions_changed", [0, 1, 2, 3], "companions", False),
                ("target_changed", [0, 1, 2, 3], "base", True),
                ("restored", [0, 1, 2, 3], "base", False),
            ], single)
            del single, data
    report["installed_source_unchanged"] = sha(original.__file__) == ns["BASE_SHA"]
    report["pass"] = report["installed_source_unchanged"] and len(report["rows"]) == 30 and all(
        r["graph_eager_exact"] and r["replay_exact"] and r["finite"]
        and all(r["single_reference_checks"]) and r["changed_target_observed"] is not False
        and r["static_pointers_unchanged"] for r in report["rows"])
except Exception as exc:
    report["error"] = type(exc).__name__ + ": " + str(exc)
    raise
finally:
    candidate._select_config = dispatch
    envs.VLLM_BATCH_INVARIANT = old_bi
    save()
print("GRAPH_DONE", len(report["rows"]), report["pass"], flush=True)
assert report["pass"], "CUDA Graph gate failed"
