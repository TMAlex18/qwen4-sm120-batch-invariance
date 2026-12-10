"""Compare QSA split-K output with and without the experimental BI dispatch."""
import json
import torch
from vllm import envs
from vllm.models.qwen4_exp.nvidia.ops.qsa import _select_config, qsa_sparse_paged_attention

assert torch.cuda.is_available(), "SM120 CUDA device required"
torch.manual_seed(20261205)
torch.backends.cuda.matmul.allow_tf32 = False
D = "cuda"
lengths = [32, 45, 35, 40]
slots = [1, 3, 5, 7]
page, kv_heads, q_heads, dim, ratio, topk = 1088, 2, 16, 256, 4, 512
key = torch.randn((9, page, kv_heads, dim), device=D, dtype=torch.bfloat16)
value = torch.randn_like(key)
queries = [torch.randn((n, q_heads, dim), device=D, dtype=torch.bfloat16) for n in lengths]
gates = [torch.randn_like(x) for x in queries]

def run(order, relocate=False, alter_companions=False):
    k, v = key.clone(), value.clone()
    page_slots = [slots[i] for i in order]
    if relocate:
        page_slots = [8, 6, 4, 2][:len(order)]
        for i, p in zip(order, page_slots):
            k[p].copy_(key[slots[i]])
            v[p].copy_(value[slots[i]])
    if alter_companions:
        for i, p in zip(order, page_slots):
            if i != 0:
                k[p].neg_()
                v[p].neg_()
    q = torch.cat([queries[i] for i in order])
    gate = torch.cat([gates[i] for i in order])
    pos, req, selected, sizes = [], [], [], []
    for local, i in enumerate(order):
        sizes.append(lengths[i])
        for p in range(lengths[i]):
            pos.append(p)
            req.append(local)
            ids = list(range((p + 1) // ratio))
            selected.append(ids + [-1] * (topk - len(ids)))
    indices = torch.tensor(selected, device=D, dtype=torch.int32)
    block_table = torch.tensor([[p] for p in page_slots], device=D, dtype=torch.int32)
    token_to_req = torch.tensor(req, device=D, dtype=torch.int32)
    positions = torch.tensor(pos, device=D, dtype=torch.int64)
    out = qsa_sparse_paged_attention(
        q, k, v, indices, block_table, token_to_req, True,
        output_gate=gate, positions=positions, compress_ratio=ratio,
    )
    torch.cuda.synchronize()
    result, offset = {}, 0
    for i, n in zip(order, sizes):
        result[i] = out[offset:offset+n].clone()
        offset += n
    config = _select_config(q.shape[0], kv_heads, True, topk * ratio + ratio - 1, False)
    return result, config

report = {"device": torch.cuda.get_device_name(), "cases": {}}
for bi in (False, True):
    envs.VLLM_BATCH_INVARIANT = bi
    single = {i: run([i])[0][i] for i in range(4)}
    single_cfg = [_select_config(n, kv_heads, True, topk * ratio + ratio - 1, False) for n in lengths]
    checks = []
    for name, order, relocate, alter in [
        ("batch", [0, 1, 2, 3], False, False),
        ("reverse", [3, 2, 1, 0], False, False),
        ("relocated_pages", [0, 1, 2, 3], True, False),
        ("changed_companions", [0, 1, 2, 3], False, True),
    ]:
        outputs, config = run(order, relocate, alter)
        targets = [0] if alter else order
        checks.append({"case": name, "config": config,
                       "bitwise": {str(i): bool(torch.equal(single[i], outputs[i])) for i in targets}})
    report["cases"]["BI_ON" if bi else "BI_OFF"] = {"single_configs": single_cfg, "checks": checks}
from pathlib import Path
Path("/content/qwen4-tools/baseline/qsa_bi_smoke.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))


