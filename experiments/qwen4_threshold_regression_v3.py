"""Full checkpoint strict threshold regression using the frozen HC Eager runner."""
import hashlib,sys
from pathlib import Path
import qwen4_hc_down_regression_v1 as hc
SELF=Path(__file__).resolve()
HC_WORKER_SHA="d877c18c3a3781a199e71c6463e25e4caf5153c39b07aa1510bc6da1d8f24e0a"
POLICY_SHA="b0edfa3024080204460bc838bad717d9fe752309499500ce751205c7cbaecab3"
LAYER_SHA="d7b2d56aa7be9ad219279b22f83ed19c88bc80b02c45d9657ca8de18f43300d5"
OPS_SHA="47f1346d67c7a085653751ff691d0cae55f89848bbe16e14c25a60e228ae643d"
SAFE_SHA="a39429d1d0ab3909054378429fd3f3df44e2caf41e7c887931891a6d431e838b"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(source):
    s=hc.transform(source)
    changes=[
        ("assert len(files) == 14","assert len(files) == 15"),
        ('    assert all(name in sys.modules and Path(sys.modules[name].__file__).resolve()==p.resolve()',
         '    from vllm.v1 import qwen4_bi_qsa_threshold_safe\n    assert all(name in sys.modules and Path(sys.modules[name].__file__).resolve()==p.resolve()'),
        ('assert files["vllm/v1/qwen4_bi.py"]["candidate"]==POLICY_SHA','''assert files["vllm/v1/qwen4_bi.py"]["candidate"]==POLICY_SHA
assert files["vllm/models/qwen4_exp/nvidia/qsa_indexer.py"]["candidate"]==LAYER_SHA
assert files["vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"]["candidate"]==OPS_SHA
assert files["vllm/v1/qwen4_bi_qsa_threshold_safe.py"]["candidate"]==SAFE_SHA'''),
        ('hc_down_worker_sha256=HC_WORKER_SHA,hc_down_modules={}','hc_down_worker_sha256=HC_WORKER_SHA,hc_down_modules={},threshold_worker_sha256=THRESHOLD_WORKER_SHA'),
        ('''    old_canonical=canonical.canonical_qsa_topk
    def observed_canonical(logits,visible,indices,block_topk=512):
        if recording:
            trace["canonical_calls"]+=1
            trace["canonical_rows"]+=logits.shape[0]
            trace["competitive_rows"]+=int((visible>512).sum().item())
            trace["max_visible_groups"]=max(trace["max_visible_groups"],int(visible.max().item()))
        return old_canonical(logits,visible,indices,block_topk)
    canonical.canonical_qsa_topk=observed_canonical''','''    from vllm.v1 import qwen4_bi_qsa_threshold_safe as strict
    old_canonical=canonical.canonical_qsa_topk
    old_strict=strict.strict_select
    def observed_canonical(*a,**kw):
        if recording:
            trace["legacy_canonical_calls"]+=1
        return old_canonical(*a,**kw)
    def observed_strict(logits,visible,indices,cutoff=None):
        assert cutoff is None
        status=old_strict(logits,visible,indices)
        if recording:
            trace["canonical_calls"]+=1
            trace["canonical_rows"]+=logits.shape[0]
            trace["competitive_rows"]+=int((visible>512).sum().item())
            trace["max_visible_groups"]=max(trace["max_visible_groups"],int(visible.max().item()))
            trace["threshold_calls"]+=1
            trace["threshold_fast_rows"]+=int((status==1).sum().item())
            trace["threshold_recovered_rows"]+=int((status==2).sum().item())
            assert bool(((status==1)|((status==2)&(visible>512))).all().item())
        return status
    canonical.canonical_qsa_topk=observed_canonical
    strict.strict_select=observed_strict'''),
        ('"qwen4_sm120_bi_hc_down":True}', '"qwen4_sm120_bi_hc_down":True,"qwen4_sm120_bi_threshold":True}'),
        ('    assert policy.hc_down_enabled(c)','    assert policy.hc_down_enabled(c) and policy.threshold_enabled(c)'),
        ('            and r.get("hc_down_rows")==81*scheduled)', '''            and r.get("hc_down_rows")==81*scheduled
            and r.get("threshold_calls")==r.get("canonical_calls")
            and r.get("legacy_canonical_calls",0)==0
            and r.get("threshold_fast_rows",0)+r.get("threshold_recovered_rows",0)==10*scheduled)'''),
        ('    hc._qwen4_bi_hc_down_projection=old_hc_down\n    report["installed_source_unchanged"]','    hc._qwen4_bi_hc_down_projection=old_hc_down\n    strict.strict_select=old_strict\n    canonical.canonical_qsa_topk=old_canonical\n    report["installed_source_unchanged"]'),
        ('scope="real checkpoint V4 Eager 258 HC down-only candidate; frozen 583-call regression; Top-20 only"','scope="real checkpoint HC Eager 258 strict threshold candidate; frozen 583-call regression; Top-20 only"')
    ]
    for a,b in changes:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s
def main():
    assert len(sys.argv)==5
    assert sha(hc.__file__)==HC_WORKER_SHA and sha(hc.budget.__file__)==hc.BUDGET_SHA and sha(hc.budget.PARENT)==hc.budget.PARENT_SHA
    s=transform(hc.budget.PARENT.read_text(encoding="utf8"))
    exec(compile(s,"<strict-threshold-transformed-v3>","exec"),dict(__name__="__main__",__file__=str(hc.budget.PARENT),
        BUDGET_WORKER_SHA=hc.BUDGET_SHA,HC_WORKER_SHA=HC_WORKER_SHA,HC_DEPENDENCIES=hc.DEPENDENCIES,HC_SHA=hc.HC_SHA,
        POLICY_SHA=POLICY_SHA,LAYER_SHA=LAYER_SHA,OPS_SHA=OPS_SHA,SAFE_SHA=SAFE_SHA,THRESHOLD_WORKER_SHA=sha(SELF)))
if __name__=="__main__":main()
