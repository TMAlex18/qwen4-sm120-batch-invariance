"""Warmed strict threshold Eager benchmark; audit only first warmup."""
import hashlib,sys
from pathlib import Path
import qwen4_hc_down_performance_v1 as hc
import qwen4_threshold_regression_v3 as reg
SELF=Path(__file__).resolve()
HC_PERF_SHA="127cb9adfef852b5cc74ff9003491b1bd6f004c897f7bac834bf6d680c2ff468"
REG_SHA="8bb4b3f15004e1a9a5b4a99ef55ff73a5aebfeedce5be992aea3c0ac9d561134"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(source):
    s=hc.transform(source)
    for a,b in (
        ('assert len(files)==14','assert len(files)==15'),
        ('assert files["vllm/v1/qwen4_bi.py"]["candidate"]==POLICY_SHA','''assert files["vllm/v1/qwen4_bi.py"]["candidate"]==POLICY_SHA
assert files["vllm/models/qwen4_exp/nvidia/qsa_indexer.py"]["candidate"]==LAYER_SHA
assert files["vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"]["candidate"]==OPS_SHA
assert files["vllm/v1/qwen4_bi_qsa_threshold_safe.py"]["candidate"]==SAFE_SHA'''),
        ('hc_down_performance_worker_sha256=HC_PERF_SHA)','hc_down_performance_worker_sha256=HC_PERF_SHA,threshold_performance_worker_sha256=THRESHOLD_PERF_SHA)'),
        ('qwen4_sm120_bi_hc_down=True)','qwen4_sm120_bi_hc_down=True,qwen4_sm120_bi_threshold=True)'),
        ('    assert verify_imports()','''    from vllm.v1 import qwen4_bi_qsa_threshold_safe as strict, qwen4_bi_qsa_topk as canonical
    assert verify_imports()
    assert c.additional_config["qwen4_sm120_bi_threshold"] is True'''),
        ('    original_hc_down=hc_module._qwen4_bi_hc_down_projection','''    original_hc_down=hc_module._qwen4_bi_hc_down_projection
    original_strict=strict.strict_select
    original_canonical=canonical.canonical_qsa_topk'''),
        ('hc_counts=Counter()','hc_counts=Counter();threshold_counts=Counter()'),
        ('        def observed_hc_down(x,layer,n):','''        def observed_strict(logits,visible,indices,cutoff=None):
            assert cutoff is None
            status=original_strict(logits,visible,indices)
            threshold_counts["calls"]+=1
            threshold_counts["fast_rows"]+=int((status==1).sum().item())
            threshold_counts["recovered_rows"]+=int((status==2).sum().item())
            threshold_counts["rows"]+=logits.shape[0]
            assert bool(((status==1)|((status==2)&(visible>512))).all().item())
            return status
        def observed_canonical(*a,**kw):
            raise AssertionError("unexpected legacy canonical dispatch")
        assert strict.strict_select is original_strict and canonical.canonical_qsa_topk is original_canonical
        def observed_hc_down(x,layer,n):'''),
        ('            hc_module._qwen4_bi_hc_down_projection=observed_hc_down','''            hc_module._qwen4_bi_hc_down_projection=observed_hc_down
            strict.strict_select=observed_strict
            canonical.canonical_qsa_topk=observed_canonical'''),
        ('                hc_module._qwen4_bi_hc_down_projection=original_hc_down','''                hc_module._qwen4_bi_hc_down_projection=original_hc_down
                strict.strict_select=original_strict
                canonical.canonical_qsa_topk=original_canonical'''),
        ('            sample.update(steps=steps,replays=replays,hc_down_route=dict(hc_counts))','''            assert threshold_counts["calls"]>0 and threshold_counts["rows"]==10*tokens
            assert threshold_counts["fast_rows"]+threshold_counts["recovered_rows"]==10*tokens
            sample.update(steps=steps,replays=replays,hc_down_route=dict(hc_counts),threshold_route=dict(threshold_counts))'''),
    ):
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s
def main():
    assert len(sys.argv)==5 and sys.argv[4]=="bi_eager"
    assert sha(hc.__file__)==HC_PERF_SHA and sha(reg.__file__)==REG_SHA
    assert sha(hc.budget.__file__)==hc.BUDGET_SHA and sha(hc.budget.PARENT)==hc.budget.PARENT_SHA and sha(hc.hc.__file__)==hc.HC_WORKER_SHA
    s=transform(hc.budget.PARENT.read_text(encoding="utf8"))
    exec(compile(s,"<strict-threshold-warmed-eager>","exec"),dict(__name__="__main__",__file__=str(hc.budget.PARENT),
        BUDGET_WORKER_SHA=hc.BUDGET_SHA,HC_PERF_SHA=HC_PERF_SHA,HC_DEPENDENCIES=hc.hc.DEPENDENCIES,HC_SHA=hc.hc.HC_SHA,
        POLICY_SHA=reg.POLICY_SHA,LAYER_SHA=reg.LAYER_SHA,OPS_SHA=reg.OPS_SHA,SAFE_SHA=reg.SAFE_SHA,THRESHOLD_PERF_SHA=sha(SELF)))
if __name__=="__main__":main()
