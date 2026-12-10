"""Run frozen budget-258 regression through the scoped HC down overlay."""
import hashlib,sys
from pathlib import Path
import qwen4_budget258_regression_v1 as budget
SELF=Path(__file__).resolve()
BUDGET_SHA="0ef2a96fc9cc98b918070288ad030f0c2284bb05134780a2fb27a6fed96866ea"
HC_SHA="aa29a2f3acc7832f8791bba2b7d3e37e3e2729842f0912a96bf71a1f413e94c1"
POLICY_SHA="83d902c33ef613f214166f1f47028aa2986f9516f549db3fe8785b66bdd25875"
FLAG="qwen4_sm120_bi_hc_down"
DEPENDENCIES={
    "vllm/third_party/flash_linear_attention/ops/layernorm_guard.py":"64ffce7f1f394b6fedabbca74d5dbca7b7b20c6af5d7a3988120764d5234d0de",
    "vllm/model_executor/determinism/batch_invariant.py":"94d52b1461bfb8982cc9fa7f1b7fb33b5b97cba4d033c52d534a138af79fa85c",
    "vllm/model_executor/determinism/batch_invariant_configs.py":"c76c3f24aaab067a72b869c73e5c767c08418e162508290a41ee79217abc4bb3",
    "vllm/model_executor/layers/linear.py":"086d7846cbe362d96f90276641462bde294f5c4af19c3f20fc3a79a8503cace0",
    "vllm/models/qwen4_exp/nvidia/ops/hc.py":"9452a8c52ebd90df6b9d5d5287c6c8a0d95e85748493fbf86cdec481aec8c7c4",
    "vllm/models/qwen4_exp/nvidia/model.py":"e8519db0ead8818c05136b90f19a5e16ffae884a4752250c3cc2880629ed1541",
}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(source):
    source=budget.transform(source)
    changes=[
        ("assert len(files) == 13","assert len(files) == 14"),
        ('''assert dependencies=={"vllm/third_party/flash_linear_attention/ops/layernorm_guard.py":
                      "64ffce7f1f394b6fedabbca74d5dbca7b7b20c6af5d7a3988120764d5234d0de"}''',
         '''assert dependencies==HC_DEPENDENCIES
assert files["vllm/models/qwen4_exp/nvidia/hyperconnection.py"]["candidate"]==HC_SHA
assert files["vllm/v1/qwen4_bi.py"]["candidate"]==POLICY_SHA'''),
        ('report.update(budget_candidate=258,budget_regression_worker_sha256=BUDGET_WORKER_SHA)',
         'report.update(budget_candidate=258,budget_regression_worker_sha256=BUDGET_WORKER_SHA,hc_down_worker_sha256=HC_WORKER_SHA,hc_down_modules={})'),
        ('    request_ids={}\n    old_norm=norm.fixed_gdn_rmsnorm','''    request_ids={}
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hc
    old_hc_down=hc._qwen4_bi_hc_down_projection
    def observed_hc_down(x,layer,n):
        y=old_hc_down(x,layer,n)
        if recording:
            trace["hc_down_calls"]+=1
            trace["hc_down_rows"]+=x.shape[0]
            trace["hc_down_merged" if n==272 else "hc_down_final"]+=1
            prefix=layer.prefix
            if prefix not in report["hc_down_modules"]:
                w=layer.weight.detach()
                assert w.shape==(n,8192)
                data=dict(shape=list(w.shape),dtype=str(w.dtype),contiguous=w.is_contiguous(),
                          padding_nonzero=int(torch.count_nonzero(w[-12:]).item()) if n==272 else 0,
                          weight_sha256=hashlib.sha256(w.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
                assert data["padding_nonzero"]==0,prefix
                report["hc_down_modules"][prefix]=data
        return y
    hc._qwen4_bi_hc_down_projection=observed_hc_down
    old_norm=norm.fixed_gdn_rmsnorm'''),
        ('additional_config={"qwen4_sm120_bi":True,"qwen4_sm120_bi_long_context":True,"gdn_prefill_backend":"triton"}',
         'additional_config={"qwen4_sm120_bi":True,"qwen4_sm120_bi_long_context":True,"gdn_prefill_backend":"triton","qwen4_sm120_bi_hc_down":True}'),
        ('    assert c.scheduler_config.max_num_batched_tokens==258',
         '''    assert policy.hc_down_enabled(c)
    assert c.scheduler_config.max_num_batched_tokens==258'''),
        ('            and r.get("max_visible_groups",0)==max_visible)',
         '''            and r.get("max_visible_groups",0)==max_visible
            and r.get("hc_down_calls")==81*n
            and r.get("hc_down_merged")==80*n
            and r.get("hc_down_final")==n
            and r.get("hc_down_rows")==81*scheduled)'''),
        ('    report["installed_source_unchanged"]=all(',
         '''    assert len(report["hc_down_modules"])==81
    hc._qwen4_bi_hc_down_projection=old_hc_down
    report["installed_source_unchanged"]=all('''),
        ('scope="real checkpoint V4 Eager budget-258 candidate; frozen 583-call regression; Top-20 only"',
         'scope="real checkpoint V4 Eager 258 HC down-only candidate; frozen 583-call regression; Top-20 only"'),
    ]
    for a,b in changes:
        assert source.count(a)==1,a
        source=source.replace(a,b)
    return source
def main():
    assert len(sys.argv)==5
    assert sha(budget.__file__)==BUDGET_SHA and sha(budget.PARENT)==budget.PARENT_SHA
    source=transform(budget.PARENT.read_text(encoding="utf8"))
    exec(compile(source,str(budget.PARENT),"exec"),dict(__name__="__main__",__file__=str(budget.PARENT),
        BUDGET_WORKER_SHA=BUDGET_SHA,HC_WORKER_SHA=sha(SELF),HC_DEPENDENCIES=DEPENDENCIES,HC_SHA=HC_SHA,POLICY_SHA=POLICY_SHA))
if __name__=="__main__":main()
