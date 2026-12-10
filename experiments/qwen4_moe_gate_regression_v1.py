"""Full checkpoint gate-only numerical regression; exact same-input audits."""
import hashlib,sys
from pathlib import Path
import qwen4_threshold_regression_v3 as prior
SELF=Path(__file__).resolve()
PRIOR_SHA="8bb4b3f15004e1a9a5b4a99ef55ff73a5aebfeedce5be992aea3c0ac9d561134"
POLICY_SHA="5c11c8f9004a81fd490da47c2abaef84848380627f3a60da5029159e1917973c"
MODEL_SHA="e1423ce858b75d2a40f49d7ec851265684bcfe743bdeab0006b1da949f57b8c5"
LINEAR_SHA="d90273bf372b4ff5b586f4536bf6ad666aa85be118815f8a69d2542c34ffd8d9"
DEPENDENCIES={k:v for k,v in prior.hc.DEPENDENCIES.items() if k not in ("vllm/models/qwen4_exp/nvidia/model.py","vllm/model_executor/layers/linear.py")}
DEPENDENCIES.update({
 "vllm/model_executor/models/qwen3_next.py":"102c7dbd87cb1216b5668db141a9197d46f1c14a2ee57c6570d755bb09d6bc36",
 "vllm/model_executor/layers/fused_moe/router/gate_linear.py":"12e8230cbd2be664037b2c1a49f414b9aeed11a63086862a6d28cf9ad6adc98c",
 "vllm/model_executor/layers/fused_moe/router/base_router.py":"ecc25fd904498d16e8658cd22f642f2d7600d0d5a7be8d07273664e69aef9043",
 "vllm/model_executor/layers/fused_moe/router/fused_moe_router.py":"440d2c292d592a93594857eac7efbb95a8dd85035fdcb6dbd8fd9a6563e8ea89",
 "vllm/model_executor/layers/fused_moe/router/fused_topk_router.py":"152a2b28d21ec87e2594a3c2121b4ff2a3bc809b817121fc0018939bfc61bd75",
 "vllm/model_executor/layers/fused_moe/experts/triton_moe.py":"74f06c8ab8165483a644241f190da581010f746f928ca3f0b8c15ceeffe7575c",
})
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(source):
    s=prior.transform(source)
    changes=[
        ("assert len(files) == 15","assert len(files) == 17"),
        ('assert files["vllm/v1/qwen4_bi.py"]["candidate"]==POLICY_SHA','''assert files["vllm/v1/qwen4_bi.py"]["candidate"]==POLICY_SHA
assert files["vllm/models/qwen4_exp/nvidia/model.py"]["candidate"]==MODEL_SHA
assert files["vllm/model_executor/layers/linear.py"]["candidate"]==LINEAR_SHA'''),
        ('threshold_worker_sha256=THRESHOLD_WORKER_SHA)','threshold_worker_sha256=THRESHOLD_WORKER_SHA,moe_gate_worker_sha256=MOE_GATE_WORKER_SHA,moe_gate_modules={})'),
        ('    from vllm.v1 import qwen4_bi_qsa_threshold_safe\n    assert all(name in sys.modules','''    from vllm.v1 import qwen4_bi_qsa_threshold_safe
    from vllm.model_executor.layers import linear as gate_linear
    from vllm.model_executor.determinism import batch_invariant as gate_bi
    from vllm.model_executor.layers.fused_moe.router.fused_moe_router import FusedMoERouter
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
    assert all(name in sys.modules'''),
        ('    request_ids={}\n    from vllm.models.qwen4_exp.nvidia import hyperconnection as hc','''    request_ids={}
    old_gate=gate_linear._qwen4_bi_moe_gate_projection
    old_route=FusedMoERouter.select_experts
    gate_reference=dict(BLOCK_SIZE_M=128,BLOCK_SIZE_N=128,BLOCK_SIZE_K=64,GROUP_SIZE_M=8,num_warps=8,num_stages=3)
    def exact_tensor(a,b):
        return a.shape==b.shape and a.dtype==b.dtype and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
    def observed_gate(x,layer,n,bias):
        y=old_gate(x,layer,n,bias)
        if recording:
            kind="router_gate" if n==256 else "shared_gate"
            assert gate_bi._get_matmul_config(x.shape[0],n,2048,x.dtype,gate_reference)==gate_reference
            ref=gate_bi.linear_batch_invariant(x,layer.weight)
            assert exact_tensor(y,ref),("gate output mismatch",layer.prefix,x.shape)
            trace[kind+"_calls"]+=1
            trace[kind+"_rows"]+=x.shape[0]
            trace[kind+"_exact"]+=1
            prefix=layer.prefix
            if prefix not in report["moe_gate_modules"]:
                w=layer.weight.detach()
                assert prefix.endswith(".mlp.gate" if n==256 else ".mlp.shared_expert_gate")
                report["moe_gate_modules"][prefix]=dict(kind=kind,shape=list(w.shape),dtype=str(w.dtype),contiguous=w.is_contiguous(),
                    layer_class=type(layer).__name__,weight_sha256=hashlib.sha256(w.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
        return y
    def observed_route(self,hidden_states,router_logits,topk_indices_dtype=None,*,input_ids=None):
        w,i=old_route(self,hidden_states,router_logits,topk_indices_dtype,input_ids=input_ids)
        if recording:
            assert type(self) is FusedTopKRouter and input_ids is None
            assert router_logits.shape==(hidden_states.shape[0],256)
            assert w.shape==i.shape==(hidden_states.shape[0],8)
            rw,ri=self._compute_routing(hidden_states,router_logits,topk_indices_dtype,input_ids=input_ids)
            assert exact_tensor(w,rw) and exact_tensor(i,ri.to(i.dtype)), "same-logits router recomputation mismatch"
            trace["route_exact"]+=1
            trace["route_rows"]+=hidden_states.shape[0]
        return w,i
    gate_linear._qwen4_bi_moe_gate_projection=observed_gate
    FusedMoERouter.select_experts=observed_route
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hc'''),
        ('"qwen4_sm120_bi_threshold":True}', '"qwen4_sm120_bi_threshold":True,"qwen4_sm120_bi_moe_gate":True}'),
        ('    assert policy.hc_down_enabled(c) and policy.threshold_enabled(c)','    assert policy.hc_down_enabled(c) and policy.threshold_enabled(c) and policy.moe_gate_enabled(c)'),
        ('            and r.get("threshold_fast_rows",0)+r.get("threshold_recovered_rows",0)==10*scheduled)','''            and r.get("threshold_fast_rows",0)+r.get("threshold_recovered_rows",0)==10*scheduled
            and r.get("router_gate_calls")==r.get("router_gate_exact")==r.get("shared_gate_calls")==r.get("shared_gate_exact")==r.get("route_exact")==40*n
            and r.get("router_gate_rows")==r.get("shared_gate_rows")==r.get("route_rows")==40*scheduled)'''),
        ('    assert len(report["hc_down_modules"])==81','''    assert len(report["hc_down_modules"])==81 and len(report["moe_gate_modules"])==80
    gate_linear._qwen4_bi_moe_gate_projection=old_gate
    FusedMoERouter.select_experts=old_route'''),
        ('scope="real checkpoint HC Eager 258 strict threshold candidate; frozen 583-call regression; Top-20 only"',
         'scope="real checkpoint strict Eager258 MoE gate-only candidate; frozen 583-call regression plus same-input gate/routing audits"'),
    ]
    for a,b in changes:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s
def main():
    assert len(sys.argv)==5 and sha(prior.SELF)==PRIOR_SHA
    hc=prior.hc
    assert sha(hc.__file__)==prior.HC_WORKER_SHA and sha(hc.budget.__file__)==hc.BUDGET_SHA and sha(hc.budget.PARENT)==hc.budget.PARENT_SHA
    s=transform(hc.budget.PARENT.read_text(encoding="utf8"))
    exec(compile(s,"<moe-gate-eager-regression-v1>","exec"),dict(__name__="__main__",__file__=str(hc.budget.PARENT),
        BUDGET_WORKER_SHA=hc.BUDGET_SHA,HC_WORKER_SHA=prior.HC_WORKER_SHA,HC_DEPENDENCIES=DEPENDENCIES,HC_SHA=hc.HC_SHA,
        POLICY_SHA=POLICY_SHA,LAYER_SHA=prior.LAYER_SHA,OPS_SHA=prior.OPS_SHA,SAFE_SHA=prior.SAFE_SHA,
        THRESHOLD_WORKER_SHA=PRIOR_SHA,MOE_GATE_WORKER_SHA=sha(SELF),MODEL_SHA=MODEL_SHA,LINEAR_SHA=LINEAR_SHA))
if __name__=="__main__":main()
