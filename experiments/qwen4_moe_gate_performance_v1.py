"""MoE gate warmed Eager arm, audit actual routes only in first warmup."""
import hashlib,sys
from pathlib import Path
import qwen4_threshold_performance_v1 as prior
import qwen4_moe_gate_regression_v1 as reg
SELF=Path(__file__).resolve()
PRIOR_SHA="8791006819118a5e71367dc2caba2cdbcb0c169849e55c7506692eb8826f2dab"
REG_SHA="06b2ed05a1862dffffb5022e75002397d9cf08a9d157c98039ff147ff43e982b"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(source):
    s=prior.transform(source)
    for a,b in (
        ('assert len(files)==15','assert len(files)==17'),
        ('assert files["vllm/v1/qwen4_bi.py"]["candidate"]==POLICY_SHA','''assert files["vllm/v1/qwen4_bi.py"]["candidate"]==POLICY_SHA
assert files["vllm/models/qwen4_exp/nvidia/model.py"]["candidate"]==MODEL_SHA
assert files["vllm/model_executor/layers/linear.py"]["candidate"]==LINEAR_SHA'''),
        ('threshold_performance_worker_sha256=THRESHOLD_PERF_SHA)','threshold_performance_worker_sha256=THRESHOLD_PERF_SHA,moe_gate_performance_worker_sha256=MOE_GATE_PERF_SHA)'),
        ('qwen4_sm120_bi_threshold=True)','qwen4_sm120_bi_threshold=True,qwen4_sm120_bi_moe_gate=True)'),
        ('    assert c.additional_config["qwen4_sm120_bi_threshold"] is True','''    assert c.additional_config["qwen4_sm120_bi_threshold"] is True and c.additional_config["qwen4_sm120_bi_moe_gate"] is True
    from vllm.model_executor.layers import linear as gate_linear
    from vllm.model_executor.layers.fused_moe.router.fused_moe_router import FusedMoERouter
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter'''),
        ('    original_hc_down=hc_module._qwen4_bi_hc_down_projection','''    original_hc_down=hc_module._qwen4_bi_hc_down_projection
    original_gate=gate_linear._qwen4_bi_moe_gate_projection
    original_route=FusedMoERouter.select_experts'''),
        ('threshold_counts=Counter()','threshold_counts=Counter();gate_counts=Counter()'),
        ('        def observed_hc_down(x,layer,n):','''        assert gate_linear._qwen4_bi_moe_gate_projection is original_gate and FusedMoERouter.select_experts is original_route
        def observed_gate(x,layer,n,bias):
            y=original_gate(x,layer,n,bias)
            kind="router_gate" if n==256 else "shared_gate"
            assert layer.prefix.endswith(".mlp.gate" if n==256 else ".mlp.shared_expert_gate")
            gate_counts[kind+"_calls"]+=1
            gate_counts[kind+"_rows"]+=x.shape[0]
            return y
        def observed_route(self,hidden_states,router_logits,topk_indices_dtype=None,*,input_ids=None):
            w,i=original_route(self,hidden_states,router_logits,topk_indices_dtype,input_ids=input_ids)
            assert type(self) is FusedTopKRouter and input_ids is None
            assert w.shape==i.shape==(hidden_states.shape[0],8)
            gate_counts["route_calls"]+=1
            gate_counts["route_rows"]+=hidden_states.shape[0]
            return w,i
        def observed_hc_down(x,layer,n):'''),
        ('            canonical.canonical_qsa_topk=observed_canonical','''            canonical.canonical_qsa_topk=observed_canonical
            gate_linear._qwen4_bi_moe_gate_projection=observed_gate
            FusedMoERouter.select_experts=observed_route'''),
        ('                canonical.canonical_qsa_topk=original_canonical','''                canonical.canonical_qsa_topk=original_canonical
                gate_linear._qwen4_bi_moe_gate_projection=original_gate
                FusedMoERouter.select_experts=original_route'''),
        ('            sample.update(steps=steps,replays=replays,hc_down_route=dict(hc_counts),threshold_route=dict(threshold_counts))','''            for k in ("router_gate","shared_gate","route"):
                assert gate_counts[k+"_calls"]==40*len(steps) and gate_counts[k+"_rows"]==40*tokens
            sample.update(steps=steps,replays=replays,hc_down_route=dict(hc_counts),threshold_route=dict(threshold_counts),moe_gate_route=dict(gate_counts))''')
    ):
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s
def main():
    assert len(sys.argv)==5 and sys.argv[4]=="bi_eager"
    assert sha(prior.SELF)==PRIOR_SHA and sha(reg.SELF)==REG_SHA
    hc=prior.hc
    assert sha(hc.__file__)==prior.HC_PERF_SHA and sha(prior.reg.__file__)==prior.REG_SHA
    assert sha(hc.budget.__file__)==hc.BUDGET_SHA and sha(hc.budget.PARENT)==hc.budget.PARENT_SHA and sha(hc.hc.__file__)==hc.HC_WORKER_SHA
    s=transform(hc.budget.PARENT.read_text(encoding="utf8"))
    exec(compile(s,"<moe-gate-warmed-eager-v1>","exec"),dict(__name__="__main__",__file__=str(hc.budget.PARENT),
        BUDGET_WORKER_SHA=hc.BUDGET_SHA,HC_PERF_SHA=prior.HC_PERF_SHA,HC_DEPENDENCIES=reg.DEPENDENCIES,HC_SHA=hc.hc.HC_SHA,
        POLICY_SHA=reg.POLICY_SHA,LAYER_SHA=prior.reg.LAYER_SHA,OPS_SHA=prior.reg.OPS_SHA,SAFE_SHA=prior.reg.SAFE_SHA,
        THRESHOLD_PERF_SHA=PRIOR_SHA,MOE_GATE_PERF_SHA=sha(SELF),MODEL_SHA=reg.MODEL_SHA,LINEAR_SHA=reg.LINEAR_SHA))
if __name__=="__main__":main()
