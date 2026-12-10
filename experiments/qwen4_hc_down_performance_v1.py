"""Warmed HC-down Eager benchmark, with hooks only in the first warmup."""
import hashlib,sys
from pathlib import Path
import qwen4_budget258_performance_v1 as budget
import qwen4_hc_down_regression_v1 as hc
SELF=Path(__file__).resolve()
BUDGET_SHA="1d39350acd0250da5a2eaaa0f8037aff4ce86ac52b8d09baba4f396b1a48defb"
HC_WORKER_SHA="d877c18c3a3781a199e71c6463e25e4caf5153c39b07aa1510bc6da1d8f24e0a"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(source):
    source=budget.transform(source)
    changes=[
        ('assert len(files)==13','''assert len(files)==14
assert deps==HC_DEPENDENCIES
assert files["vllm/models/qwen4_exp/nvidia/hyperconnection.py"]["candidate"]==HC_SHA
assert files["vllm/v1/qwen4_bi.py"]["candidate"]==POLICY_SHA'''),
        ('report.update(budget_worker_sha256=BUDGET_WORKER_SHA, budget_candidate=258)',
         'report.update(budget_worker_sha256=BUDGET_WORKER_SHA,budget_candidate=258,hc_down_performance_worker_sha256=HC_PERF_SHA)'),
        ('if bi:additional.update(qwen4_sm120_bi=True,qwen4_sm120_bi_long_context=True)',
         'if bi:additional.update(qwen4_sm120_bi=True,qwen4_sm120_bi_long_context=True,qwen4_sm120_bi_hc_down=True)'),
        ('    def run(profile,audit=False):','''    from vllm.models.qwen4_exp.nvidia import hyperconnection as hc_module
    original_hc_down=hc_module._qwen4_bi_hc_down_projection
    def run(profile,audit=False):'''),
        ('        steps=[];replays=[];request_ids={}','''        steps=[];replays=[];request_ids={};hc_counts=Counter()
        def observed_hc_down(x,layer,n):
            y=original_hc_down(x,layer,n)
            hc_counts["calls"]+=1
            hc_counts["rows"]+=x.shape[0]
            hc_counts["merged" if n==272 else "final"]+=1
            return y
        assert hc_module._qwen4_bi_hc_down_projection is original_hc_down'''),
        ('            Scheduler.schedule=observed_schedule;ModelCudaGraphManager.run_fullgraph=observed_replay',
         '            Scheduler.schedule=observed_schedule;ModelCudaGraphManager.run_fullgraph=observed_replay\n            hc_module._qwen4_bi_hc_down_projection=observed_hc_down'),
        ('                Scheduler.schedule=original_schedule;ModelCudaGraphManager.run_fullgraph=original_replay',
         '                Scheduler.schedule=original_schedule;ModelCudaGraphManager.run_fullgraph=original_replay\n                hc_module._qwen4_bi_hc_down_projection=original_hc_down'),
        ('            sample.update(steps=steps,replays=replays)','''            tokens=sum(r[-1] for step in steps for r in step)
            assert hc_counts==Counter(calls=81*len(steps),merged=80*len(steps),final=len(steps),rows=81*tokens)
            sample.update(steps=steps,replays=replays,hc_down_route=dict(hc_counts))'''),
    ]
    for a,b in changes:
        assert source.count(a)==1,a
        source=source.replace(a,b)
    return source
def main():
    assert len(sys.argv)==5 and sys.argv[4]=="bi_eager"
    assert sha(budget.__file__)==BUDGET_SHA and sha(budget.PARENT)==budget.PARENT_SHA and sha(hc.__file__)==HC_WORKER_SHA
    source=transform(budget.PARENT.read_text(encoding="utf8"))
    exec(compile(source,str(budget.PARENT),"exec"),dict(__name__="__main__",__file__=str(budget.PARENT),
        BUDGET_WORKER_SHA=BUDGET_SHA,HC_PERF_SHA=sha(SELF),HC_DEPENDENCIES=hc.DEPENDENCIES,HC_SHA=hc.HC_SHA,POLICY_SHA=hc.POLICY_SHA))
if __name__=="__main__":main()
