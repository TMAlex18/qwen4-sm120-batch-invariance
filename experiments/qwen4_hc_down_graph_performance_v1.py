"""Warmed HC-down 258 Graph arm: actual capture descriptors, untimed route audit."""
import hashlib,sys
from pathlib import Path
import qwen4_hc_down_performance_v1 as eager
import qwen4_hc_down_graph_regression_v1 as graph
SELF=Path(__file__).resolve()
EAGER_SHA="127cb9adfef852b5cc74ff9003491b1bd6f004c897f7bac834bf6d680c2ff468"
GRAPH_REG_SHA="3c8e957996736a6d22c6610201ee4980084337ad3dfe1e1828cf8e273c29493e"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(source):
    source=eager.transform(source)
    changes=[
        ('hc_down_performance_worker_sha256=HC_PERF_SHA',
         'hc_down_performance_worker_sha256=HC_PERF_SHA,hc_down_graph_performance_worker_sha256=HC_GRAPH_PERF_SHA'),
        ('            tokens=sum(r[-1] for step in steps for r in step)\n            assert hc_counts==Counter(calls=81*len(steps),merged=80*len(steps),final=len(steps),rows=81*tokens)',
         '''            replay_ids={r["step"] for r in replays}
            eager_steps=[step for i,step in enumerate(steps) if i not in replay_ids]
            tokens=sum(r[-1] for step in eager_steps for r in step)
            n=len(eager_steps)
            assert hc_counts==Counter(calls=81*n,merged=80*n,final=n,rows=81*tokens)'''),
    ]
    for a,b in changes:
        assert source.count(a)==1,a
        source=source.replace(a,b)
    return source
def main():
    assert len(sys.argv)==5 and sys.argv[4]=="bi_graph"
    assert sha(eager.__file__)==EAGER_SHA and sha(graph.__file__)==GRAPH_REG_SHA
    assert sha(eager.budget.__file__)==eager.BUDGET_SHA and sha(eager.budget.PARENT)==eager.budget.PARENT_SHA
    assert sha(eager.hc.__file__)==eager.HC_WORKER_SHA
    source=transform(eager.budget.PARENT.read_text(encoding="utf8"))
    exec(compile(source,str(eager.budget.PARENT),"exec"),dict(__name__="__main__",__file__=str(eager.budget.PARENT),
        BUDGET_WORKER_SHA=eager.BUDGET_SHA,HC_PERF_SHA=EAGER_SHA,HC_GRAPH_PERF_SHA=sha(SELF),
        HC_DEPENDENCIES=eager.hc.DEPENDENCIES,HC_SHA=eager.hc.HC_SHA,POLICY_SHA=graph.POLICY_SHA))
if __name__=="__main__":main()
