"""Warmed strict threshold HC258 Graph arm; no status read during timed replay."""
import hashlib,sys
from pathlib import Path
import qwen4_threshold_performance_v1 as eager
import qwen4_threshold_graph_regression_v1 as graph
SELF=Path(__file__).resolve()
EAGER_SHA="8791006819118a5e71367dc2caba2cdbcb0c169849e55c7506692eb8826f2dab"
GRAPH_REG_SHA="d365efd7ce674d037ed42536d4d1b5062df7cf9c3738fe5798313973993a0114"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(source):
    s=eager.transform(source)
    changes=[
        ('threshold_performance_worker_sha256=THRESHOLD_PERF_SHA)',
         'threshold_performance_worker_sha256=THRESHOLD_PERF_SHA,threshold_graph_performance_worker_sha256=THRESHOLD_GRAPH_PERF_SHA)'),
        ('''            tokens=sum(r[-1] for step in steps for r in step)
            assert hc_counts==Counter(calls=81*len(steps),merged=80*len(steps),final=len(steps),rows=81*tokens)''',
         '''            replay_ids={r["step"] for r in replays}
            eager_steps=[step for i,step in enumerate(steps) if i not in replay_ids]
            tokens=sum(r[-1] for step in eager_steps for r in step)
            n=len(eager_steps)
            assert hc_counts==Counter(calls=81*n,merged=80*n,final=n,rows=81*tokens)'''),
    ]
    for a,b in changes:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s
def main():
    assert len(sys.argv)==5 and sys.argv[4]=="bi_graph"
    assert sha(eager.__file__)==EAGER_SHA and sha(graph.__file__)==GRAPH_REG_SHA
    assert sha(eager.hc.__file__)==eager.HC_PERF_SHA and sha(eager.reg.__file__)==eager.REG_SHA
    assert sha(eager.hc.budget.__file__)==eager.hc.BUDGET_SHA and sha(eager.hc.budget.PARENT)==eager.hc.budget.PARENT_SHA
    assert sha(eager.hc.hc.__file__)==eager.hc.HC_WORKER_SHA
    s=transform(eager.hc.budget.PARENT.read_text(encoding="utf8"))
    exec(compile(s,"<strict-threshold-warmed-graph>","exec"),dict(__name__="__main__",__file__=str(eager.hc.budget.PARENT),
        BUDGET_WORKER_SHA=eager.hc.BUDGET_SHA,HC_PERF_SHA=eager.HC_PERF_SHA,HC_DEPENDENCIES=eager.hc.hc.DEPENDENCIES,
        HC_SHA=eager.hc.hc.HC_SHA,POLICY_SHA=graph.POLICY_SHA,LAYER_SHA=eager.reg.LAYER_SHA,OPS_SHA=eager.reg.OPS_SHA,
        SAFE_SHA=eager.reg.SAFE_SHA,THRESHOLD_PERF_SHA=EAGER_SHA,THRESHOLD_GRAPH_PERF_SHA=sha(SELF)))
if __name__=="__main__":main()
