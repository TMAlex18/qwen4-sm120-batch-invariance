"""HC-down 258 real-model exact-shape decode Graph numerical gate."""
import hashlib,sys
from pathlib import Path
import qwen4_hc_down_regression_v1 as eager
SELF=Path(__file__).resolve()
PARENT=SELF.with_name("qwen4_full_bi_decode_graph_regression_v1.py")
PARENT_SHA="9685eaf34629219321ff75044aa0293024f9da53857935187b14bf35acf404df"
EAGER_WORKER_SHA="d877c18c3a3781a199e71c6463e25e4caf5153c39b07aa1510bc6da1d8f24e0a"
POLICY_SHA="a4ed2542636ade6835bab28e117f7798f44c9990f092e34d7aae312283a0597c"
PLAN_SHA="63254ff23ad307c9e4be7f51049905906e53cc88e8db9f8c5f88f99f7e01124b"
BUDGET_RECORDS_SHA="897533f8eae244d565f51ae77477529c4f0e75dc3fe90f16a1756348d8579e1f"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(source):
    changes=[
        ("assert len(files) == 13","assert len(files) == 14"),
        ('''assert dependencies=={"vllm/third_party/flash_linear_attention/ops/layernorm_guard.py":
                      "64ffce7f1f394b6fedabbca74d5dbca7b7b20c6af5d7a3988120764d5234d0de"}''',
         '''assert dependencies==HC_DEPENDENCIES
assert files["vllm/models/qwen4_exp/nvidia/hyperconnection.py"]["candidate"]==HC_SHA
assert files["vllm/v1/qwen4_bi.py"]["candidate"]==GRAPH_POLICY_SHA'''),
        ('scope="real checkpoint V5 complete 583-call decode-only graph regression; exact V4 Eager references; Top-20 only"',
         'scope="real checkpoint HC down 258 decode-only Graph candidate; frozen 583-call plan; Top-20 only"'),
        ('def save():','report.update(hc_graph_worker_sha256=HC_GRAPH_WORKER_SHA,budget_candidate=258,hc_down_modules={},hc_capture_groups=[])\ndef save():'),
        ('    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager',
         '''    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager, CudaGraphManager
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hc
    old_hc_down=hc._qwen4_bi_hc_down_projection
    capture_group=None
    capture_event=None
    def observed_hc_down(x,layer,n):
        y=old_hc_down(x,layer,n)
        if capture_event is not None:
            # Host-only metadata. Never read a tensor, hash a weight, or sync here.
            assert x.shape[0]==capture_event["descriptor"]["tokens"]
            capture_event["counts"]["calls"]+=1
            capture_event["counts"]["rows"]+=x.shape[0]
            capture_event["counts"]["merged" if n==272 else "final"]+=1
            capture_event["modules"].append(layer.prefix)
        elif recording:
            trace["hc_down_calls"]+=1
            trace["hc_down_rows"]+=x.shape[0]
            trace["hc_down_merged" if n==272 else "hc_down_final"]+=1
            prefix=layer.prefix
            if prefix not in report["hc_down_modules"]:
                assert not torch.cuda.is_current_stream_capturing()
                w=layer.weight.detach()
                assert w.shape==(n,8192)
                data=dict(shape=list(w.shape),dtype=str(w.dtype),contiguous=w.is_contiguous(),
                          padding_nonzero=int(torch.count_nonzero(w[-12:]).item()) if n==272 else 0,
                          weight_sha256=hashlib.sha256(w.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
                assert data["padding_nonzero"]==0,prefix
                report["hc_down_modules"][prefix]=data
        return y
    hc._qwen4_bi_hc_down_projection=observed_hc_down
    old_base_capture=CudaGraphManager.capture
    def observed_base_capture(self,create_forward_fn,*args,**kwargs):
        if not isinstance(self,ModelCudaGraphManager):
            return old_base_capture(self,create_forward_fn,*args,**kwargs)
        assert capture_group is not None
        def factory(desc):
            forward=create_forward_fn(desc)
            def audited_forward(mode):
                nonlocal capture_event
                if mode.name!="FULL":
                    assert not torch.cuda.is_current_stream_capturing()
                    return forward(mode)
                assert torch.cuda.is_current_stream_capturing() and capture_event is None
                d=descriptor(desc)
                assert d["mode"]=="FULL" and d["tokens"] in (1,2,3,4)
                assert d==dict(mode="FULL",tokens=d["tokens"],requests=d["tokens"],uniform=1,ubatches=1)
                ev=dict(descriptor=d,counts=collections.Counter(),modules=[])
                capture_event=ev
                try:result=forward(mode)
                finally:capture_event=None
                assert ev["counts"]==collections.Counter(calls=81,merged=80,final=1,rows=81*d["tokens"])
                assert len(set(ev["modules"]))==81
                ev["counts"]=dict(ev["counts"])
                ev["modules"]=sorted(ev["modules"])
                capture_group["events"].append(ev)
                return result
            return audited_forward
        return old_base_capture(self,factory,*args,**kwargs)
    CudaGraphManager.capture=observed_base_capture'''),
        ('''    def capture(self,*args,**kwargs):
        result=old_capture(self,*args,**kwargs)
        ds=sorted((descriptor(d) for d in self.graphs),key=lambda d:d["tokens"])''',
         '''    def capture(self,*args,**kwargs):
        nonlocal_unused = None
        # The exec-transformed worker is module scope, so capture_group is global.
        global capture_group
        assert capture_group is None
        group=dict(events=[],retained=[])
        capture_group=group
        try:result=old_capture(self,*args,**kwargs)
        finally:capture_group=None
        ds=sorted((descriptor(d) for d in self.graphs),key=lambda d:d["tokens"])
        group["retained"]=ds
        assert sorted((ev["descriptor"] for ev in group["events"]),key=lambda d:d["tokens"])==ds
        if ds:report["hc_capture_groups"].append(group)'''),
        ('        if recording:\n            trace["schedule_calls"]+=1',
         '''        if recording:
            assert self.max_num_scheduled_tokens==258 and not self.adaptive_long_prefill_threshold
            trace["schedule_calls"]+=1'''),
        ('            steps.append(step)','            assert sum(x[-1] for x in step)<=258\n            steps.append(step)'),
        ('max_num_seqs=4,max_num_batched_tokens=256,','max_num_seqs=4,max_num_batched_tokens=258,'),
        ('"qwen4_sm120_bi_decode_graph":True,"gdn_prefill_backend":"triton"}',
         '"qwen4_sm120_bi_decode_graph":True,"qwen4_sm120_bi_hc_down":True,"gdn_prefill_backend":"triton"}'),
        ('    assert policy.require_execution_mode(c) and not c.compilation_config.use_breakable_cudagraph',
         '''    assert policy.require_execution_mode(c) and policy.hc_down_enabled(c) and not c.compilation_config.use_breakable_cudagraph
    assert c.scheduler_config.max_num_batched_tokens==258
    report["resolved_scheduler"]=dict(max_num_scheduled_tokens=c.scheduler_config.max_num_scheduled_tokens,
        long_prefill_token_threshold_adaptive=c.scheduler_config.long_prefill_token_threshold_adaptive)
    assert report["resolved_scheduler"]==dict(max_num_scheduled_tokens=None,long_prefill_token_threshold_adaptive=False)'''),
        ('    report["capture_observations"]=captures',
         '''    report["capture_observations"]=captures
    assert report["hc_capture_groups"] and report["hc_capture_groups"][-1]["retained"]==captures[-1]
    CudaGraphManager.capture=old_base_capture
    ModelCudaGraphManager.capture=old_capture'''),
        ('"5ddb2cfdb9ffa631c6bc35c2e99cdce9f75359ddde4187e72f4edc1a025e5f72"','GRAPH_PLAN_SHA'),
        ('"a450687c5c8b2bc86fd7933847dac3b9e5439c9c8fd5055babce8971f9ca6df8"','BUDGET_RECORDS_SHA'),
        ('            and r.get("max_visible_groups",0)==max_visible)',
         '''            and r.get("max_visible_groups",0)==max_visible
            and r.get("hc_down_calls")==81*n
            and r.get("hc_down_merged")==80*n
            and r.get("hc_down_final")==n
            and r.get("hc_down_rows")==81*scheduled)'''),
        ('    report["installed_source_unchanged"]=all(',
         '''    assert len(report["hc_down_modules"])==81
    for group in report["hc_capture_groups"]:
        for ev in group["events"]:
            assert ev["modules"]==sorted(report["hc_down_modules"])
    hc._qwen4_bi_hc_down_projection=old_hc_down
    ModelCudaGraphManager.run_fullgraph=old_replay
    report["installed_source_unchanged"]=all(''')
    ]
    for a,b in changes:
        assert source.count(a)==1,a
        source=source.replace(a,b)
    # The transformed worker executes at module scope, not inside a function.
    source=source.replace("                nonlocal capture_event","                global capture_event")
    source=source.replace("        nonlocal_unused = None\n","")
    return source
def main():
    assert len(sys.argv)==5
    assert sha(PARENT)==PARENT_SHA and sha(eager.__file__)==EAGER_WORKER_SHA
    source=transform(PARENT.read_text(encoding="utf8"))
    exec(compile(source,str(PARENT),"exec"),dict(__name__="__main__",__file__=str(PARENT),
        HC_GRAPH_WORKER_SHA=sha(SELF),HC_DEPENDENCIES=eager.DEPENDENCIES,HC_SHA=eager.HC_SHA,
        GRAPH_POLICY_SHA=POLICY_SHA,GRAPH_PLAN_SHA=PLAN_SHA,BUDGET_RECORDS_SHA=BUDGET_RECORDS_SHA))
if __name__=="__main__":main()
