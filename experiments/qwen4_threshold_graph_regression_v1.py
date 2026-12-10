"""Strict threshold HC258 Graph gate, with actual capture and replay certificates."""
import hashlib,sys
from pathlib import Path
import qwen4_hc_down_graph_regression_v1 as hc
import qwen4_threshold_regression_v3 as strict_reg
SELF=Path(__file__).resolve()
HC_GRAPH_SHA="3c8e957996736a6d22c6610201ee4980084337ad3dfe1e1828cf8e273c29493e"
STRICT_REG_SHA="8bb4b3f15004e1a9a5b4a99ef55ff73a5aebfeedce5be992aea3c0ac9d561134"
POLICY_SHA="69d2e85f3f7da6742935bd31d24626e1a2c4839aac5bf1e8eeb836332a10be14"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(source):
    s=hc.transform(source)
    changes=[
        ("assert len(files) == 14","assert len(files) == 15"),
        ('assert files["vllm/v1/qwen4_bi.py"]["candidate"]==GRAPH_POLICY_SHA','''assert files["vllm/v1/qwen4_bi.py"]["candidate"]==GRAPH_POLICY_SHA
assert files["vllm/models/qwen4_exp/nvidia/qsa_indexer.py"]["candidate"]==STRICT_LAYER_SHA
assert files["vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"]["candidate"]==STRICT_OPS_SHA
assert files["vllm/v1/qwen4_bi_qsa_threshold_safe.py"]["candidate"]==STRICT_SAFE_SHA'''),
        ('hc_capture_groups=[])','hc_capture_groups=[],strict_graph_worker_sha256=STRICT_GRAPH_WORKER_SHA)'),
        ('    assert all(name in sys.modules and Path(sys.modules[name].__file__).resolve()==p.resolve()','''    from vllm.v1 import qwen4_bi_qsa_threshold_safe as strict
    assert all(name in sys.modules and Path(sys.modules[name].__file__).resolve()==p.resolve()'''),
        ('    capture_event=None\n    def observed_hc_down','''    capture_event=None
    captured_status_buffers={}
    def observed_hc_down'''),
        ('ev=dict(descriptor=d,counts=collections.Counter(),modules=[])','ev=dict(descriptor=d,counts=collections.Counter(),modules=[],_status_tensors=[])'),
        ('                ev["counts"]=dict(ev["counts"])','''                status_tensors=ev.pop("_status_tensors")
                assert len(status_tensors)==10 and all(t.shape==(d["tokens"],) and t.dtype==torch.int32 and t.is_cuda for t in status_tensors)
                # Hold graph-produced buffers alive for untimed replay audits.
                # No host value reads or syncs while capture is active.
                captured_status_buffers[(id(self),desc)]=tuple(status_tensors)
                ev["strict_capture_calls"]=len(status_tensors)
                ev["strict_capture_rows"]=sum(t.numel() for t in status_tensors)
                ev["counts"]=dict(ev["counts"])'''),
        ('        capture_group=group\n        try:result=old_capture','''        capture_group=group
        for key in list(captured_status_buffers):
            if key[0]==id(self):del captured_status_buffers[key]
        try:result=old_capture'''),
        ('        if ds:report["hc_capture_groups"].append(group)','''        if ds:
            for desc in self.graphs:
                tensors=captured_status_buffers[(id(self),desc)]
                assert len({t.data_ptr() for t in tensors})==10
            report["hc_capture_groups"].append(group)'''),
        ('        if recording:replays.append(dict(step=len(steps)-1,**d))','''        if recording:
            tensors=captured_status_buffers[(id(self),desc)]
            st=torch.cat(tensors).cpu().tolist()
            assert len(st)==10*d["tokens"] and all(x in (1,2) for x in st)
            competitive=10*sum((p+n)//4>512 for _,p,_,n in step)
            assert st.count(2)<=competitive
            trace["graph_strict_replay_calls"]+=1
            trace["graph_strict_fast_rows"]+=st.count(1)
            trace["graph_strict_recovered_rows"]+=st.count(2)
            replays.append(dict(step=len(steps)-1,**d))'''),
        ('''    old_canonical=canonical.canonical_qsa_topk
    def observed_canonical(logits,visible,indices,block_topk=512):
        if recording:
            trace["canonical_calls"]+=1
            trace["canonical_rows"]+=logits.shape[0]
            trace["competitive_rows"]+=int((visible>512).sum().item())
            trace["max_visible_groups"]=max(trace["max_visible_groups"],int(visible.max().item()))
        return old_canonical(logits,visible,indices,block_topk)
    canonical.canonical_qsa_topk=observed_canonical''','''    old_canonical=canonical.canonical_qsa_topk
    old_strict=strict.strict_select
    def observed_canonical(*a,**kw):
        if recording or capture_event is not None:
            raise AssertionError("unexpected legacy canonical dispatch")
        return old_canonical(*a,**kw)
    def observed_strict(logits,visible,indices,cutoff=None):
        assert cutoff is None
        status=old_strict(logits,visible,indices)
        if capture_event is not None:
            assert torch.cuda.is_current_stream_capturing()
            capture_event["_status_tensors"].append(status)
        elif recording:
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
        ('"qwen4_sm120_bi_hc_down":True,"gdn_prefill_backend":"triton"}','"qwen4_sm120_bi_hc_down":True,"qwen4_sm120_bi_threshold":True,"gdn_prefill_backend":"triton"}'),
        ('assert policy.require_execution_mode(c) and policy.hc_down_enabled(c) and not','assert policy.require_execution_mode(c) and policy.hc_down_enabled(c) and policy.threshold_enabled(c) and not'),
        ('            and r.get("hc_down_rows")==81*scheduled)','''            and r.get("hc_down_rows")==81*scheduled
            and r.get("threshold_calls")==r.get("canonical_calls")
            and r.get("threshold_fast_rows",0)+r.get("threshold_recovered_rows",0)==10*scheduled
            and r.get("graph_strict_replay_calls",0)==len(replays)
            and r.get("graph_strict_fast_rows",0)+r.get("graph_strict_recovered_rows",0)==10*sum(x["tokens"] for x in replays))'''),
        ('    hc._qwen4_bi_hc_down_projection=old_hc_down\n    ModelCudaGraphManager.run_fullgraph=old_replay','''    hc._qwen4_bi_hc_down_projection=old_hc_down
    strict.strict_select=old_strict
    canonical.canonical_qsa_topk=old_canonical
    ModelCudaGraphManager.run_fullgraph=old_replay'''),
    ]
    for a,b in changes:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s
def main():
    assert len(sys.argv)==5
    assert sha(hc.__file__)==HC_GRAPH_SHA and sha(strict_reg.__file__)==STRICT_REG_SHA
    assert sha(hc.PARENT)==hc.PARENT_SHA and sha(hc.eager.__file__)==hc.EAGER_WORKER_SHA
    s=transform(hc.PARENT.read_text(encoding="utf8"))
    exec(compile(s,"<strict-threshold-graph-v1>","exec"),dict(__name__="__main__",__file__=str(hc.PARENT),
        HC_GRAPH_WORKER_SHA=HC_GRAPH_SHA,STRICT_GRAPH_WORKER_SHA=sha(SELF),
        HC_DEPENDENCIES=hc.eager.DEPENDENCIES,HC_SHA=hc.eager.HC_SHA,GRAPH_POLICY_SHA=POLICY_SHA,
        GRAPH_PLAN_SHA=hc.PLAN_SHA,BUDGET_RECORDS_SHA=hc.BUDGET_RECORDS_SHA,
        STRICT_LAYER_SHA=strict_reg.LAYER_SHA,STRICT_OPS_SHA=strict_reg.OPS_SHA,STRICT_SAFE_SHA=strict_reg.SAFE_SHA))
if __name__=="__main__":main()
