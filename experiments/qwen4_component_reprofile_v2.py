"""Current strict HC258/Graph component diagnostic, with fresh off control.

All selected event intervals are diagnostic; no instrumentation during capture.
Same-stream offsets allow a non-overlapping outer-range envelope; auxiliary
stream observations are explicitly labeled and never summed into it.
"""
import hashlib,json,sys
from pathlib import Path
import qwen4_budget258_performance_v1 as budget
SELF=Path(__file__).resolve()
PARENT=SELF.with_name("qwen4_warmed_performance_v1.py")
PARENT_SHA="0794876fe12ee0e59d4487c6997f16cbfd5b1ccb132a2e907c1bb57e381174fd"
BUDGET_SHA="1d39350acd0250da5a2eaaa0f8037aff4ce86ac52b8d09baba4f396b1a48defb"
SELECTION_SHA="7e20267e3ec5de155f0eb97df6c7fd5b5cbf9f6a4cddb672c4d6a03a8abc0555"
MODES=("bi_eager","bi_graph","off_eager")
PINNED={
    "vllm/models/qwen4_exp/nvidia/model.py":"e8519db0ead8818c05136b90f19a5e16ffae884a4752250c3cc2880629ed1541",
    "vllm/models/qwen4_exp/nvidia/hyperconnection.py":"32927826670ec210d6fd2c8ed055067cf47b705436ec13109ed238313a217ac9",
    "vllm/model_executor/layers/layernorm.py":"4665111402aa69bb0cf1152ab6b4c2225d985c62a3f72316c0fc4d67e2ad7154",
}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(s,mode):
    bi=mode!="off_eager"
    if bi:s=budget.transform(s)
    changes=[
        ("def verify_sources():","pinned.update(PROFILE_PINNED)\ndef verify_sources():"),
        ("def save():",'''report.update(scope="current component profile; inclusive CUDA stream event envelopes, not performance",
    profile_schema=2,profile_worker_sha256=PROFILE_WORKER_SHA,profile_plan_sha256=SELECTION_SHA,profile_results=[])
def save():'''),
        ("            ret=original_replay(self,desc);replays.append(dict(step=len(steps)-1,**d));return ret",
         "            ret=profile_replay(original_replay,self,desc);replays.append(dict(step=len(steps)-1,**d));return ret"),
    ]
    if bi:
        changes.extend([
            ("assert len(files)==13","assert len(files)==15"),
            ("qwen4_sm120_bi_long_context=True)","qwen4_sm120_bi_long_context=True,qwen4_sm120_bi_hc_down=True,qwen4_sm120_bi_threshold=True)"),
            ("    assert verify_imports()","    from vllm.v1 import qwen4_bi_qsa_threshold_safe, qwen4_bi_qsa_topk\n    assert verify_imports()\n    assert c.additional_config['qwen4_sm120_bi_threshold'] is True"),
            ("                steps.append(step)","                steps.append(step)\n                profile_observe_step(len(steps)-1,step)"),
        ])
    else:
        changes.append(("            if step:steps.append(step)","            if step:\n                steps.append(step)\n                profile_observe_step(len(steps)-1,step)"))
    for a,b in changes:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    a=s.index('    for repeat in range(plan["warmups"]):')
    z=s.index('except Exception as exc:\n    report["status"]="error"',a)
    s=s[:a]+"    run_component_profile(run,report,save,mode,plan,verify_sources,verify_imports,telemetry)\n"+s[z:]
    return s
STATE=dict(enabled=False,current=None,stack=[],root_stream=None,pools={})
def profile_observe_step(index,step):
    s=STATE
    if not s["enabled"]:return
    assert not s["stack"]
    s["current"]=s["pools"].get(index);s["root_stream"]=None
    if s["current"] is not None:
        assert s["current"]["spec"]["rows"]==step and not s["current"]["used"]
def mark(category,fn,args,kwargs):
    import torch
    s=STATE;row=s["current"]
    if row is None or (not s["stack"] and category not in ("model","graph_replay")):
        return fn(*args,**kwargs)
    assert not torch.cuda.is_current_stream_capturing()
    idx=row["used"];assert idx<len(row["pool"]),"event pool exhausted"
    row["used"]+=1;begin,end=row["pool"][idx]
    stream=torch.cuda.current_stream();ptr=stream.cuda_stream
    parent=s["stack"][-1] if s["stack"] else None
    if parent is None:
        assert idx==0 and category==("model" if row["spec"]["execution"]=="eager" else "graph_replay")
        s["root_stream"]=ptr;row["root_begin"]=begin
    meta=dict(id=idx,parent=parent,stream_role="main" if ptr==s["root_stream"] else "aux")
    if category=="topk":
        logits=args[0] if args else kwargs["logits"]
        meta.update(rows=int(logits.shape[0]),width=int(logits.shape[1]),
                    prefill=bool(kwargs.get("prefill",args[7] if len(args)>7 else False)),
                    canonical=bool(kwargs.get("bi_canonical",False)),threshold=bool(kwargs.get("bi_threshold",False)))
    if category=="hc_down_gemm":
        meta.update(rows=int(args[0].shape[0]),projection=int(args[2]))
    s["stack"].append(idx);begin.record(stream)
    try:return fn(*args,**kwargs)
    finally:
        assert torch.cuda.current_stream().cuda_stream==ptr
        end.record(stream);assert s["stack"].pop()==idx
        row["records"].append((category,begin,end,meta))
def profile_replay(fn,*args):
    return mark("graph_replay",fn,args,{})
def run_component_profile(run,report,save,mode,plan,verify_sources,verify_imports,telemetry):
    import functools,math
    from collections import Counter
    import torch
    from vllm.models.qwen4_exp.nvidia import model as model_mod
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hc
    from vllm.models.qwen4_exp.nvidia import qsa,qsa_indexer,ple_layer
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    from vllm.model_executor.layers import layernorm as ln
    selection=json.loads(Path(sys.argv[5]).read_bytes())
    assert selection["schema"]==2 and selection["modes"]==list(MODES) and selection["warmups"]==selection["repeats"]==2
    assert selection["benchmark_plan_sha256"]=="5160586ffc92d247bcf27e5cff78b8bb33b690fbcda36038fc175eb5fc869e56"
    plans={p["name"]:p for p in plan["profiles"]}
    bi=mode!="off_eager";patched=[]
    expected={"model":1,"moe":40,"gdn":30,"qsa":10,"indexer":10,"ple":1,"hc_down_path":81,"hc_up_gate_mix":81}
    if bi:expected.update(norm=30,hc_down_gemm=81,hc_up_gemm=81)
    def wrap(obj,name,category,predicate=None):
        fn=getattr(obj,name);own=name in vars(obj)
        @functools.wraps(fn)
        def observed(*args,**kwargs):
            if predicate is not None and not predicate(*args,**kwargs):return fn(*args,**kwargs)
            return mark(category,fn,args,kwargs)
        setattr(obj,name,observed);patched.append((obj,name,fn,own))
    def install():
        wrap(model_mod.Qwen4ExpModel,"forward","model")
        wrap(model_mod.Qwen4ExpSparseMoeBlock,"forward","moe")
        wrap(model_mod.Qwen4ExpSparseMoeBlock,"_ungated_shared_expert","moe_shared")
        wrap(gdn.QwenGatedDeltaNetAttention,"forward","gdn")
        wrap(gdn.QwenGatedDeltaNetAttention,"_forward_core","gdn_core")
        wrap(gdn.QwenGatedDeltaNetAttention,"_output_projection","gdn_out_projection")
        wrap(qsa.Qwen4ExpQSAAttention,"forward","qsa")
        wrap(qsa.Qwen4ExpQSAImpl,"forward","qsa_attention_impl")
        wrap(qsa_indexer.QSAIndexer,"forward","indexer")
        wrap(qsa_indexer,"qsa_prepare","qsa_prepare")
        wrap(ops,"_topk","topk")
        wrap(ops,"_prefill_logits","prefill_score")
        wrap(ops,"qsa_select_paged_prefill","indexer_select_prefill")
        wrap(ops,"qsa_select_paged_decode","indexer_select_decode")
        wrap(ple_layer.Qwen4ExpPLELayer,"forward","ple")
        for name,cat in (("mix","hc_mix"),("combine_and_mix","hc_combine_and_mix"),("combine","hc_combine"),
                         ("_down_and_inject","hc_down_path"),("_up_gate_mix","hc_up_gate_mix")):
            wrap(hc.GatedResidual,name,cat)
        for name,cat in (("hc_combine_norm","hc_combine_norm"),("grouped_gemma_rmsnorm","hc_grouped_norm"),
                         ("hc_gate_mix","hc_gate_mix"),("hc_silu","hc_silu")):
            wrap(hc,name,cat)
        wrap(hc.ReplicatedLinear,"forward","hc_up_gemm",lambda self,*a,**kw: str(getattr(self,"prefix","")).endswith(".input_mix_weight_up"))
        if bi:
            from vllm.v1 import qwen4_bi_gdn_norm
            wrap(qwen4_bi_gdn_norm,"fixed_gdn_rmsnorm","norm")
            wrap(hc,"_qwen4_bi_hc_down_projection","hc_down_gemm")
        else:wrap(ln.RMSNormGated,"forward","norm")
    def remove():
        for obj,name,fn,own in reversed(patched):
            if own:setattr(obj,name,fn)
            else:delattr(obj,name)
        patched.clear()
    def ids(s):return [r["ids"] for r in s["requests"]]
    def sample_gate(s,spec,audit):
        if audit:assert s["steps"]==spec["expected_steps"][mode] and s["replays"]==spec["expected_replays"][mode],spec["name"]
        if bi:assert ids(s)==spec["expected_ids"][mode],spec["name"]
    try:
        report["status"]="profile_warming";save()
        for rep in range(selection["warmups"]):
            for spec in selection["profiles"]:
                name=spec["name"];s=run(plans[name],audit=rep==0)
                sample_gate(s,spec,rep==0)
                s["repeat"]=rep;report["warmups"].append(s);save()
                print("PROFILE_WARM",mode,rep,name,flush=True)
        install();report["status"]="profiling";save()
        for rep in range(selection["repeats"]):
            specs=selection["profiles"] if rep==0 else list(reversed(selection["profiles"]))
            for spec in specs:
                name=spec["name"];chosen=spec["selected"][mode];pools={};stream=torch.cuda.current_stream()
                for item in chosen:
                    pool=[]
                    # Pre-create enough events for all nested intervals; Graph
                    # replay has only one root event pair, no layer estimates.
                    for _ in range(1536 if item["execution"]=="eager" else 1):
                        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                        a.record(stream);b.record(stream);pool.append((a,b))
                    pools[item["step"]]=dict(spec=item,pool=pool,used=0,records=[])
                torch.cuda.synchronize()
                STATE.update(pools=pools,current=None,stack=[],root_stream=None,enabled=True)
                report["telemetry"].append(dict(phase="profile_start",profile=name,repeat=rep,gpu=telemetry()))
                try:s=run(plans[name],audit=True)
                finally:STATE.update(enabled=False,current=None,stack=[],root_stream=None)
                sample_gate(s,spec,True)
                rows=[]
                for item in chosen:
                    events=pools[item["step"]];calls=[];counts=Counter()
                    for cat,a,b,meta in events["records"]:
                        ms=float(a.elapsed_time(b));assert math.isfinite(ms) and ms>=0
                        x=dict(category=cat,ms=ms,**meta)
                        if meta["stream_role"]=="main":
                            x.update(start_ms=float(events["root_begin"].elapsed_time(a)),end_ms=float(events["root_begin"].elapsed_time(b)))
                        assert all(math.isfinite(x[k]) for k in ("start_ms","end_ms") if k in x)
                        calls.append(x);counts[cat]+=1
                    if item["execution"]=="graph":assert counts==Counter(graph_replay=1)
                    else:assert all(counts[k]==n for k,n in expected.items()),(name,item["step"],dict(counts))
                    assert len(calls)==events["used"] and calls[-1]["id"]==0
                    rows.append(dict(**item,calls=calls,counts=dict(counts)))
                report["profile_results"].append(dict(profile=name,repeat=rep,sample=s,steps=rows,
                    exact_archived_sequence=ids(s)==spec["expected_ids"][mode]))
                report["telemetry"].append(dict(phase="profile_end",profile=name,repeat=rep,gpu=telemetry()))
                save();print("PROFILE_DONE",mode,rep,name,len(rows),flush=True)
                STATE["pools"]={};del pools
        assert len(report["profile_results"])==len(selection["profiles"])*selection["repeats"]
        report["installed_source_unchanged"]=verify_sources()
        report["imports_verified"]=verify_imports()
        assert report["installed_source_unchanged"] and report["imports_verified"]
        report["status"]="completed";save()
        print("COMPONENT_PROFILE_COMPLETE",mode,len(report["profile_results"]),flush=True)
    finally:remove()
def main():
    assert len(sys.argv)==6 and sys.argv[4] in MODES
    assert sha(PARENT)==PARENT_SHA and sha(budget.__file__)==BUDGET_SHA and sha(sys.argv[5])==SELECTION_SHA
    s=transform(PARENT.read_text(encoding="utf8"),sys.argv[4])
    exec(compile(s,"<component-reprofile-v2>","exec"),dict(__name__="__main__",__file__=str(PARENT),
         PROFILE_PINNED=PINNED,PROFILE_WORKER_SHA=sha(SELF),SELECTION_SHA=SELECTION_SHA,BUDGET_WORKER_SHA=BUDGET_SHA,
         run_component_profile=run_component_profile,profile_observe_step=profile_observe_step,profile_replay=profile_replay))
if __name__=="__main__":main()
