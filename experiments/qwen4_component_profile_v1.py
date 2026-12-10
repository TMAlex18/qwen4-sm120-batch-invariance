"""Diagnostic CUDA-event envelopes on frozen V4 Eager and pristine Eager.

Reuse the hash-pinned warmed worker's engine construction and audit path.
Do not time the instrumented output as a performance benchmark. Event intervals
are inclusive current-stream envelopes, not isolated kernel durations.
"""
import hashlib,json,sys
from pathlib import Path
SELF=Path(__file__).resolve()
PARENT=SELF.with_name("qwen4_warmed_performance_v1.py")
PARENT_SHA="0794876fe12ee0e59d4487c6997f16cbfd5b1ccb132a2e907c1bb57e381174fd"
SELECTION_SHA="8cf40c4ce9288fb3d777d8cc4c9a740c9217b6e6a575c965f519180fac32b523"
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert len(sys.argv)==6 and sys.argv[4] in ("off_eager","bi_eager")
assert digest(PARENT)==PARENT_SHA and digest(sys.argv[5])==SELECTION_SHA
source=PARENT.read_text(encoding="utf-8")
a="def verify_sources():"
assert source.count(a)==1
source=source.replace(a,'''pinned.update({
    "vllm/models/qwen4_exp/nvidia/model.py":"e8519db0ead8818c05136b90f19a5e16ffae884a4752250c3cc2880629ed1541",
    "vllm/models/qwen4_exp/nvidia/hyperconnection.py":"32927826670ec210d6fd2c8ed055067cf47b705436ec13109ed238313a217ac9",
    "vllm/model_executor/layers/layernorm.py":"4665111402aa69bb0cf1152ab6b4c2225d985c62a3f72316c0fc4d67e2ad7154",
})
def verify_sources():''')
a="def save():"
assert source.count(a)==1
source=source.replace(a,'''report.update(scope="diagnostic inclusive CUDA current-stream event envelopes; not benchmark latency",
    profile_schema=1,profile_worker_sha256=PROFILE_SELF_SHA,profile_plan_sha256=SELECTION_SHA,
    profile_results=[],status="initializing")
def save():''')
a="            if step:steps.append(step)"
assert source.count(a)==1
source=source.replace(a,'''            if step:
                steps.append(step)
                profile_observe_step(len(steps)-1,step)''')
start=source.index('    for repeat in range(plan["warmups"]):')
end=source.index('except Exception as exc:\n    report["status"]="error"',start)
source=source[:start]+'''    run_component_profile(run,report,save,mode,plan,verify_sources,verify_imports,telemetry)
'''+source[end:]
def run_component_profile(run,report,save,mode,plan,verify_sources,verify_imports,telemetry):
    import functools,math
    from collections import Counter
    import torch
    from vllm.models.qwen4_exp.nvidia import model as model_mod
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hc
    from vllm.models.qwen4_exp.nvidia import qsa, qsa_indexer, ple_layer
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    from vllm.model_executor.layers import layernorm as ln
    selection=json.loads(Path(sys.argv[5]).read_bytes())
    assert selection["schema"]==1 and selection["modes"]==["off_eager","bi_eager"] and selection["warmups"]==2
    assert selection["benchmark_plan_sha256"]=="5160586ffc92d247bcf27e5cff78b8bb33b690fbcda36038fc175eb5fc869e56"
    plans={p["name"]:p for p in plan["profiles"]}
    state=PROFILE_STATE
    patched=[]
    expected={"model":1,"moe":40,"gdn":30,"qsa":10,"indexer":10,"ple":1}
    if mode=="bi_eager":expected["norm"]=30
    def mark(category,fn,args,kwargs):
        if state["current"] is None or (category!="model" and not state["inside"]):
            return fn(*args,**kwargs)
        row=state["current"]
        assert row["used"]<len(row["pool"]),"event pool exhausted"
        begin,end=row["pool"][row["used"]];row["used"]+=1
        stream=torch.cuda.current_stream()
        metadata={}
        if category=="topk":
            logits=args[0] if args else kwargs["logits"]
            metadata={"rows":int(logits.shape[0]),"width":int(logits.shape[1]),
                "prefill":bool(kwargs.get("prefill",args[7] if len(args)>7 else False)),
                "canonical":bool(kwargs.get("bi_canonical",False))}
        begin.record(stream)
        try:
            result=fn(*args,**kwargs)
        finally:
            assert torch.cuda.current_stream().cuda_stream==stream.cuda_stream
            end.record(stream)
            row["records"].append((category,begin,end,metadata))
        return result
    def wrap(obj,name,category):
        fn=getattr(obj,name)
        own=name in vars(obj)
        @functools.wraps(fn)
        def observed(*args,**kwargs):
            if category=="model" and state["current"] is not None:
                assert not state["inside"],"nested model forward"
                state["inside"]=True
                try:return mark(category,fn,args,kwargs)
                finally:state["inside"]=False
            return mark(category,fn,args,kwargs)
        setattr(obj,name,observed)
        patched.append((obj,name,fn,own))
    def install():
        wrap(model_mod.Qwen4ExpModel,"forward","model")
        wrap(model_mod.Qwen4ExpSparseMoeBlock,"forward","moe")
        wrap(gdn.QwenGatedDeltaNetAttention,"forward","gdn")
        wrap(gdn.QwenGatedDeltaNetAttention,"_forward_core","gdn_core")
        wrap(gdn.QwenGatedDeltaNetAttention,"_output_projection","gdn_out_projection")
        wrap(qsa.Qwen4ExpQSAAttention,"forward","qsa")
        wrap(qsa.Qwen4ExpQSAImpl,"forward","qsa_attention_impl")
        wrap(qsa_indexer.QSAIndexer,"forward","indexer")
        wrap(ops,"_topk","topk")
        wrap(ops,"qsa_select_paged_prefill","indexer_select_prefill")
        wrap(ops,"qsa_select_paged_decode","indexer_select_decode")
        wrap(ple_layer.Qwen4ExpPLELayer,"forward","ple")
        for method in ("mix","combine_and_mix","combine"):
            wrap(hc.GatedResidual,method,"hc_"+method)
        if mode=="bi_eager":
            from vllm.v1 import qwen4_bi_gdn_norm
            wrap(qwen4_bi_gdn_norm,"fixed_gdn_rmsnorm","norm")
        else:wrap(ln.RMSNormGated,"forward","norm")
    def remove():
        for obj,name,fn,own in reversed(patched):
            if own:setattr(obj,name,fn)
            else:delattr(obj,name)
        patched.clear()
    def ids(s):return [r["ids"] for r in s["requests"]]
    try:
        report["status"]="profile_warming";save()
        # Warm all selected profiles twice before any measurement wrappers.
        for rep in range(2):
            for spec in selection["profiles"]:
                name=spec["name"]
                s=run(plans[name],audit=rep==0)
                if rep==0:assert s["steps"]==spec["expected_steps"][mode],name
                if mode=="bi_eager":assert ids(s)==spec["expected_ids"][mode],name
                s["repeat"]=rep;report["warmups"].append(s);save()
                print("PROFILE_WARM",mode,rep,name,flush=True)
        install()
        report["status"]="profiling";save()
        for spec in selection["profiles"]:
            name=spec["name"];chosen=spec["selected"][mode]
            assert chosen
            # Initialize all timing events outside the diagnostic forward.
            # No synchronizations inside a measured range.
            pools={}
            stream=torch.cuda.current_stream()
            for item in chosen:
                pool=[]
                for _ in range(512):
                    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                    a.record(stream);b.record(stream);pool.append((a,b))
                pools[item["step"]]=dict(spec=item,pool=pool,used=0,records=[])
            torch.cuda.synchronize()
            state.update(pools=pools,current=None,inside=False,enabled=True)
            report["telemetry"].append(dict(phase="profile_start",profile=name,gpu=telemetry()))
            try:s=run(plans[name],audit=True)
            finally:state.update(enabled=False,current=None,inside=False)
            assert s["steps"]==spec["expected_steps"][mode],name
            if mode=="bi_eager":assert ids(s)==spec["expected_ids"][mode],name
            rows=[]
            for item in chosen:
                events=pools[item["step"]]
                calls=[];counts=Counter()
                for cat,a,b,meta in events["records"]:
                    ms=float(a.elapsed_time(b));assert math.isfinite(ms) and ms>=0
                    calls.append(dict(category=cat,ms=ms,**meta));counts[cat]+=1
                assert all(counts[k]==n for k,n in expected.items()),(name,item["step"],dict(counts))
                rows.append(dict(**item,calls=calls,counts=dict(counts)))
            report["profile_results"].append(dict(profile=name,sample=s,steps=rows,
                exact_archived_sequence=ids(s)==spec["expected_ids"][mode]))
            report["telemetry"].append(dict(phase="profile_end",profile=name,gpu=telemetry()))
            save();print("PROFILE_DONE",mode,name,len(rows),flush=True)
            state["pools"]={};del pools
        assert len(report["profile_results"])==6
        report["installed_source_unchanged"]=verify_sources()
        report["imports_verified"]=verify_imports()
        report["status"]="completed";save()
        print("COMPONENT_PROFILE_COMPLETE",mode,len(report["profile_results"]),flush=True)
    finally:remove()
PROFILE_STATE=dict(enabled=False,current=None,inside=False,pools={})
def profile_observe_step(index,step):
    s=PROFILE_STATE
    if not s["enabled"]:return
    assert not s["inside"]
    s["current"]=s["pools"].get(index)
    if s["current"] is not None:
        assert s["current"]["spec"]["rows"]==step
        assert not s["current"]["used"]
ns=dict(__name__="__main__",__file__=str(PARENT),PROFILE_SELF_SHA=digest(SELF),
        SELECTION_SHA=SELECTION_SHA,run_component_profile=run_component_profile,
        profile_observe_step=profile_observe_step)
exec(compile(source,str(PARENT),"exec"),ns)
