"""Actual checkpoint MoE fixture capture and same-input tile/stream isolation.

No production patch; candidate configurations apply only to direct isolated
TritonExperts calls after the frozen full-model fixture generation.
"""
import hashlib,inspect,json,math,random,statistics,sys
from pathlib import Path
from collections import Counter
import qwen4_component_reprofile_v2 as parent

SELF=Path(__file__).resolve()
PARENT_SHA="f0294a4e82cb8741d825562acaee342f7fa27e89ce119b685cb5c2855028b5f7"
SELECTION_SHA=parent.SELECTION_SHA
PICKS={"generate_128_b1":(0,1),"generate_128_b4":(0,1,2,64),
       "mixed_128_8193":(1,64),"prefill_16320_b1":(63,)}
LAYERS=(0,19,39)
REFERENCE={"BLOCK_SIZE_M":64,"BLOCK_SIZE_N":64,"BLOCK_SIZE_K":32,"GROUP_SIZE_M":8,"SPLIT_K":1}
TILES={"reference":(64,64),"m32n64":(32,64),"m16n64":(16,64),
       "m32n128":(32,128),"m16n128":(16,128)}
BLOCKS=4
INNER=10
SOURCES={
 "vllm/model_executor/models/qwen3_next.py":"102c7dbd87cb1216b5668db141a9197d46f1c14a2ee57c6570d755bb09d6bc36",
 "vllm/model_executor/layers/fused_moe/fused_moe.py":"42823bace6b83907529adbe6380ac332862e188a4281565f93b8e6057cdd6d5b",
 "vllm/model_executor/layers/fused_moe/experts/triton_moe.py":"74f06c8ab8165483a644241f190da581010f746f928ca3f0b8c15ceeffe7575c",
 "vllm/model_executor/layers/fused_moe/runner/moe_runner.py":"3dd19a101628de463300d1193f481cfc3f971395608e617095ae460ec0960fa1",
 "vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py":"feac9fc1ebe87f8dd2f552a9bc1d3a9839dcfc2c93d9b182f2af9ae031c97755",
 "vllm/model_executor/layers/fused_moe/modular_kernel.py":"2f34a757ef9d3e296e97833a21f70282640d4b1243024b15b73503d35ce2a221",
 "vllm/model_executor/layers/fused_moe/router/base_router.py":"ecc25fd904498d16e8658cd22f642f2d7600d0d5a7be8d07273664e69aef9043",
 "vllm/model_executor/layers/fused_moe/router/fused_moe_router.py":"440d2c292d592a93594857eac7efbb95a8dd85035fdcb6dbd8fd9a6563e8ea89",
 "vllm/model_executor/layers/fused_moe/router/fused_topk_router.py":"152a2b28d21ec87e2594a3c2121b4ff2a3bc809b817121fc0018939bfc61bd75",
 "vllm/model_executor/layers/fused_moe/router/gate_linear.py":"12e8230cbd2be664037b2c1a49f414b9aeed11a63086862a6d28cf9ad6adc98c",
 "vllm/model_executor/determinism/batch_invariant_configs.py":"c76c3f24aaab067a72b869c73e5c767c08418e162508290a41ee79217abc4bb3",
 "vllm/model_executor/layers/linear.py":"086d7846cbe362d96f90276641462bde294f5c4af19c3f20fc3a79a8503cace0",
}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tile(name):
    m,n=TILES[name]
    return dict(REFERENCE,BLOCK_SIZE_M=m,BLOCK_SIZE_N=n)
def partitions(m):
    # Explicitly exercise both sides of the actual naive/aligned assignment
    # cutoff (8 tokens), as well as permutation and changed companions.
    out={"full":list(range(m))}
    for label,ids in (("first",[0]),("last",[m-1]),("reverse",list(reversed(range(m)))),
                      ("first7",list(range(min(m,7)))),("last8",list(range(max(0,m-8),m))),
                      ("first9",list(range(min(m,9))))):
        if ids not in out.values():out[label]=ids
    return out
def padding(ids,bm):
    m=len(ids);hist=Counter(e for r in ids for e in r)
    assert m>0 and all(len(r)==8 and len(set(r))==8 and all(0<=e<256 for e in r) for r in ids)
    naive=m*8*4<=256
    return dict(naive=naive,active_experts=len(hist),route_rows=m*8,
                padded_rows=m*8*bm if naive else sum((n+bm-1)//bm*bm for n in hist.values()),
                histogram=[hist[i] for i in range(256)])
def transform(source):
    s=parent.transform(source,"bi_eager")
    a='    run_component_profile(run,report,save,mode,plan,verify_sources,verify_imports,telemetry)'
    b='    run_moe_probe(run,report,save,mode,plan,verify_sources,verify_imports,telemetry)'
    assert s.count(a)==1;s=s.replace(a,b)
    a='report.update(scope="current component profile; inclusive CUDA stream event envelopes, not performance",\n    profile_schema=2,profile_worker_sha256=PROFILE_WORKER_SHA,profile_plan_sha256=SELECTION_SHA,profile_results=[])'
    b='report.update(scope="actual strict Eager MoE fixtures; same-input isolated routed tiles and shared/routing/stream diagnostic",\n    moe_probe_schema=1,moe_probe_worker_sha256=PROFILE_WORKER_SHA,fixture_plan_sha256=SELECTION_SHA,fixture_samples=[],fixtures=[],loaded_layers={})'
    assert s.count(a)==1;s=s.replace(a,b)
    return s

STATE={"enabled":False,"profile":None,"step":None,"rows":None,"layer":0,"active":None,"captured":[],"seen":{}}
def observe_step(i,rows):
    if not STATE["enabled"]:return
    assert STATE["active"] is None
    STATE.update(step=i,rows=rows,layer=0)
def no_replay(*a,**k):raise AssertionError("unexpected Graph replay")
def run_moe_probe(run,report,save,mode,plan,verify_sources,verify_imports,telemetry):
    import torch
    from vllm.models.qwen4_exp.nvidia import model as model_mod
    from vllm.model_executor.layers.fused_moe.experts import triton_moe as tm
    from vllm.model_executor.layers.fused_moe.router.fused_moe_router import FusedMoERouter
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm import envs
    import re
    assert mode=="bi_eager" and envs.VLLM_BATCH_INVARIANT
    selection=json.loads(Path(sys.argv[5]).read_bytes())
    specs={p["name"]:p for p in selection["profiles"]};profiles={p["name"]:p for p in plan["profiles"]}
    expected={(p,i,l) for p,steps in PICKS.items() for i in steps for l in LAYERS}
    original_forward=model_mod.Qwen4ExpSparseMoeBlock.forward
    original_apply=tm.TritonExperts.apply
    original_route=FusedMoERouter.select_experts
    original_gate=GateLinear.forward
    original_config=tm.try_get_optimal_moe_config
    def clone(t):return t.detach().clone()
    def exact(a,b):
        return a.shape==b.shape and a.dtype==b.dtype and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
    def digest(t):
        return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    def evidence(a,b):
        ea=exact(a,b);ha,hb=digest(a),digest(b);assert ea==(ha==hb)
        return dict(exact=ea,actual_sha256=ha,reference_sha256=hb)
    def tensor_record(t):
        return dict(shape=list(t.shape),dtype=str(t.dtype),sha256=digest(t))
    def forward(self,hidden_states,*args,**kwargs):
        if not STATE["enabled"] or STATE["step"] not in PICKS[STATE["profile"]]:
            return original_forward(self,hidden_states,*args,**kwargs)
        layer=STATE["layer"];STATE["layer"]+=1
        k=(STATE["profile"],STATE["step"]);STATE["seen"][k]=STATE["layer"]
        if layer not in LAYERS:return original_forward(self,hidden_states,*args,**kwargs)
        assert self.defer_shared_add and self.tp_size==self.ep_size==1 and not self.is_sequence_parallel
        assert self.shared_expert is not None and not self.enable_eplb and self.n_routed_experts==256
        prefix=str(self.gate.prefix);match=re.search(r"(?:^|\.)layers\.(\d+)\.",prefix)
        assert match and int(match.group(1))==layer,prefix
        item=dict(profile=k[0],step=k[1],rows=STATE["rows"],layer=layer,prefix=prefix,module=self,x=clone(hidden_states))
        assert item["x"].shape==(sum(r[-1] for r in item["rows"]),2048)
        assert STATE["active"] is None;STATE["active"]=item
        try:
            result=original_forward(self,hidden_states,*args,**kwargs)
            assert "expert" in item and "router" in item and "logits" in item
            item["routed_outer"]=clone(result.routed);item["shared"]=clone(result.shared);item["shared_gate"]=clone(result.shared_gate)
            STATE["captured"].append(item)
            return result
        finally:STATE["active"]=None
    def gate(self,x,*args,**kwargs):
        result=original_gate(self,x,*args,**kwargs);f=STATE["active"]
        if f is not None and self is f["module"].gate:
            assert "logits" not in f
            f["logits"]=clone(result[0] if isinstance(result,tuple) else result)
        return result
    def route(self,*args,**kwargs):
        f=STATE["active"];result=original_route(self,*args,**kwargs)
        if f is not None:
            assert "router" not in f
            b=inspect.signature(original_route).bind(self,*args,**kwargs);b.apply_defaults()
            assert b.arguments["input_ids"] is None
            f["router"]=self;f["router_input"]=clone(b.arguments["hidden_states"])
            f["router_logits"]=clone(b.arguments["router_logits"])
            f["indices_dtype"]=b.arguments["topk_indices_dtype"]
            f["route_w"]=clone(result[0]);f["route_ids"]=clone(result[1])
        return result
    def config(*args,**kwargs):
        result=original_config(*args,**kwargs);f=STATE["active"]
        if f is not None:
            assert "config" not in f;f["config"]=dict(result)
        return result
    def apply(self,*args,**kwargs):
        f=STATE["active"]
        if f is None:return original_apply(self,*args,**kwargs)
        assert "expert" not in f and type(self) is tm.TritonExperts
        b=inspect.signature(original_apply).bind(self,*args,**kwargs);b.apply_defaults();z=b.arguments
        assert self.quant_dtype is None and self.weight_quant_dtype is None and self.block_shape is None
        assert self._lora_context is None and not self.defer_finalize and self.post_gemm2_hook is None
        assert z["expert_map"] is None and z["a1q_scale"] is None and z["a2_scale"] is None
        assert z["global_num_experts"]==256 and not z["apply_router_weight_on_input"]
        assert z["expert_tokens_meta"] is None
        w1,w2=z["w1"],z["w2"];x=z["hidden_states"]
        assert w1.shape==(256,1024,2048) and w2.shape==(256,2048,512)
        assert w1.dtype==w2.dtype==x.dtype==torch.bfloat16 and w1.is_cuda and w2.is_cuda and x.is_contiguous()
        f.update(expert=self,w1=w1,w2=w2,expert_x=clone(x),expert_w=clone(z["topk_weights"]),
                 expert_ids=clone(z["topk_ids"]),activation=z["activation"])
        ret=original_apply(self,*args,**kwargs)
        assert ret is None
        f["expert_y"]=clone(z["output"])
        return ret
    patches=[(model_mod.Qwen4ExpSparseMoeBlock,"forward",original_forward,forward),
             (GateLinear,"forward",original_gate,gate),(FusedMoERouter,"select_experts",original_route,route),
             (tm.TritonExperts,"apply",original_apply,apply),(tm,"try_get_optimal_moe_config",original_config,config)]
    report["status"]="capturing_fixtures";report["planned_fixtures"]=len(expected);save()
    for obj,n,old,new in patches:assert getattr(obj,n) is old;setattr(obj,n,new)
    try:
        for name,steps in PICKS.items():
            spec=specs[name]
            assert all(any(r["step"]==i for r in spec["selected"][mode]) for i in steps)
            STATE.update(enabled=True,profile=name,step=None,active=None,layer=0)
            try:s=run(profiles[name],audit=True)
            finally:STATE.update(enabled=False,active=None)
            assert s["steps"]==spec["expected_steps"][mode] and s["replays"]==[]
            assert [r["ids"] for r in s["requests"]]==spec["expected_ids"][mode]
            assert all(STATE["seen"][(name,i)]==40 for i in steps)
            report["fixture_samples"].append(dict(profile=name,sample=s,selected_steps=list(steps)))
            save();print("MOE_CAPTURE",name,len(STATE["captured"]),flush=True)
    finally:
        for obj,n,old,new in reversed(patches):setattr(obj,n,old)
    assert {(f["profile"],f["step"],f["layer"]) for f in STATE["captured"]}==expected and len(STATE["captured"])==len(expected)
    report["status"]="isolating";report["telemetry"].append(dict(phase="isolation_start",gpu=telemetry()));save()
    torch.cuda.synchronize()
    # Frozen source and exact loaded weight identities, chunked to limit host RAM.
    def weight_record(t):
        h=hashlib.sha256()
        for x in t.split(8,dim=0):h.update(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        return dict(shape=list(t.shape),dtype=str(t.dtype),stride=list(t.stride()),sha256=h.hexdigest())
    def time_arms(arms,seed):
        rng=random.Random(seed);times={k:[] for k in arms}
        for fn in arms.values():
            for _ in range(3):fn()
        torch.cuda.synchronize()
        for _ in range(BLOCKS):
            order=list(arms);rng.shuffle(order)
            for name in order:
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(INNER):arms[name]()
                b.record();b.synchronize()
                v=float(a.elapsed_time(b))*1000/INNER
                assert math.isfinite(v) and v>0;times[name].append(v)
        return times
    def elapsed_parts(fn,install):
        events=[];restore=[]
        def hook(obj,name,category):
            old=getattr(obj,name);own=name in vars(obj)
            def wrapped(*a,**kw):
                a0,b0=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                stream=torch.cuda.current_stream();a0.record(stream)
                try:return old(*a,**kw)
                finally:
                    assert torch.cuda.current_stream().cuda_stream==stream.cuda_stream
                    b0.record(stream);events.append((category,a0,b0))
            setattr(obj,name,wrapped);restore.append((obj,name,old,own))
        try:
            install(hook)
            fn();torch.cuda.synchronize()
            return [dict(category=k,us=float(a.elapsed_time(b))*1000) for k,a,b in events]
        finally:
            for obj,n,old,own in reversed(restore):
                if own:setattr(obj,n,old)
                else:delattr(obj,n)
    with torch.inference_mode():
        for fi,f in enumerate(STATE["captured"]):
            m=f["x"].shape[0];layer=str(f["layer"]);x=f["x"];module=f["module"]
            assert f["config"]==REFERENCE,(f["prefix"],f["config"])
            assert exact(x,f["router_input"]) and exact(x,f["expert_x"])
            assert exact(f["logits"],f["router_logits"]) and exact(f["route_w"],f["expert_w"]) and exact(f["route_ids"],f["expert_ids"])
            assert exact(f["routed_outer"],f["expert_y"])
            assert f["route_w"].dtype==torch.float32 and f["route_ids"].shape==(m,8)
            route_ids=f["route_ids"].cpu().tolist()
            if layer not in report["loaded_layers"]:
                weights={n:weight_record(f[n]) for n in ("w1","w2")}
                for n in ("gate_up_proj","down_proj","expert_gate"):
                    weights["shared_"+n]=weight_record(getattr(module.shared_expert,n).weight)
                weights["router_gate"]=weight_record(module.gate.weight)
                report["loaded_layers"][layer]=dict(prefix=f["prefix"],weights=weights,expert_class=type(f["expert"]).__name__,router_class=type(f["router"]).__name__)
            rec=dict(profile=f["profile"],step=f["step"],layer=f["layer"],rows=f["rows"],m=m,config=f["config"],
                route_ids=route_ids,inputs={k:tensor_record(f[k]) for k in ("x","logits","route_w","route_ids","expert_y","shared","shared_gate")},
                partitions=partitions(m),tiles={},timing_us={},parts={})
            ex=f["expert"];activation=f["activation"];w1,w2=f["w1"],f["w2"]
            def make_route(ids):
                idx=torch.tensor(ids,device=x.device,dtype=torch.long)
                xx=x.index_select(0,idx).contiguous();tw=f["route_w"].index_select(0,idx).contiguous();ti=f["route_ids"].index_select(0,idx).contiguous()
                shape=ex.workspace_shapes(len(ids),1024,2048,8,256,256,None,activation)
                ws1,ws2,out=(torch.empty(a,dtype=x.dtype,device=x.device) for a in shape)
                return dict(output=out,hidden_states=xx,w1=w1,w2=w2,topk_weights=tw,topk_ids=ti,activation=activation,
                    global_num_experts=256,expert_map=None,a1q_scale=None,a2_scale=None,workspace13=ws1,workspace2=ws2,expert_tokens_meta=None,apply_router_weight_on_input=False),idx
            parts={n:make_route(ids) for n,ids in rec["partitions"].items()}
            def isolated(name,args,diagnostic=False):
                cfg=tile(name);old=tm.try_get_optimal_moe_config
                def override(w1_shape,w2_shape,top_k,dtype,M,block_shape=None):
                    assert tuple(w1_shape)==(256,1024,2048) and tuple(w2_shape)==(256,2048,512)
                    assert top_k==8 and dtype is None and block_shape is None and 1<=M<=258
                    assert old(w1_shape,w2_shape,top_k,dtype,M,block_shape)==REFERENCE
                    return dict(cfg)
                tm.try_get_optimal_moe_config=override
                try:
                    ret=original_apply(ex,**args);assert ret is None
                    return args["output"]
                finally:tm.try_get_optimal_moe_config=old
            def actual_padding(name,args):
                old=tm._prepare_expert_assignment;obs=[]
                def wrapped(*a,**kw):
                    z=old(*a,**kw);obs.append((z[0] is None,z[2]));return z
                tm._prepare_expert_assignment=wrapped
                try:y=isolated(name,args)
                finally:tm._prepare_expert_assignment=old
                assert len(obs)==1
                got=dict(naive=obs[0][0],padded_rows=int(obs[0][1].item()))
                want=padding(args["topk_ids"].cpu().tolist(),tile(name)["BLOCK_SIZE_M"])
                assert got=={k:want[k] for k in got}
                return y,got
            full=parts["full"][0]
            for name in TILES:
                verdicts={}
                for part,(args,idx) in parts.items():
                    yy,pad=actual_padding(name,args)
                    ev=evidence(yy,f["expert_y"].index_select(0,idx))
                    verdicts[part]=dict(**ev,**pad)
                rec["tiles"][name]=dict(config=tile(name),checks=verdicts,eligible=all(v["exact"] for v in verdicts.values()))
            assert rec["tiles"]["reference"]["checks"]["full"]["exact"],"actual loaded baseline replay mismatch"
            # Fail closed on current-reference partition drift, but retain all
            # individual candidate verdicts. Only eligible variants are timed.
            eligible=[n for n,v in rec["tiles"].items() if v["eligible"]]
            rec["reference_partition_exact"]=rec["tiles"]["reference"]["eligible"]
            def routing():
                g=original_gate(module.gate,x)
                logits=g[0] if isinstance(g,tuple) else g
                tw,ti=original_route(f["router"],hidden_states=x,router_logits=logits,topk_indices_dtype=f["indices_dtype"],input_ids=None)
                return logits,tw,ti
            def shared():return module._ungated_shared_expert(x)
            gl,tw,ti=routing();sy,sg=shared()
            rec["same_input_checks"]={k:evidence(a,b) for k,a,b in (("router_logits",gl,f["logits"]),("router_weights",tw,f["route_w"]),
                ("router_ids",ti,f["route_ids"]),("shared",sy,f["shared"]),("shared_gate",sg,f["shared_gate"]))}
            assert all(v["exact"] for v in rec["same_input_checks"].values())
            if eligible:
                rec["timing_us"]["routed_tiles"]=time_arms({n:(lambda n=n:isolated(n,full)) for n in eligible},20261210+fi)
                for n in eligible:assert exact(isolated(n,full),f["expert_y"])
            def routed():return isolated("reference",full)
            # Explicit same-input serial/parallel schedule; this excludes the
            # model's modular runner overhead and is a diagnostic, not a serving patch.
            aux=torch.cuda.Stream();ready=torch.cuda.Event();done=torch.cuda.Event()
            def schedule(overlap):
                if overlap:
                    main=torch.cuda.current_stream();ready.record(main)
                    with torch.cuda.stream(aux):
                        ready.wait(aux);a,b=shared();done.record(aux)
                    _,rw,ri=routing()
                    args=dict(full,topk_weights=rw,topk_ids=ri)
                    y=isolated("reference",args);done.wait(main)
                else:
                    a,b=shared();_,rw,ri=routing()
                    y=isolated("reference",dict(full,topk_weights=rw,topk_ids=ri))
                return y,a,b
            for name,overlap in (("serial",False),("overlap",True)):
                y,a,b=schedule(overlap);torch.cuda.synchronize()
                rec["same_input_checks"][name+"_routed"]=evidence(y,f["expert_y"])
                rec["same_input_checks"][name+"_shared"]=evidence(a,f["shared"])
                rec["same_input_checks"][name+"_gate"]=evidence(b,f["shared_gate"])
            assert all(v["exact"] for v in rec["same_input_checks"].values())
            rec["timing_us"]["paths"]=time_arms({"routing":routing,"shared":shared,"routed":routed,
                "serial":lambda:schedule(False),"overlap":lambda:schedule(True)},20261299+fi)
            def route_hooks(h):
                h(tm,"_prepare_expert_assignment","assignment")
                h(tm,"invoke_fused_moe_triton_kernel","expert_gemm")
                h(ex,"activation","activation")
                h(ex,"moe_sum","reduce")
            # Activation and reduction are bound methods on a non-Module object.
            rec["parts"]["routed"]=elapsed_parts(routed,route_hooks)
            def shared_hooks(h):
                for n in ("gate_up_proj","down_proj","expert_gate"):
                    h(getattr(module.shared_expert,n),"forward",n)
            rec["parts"]["shared"]=elapsed_parts(shared,shared_hooks)
            assert Counter(z["category"] for z in rec["parts"]["routed"])==Counter(assignment=1,expert_gemm=2,activation=1,reduce=1)
            assert Counter(z["category"] for z in rec["parts"]["shared"])==Counter(gate_up_proj=1,down_proj=1,expert_gate=1)
            assert all(math.isfinite(z["us"]) and z["us"]>=0 for zs in rec["parts"].values() for z in zs)
            report["fixtures"].append(rec);save()
            print("MOE_FIXTURE",fi+1,len(expected),f["profile"],f["step"],f["layer"],m,eligible,flush=True)
    assert len(report["fixtures"])==len(expected) and set(report["loaded_layers"])==set(map(str,LAYERS))
    report["telemetry"].append(dict(phase="isolation_end",gpu=telemetry()))
    report["installed_source_unchanged"]=verify_sources();report["imports_verified"]=verify_imports()
    assert report["installed_source_unchanged"] and report["imports_verified"]
    report["status"]="completed";save();print("MOE_PROBE_COMPLETE",len(report["fixtures"]),flush=True)
def main():
    assert len(sys.argv)==6 and sys.argv[4]=="bi_eager"
    assert sha(parent.__file__)==PARENT_SHA and sha(parent.PARENT)==parent.PARENT_SHA and sha(parent.budget.__file__)==parent.BUDGET_SHA
    assert sha(sys.argv[5])==SELECTION_SHA
    s=transform(parent.PARENT.read_text(encoding="utf8"))
    exec(compile(s,"<actual-moe-isolation-v1>","exec"),dict(__name__="__main__",__file__=str(parent.PARENT),
        PROFILE_PINNED=dict(parent.PINNED,**SOURCES),PROFILE_WORKER_SHA=sha(SELF),SELECTION_SHA=SELECTION_SHA,
        BUDGET_WORKER_SHA=parent.BUDGET_SHA,run_moe_probe=run_moe_probe,profile_observe_step=observe_step,profile_replay=no_replay))
if __name__=="__main__":main()
