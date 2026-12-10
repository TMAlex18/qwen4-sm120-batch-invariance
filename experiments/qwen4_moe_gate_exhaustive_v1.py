"""Exhaustive sampled geometry and changing-input Graph gate for the two MoE gates."""
import hashlib,json,math,random,sys
from pathlib import Path
ROWS=tuple(range(1,259))
LAYERS=(0,19,39)
KINDS=("shared_expert_gate","router_gate")
SHAPES={"shared_expert_gate":(1,2048),"router_gate":(256,2048)}
WIDTHS=(1,2,3,4)
REPLAYS=5
BLOCKS=5
INNER=50
SEED=202612103
PRIOR_REPORT_SHA="c4a4947124ecb14ffedbb5382db1f27a8367c749687e9b53ce3d7cc11c84a411"
PRIOR_VALIDATION_SHA="6bd9a4eaa665a166153dc4095e0236fc01da4bd9d2995dff2451236aee8945a4"
PRIOR_MOE_SHA="2eeda6dee4acfa66b82844156e8fac308b65f2ce1072dea9dfd6461f2efc374a"
LOCK_SHA="dd307636fa20785c08254f972af829ba0c6849cc64851e7cec7095b3b96f3dde"
REVISION="849378c8db0d4537b7c6731738147378729d8920"
SOURCES={
 "vllm/model_executor/determinism/batch_invariant.py":"94d52b1461bfb8982cc9fa7f1b7fb33b5b97cba4d033c52d534a138af79fa85c",
 "vllm/model_executor/determinism/batch_invariant_configs.py":"c76c3f24aaab067a72b869c73e5c767c08418e162508290a41ee79217abc4bb3",
 "vllm/model_executor/layers/linear.py":"086d7846cbe362d96f90276641462bde294f5c4af19c3f20fc3a79a8503cace0",
 "vllm/model_executor/layers/fused_moe/router/gate_linear.py":"12e8230cbd2be664037b2c1a49f414b9aeed11a63086862a6d28cf9ad6adc98c",
}
REFERENCE=dict(BLOCK_SIZE_M=128,BLOCK_SIZE_N=128,BLOCK_SIZE_K=64,GROUP_SIZE_M=8,num_warps=8,num_stages=3)
CANDIDATE=dict(BLOCK_SIZE_M=16,BLOCK_SIZE_N=32,BLOCK_SIZE_K=64,GROUP_SIZE_M=8,num_warps=4,num_stages=3)
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def indices(m,layout):
    assert m in ROWS and layout in ("prefix","changed_companions")
    a=list(range(min(m,2)))
    return list(range(m)) if layout=="prefix" else list(range(258,258+m-len(a)))+list(reversed(a))
def weight_key(layer,kind):
    assert layer in LAYERS and kind in KINDS
    return f"model.language_model.layers.{layer}.mlp."+("gate.weight" if kind=="router_gate" else "shared_expert_gate.weight")
def main():
    import torch
    from safetensors import safe_open
    from vllm.model_executor.determinism import batch_invariant as bi
    from vllm import envs
    out=Path(sys.argv[1]);assert len(sys.argv)==2 and not out.exists()
    assert torch.cuda.get_device_capability()==(12,0) and envs.VLLM_BATCH_INVARIANT
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(SEED)
    assert torch.cuda.mem_get_info()[0]>=90000*2**20
    torch.cuda.set_per_process_memory_fraction(.06)
    base=Path(sys.executable).parent.parent/"lib/python3.13/site-packages"
    assert all(sha(base/r)==h for r,h in SOURCES.items())
    assert Path(bi.__file__).resolve()==(base/"vllm/model_executor/determinism/batch_invariant.py").resolve()
    prior=Path("/content/qwen4-tools/baseline/qwen4-moe-projection-probe-v1/report.json")
    assert sha(prior)==PRIOR_REPORT_SHA
    previous=json.loads(prior.read_bytes());assert previous["status"]=="completed" and len(previous["fixtures"])==27
    assert previous["prior_moe_report_sha256"]==PRIOR_MOE_SHA
    root=Path("/content/Qwen4-35B-A3B");lock_path=Path("/content/g4-restore-stage/g4-sm120-runtime/model-lock.json")
    assert sha(lock_path)==LOCK_SHA
    lock=json.loads(lock_path.read_bytes());assert lock["revision"]==REVISION
    files={x["path"]:x for x in lock["files"]}
    for n in ("config.json","model.safetensors.index.json"):
        assert sha(root/n)==files[n]["sha256"]
    cfg=json.loads((root/"config.json").read_bytes())["text_config"]
    assert (cfg["hidden_size"],cfg["num_experts"],cfg["num_experts_per_tok"],cfg["shared_expert_intermediate_size"])==(2048,256,8,512)
    index=json.loads((root/"model.safetensors.index.json").read_bytes())["weight_map"]
    device=torch.device("cuda",torch.cuda.current_device());dtype=torch.bfloat16;sms=bi.num_compute_units(device.index)
    def digest(t):return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    def diff(a,b):
        assert a.shape==b.shape and a.dtype==b.dtype==dtype
        return int((a.contiguous().view(torch.int16)!=b.contiguous().view(torch.int16)).sum().item())
    def project(x,w,c):
        m,k=x.shape;n=w.shape[0]
        assert m in ROWS and (n,k) in SHAPES.values() and x.dtype==w.dtype==dtype and x.is_contiguous() and w.is_contiguous()
        b=w.t();y=torch.empty((m,n),device=device,dtype=dtype)
        grid=(min(sms,bi.triton.cdiv(m,c["BLOCK_SIZE_M"])*bi.triton.cdiv(n,c["BLOCK_SIZE_N"])),)
        bi.matmul_kernel_persistent[grid](x,b,y,None,m,n,k,x.stride(0),x.stride(1),b.stride(0),b.stride(1),y.stride(0),y.stride(1),1,
            NUM_SMS=sms,A_LARGE=False,B_LARGE=False,C_LARGE=False,HAS_BIAS=False,**c)
        return y
    def compare(x,ref,y):
        return dict(input_sha256=digest(x),reference_sha256=digest(ref),candidate_sha256=digest(y),
            different_elements=diff(ref,y),finite=bool(torch.isfinite(ref).all() and torch.isfinite(y).all()))
    d=dict(schema=1,status="running",worker_sha256=sha(__file__),prior_report_sha256=PRIOR_REPORT_SHA,
        prior_moe_report_sha256=PRIOR_MOE_SHA,checkpoint_revision=REVISION,model_lock_sha256=LOCK_SHA,
        device=torch.cuda.get_device_name(),capability=[12,0],sm_count=sms,sources=SOURCES,
        reference_config=REFERENCE,candidate_config=CANDIDATE,seed=SEED,fixtures=[])
    def save():
        p=out.with_suffix(".tmp");p.write_text(json.dumps(d,indent=2,allow_nan=False),encoding="utf8");p.replace(out)
    save()
    try:
        with torch.inference_mode():
            for layer in LAYERS:
                for kind in KINDS:
                    n,k=SHAPES[kind];key=weight_key(layer,kind);p=root/index[key]
                    assert p.stat().st_size==files[index[key]]["bytes"]
                    with safe_open(str(p),framework="pt",device="cpu") as f:w=f.get_tensor(key)
                    assert w.shape==(n,k) and w.dtype==dtype
                    w=w.to(device).contiguous()
                    old=previous["loaded_layers"][str(layer)]["weights"][kind]
                    assert digest(w)==old["sha256"]
                    bank=(torch.randn((516,k),device=device,dtype=torch.float32)*torch.exp(torch.linspace(-4,2,516,device=device))[:,None]).to(dtype).contiguous()
                    anchors=torch.cat([bi.linear_batch_invariant(bank[i:i+1],w) for i in range(2)])
                    f=dict(layer=layer,kind=kind,key=key,n=n,k=k,weight_sha256=digest(w),input_bank_sha256=digest(bank),eager=[],graphs=[])
                    d["fixtures"].append(f)
                    for m in ROWS:
                        assert bi._get_matmul_config(m,n,k,dtype,REFERENCE)==REFERENCE
                        for layout in ("prefix","changed_companions"):
                            ids=indices(m,layout);x=bank[ids].contiguous()
                            ref=bi.linear_batch_invariant(x,w);y=project(x,w,CANDIDATE)
                            loc=[ids.index(i) for i in range(min(m,2))]
                            f["eager"].append(dict(m=m,layout=layout,**compare(x,ref,y),
                                reference_anchor_diff=diff(ref[loc],anchors[:len(loc)]),
                                candidate_anchor_diff=diff(y[loc],anchors[:len(loc)])))
                        if m%64==0 or m==258:save();print("GATE_EAGER",layer,kind,m,258,flush=True)
                    for m in WIDTHS:
                        static=bank[:m].clone().contiguous()
                        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(side):
                            for _ in range(3):
                                r=bi.linear_batch_invariant(static,w);y=project(static,w,CANDIDATE)
                        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize();del r,y
                        graphs={};outputs={}
                        for name,call in (("reference",lambda:bi.linear_batch_invariant(static,w)),("candidate",lambda:project(static,w,CANDIDATE))):
                            g=torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g):y=call()
                            graphs[name]=g;outputs[name]=y
                        ptrs={name:y.data_ptr() for name,y in outputs.items()}
                        replays=[]
                        for i in range(REPLAYS):
                            static.copy_(bank[16+i*8:16+i*8+m]);ref=bi.linear_batch_invariant(static,w)
                            torch.cuda.synchronize()
                            for g in graphs.values():g.replay()
                            torch.cuda.synchronize()
                            assert all(outputs[name].data_ptr()==ptr for name,ptr in ptrs.items())
                            replays.append(dict(replay=i,**compare(static,ref,outputs["candidate"]),
                                reference_graph_sha256=digest(outputs["reference"]),reference_graph_diff=diff(ref,outputs["reference"])))
                        ok=all(z["finite"] and z["different_elements"]==z["reference_graph_diff"]==0 for z in replays)
                        times={}
                        if ok:
                            rng=random.Random(SEED+layer*100+m+(1 if kind=="router_gate" else 0))
                            times={name:[] for name in graphs}
                            for _ in range(BLOCKS):
                                order=list(graphs);rng.shuffle(order)
                                for name in order:
                                    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                                    a.record()
                                    for _ in range(INNER):graphs[name].replay()
                                    b.record();b.synchronize()
                                    v=float(a.elapsed_time(b))*1000/INNER
                                    assert math.isfinite(v) and v>0;times[name].append(v)
                            assert all(diff(ref,y)==0 for y in outputs.values())
                        f["graphs"].append(dict(width=m,captured=True,stable_outputs=True,replays=replays,timing_us=times))
                        del graphs,outputs,g,y,static,side,ref
                        print("GATE_GRAPH",layer,kind,m,REPLAYS,flush=True)
                    save();del w,bank,anchors
            d["installed_source_unchanged"]=all(sha(base/r)==h for r,h in SOURCES.items())
            assert d["installed_source_unchanged"];d["status"]="completed"
    except Exception as e:
        d["status"]="error";d["error_type"]=type(e).__name__;raise
    finally:save()
    print("GATE_DONE",len(d["fixtures"]),flush=True)
if __name__=="__main__":main()
