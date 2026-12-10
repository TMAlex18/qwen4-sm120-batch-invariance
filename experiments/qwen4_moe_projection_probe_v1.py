"""Real-input shared/router projection isolation; pinned prior capture recipe."""
import hashlib,sys
from pathlib import Path
import qwen4_moe_actual_probe_v1 as old
SELF=Path(__file__).resolve()
PARENT_SHA="eda7940f6ae3e904e93680aadae9cd04d1817909df9614fcb04e0498fb5ae9d4"
MOE_REPORT_SHA="2eeda6dee4acfa66b82844156e8fac308b65f2ce1072dea9dfd6461f2efc374a"
PROJ_SHAPES={"shared_gate_up_proj":(1024,2048),"shared_down_proj":(2048,512),"shared_expert_gate":(1,2048),"router_gate":(256,2048)}
PROJ_TILES={"reference":None,"m16n32":(16,32),"m16n64":(16,64),"m32n64":(32,64),"m32n128":(32,128),"m64n64":(64,64)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def projection_config(name,cfg):
    if name=="reference":return dict(cfg)
    m,n=PROJ_TILES[name]
    return dict(cfg,BLOCK_SIZE_M=m,BLOCK_SIZE_N=n,num_warps=4,num_stages=3)
def transform(s):
    def replace(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    replace('moe_probe_schema=1,moe_probe_worker_sha256=PROFILE_WORKER_SHA','projection_probe_schema=1,projection_probe_worker_sha256=PROFILE_WORKER_SHA')
    replace('scope="actual strict Eager MoE fixtures; same-input isolated routed tiles and shared/routing/stream diagnostic"','scope="actual strict Eager MoE projections; identical captured inputs; isolated fixed-K tile comparison"')
    replace(' "vllm/model_executor/determinism/batch_invariant_configs.py":', ' "vllm/model_executor/determinism/batch_invariant.py":"94d52b1461bfb8982cc9fa7f1b7fb33b5b97cba4d033c52d534a138af79fa85c",\n "vllm/model_executor/determinism/batch_invariant_configs.py":')
    replace('    original_config=tm.try_get_optimal_moe_config','''    original_config=tm.try_get_optimal_moe_config
    from vllm.model_executor.determinism import batch_invariant as bi
    original_linear=UnquantizedLinearMethod.apply
    original_matmul_config=bi._get_matmul_config
    def linear(self,layer,x,bias=None):
        f=STATE["active"]
        if f is None:return original_linear(self,layer,x,bias)
        module=f["module"];mlp=module.shared_expert
        targets={"router_gate":module.gate,"shared_gate_up_proj":mlp.gate_up_proj,
                 "shared_down_proj":mlp.down_proj,"shared_expert_gate":mlp.expert_gate}
        name=next((n for n,v in targets.items() if layer is v),None)
        if name is None:return original_linear(self,layer,x,bias)
        assert type(self) is UnquantizedLinearMethod and bias is None
        n,k=PROJ_SHAPES[name]
        assert x.ndim==2 and x.shape[1]==k and layer.weight.shape==(n,k) and x.dtype==layer.weight.dtype==torch.bfloat16
        assert x.is_contiguous() and layer.weight.is_contiguous()
        assert name not in f.setdefault("projections",{})
        seen=[]
        def observed(m,nn,kk,dtype,default):
            c=original_matmul_config(m,nn,kk,dtype,default)
            assert (m,nn,kk,dtype)==(x.shape[0],n,k,x.dtype)
            seen.append((dict(default),dict(c)));return c
        xx=clone(x)
        assert bi._get_matmul_config is original_matmul_config
        bi._get_matmul_config=observed
        try:y=original_linear(self,layer,x,bias)
        finally:bi._get_matmul_config=original_matmul_config
        assert len(seen)==1 and isinstance(y,torch.Tensor)
        default,cfg=seen[0]
        f["projections"][name]=dict(x=xx,y=clone(y),weight=layer.weight,config=cfg,default=default)
        return y''')
    replace('             (GateLinear,"forward",original_gate,gate)', '             (UnquantizedLinearMethod,"apply",original_linear,linear),\n             (GateLinear,"forward",original_gate,gate)')
    replace('            STATE["captured"].append(item)','            assert set(item["projections"])==set(PROJ_SHAPES)\n            STATE["captured"].append(item)')
    a=s.index('    with torch.inference_mode():')
    z=s.index('    assert len(report["fixtures"])==len(expected)',a)
    s=s[:a]+"    from vllm.model_executor.determinism import batch_invariant as bi\n    assert all(len(f[\"projections\"])==4 for f in STATE[\"captured\"])\n    prior=Path(\"/content/qwen4-tools/baseline/qwen4-moe-actual-probe-v1/report.json\")\n    assert sha(prior)==MOE_REPORT_SHA\n    previous=json.loads(prior.read_bytes())\n    previous_fixtures={(f[\"profile\"],f[\"step\"],f[\"layer\"]):f for f in previous[\"fixtures\"]}\n    report[\"prior_moe_report_sha256\"]=MOE_REPORT_SHA\n    with torch.inference_mode():\n        for fi,f in enumerate(STATE[\"captured\"]):\n            m=f[\"x\"].shape[0];layer=str(f[\"layer\"]);x=f[\"x\"];module=f[\"module\"]\n            assert f[\"config\"]==REFERENCE\n            key=f[\"profile\"],f[\"step\"],f[\"layer\"]\n            prev=previous_fixtures[key]\n            inputs={k:tensor_record(f[k]) for k in (\"x\",\"logits\",\"route_w\",\"route_ids\",\"expert_y\",\"shared\",\"shared_gate\")}\n            assert inputs==prev[\"inputs\"],(\"recapture input/output drift\",key)\n            assert f[\"route_ids\"].cpu().tolist()==prev[\"route_ids\"]\n            if layer not in report[\"loaded_layers\"]:\n                weights={n:weight_record(f[n]) for n in (\"w1\",\"w2\")}\n                for n in (\"gate_up_proj\",\"down_proj\",\"expert_gate\"):\n                    weights[\"shared_\"+n]=weight_record(getattr(module.shared_expert,n).weight)\n                weights[\"router_gate\"]=weight_record(module.gate.weight)\n                record=dict(prefix=f[\"prefix\"],weights=weights,expert_class=type(f[\"expert\"]).__name__,router_class=type(f[\"router\"]).__name__)\n                assert record==previous[\"loaded_layers\"][layer]\n                report[\"loaded_layers\"][layer]=record\n            rec=dict(profile=f[\"profile\"],step=f[\"step\"],layer=f[\"layer\"],rows=f[\"rows\"],m=m,inputs=inputs,\n                     partitions=partitions(m),projections={})\n            for pi,(name,p) in enumerate(sorted(f[\"projections\"].items())):\n                xx,yy,weight=p[\"x\"],p[\"y\"],p[\"weight\"];cfg=p[\"config\"];default=p[\"default\"]\n                n,k=PROJ_SHAPES[name]\n                assert xx.shape==(m,k) and yy.shape==(m,n) and weight.shape==(n,k)\n                assert xx.dtype==yy.dtype==weight.dtype==torch.bfloat16\n                assert xx.is_contiguous() and weight.is_contiguous()\n                assert cfg==bi._get_matmul_config(m,n,k,xx.dtype,default)\n                assert cfg[\"BLOCK_SIZE_K\"] in (32,64,128)\n                assert cfg[\"GROUP_SIZE_M\"]==8\n                # All arms use the exact same pinned persistent kernel, no bias,\n                # same accumulation and allocation path; no global config change.\n                def project(v,c):\n                    assert v.is_contiguous() and v.ndim==2 and v.shape[1]==k\n                    mm=v.shape[0];b=weight.t();out=torch.empty((mm,n),device=v.device,dtype=v.dtype)\n                    sms=bi.num_compute_units(v.device.index)\n                    grid=(min(sms,bi.triton.cdiv(mm,c[\"BLOCK_SIZE_M\"])*bi.triton.cdiv(n,c[\"BLOCK_SIZE_N\"])),)\n                    bi.matmul_kernel_persistent[grid](v,b,out,None,mm,n,k,\n                        v.stride(0),v.stride(1),b.stride(0),b.stride(1),out.stride(0),out.stride(1),1,\n                        NUM_SMS=sms,A_LARGE=v.numel()>2**31,B_LARGE=b.numel()>2**31,C_LARGE=out.numel()>2**31,HAS_BIAS=False,**c)\n                    return out\n                ps={}\n                for part,ids in rec[\"partitions\"].items():\n                    idx=torch.tensor(ids,device=xx.device,dtype=torch.long)\n                    u=xx.index_select(0,idx).contiguous();target=yy.index_select(0,idx).contiguous()\n                    rc=bi._get_matmul_config(len(ids),n,k,xx.dtype,default)\n                    assert rc[\"BLOCK_SIZE_K\"]==cfg[\"BLOCK_SIZE_K\"] and rc[\"GROUP_SIZE_M\"]==cfg[\"GROUP_SIZE_M\"]\n                    ps[part]=(u,target,rc)\n                choices={}\n                for candidate in PROJ_TILES:\n                    checks={}\n                    for part,(u,target,rc) in ps.items():\n                        c=projection_config(candidate,rc)\n                        result=project(u,c)\n                        checks[part]=dict(**evidence(result,target),config=c)\n                    choices[candidate]=dict(checks=checks,eligible=all(v[\"exact\"] for v in checks.values()))\n                assert choices[\"reference\"][\"checks\"][\"full\"][\"exact\"],(\"actual reference replay\",key,name)\n                eligible=[z for z,v in choices.items() if v[\"eligible\"]]\n                times=time_arms({z:(lambda z=z:project(xx,projection_config(z,cfg))) for z in eligible},20261210+fi*4+pi) if eligible else {}\n                for z in eligible:assert exact(project(xx,projection_config(z,cfg)),yy)\n                rec[\"projections\"][name]=dict(input=tensor_record(xx),output=tensor_record(yy),\n                    actual_config=cfg,default_config=default,weight_sha256=report[\"loaded_layers\"][layer][\"weights\"][name][\"sha256\"],\n                    candidates=choices,timing_us=times)\n            report[\"fixtures\"].append(rec);save()\n            print(\"PROJECTION_FIXTURE\",fi+1,len(expected),f[\"profile\"],f[\"step\"],f[\"layer\"],m,flush=True)\n"+s[z:]
    # Parent executes the transformed warm runner in a distinct namespace;
    # injected helpers are referenced only from the run_moe_probe closure.
    return s
def main():
    assert sha(old.SELF)==PARENT_SHA
    s=transform(old.SELF.read_text(encoding="utf8"))
    exec(compile(s,"<moe-shared-projection-isolation-v1>","exec"),dict(__name__="__main__",__file__=str(SELF),
        PROJ_SHAPES=PROJ_SHAPES,PROJ_TILES=PROJ_TILES,projection_config=projection_config,MOE_REPORT_SHA=MOE_REPORT_SHA))
if __name__=="__main__":main()
