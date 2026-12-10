"""Paired isolated selector benchmark, including strict recovery and assertion."""
import argparse,hashlib,importlib.util,json,math,random,sys
from pathlib import Path
import qsa_threshold_gpu_smoke_v1 as smoke
SMOKE_SHA="3f7e480a45f129b400733947f58c598451f6598a3c8447fb4c73acc6f0b0d433"
MODES=("reference","threshold","strict")
SAFE_SHA="a39429d1d0ab3909054378429fd3f3df44e2caf41e7c887931891a6d431e838b"
JOINT_SHA="18315a096eff1b285e5d46e5964d4dedf86fafc68b0fc04842aaf2406c9ec0d2"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fixture(case,seed):
    rng=random.Random(seed);m,w=case["rows"],case["width"];pattern=case["pattern"];desc=[];a=[]
    for i in range(m):
        low=min(w,[0,1,31,64,511,512][i%6])
        if pattern=="under":v=low if m>1 else min(w,64)
        elif pattern=="competitive":v=[513,max(513,w//2),w][i%3]
        elif pattern=="mixed":v=low if i%2==0 else max(513,w-i%17)
        else:raise ValueError(pattern)
        v=min(v,w)
        name=smoke.PATTERNS[(i+1)%len(smoke.PATTERNS)]
        x=smoke.row(w,v,name,rng.randrange(2**31));desc.append(v);a.append(x)
    # Ensure both under and competitive rows occur in mixed cases.
    assert pattern!="mixed" or (any(v<=512 for v in desc) and any(v>512 for v in desc))
    return a,desc
def main():
    ap=argparse.ArgumentParser();ap.add_argument("output",type=Path);ap.add_argument("probe",type=Path);ap.add_argument("reference",type=Path);ap.add_argument("plan",type=Path);ap.add_argument("plan_sha");ap.add_argument("safe",type=Path);a=ap.parse_args()
    assert not a.output.exists() and sha(a.probe)==smoke.PROBE_SHA and sha(a.reference)==smoke.REF_SHA and sha(smoke.__file__)==SMOKE_SHA and sha(a.plan)==a.plan_sha
    assert sha(a.safe)==SAFE_SHA and sha(Path("/content/qwen4-tools/baseline/qsa-threshold-joint-probe-v1/report.json"))==JOINT_SHA
    import torch
    assert torch.cuda.get_device_capability()==(12,0) and torch.cuda.mem_get_info()[0]>=90000*2**20
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.04)
    def module(n,p):
        s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
    probe=module("threshold_bench_probe",a.probe);ref=module("threshold_bench_reference",a.reference);safe=module("threshold_strict_bench",a.safe)
    plan=json.loads(a.plan.read_bytes());assert plan["schema"]==1
    doc=dict(schema=1,status="running",scope="paired warm canonical/original threshold/strict recovery selector calls; synthetic scores",
        worker_sha256=sha(__file__),probe_sha256=smoke.PROBE_SHA,reference_sha256=smoke.REF_SHA,smoke_worker_sha256=SMOKE_SHA,
        safe_sha256=SAFE_SHA,joint_report_sha256=JOINT_SHA,plan_sha256=sha(a.plan),device=torch.cuda.get_device_name(),capability=[12,0],torch=str(torch.__version__),cuda=torch.version.cuda,cases=[])
    def save():
        p=a.output.with_suffix(".tmp");p.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf8");p.replace(a.output)
    def time_call(fn,n):
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(n):fn()
        end.record();end.synchronize()
        t=start.elapsed_time(end)*1000/n;assert math.isfinite(t) and t>0
        return t
    def alloc(fn):
        torch.cuda.synchronize();base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        fn();torch.cuda.synchronize()
        peak=torch.cuda.max_memory_allocated()-base
        assert peak>=0;return peak
    save();rng=random.Random(plan["seed"])
    try:
        with torch.inference_mode():
            for i,c in enumerate(plan["cases"]):
                m,w=c["rows"],c["width"]
                vals,vis=fixture(c,plan["seed"]+i)
                x=torch.tensor(vals,dtype=torch.float32,device="cuda")
                v=torch.tensor(vis,dtype=torch.int32,device="cuda")
                expected=[smoke.oracle(row,n) for row,n in zip(vals,vis)]
                outs={name:torch.empty((m,512),dtype=torch.int32,device="cuda") for name in MODES}
                certs={}
                def reference():ref.canonical_qsa_topk(x,v,outs["reference"])
                def threshold():certs["threshold"]=probe.threshold_probe(x,v,outs["threshold"])
                def strict():certs["strict"]=safe.strict_select(x,v,outs["strict"])
                funcs=dict(reference=reference,threshold=threshold,strict=strict)
                def verify(name):
                    got=outs[name].cpu().tolist()
                    cert=certs[name].cpu().tolist() if name!="reference" else None
                    return dict(output_sha256=smoke.digest_rows(got,"i"),exact_rows=sum(q==z for q,z in zip(got,expected)),status=cert)
                evidence={};allocs={};orders=[];times={k:[] for k in MODES};graphs=None
                for name,fn in funcs.items():
                    for _ in range(4):fn()
                    torch.cuda.synchronize();evidence[name]=verify(name)
                eligible=[name for name,e in evidence.items() if e["exact_rows"]==m and
                    (e["status"] is None or all(z in ((1,2) if name=="strict" and n>512 else (1,)) for z,n in zip(e["status"],vis)))]
                assert len(eligible)==len(MODES),"exactness before timing"
                for name in eligible:allocs[name]=alloc(funcs[name])
                for _ in range(plan["blocks"]):
                    order=list(eligible);rng.shuffle(order);orders.append(order)
                    for name in order:times[name].append(time_call(funcs[name],plan["inner"]))
                after={name:verify(name) for name in eligible}
                if c["graph"] and len(eligible)==len(MODES):
                    gs={};captured={};ptrs={}
                    for name,fn in funcs.items():
                        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(side):
                            for _ in range(3):fn()
                        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
                        g=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):fn()
                        gs[name]=g
                        if name!="reference":captured[name]=certs[name]
                        ptrs[name]=outs[name].data_ptr()
                    gtimes={name:[] for name in MODES};gorders=[]
                    for _ in range(plan["blocks"]):
                        order=list(MODES);rng.shuffle(order);gorders.append(order)
                        for name in order:gtimes[name].append(time_call(gs[name].replay,plan["graph_inner"]))
                    for name,g in gs.items():
                        g.replay();torch.cuda.synchronize();assert outs[name].data_ptr()==ptrs[name]
                        if name!="reference":certs[name]=captured[name]
                    graphs=dict(captured=True,timings_us=gtimes,orders=gorders,outputs={name:verify(name) for name in MODES})
                    del gs,captured,g
                doc["cases"].append(dict(**c,input_sha256=smoke.digest_rows(vals,"f"),visible=vis,
                    oracle_sha256=smoke.digest_rows(expected,"i"),before=evidence,after=after,
                    peak_incremental_allocated_bytes=allocs,timing_orders=orders,timings_us=times,graph_results=graphs))
                save();print("TOPK_STRICT_BENCH_CASE",c["name"],eligible,flush=True)
                del funcs,outs,certs,x,v
        doc["status"]="completed"
    except Exception as exc:
        doc["status"]="error";doc["error_type"]=type(exc).__name__;raise
    finally:save()
    print("TOPK_STRICT_BENCH_DONE",len(doc["cases"]),flush=True)
if __name__=="__main__":main()
