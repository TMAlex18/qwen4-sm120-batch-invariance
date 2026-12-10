"""Isolated warmed offline performance worker, pinned Qwen4 SM120 runtime.

No kernel/graph/scheduler hooks are installed during timed trials. One
untimed route audit per profile; all profiles warmed twice before timing.
"""
import hashlib
import importlib.abc
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

overlay, plan_path, dest = map(Path,sys.argv[1:4])
mode=sys.argv[4]
assert mode in ("off_eager","bi_eager","bi_graph") and not dest.exists()
bi=mode!="off_eager";graph=mode=="bi_graph"
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
PLAN_SHA="5160586ffc92d247bcf27e5cff78b8bb33b690fbcda36038fc175eb5fc869e56"
assert sha(plan_path)==PLAN_SHA
plan=json.loads(plan_path.read_bytes())
assert plan["schema"]==1 and len(plan["profiles"])==14 and plan["warmups"]==2 and plan["rounds"]==5
assert plan["modes"]==["off_eager","bi_eager","bi_graph"]
manifest=json.loads((overlay/"manifest.json").read_bytes());files=manifest["files"];deps=manifest["dependencies"]
assert len(files)==13
base=Path(sys.executable).parent.parent/"lib/python3.13/site-packages"
pinned={
    "vllm/outputs.py":"e91a0f52b1f3cb286bf7f5ee605f6bfeac7b189fc892d8482d8546f1929c929b",
    "vllm/v1/metrics/stats.py":"4d4edd96df535f06daf0b403b995031dc082111dbc4b4920ce5432f62a93e1d0",
    "vllm/v1/engine/output_processor.py":"e0a587aed8c1dd0563fa8ec23f131859359eea1a3d319e3fb86295492cadbb94",
    "vllm/entrypoints/llm.py":"74fe0692537a5144fc52a2cdd5b6cabdb35629445a160bf2f575a6437e3b6011",
    "vllm/v1/engine/llm_engine.py":"a2c096c4b03e4ca4a326ff0a6a9674717d6ef7647c24aee99253e3ea8b21d32a",
    "vllm/v1/worker/gpu/model_runner.py":"6bf1ce97129055d0921ec5d232c29da25971e9d78c42242ae1b8cf7bcb43f331",
    "vllm/v1/worker/gpu/cudagraph_utils.py":"ea3a11353d004baa278570a4bebb9d9ed543d867df9a8d0bba1610500a0c457d",
    "vllm/config/vllm.py":"910c955ad2e3790a9ffa35f66f082a7c1e5494e42810417554cb9e5b1211bbd0",
    "vllm/config/compilation.py":"b01afa1c56d8e5c427e4423babd7640dd202a69dd084f4acdd1b010e30c86740",
}
def verify_sources():
    for rel,h in files.items():
        assert sha(overlay/rel)==h["candidate"],rel
        if h["baseline"] is None:assert not (base/rel).exists(),rel
        else:assert sha(base/rel)==h["baseline"],rel
    assert all(sha(base/rel)==h for rel,h in {**deps,**pinned}.items())
    return True
verify_sources()
mapping={r[:-3].replace("/","."):overlay/r for r in files}
assert not set(mapping)&set(sys.modules)
class OverlayFinder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname in mapping:return importlib.util.spec_from_file_location(fullname,mapping[fullname])
if bi:sys.meta_path.insert(0,OverlayFinder())
os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_BATCH_INVARIANT="1" if bi else "0",
    VLLM_USE_BREAKABLE_CUDAGRAPH="0",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="2")
root=Path("/content/Qwen4-35B-A3B")
lock=json.loads(Path("/content/g4-restore-stage/g4-sm120-runtime/model-lock.json").read_bytes())
assert lock["repo"]=="Qwen/Qwen4-35B-A3B" and lock["revision"]=="849378c8db0d4537b7c6731738147378729d8920"
assert len(lock["files"])==54 and len(list(root.glob("*.safetensors")))==33
assert all((root/x["path"]).is_file() and (root/x["path"]).stat().st_size==x["bytes"] for x in lock["files"])
report=dict(schema=1,scope="warmed offline batched generation; no network/tokenization/detokenization/logprobs; whole system",
    mode=mode,probe_sha256=sha(__file__),plan_sha256=PLAN_SHA,checkpoint_revision=lock["revision"],
    reference_overlay=files,dependencies=deps,metric_sources=pinned,status="initializing",
    completed_timed=0,warmups=[],samples=[],telemetry=[],captures=[])
def save():
    p=dest.with_suffix(".tmp");p.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8");p.replace(dest)
def telemetry():
    fields=["name","driver_version","memory.total","memory.used","memory.free","temperature.gpu",
            "clocks.current.sm","clocks.current.memory","power.draw","power.limit","utilization.gpu"]
    raw=subprocess.check_output(["nvidia-smi","--query-gpu="+",".join(fields),"--format=csv,noheader,nounits"],text=True,timeout=15).strip()
    vals=[s.strip() for s in raw.split(",")]
    assert len(vals)==len(fields) and "RTX PRO 6000" in vals[0]
    return dict(zip(fields,vals))
def verify_imports():
    if bi:
        return all(name in sys.modules and Path(sys.modules[name].__file__).resolve()==p.resolve() for name,p in mapping.items())
    for rel,h in files.items():
        name=rel[:-3].replace("/",".")
        if h["baseline"] is None:assert name not in sys.modules,name
        elif name in sys.modules:assert Path(sys.modules[name].__file__).resolve()==(base/rel).resolve(),name
    return True
save()
llm=None
try:
    import torch
    from collections import Counter
    from vllm import LLM,SamplingParams,envs
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    assert bool(envs.VLLM_BATCH_INVARIANT)==bi and torch.cuda.get_device_capability()==(12,0)
    report.update(device=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
                  global_bi=bool(envs.VLLM_BATCH_INVARIANT),cpu_threads=torch.get_num_threads())
    report["telemetry"].append(dict(phase="before_load",gpu=telemetry()))
    original_capture=ModelCudaGraphManager.capture
    original_replay=ModelCudaGraphManager.run_fullgraph
    original_schedule=Scheduler.schedule
    def descriptor(d):
        return dict(mode=d.cg_mode.name,tokens=d.num_tokens,requests=d.num_reqs,uniform=d.uniform_token_count,ubatches=d.num_ubatches)
    def capture(self,*args,**kwargs):
        ret=original_capture(self,*args,**kwargs)
        ds=sorted((descriptor(d) for d in self.graphs),key=lambda x:x["tokens"])
        if ds:report["captures"].append(ds)
        return ret
    ModelCudaGraphManager.capture=capture
    additional={"gdn_prefill_backend":"triton"}
    if bi:additional.update(qwen4_sm120_bi=True,qwen4_sm120_bi_long_context=True)
    if graph:additional["qwen4_sm120_bi_decode_graph"]=True
    params=dict(model=str(root),tokenizer=str(root/"tokenizer-compat"),tokenizer_mode="hf",
        trust_remote_code=False,dtype="bfloat16",tensor_parallel_size=1,language_model_only=True,
        gpu_memory_utilization=.94,max_model_len=16384,max_num_seqs=4,max_num_batched_tokens=256,
        enable_chunked_prefill=True,long_prefill_token_threshold=128,async_scheduling=False,
        enable_prefix_caching=False,kv_cache_dtype="bfloat16",mamba_cache_dtype="bfloat16",
        mamba_ssm_cache_dtype="float32",attention_config={"indexer_kv_dtype":"fp8"},enforce_eager=not graph,
        kernel_config={"enable_flashinfer_autotune":False},additional_config=additional,
        generation_config="vllm",disable_log_stats=False)
    if graph:params["compilation_config"]={"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY",
        "prefill_cudagraph_capture_token_sizes":[],"decode_cudagraph_capture_request_sizes":[1,2,3,4]}
    report["params"]=params;report["status"]="loading";save()
    start=time.perf_counter()
    try:llm=LLM(**params)
    finally:ModelCudaGraphManager.capture=original_capture
    report["load_seconds"]=time.perf_counter()-start
    engine=llm.llm_engine;c=engine.vllm_config
    assert type(engine.engine_core).__name__=="InprocClient"
    assert verify_imports()
    report["actual_config"]=dict(architecture=c.model_config.architecture,
        text_config=type(c.model_config.hf_text_config).__name__,max_model_len=c.model_config.max_model_len,
        moe_backend=str(c.kernel_config.moe_backend),gdn_prefill_backend=c.additional_config["gdn_prefill_backend"],
        graph=str(c.compilation_config.cudagraph_mode),compilation_mode=int(c.compilation_config.mode),
        breakable_graph=c.compilation_config.use_breakable_cudagraph,
        decode_capture_sizes=c.compilation_config.decode_cudagraph_capture_request_sizes,
        prefill_capture_sizes=c.compilation_config.prefill_cudagraph_capture_token_sizes,
        max_num_seqs=c.scheduler_config.max_num_seqs,max_num_batched_tokens=c.scheduler_config.max_num_batched_tokens,
        long_prefill_token_threshold=c.scheduler_config.long_prefill_token_threshold,async_scheduling=c.scheduler_config.async_scheduling,
        prefix_caching=c.cache_config.enable_prefix_caching,speculative_config=None if c.speculative_config is None else "enabled",
        mamba_cache_dtype=c.cache_config.mamba_cache_dtype,mamba_ssm_cache_dtype=c.cache_config.mamba_ssm_cache_dtype,
        indexer_kv_dtype=c.attention_config.resolve_indexer_kv_dtype("bf16"),
        cache_dtype=c.cache_config.cache_dtype)
    a=report["actual_config"]
    assert a["graph"]==("FULL_DECODE_ONLY" if graph else "NONE") and a["compilation_mode"]==0 and not a["breakable_graph"]
    assert a["max_model_len"]==16384 and a["max_num_seqs"]==4 and a["max_num_batched_tokens"]==256
    assert a["long_prefill_token_threshold"]==128 and not a["async_scheduling"] and not a["prefix_caching"] and a["speculative_config"] is None
    assert a["indexer_kv_dtype"]=="fp8" and a["mamba_cache_dtype"]=="bfloat16" and a["mamba_ssm_cache_dtype"]=="float32"
    if graph:
        assert report["captures"] and report["captures"][-1]==[dict(mode="FULL",tokens=i,requests=i,uniform=1,ubatches=1) for i in (1,2,3,4)]
    else:assert not report["captures"]
    report["telemetry"].append(dict(phase="after_load",gpu=telemetry()))
    report["status"]="warming";save()
    print("PERF_ENGINE_READY",mode,round(report["load_seconds"],3),flush=True)
    def run(profile,audit=False):
        names=profile["prompts"];g=profile["output_tokens"];prompts=[plan["prompts"][k] for k in names]
        steps=[];replays=[];request_ids={}
        def observed_schedule(self,*args,**kwargs):
            before={k:(r.num_computed_tokens,r.num_prompt_tokens) for k,r in self.requests.items()}
            out=original_schedule(self,*args,**kwargs)
            step=[]
            for req_id,n in out.num_scheduled_tokens.items():
                p,q=before[req_id]
                step.append([request_ids.setdefault(req_id,len(request_ids)),int(p),int(q),int(n)])
            if step:steps.append(step)
            return out
        def observed_replay(self,desc):
            assert steps and desc in self.graphs
            s=steps[-1]
            assert all(p>=q and n==1 for _,p,q,n in s)
            d=descriptor(desc)
            assert d==dict(mode="FULL",tokens=len(s),requests=len(s),uniform=1,ubatches=1)
            ret=original_replay(self,desc);replays.append(dict(step=len(steps)-1,**d));return ret
        assert Scheduler.schedule is original_schedule and ModelCudaGraphManager.run_fullgraph is original_replay
        if audit:
            Scheduler.schedule=observed_schedule;ModelCudaGraphManager.run_fullgraph=observed_replay
        try:
            sp=SamplingParams(**plan["sampling"],max_tokens=g,min_tokens=g)
            inputs=[{"prompt_token_ids":p} for p in prompts]
            torch.cuda.synchronize()
            start=time.perf_counter()
            got=llm.generate(inputs,sp,use_tqdm=False)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
        finally:
            if audit:
                Scheduler.schedule=original_schedule;ModelCudaGraphManager.run_fullgraph=original_replay
        assert len(got)==len(names)
        records=[]
        for name,p,o in zip(names,prompts,got):
            assert list(o.prompt_token_ids)==p and o.finished and len(o.outputs)==1
            x=o.outputs[0];s=o.metrics
            assert len(x.token_ids)==g and x.finish_reason=="length" and s is not None
            assert s.num_generation_tokens==g and s.num_preemptions==0 and not s.is_corrupted
            assert o.num_cached_tokens in (None,0)
            dt=s.last_token_ts-s.first_token_ts
            values=dict(ttft_seconds=float(s.first_token_latency),decode_seconds=float(dt),
                queue_seconds=float(s.scheduled_ts-s.queued_ts),prefill_seconds=float(s.first_token_ts-s.scheduled_ts))
            assert all(math.isfinite(v) and v>=0 for v in values.values()) and values["ttft_seconds"]>0
            assert (dt>0 if g>1 else dt==0)
            records.append(dict(name=name,prompt_tokens=len(p),generated_tokens=g,ids=list(x.token_ids),finish=x.finish_reason,
                cached_tokens=o.num_cached_tokens,preemptions=s.num_preemptions,**values))
        sample=dict(profile=profile["name"],elapsed_seconds=elapsed,input_tokens=sum(map(len,prompts)),output_tokens=len(names)*g,requests=records)
        if audit:
            assert steps
            want=[i for i,s in enumerate(steps) if all(p>=q and n==1 for _,p,q,n in s)]
            assert [r["step"] for r in replays]==(want if graph else [])
            sample.update(steps=steps,replays=replays)
        return sample
    for repeat in range(plan["warmups"]):
        for p in plan["profiles"]:
            sample=run(p,audit=repeat==0)
            sample["repeat"]=repeat
            report["warmups"].append(sample);save()
            print("PERF_WARM",mode,repeat,p["name"],round(sample["elapsed_seconds"],3),flush=True)
    report["status"]="timing";save()
    for i,order in enumerate(plan["orders"]):
        report["telemetry"].append(dict(phase="round_start",round=i,gpu=telemetry()))
        for pos,j in enumerate(order):
            p=plan["profiles"][j];sample=run(p)
            sample.update(round=i,order=pos)
            report["samples"].append(sample);report["completed_timed"]+=1;save()
            print("PERF_TIMED",mode,i,p["name"],round(sample["elapsed_seconds"],3),flush=True)
        report["telemetry"].append(dict(phase="round_end",round=i,gpu=telemetry()));save()
    assert len(report["warmups"])==28 and len(report["samples"])==70
    report["installed_source_unchanged"]=verify_sources()
    report["imports_verified"]=verify_imports()
    assert report["installed_source_unchanged"] and report["imports_verified"]
    report["status"]="completed";save()
    print("PERF_DONE",mode,report["completed_timed"],flush=True)
except Exception as exc:
    report["status"]="error";report["error"]=type(exc).__name__+": "+str(exc);save();raise
finally:
    if llm is not None:
        try:llm.llm_engine.engine_core.shutdown()
        except Exception as exc:print("ENGINE_SHUTDOWN_ERROR",type(exc).__name__,flush=True)
