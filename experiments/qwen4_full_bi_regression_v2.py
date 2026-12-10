"""Real-checkpoint, in-process Eager smoke for the experimental Qwen4 BI overlay.

The first gate is deliberately small and records actual scheduler/kernel routes.
It does not establish full-vocabulary equality, performance, or production support.
"""
import hashlib
import importlib.abc
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

overlay, cases_path, report_path = map(Path, sys.argv[1:4])
assert not report_path.exists()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest = json.loads((overlay / "manifest.json").read_bytes())
files = manifest["files"]
assert len(files) == 11
base = Path(sys.executable).parent.parent / "lib/python3.13/site-packages"
assert (base / "vllm/__init__.py").is_file()
dependencies=manifest["dependencies"]
assert dependencies=={"vllm/third_party/flash_linear_attention/ops/layernorm_guard.py":
                      "64ffce7f1f394b6fedabbca74d5dbca7b7b20c6af5d7a3988120764d5234d0de"}
for rel,h in dependencies.items():
    assert sha(base/rel)==h,rel
for rel, h in files.items():
    assert sha(overlay / rel) == h["candidate"], rel
    if h["baseline"] is None:
        assert not (base / rel).exists(), rel
    else:
        assert sha(base / rel) == h["baseline"], rel

mapping = {rel[:-3].replace("/", "."): overlay / rel for rel in files}
assert not set(mapping) & set(sys.modules)

class OverlayFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in mapping:
            return importlib.util.spec_from_file_location(fullname, mapping[fullname])

sys.meta_path.insert(0, OverlayFinder())
os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0",
                  VLLM_BATCH_INVARIANT="1", HF_HUB_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
root = Path("/content/Qwen4-35B-A3B")
assert len(list(root.glob("*.safetensors"))) == 33
assert (root / "tokenizer-compat").is_dir()
lock = json.loads(Path("/content/g4-restore-stage/g4-sm120-runtime/model-lock.json").read_bytes())
assert lock["repo"] == "Qwen/Qwen4-35B-A3B"
assert lock["revision"] == "849378c8db0d4537b7c6731738147378729d8920"
assert len(lock["files"]) == 54
assert all((root / x["path"]).is_file() and (root / x["path"]).stat().st_size == x["bytes"] for x in lock["files"])

report = dict(scope="real checkpoint, constrained Eager BI full frozen regression plus actual mixed-step gate; Top-20 only",
              overlay=files, dependencies=dependencies, probe_sha256=sha(__file__), cases_sha256=sha(cases_path),
              checkpoint_revision=lock["revision"], status="initializing",
              completed_calls=0)
def save():
    tmp=report_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(report_path)

save()
llm=None
try:
    import torch
    import collections
    from vllm import LLM, SamplingParams, envs
    from vllm.engine.arg_utils import EngineArgs
    from vllm.models.qwen4_exp.nvidia import model as model_module
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    from vllm.models.qwen4_exp.nvidia import qsa_indexer as indexer
    from vllm.models.qwen4_exp.nvidia import ple_layer as ple
    from vllm.models.qwen4_exp.common.qsa_indexer import Qwen4ExperimentalBIIndexerBackend, require_indexer_config
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    from vllm.v1 import qwen4_bi as policy, qwen4_bi_gdn_norm as norm
    from vllm.v1.core.sched import scheduler as sched
    from vllm.forward_context import get_forward_context

    assert torch.cuda.get_device_capability() == (12,0)
    report["device"]=torch.cuda.get_device_name()
    report["torch"]=str(torch.__version__)
    report["cuda"]=torch.version.cuda
    assert all(name in sys.modules and Path(sys.modules[name].__file__).resolve()==p.resolve()
               for name,p in mapping.items())
    assert envs.VLLM_BATCH_INVARIANT
    trace=collections.Counter()
    recording=False
    steps=[]
    request_ids={}
    old_norm=norm.fixed_gdn_rmsnorm
    def observed_norm(*args,**kwargs):
        if recording:
            trace["fixed_norm_calls"]+=1
        return old_norm(*args,**kwargs)
    norm.fixed_gdn_rmsnorm=observed_norm
    old_qsa=qsa_ops.qsa_sparse_paged_attention
    old_core=gdn.QwenGatedDeltaNetAttention._forward_core
    old_schedule=sched.Scheduler.schedule
    old_indexer=indexer.QSAIndexer.forward
    old_ple=ple.Qwen4ExpPLELayer._short_conv_dilated_dispatch
    def observed_indexer(self,*args,**kwargs):
        if recording and self._metadata() is not None:
            trace["indexer_calls"]+=1
            if (self._qwen4_sm120_bi and kwargs["attn"].use_fused_qsa_prepare
                    and not self.skip_topk and self.topk_backend=="auto"
                    and self.raw_key_cache.get_attn_backend() is Qwen4ExperimentalBIIndexerBackend
                    and self.compressed_key_cache.get_attn_backend() is Qwen4ExperimentalBIIndexerBackend):
                trace["indexer_candidate"]+=1
        return old_indexer(self,*args,**kwargs)
    def observed_ple(self,*args,**kwargs):
        if recording:
            trace["ple_calls"]+=1
            if (self._qwen4_sm120_bi and self.get_attn_backend() is ple.Qwen4ExperimentalBIPLEBackend):
                trace["ple_candidate"]+=1
        return old_ple(self,*args,**kwargs)
    def observed_qsa(*args,**kwargs):
        if recording:
            trace["qsa_calls"]+=1
            trace["qsa_fixed2" if kwargs.get("bi_fixed_split") else "qsa_not_fixed2"]+=1
        return old_qsa(*args,**kwargs)
    def observed_core(self,*args,**kwargs):
        if recording:
            m=get_forward_context().attn_metadata
            md=m.get(self.prefix) if isinstance(m,dict) else None
            if md is not None:
                trace["gdn_calls"]+=1
                if (self._qwen4_sm120_bi and self.gdn_prefill_backend=="triton"
                      and not self.enable_packed_recurrent_decode and not self.use_replayssm):
                    trace["gdn_candidate"]+=1
                else:trace["gdn_other"]+=1
                if md.num_prefills and md.num_decodes:trace["gdn_mixed"]+=1
                elif md.num_prefills:trace["gdn_prefill"]+=1
                elif md.num_decodes:trace["gdn_decode"]+=1
        return old_core(self,*args,**kwargs)
    def observed_schedule(self,*args,**kwargs):
        before={k:(r.num_computed_tokens,r.num_prompt_tokens)
                for k,r in self.requests.items()} if recording else {}
        result=old_schedule(self,*args,**kwargs)
        if recording:
            trace["schedule_calls"]+=1
            if not self.qwen4_sm120_bi:trace["scheduler_other"]+=1
            step=[]
            for req_id,n in result.num_scheduled_tokens.items():
                prior,prompt=before[req_id]
                ordinal=request_ids.setdefault(req_id,len(request_ids))
                step.append([ordinal,int(prior),int(prompt),int(n)])
                trace["scheduled_steps"]+=1
                if n>1:trace["multi_token_steps"]+=1
            steps.append(step)
        return result
    qsa_ops.qsa_sparse_paged_attention=observed_qsa
    gdn.QwenGatedDeltaNetAttention._forward_core=observed_core
    sched.Scheduler.schedule=observed_schedule
    indexer.QSAIndexer.forward=observed_indexer
    ple.Qwen4ExpPLELayer._short_conv_dilated_dispatch=observed_ple

    params=dict(model=str(root),tokenizer=str(root/"tokenizer-compat"),tokenizer_mode="hf",
                trust_remote_code=False,dtype="bfloat16",tensor_parallel_size=1,
                language_model_only=True,gpu_memory_utilization=.94,max_model_len=1024,
                max_num_seqs=4,max_num_batched_tokens=256,enable_chunked_prefill=True,
                long_prefill_token_threshold=128,async_scheduling=False,
                enable_prefix_caching=False,kv_cache_dtype="bfloat16",
                mamba_cache_dtype="bfloat16",mamba_ssm_cache_dtype="float32",
                attention_config={"indexer_kv_dtype":"fp8"},
                enforce_eager=True,kernel_config={"enable_flashinfer_autotune":False},
                additional_config={"qwen4_sm120_bi":True,"gdn_prefill_backend":"triton"},
                generation_config="vllm",disable_log_stats=False)
    report["params"]=params
    print("BI_ENGINE_ARGS",flush=True)
    args=EngineArgs(**params)
    report["status"]="loading"
    save()
    print("BI_MODEL_LOADING",flush=True)
    started=time.monotonic()
    llm=LLM(**params)
    engine=llm.llm_engine
    assert type(engine.engine_core).__name__=="InprocClient"
    c=engine.vllm_config
    assert policy.require_config(c,envs.VLLM_BATCH_INVARIANT)
    assert require_indexer_config(c)
    assert str(c.compilation_config.cudagraph_mode).split(".")[-1]=="NONE"
    assert c.speculative_config is None and not c.cache_config.enable_prefix_caching
    report["actual_config"]=dict(
        architecture=c.model_config.architecture, text_config=type(c.model_config.hf_text_config).__name__,
        moe_backend=str(c.kernel_config.moe_backend),gdn_prefill_backend=c.additional_config["gdn_prefill_backend"],
        graph=str(c.compilation_config.cudagraph_mode),max_num_batched_tokens=c.scheduler_config.max_num_batched_tokens,
        async_scheduling=c.scheduler_config.async_scheduling, prefix_caching=c.cache_config.enable_prefix_caching,
        speculative_config=None, mamba_cache_dtype=c.cache_config.mamba_cache_dtype,
        mamba_ssm_cache_dtype=c.cache_config.mamba_ssm_cache_dtype)
    report["load_seconds"]=time.monotonic()-started
    report["status"]="running";save()
    print("BI_ENGINE_READY",json.dumps(report["actual_config"]),flush=True)

    import random
    cases=json.loads(cases_path.read_bytes())
    prompts={x["name"]:list(x["ids"]) for x in cases}
    primary=[x["name"] for x in cases if x["family"]=="primary"]
    boundary=[x["name"] for x in cases if x["family"]=="boundary"]
    fixed=[x["name"] for x in cases if x["family"]=="fixed_prefix"]
    assert (len(primary),len(boundary),len(fixed))==(8,40,23)
    assert len(prompts)==71
    plan=[]
    for trial in range(1,6):
        for k in primary:
            for bs in (1,2,3,4):plan.append((f"homogeneous/{k}/{bs}",[k]*bs,1,trial))
        for order in (primary[:4],primary[4:],primary[:4][::-1],primary[4:][::-1]):
            plan.append(("mixed/"+",".join(order),order,1,trial))
    for trial in range(1,4):
        for k in boundary:
            for bs in (1,2):plan.append((f"boundary/{k}/{bs}",[k]*bs,1,trial))
    for k in fixed:
        for bs in (1,2):plan.append((f"prefix/{k}/{bs}",[k]*bs,1,1))
    for trial in (1,2):
        for k in primary:
            for bs in (1,2,4):plan.append((f"generate/{k}/{bs}",[k]*bs,64,trial))
    random.Random(20261205).shuffle(plan)
    assert len(plan)==514 and sum(len(x[1]) for x in plan)==1021
    assert sum(x[2]==1 for x in plan)==466
    assert all(sum(len(prompts[k]) for k in names)<=256 for _,names,n,_ in plan if n==1)
    seed=prompts["arithmetic"]
    filler=[x for x in seed if 0<=x<248000]
    assert filler
    for n in (193,257,513,961):
        extra=n-len(seed)
        prompts[f"mixed_long_{n}"]=(filler*((extra+len(filler)-1)//len(filler)))[:extra]+seed
    short=["arithmetic","science_en"]
    longs=[f"mixed_long_{n}" for n in (193,257,513,961)]
    extra_plan=[("mixed_ref/"+k,[k],16,1) for k in short+longs]
    for i,k in enumerate(longs):
        s=short[i%2]
        extra_plan.extend([("mixed_pair/"+s+"/"+k,[s,k],16,1),
                           ("mixed_pair/"+k+"/"+s,[k,s],16,1)])
    extra_plan.extend([
        ("mixed_quad/a",[short[0],longs[0],short[1],longs[2]],16,1),
        ("mixed_quad/a_reverse",[longs[2],short[1],longs[0],short[0]],16,1),
        ("mixed_quad/b",[short[0],longs[1],short[1],longs[3]],16,1),
        ("mixed_quad/b_reverse",[longs[3],short[1],longs[1],short[0]],16,1)])
    assert len(extra_plan)==18 and all(len(prompts[k])+16<=1024 for _,names,_,_ in extra_plan for k in names)
    report["prompt_lengths"]={k:len(v) for k,v in prompts.items()}
    report["prompt_sha256"]={k:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest() for k,v in prompts.items()}
    report["plan_counts"]={"frozen":514,"mixed":18}
    records_path=report_path.with_name(report_path.stem+"_records.jsonl")
    assert not records_path.exists()

    METRIC_KEYS=("vllm:prefix_cache_queries","vllm:prefix_cache_hits","vllm:spec_decode_num_draft_tokens","vllm:spec_decode_num_accepted_tokens")
    def metrics():
        z={}
        for m in llm.get_metrics():
            if m.name.startswith("vllm:iteration_tokens") and hasattr(m,"count"):
                z["iterations"]=z.get("iterations",0)+m.count
                z["iteration_tokens"]=z.get("iteration_tokens",0)+m.sum
            if m.name in METRIC_KEYS and hasattr(m,"value"):
                z[m.name]=z.get(m.name,0)+m.value
        return z

    def output(o,n,forced):
        x=o.outputs[0]
        assert 0<len(x.token_ids)<=n and len(x.token_ids)==len(x.logprobs)
        assert not forced or len(x.token_ids)==n
        top=[]
        for token,t in zip(x.token_ids,x.logprobs):
            assert len(t)==20 and token in t
            d={str(int(k)):float(v.logprob) for k,v in t.items()}
            assert all(math.isfinite(v) for v in d.values())
            top.append(d)
        return dict(ids=list(x.token_ids),top=top,finish=x.finish_reason,text=x.text)

    def route_ok(route):
        return (all(route.get(k,0)>0 and route.get(k)==route.get(v) for k,v in (
            ("qsa_calls","qsa_fixed2"),("gdn_calls","gdn_candidate"),
            ("indexer_calls","indexer_candidate"),("ple_calls","ple_candidate")))
            and route.get("fixed_norm_calls",0)==route.get("gdn_calls")
            and route.get("schedule_calls",0)>0 and not route.get("scheduler_other",0))

    def run(suite,label,names,n,trial):
        global recording
        forced=suite=="mixed"
        trace.clear();steps.clear();request_ids.clear()
        before=metrics();start=time.monotonic()
        params=SamplingParams(temperature=0,max_tokens=n,logprobs=20,seed=0,
            **({"min_tokens":n,"ignore_eos":True} if forced else {}))
        recording=True
        try:
            got=llm.generate([{"prompt_token_ids":prompts[k]} for k in names],params,use_tqdm=False)
            torch.cuda.synchronize()
        finally:
            recording=False
        after=metrics();delta={k:after[k]-before.get(k,0) for k in after}
        assert len(got)==len(names)
        assert all(list(o.prompt_token_ids)==prompts[k] for o,k in zip(got,names))
        out=[output(x,n,forced) for x in got]
        route=dict(trace)
        prompt_count=sum(len(prompts[k]) for k in names)
        single=n==1 and suite=="frozen"
        one_ok=(not single or (delta.get("iterations")==1 and route.get("schedule_calls")==1
                and delta.get("iteration_tokens")==prompt_count+len(names)
                and len(steps)==1))
        nocache=all(delta.get(k,0)==0 for k in METRIC_KEYS)
        r=dict(suite=suite,condition=label,names=names,limit=n,trial=trial,
               metrics=delta,trace=route,steps=list(steps),route_ok=route_ok(route),
               one_iteration_verified=one_ok,no_cache_or_spec=nocache,elapsed=time.monotonic()-start,outputs=out)
        with records_path.open("a",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(r,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n")
        report["completed_calls"]+=1
        report["completed_by_suite"][suite]+=1
        if not r["route_ok"] or not one_ok or not nocache:report["accounting_failures"].append([suite,label,trial])
        if forced:
            print("BI_MIXED_CASE",label,"scheduler",len(steps),"mixed_gdn",route.get("gdn_mixed",0),
                  "mixed_schedule_steps",sum(any(x[1]<x[2] for x in step) and any(x[1]>=x[2] for x in step) for step in steps),flush=True)
        if report["completed_calls"]%10==0 or forced:
            save()
            print("BI_REGRESSION_PROGRESS",report["completed_calls"],532,flush=True)

    report["completed_calls"]=0
    report["completed_by_suite"]={"frozen":0,"mixed":0}
    report["accounting_failures"]=[]
    report["status"]="regression";save()
    # Run mixed coverage first so any genuinely mixed-core failure is detected
    # before spending time on the complete homogeneous regression.
    for label,names,n,trial in extra_plan:run("mixed",label,names,n,trial)
    for label,names,n,trial in plan:run("frozen",label,names,n,trial)
    report["installed_source_unchanged"]=all(
        (not (base/rel).exists()) if h["baseline"] is None else sha(base/rel)==h["baseline"]
        for rel,h in files.items()) and all(sha(base/rel)==h for rel,h in dependencies.items())
    report["records_sha256"]=sha(records_path)
    report["records_bytes"]=records_path.stat().st_size
    report["status"]="completed";save()
    print("BI_REGRESSION_DONE",report["completed_by_suite"],len(report["accounting_failures"]),flush=True)
except Exception as exc:
    report["status"]="error"
    report["error"]=type(exc).__name__+": "+str(exc)
    save()
    raise
finally:
    if llm is not None:
        try:llm.llm_engine.engine_core.shutdown()
        except Exception as exc:
            print("ENGINE_SHUTDOWN_ERROR",type(exc).__name__,flush=True)
