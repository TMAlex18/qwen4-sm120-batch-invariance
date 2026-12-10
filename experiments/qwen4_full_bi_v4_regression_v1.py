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
assert len(files) == 13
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

report = dict(scope="real checkpoint V4 frozen short-context and diverse 16K long-generation regression; Top-20 only",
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
    from vllm.v1 import qwen4_bi as policy, qwen4_bi_gdn_norm as norm, qwen4_bi_qsa_topk as canonical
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
    old_canonical=canonical.canonical_qsa_topk
    def observed_canonical(logits,visible,indices,block_topk=512):
        if recording:
            trace["canonical_calls"]+=1
            trace["canonical_rows"]+=logits.shape[0]
            trace["competitive_rows"]+=int((visible>512).sum().item())
            trace["max_visible_groups"]=max(trace["max_visible_groups"],int(visible.max().item()))
        return old_canonical(logits,visible,indices,block_topk)
    canonical.canonical_qsa_topk=observed_canonical
    old_qsa=qsa_ops.qsa_sparse_paged_attention
    old_core=gdn.QwenGatedDeltaNetAttention._forward_core
    old_schedule=sched.Scheduler.schedule
    old_indexer=indexer.QSAIndexer.forward
    old_ple=ple.Qwen4ExpPLELayer._short_conv_dilated_dispatch
    def observed_indexer(self,*args,**kwargs):
        if recording and self._metadata() is not None:
            trace["indexer_calls"]+=1
            if (self._qwen4_sm120_bi and self._qwen4_sm120_bi_long and kwargs["attn"].use_fused_qsa_prepare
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
                language_model_only=True,gpu_memory_utilization=.94,max_model_len=16384,
                max_num_seqs=4,max_num_batched_tokens=256,enable_chunked_prefill=True,
                long_prefill_token_threshold=128,async_scheduling=False,
                enable_prefix_caching=False,kv_cache_dtype="bfloat16",
                mamba_cache_dtype="bfloat16",mamba_ssm_cache_dtype="float32",
                attention_config={"indexer_kv_dtype":"fp8"},
                enforce_eager=True,kernel_config={"enable_flashinfer_autotune":False},
                additional_config={"qwen4_sm120_bi":True,"qwen4_sm120_bi_long_context":True,"gdn_prefill_backend":"triton"},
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
    assert require_indexer_config(c) and c.model_config.max_model_len==16384 and c.additional_config["qwen4_sm120_bi_long_context"] is True
    assert str(c.compilation_config.cudagraph_mode).split(".")[-1]=="NONE"
    assert c.speculative_config is None and not c.cache_config.enable_prefix_caching
    report["actual_config"]=dict(
        architecture=c.model_config.architecture, text_config=type(c.model_config.hf_text_config).__name__,
        moe_backend=str(c.kernel_config.moe_backend),gdn_prefill_backend=c.additional_config["gdn_prefill_backend"],
        graph=str(c.compilation_config.cudagraph_mode),max_num_batched_tokens=c.scheduler_config.max_num_batched_tokens,
        max_model_len=c.model_config.max_model_len,long_context_optin=c.additional_config["qwen4_sm120_bi_long_context"],
        async_scheduling=c.scheduler_config.async_scheduling, prefix_caching=c.cache_config.enable_prefix_caching,
        speculative_config=None, mamba_cache_dtype=c.cache_config.mamba_cache_dtype,
        mamba_ssm_cache_dtype=c.cache_config.mamba_ssm_cache_dtype)
    report["load_seconds"]=time.monotonic()-started
    report["status"]="running";save()
    print("BI_ENGINE_READY",json.dumps(report["actual_config"]),flush=True)

    plan_path=Path(sys.argv[4])
    plan_raw=plan_path.read_bytes()
    assert sha(plan_path)=="d36d2ad57598df5da159d83b8bf308f95a45e865dfa056aaf31d64cd5b892907"
    workload=json.loads(plan_raw)
    assert workload["schema"]==1 and workload["case_sha256"]==sha(cases_path)
    prompts=workload["prompts"];plan=workload["calls"]
    assert len(plan)==583 and collections.Counter(x["suite"] for x in plan)=={"long":51,"mixed":18,"frozen":514}
    assert all(1<=len(r["names"])<=4 and all(len(prompts[k])+r["limit"]<=16384 for k in r["names"]) for r in plan)
    report["plan_sha256"]=sha(plan_path)
    report["prompt_lengths"]={k:len(v) for k,v in prompts.items()}
    report["prompt_sha256"]={k:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest() for k,v in prompts.items()}
    report["plan_counts"]={"long":51,"mixed":18,"frozen":514}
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
            assert len(t)>=20 and token in t
            d={str(int(k)):float(v.logprob) for k,v in t.items()}
            assert all(math.isfinite(v) for v in d.values())
            top.append(d)
        return dict(ids=list(x.token_ids),top=top,finish=x.finish_reason,text=x.text)

    def exact(a,b):
        return a["ids"]==b["ids"] and a["finish"]==b["finish"] and len(a["top"])==len(b["top"]) and all(
            x.keys()==y.keys() and all(struct.pack("!d",v)==struct.pack("!d",y[k]) for k,v in x.items())
            for x,y in zip(a["top"],b["top"]))

    def route_ok(r):
        n=len(steps)
        scheduled=sum(x[3] for step in steps for x in step)
        competitive=sum((p+t+1)//4>512 for step in steps for _,p,_,size in step for t in range(size))
        max_visible=max((p+size)//4 for step in steps for _,p,_,size in step)
        return (n>0 and r.get("schedule_calls")==n and not r.get("scheduler_other",0)
            and r.get("gdn_calls")==r.get("gdn_candidate")==r.get("fixed_norm_calls")==30*n
            and r.get("indexer_calls")==r.get("indexer_candidate")==10*n
            and r.get("ple_calls")==r.get("ple_candidate")==n
            and r.get("qsa_calls",0)>0 and r.get("qsa_calls")==r.get("qsa_fixed2")
            and r.get("canonical_calls",0)>0 and r.get("canonical_rows")==10*scheduled
            and r.get("competitive_rows",0)==10*competitive
            and r.get("max_visible_groups",0)==max_visible)

    report["completed_calls"]=0
    report["completed_by_suite"]={"long":0,"mixed":0,"frozen":0}
    report["accounting_failures"]=[]
    report["long_summary"]={"comparisons":0,"token_exact":0,"output_exact":0}
    report["long_failed"]=[]
    report["status"]="regression"
    refs={}
    save()
    for call in plan:
        suite=call["suite"];label=call["condition"];names=call["names"];n=call["limit"];trial=call["trial"]
        forced=call["forced"];is_ref=call["reference"]
        trace.clear();steps.clear();request_ids.clear()
        before=metrics();start=time.monotonic()
        sp=SamplingParams(temperature=0,max_tokens=n,logprobs=20,seed=0,
            **({"min_tokens":n,"ignore_eos":True} if forced else {}))
        recording=True
        try:
            got=llm.generate([{"prompt_token_ids":prompts[k]} for k in names],sp,use_tqdm=False)
            torch.cuda.synchronize()
        finally:recording=False
        assert len(got)==len(names) and all(list(o.prompt_token_ids)==prompts[k] for o,k in zip(got,names))
        after=metrics();delta={k:after[k]-before.get(k,0) for k in after}
        outputs=[output(o,n,forced) for o in got]
        route=dict(trace)
        nocache=all(delta.get(k,0)==0 for k in METRIC_KEYS)
        single=suite=="frozen" and n==1
        one=(not single or (delta.get("iterations")==1 and route.get("schedule_calls")==1
            and delta.get("iteration_tokens")==sum(len(prompts[k]) for k in names)+len(names) and len(steps)==1))
        ok=route_ok(route)
        checks=[]
        if suite=="long":
            if is_ref:
                assert len(names)==1 and names[0] not in refs
                refs[names[0]]=outputs[0]
            checks=[dict(name=k,token_exact=o["ids"]==refs[k]["ids"],output_exact=exact(o,refs[k])) for k,o in zip(names,outputs)]
            if not is_ref:
                report["long_summary"]["comparisons"]+=len(names)
                report["long_summary"]["token_exact"]+=sum(x["token_exact"] for x in checks)
                report["long_summary"]["output_exact"]+=sum(x["output_exact"] for x in checks)
                report["long_failed"].extend([[label,trial,x["name"]] for x in checks if not x["output_exact"]])
        row=dict(**call,metrics=delta,trace=route,steps=list(steps),route_ok=ok,no_cache_or_spec=nocache,
                 one_iteration_verified=one,outputs=outputs,checks=checks,elapsed=time.monotonic()-start)
        with records_path.open("a",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(row,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n")
        if not ok or not nocache or not one:report["accounting_failures"].append([suite,label,trial])
        report["completed_calls"]+=1
        report["completed_by_suite"][suite]+=1
        if suite=="long":
            print("V4_LONG_CASE",label,trial,"exact",sum(x["output_exact"] for x in checks),"/",len(names),
                  "steps",len(steps),"mixed_gdn",route.get("gdn_mixed",0),"competitive_rows",route.get("competitive_rows",0),"route",ok,flush=True)
        if suite=="long" or report["completed_calls"]%10==0:
            save();print("V4_REGRESSION_PROGRESS",report["completed_calls"],583,flush=True)
    report["installed_source_unchanged"]=all(
        (not (base/rel).exists()) if h["baseline"] is None else sha(base/rel)==h["baseline"]
        for rel,h in files.items()) and all(sha(base/rel)==h for rel,h in dependencies.items())
    report["records_sha256"]=sha(records_path);report["records_bytes"]=records_path.stat().st_size
    report["status"]="completed"
    report["worker_long_gate"]=(report["completed_calls"]==len(plan) and not report["accounting_failures"]
                         and report["long_summary"]["output_exact"]==report["long_summary"]["comparisons"]==88
                         and report["installed_source_unchanged"])
    save();print("V4_REGRESSION_DONE",report["completed_by_suite"],report["long_summary"],report["worker_long_gate"],flush=True)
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
