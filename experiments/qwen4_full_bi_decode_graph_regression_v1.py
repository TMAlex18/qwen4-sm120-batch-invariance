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
                  TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                  VLLM_USE_BREAKABLE_CUDAGRAPH="0")
root = Path("/content/Qwen4-35B-A3B")
assert len(list(root.glob("*.safetensors"))) == 33
assert (root / "tokenizer-compat").is_dir()
lock = json.loads(Path("/content/g4-restore-stage/g4-sm120-runtime/model-lock.json").read_bytes())
assert lock["repo"] == "Qwen/Qwen4-35B-A3B"
assert lock["revision"] == "849378c8db0d4537b7c6731738147378729d8920"
assert len(lock["files"]) == 54
assert all((root / x["path"]).is_file() and (root / x["path"]).stat().st_size == x["bytes"] for x in lock["files"])

report = dict(scope="real checkpoint V5 complete 583-call decode-only graph regression; exact V4 Eager references; Top-20 only",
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
    graph_sources={
        "vllm/config/vllm.py":"910c955ad2e3790a9ffa35f66f082a7c1e5494e42810417554cb9e5b1211bbd0",
        "vllm/config/compilation.py":"b01afa1c56d8e5c427e4423babd7640dd202a69dd084f4acdd1b010e30c86740",
        "vllm/v1/worker/gpu/model_runner.py":"6bf1ce97129055d0921ec5d232c29da25971e9d78c42242ae1b8cf7bcb43f331",
        "vllm/v1/worker/gpu/cudagraph_utils.py":"ea3a11353d004baa278570a4bebb9d9ed543d867df9a8d0bba1610500a0c457d",
    }
    assert all(sha(base/rel)==h for rel,h in graph_sources.items())
    report["graph_sources"]=graph_sources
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
    replays=[]
    captures=[]
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    old_capture=ModelCudaGraphManager.capture
    old_replay=ModelCudaGraphManager.run_fullgraph
    def descriptor(d):
        return dict(mode=d.cg_mode.name,tokens=d.num_tokens,requests=d.num_reqs,uniform=d.uniform_token_count,ubatches=d.num_ubatches)
    def capture(self,*args,**kwargs):
        result=old_capture(self,*args,**kwargs)
        ds=sorted((descriptor(d) for d in self.graphs),key=lambda d:d["tokens"])
        if ds:
            captures.append(ds)
            print("MODEL_GRAPH_CAPTURE",json.dumps(ds),flush=True)
        return result
    def replay(self,desc):
        d=descriptor(desc)
        if recording:
            assert steps and desc in self.graphs
            step=steps[-1]
            assert step and all(p>=q and n==1 for _,p,q,n in step),"Unexpected non-decode graph replay"
            assert d==dict(mode="FULL",tokens=len(step),requests=len(step),uniform=1,ubatches=1),"Unexpected padding/shape"
            assert not replays or replays[-1]["step"]<len(steps)-1
        result=old_replay(self,desc)
        if recording:replays.append(dict(step=len(steps)-1,**d))
        return result
    ModelCudaGraphManager.capture=capture
    ModelCudaGraphManager.run_fullgraph=replay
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
                enforce_eager=False,kernel_config={"enable_flashinfer_autotune":False},
                compilation_config={"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY",
                    "prefill_cudagraph_capture_token_sizes":[],"decode_cudagraph_capture_request_sizes":[1,2,3,4]},
                additional_config={"qwen4_sm120_bi":True,"qwen4_sm120_bi_long_context":True,"qwen4_sm120_bi_decode_graph":True,"gdn_prefill_backend":"triton"},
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
    assert str(c.compilation_config.cudagraph_mode).split(".")[-1]=="FULL_DECODE_ONLY"
    assert policy.require_execution_mode(c) and not c.compilation_config.use_breakable_cudagraph
    assert captures and captures[-1]==[dict(mode="FULL",tokens=i,requests=i,uniform=1,ubatches=1) for i in (1,2,3,4)],captures
    report["captured_graphs"]=captures[-1]
    report["capture_observations"]=captures
    assert c.speculative_config is None and not c.cache_config.enable_prefix_caching
    report["actual_config"]=dict(
        architecture=c.model_config.architecture, text_config=type(c.model_config.hf_text_config).__name__,
        moe_backend=str(c.kernel_config.moe_backend),gdn_prefill_backend=c.additional_config["gdn_prefill_backend"],
        graph=str(c.compilation_config.cudagraph_mode),max_num_batched_tokens=c.scheduler_config.max_num_batched_tokens,
        max_model_len=c.model_config.max_model_len,long_context_optin=c.additional_config["qwen4_sm120_bi_long_context"],
        decode_graph_optin=c.additional_config["qwen4_sm120_bi_decode_graph"],
        compilation_mode=int(c.compilation_config.mode),prefill_capture_sizes=c.compilation_config.prefill_cudagraph_capture_token_sizes,
        decode_capture_sizes=c.compilation_config.decode_cudagraph_capture_request_sizes,
        breakable_graph=c.compilation_config.use_breakable_cudagraph,
        async_scheduling=c.scheduler_config.async_scheduling, prefix_caching=c.cache_config.enable_prefix_caching,
        speculative_config=None, mamba_cache_dtype=c.cache_config.mamba_cache_dtype,
        mamba_ssm_cache_dtype=c.cache_config.mamba_ssm_cache_dtype)
    report["load_seconds"]=time.monotonic()-started
    report["status"]="running";save()
    print("BI_ENGINE_READY",json.dumps(report["actual_config"]),flush=True)

    plan_path=Path(sys.argv[4])
    assert sha(plan_path)=="5ddb2cfdb9ffa631c6bc35c2e99cdce9f75359ddde4187e72f4edc1a025e5f72"
    workload=json.loads(plan_path.read_bytes())
    assert workload["schema"]==1
    assert workload["eager_plan_sha256"]=="d36d2ad57598df5da159d83b8bf308f95a45e865dfa056aaf31d64cd5b892907"
    assert workload["eager_records_sha256"]=="a450687c5c8b2bc86fd7933847dac3b9e5439c9c8fd5055babce8971f9ca6df8"
    prompts=workload["prompts"];plan=workload["calls"]
    assert len(plan)==583 and sum(len(x["names"]) for x in plan)==1162
    report["plan_sha256"]=sha(plan_path)
    report["prompt_lengths"]={k:len(v) for k,v in prompts.items()}
    report["prompt_sha256"]={k:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest() for k,v in prompts.items()}
    report["plan_count"]=len(plan)
    report["completed_by_suite"]={"long":0,"mixed":0,"frozen":0}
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
    def fingerprint(o):
        def encode(d):
            return (json.dumps(d,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n").encode()
        top=[[[int(k),float(v).hex()] for k,v in sorted(d.items(),key=lambda p:int(p[0]))] for d in o["top"]]
        return dict(ids_sha256=hashlib.sha256(encode(o["ids"])).hexdigest(),
                    output_sha256=hashlib.sha256(encode([o["ids"],o["finish"],top])).hexdigest())
    def route_ok(r):
        ids=[x["step"] for x in replays]
        expected=[i for i,s in enumerate(steps) if s and all(p>=q and n==1 for _,p,q,n in s)]
        eager=[s for i,s in enumerate(steps) if i not in set(ids)]
        n=len(eager)
        scheduled=sum(x[3] for step in eager for x in step)
        competitive=sum((p+t+1)//4>512 for step in eager for _,p,_,size in step for t in range(size))
        max_visible=max(((p+size)//4 for step in eager for _,p,_,size in step),default=0)
        return (n>0 and ids==expected and r.get("schedule_calls")==len(steps) and not r.get("scheduler_other",0)
            and r.get("gdn_calls")==r.get("gdn_candidate")==r.get("fixed_norm_calls")==30*n
            and r.get("indexer_calls")==r.get("indexer_candidate")==10*n
            and r.get("ple_calls")==r.get("ple_candidate")==n
            and r.get("qsa_calls",0)>0 and r.get("qsa_calls")==r.get("qsa_fixed2")
            and r.get("canonical_calls",0)>0 and r.get("canonical_rows")==10*scheduled
            and r.get("competitive_rows",0)==10*competitive
            and r.get("max_visible_groups",0)==max_visible)
    report["completed_calls"]=0
    report["accounting_failures"]=[]
    report["summary"]={"comparisons":0,"token_exact":0,"output_exact":0}
    report["failed"]=[]
    report["status"]="regression"
    save()
    replay_widths=collections.Counter()
    for call in plan:
        suite=call["suite"];label=call["condition"];names=call["names"];n=call["limit"];trial=call["trial"]
        forced=call["forced"]
        trace.clear();steps.clear();request_ids.clear();replays.clear()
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
        outputs=[output(o,n,forced) for o in got];route=dict(trace)
        nocache=all(delta.get(k,0)==0 for k in METRIC_KEYS)
        single=suite=="frozen" and n==1
        one=(not single or (delta.get("iterations")==1 and route.get("schedule_calls")==1
            and delta.get("iteration_tokens")==sum(len(prompts[k]) for k in names)+len(names) and len(steps)==1))
        ok=route_ok(route)
        checks=[]
        for k,o,ref in zip(names,outputs,call["expected"]):
            h=fingerprint(o)
            checks.append(dict(name=k,token_exact=h["ids_sha256"]==ref["ids_sha256"],output_exact=h["output_sha256"]==ref["output_sha256"]))
        report["summary"]["comparisons"]+=len(names)
        report["summary"]["token_exact"]+=sum(x["token_exact"] for x in checks)
        report["summary"]["output_exact"]+=sum(x["output_exact"] for x in checks)
        report["failed"].extend([[label,trial,x["name"]] for x in checks if not x["output_exact"]])
        row={k:v for k,v in call.items() if k!="expected"}
        row.update(metrics=delta,trace=route,steps=list(steps),graph_replays=list(replays),route_ok=ok,no_cache_or_spec=nocache,
                   one_iteration_verified=one,outputs=outputs,checks=checks,elapsed=time.monotonic()-start)
        with records_path.open("a",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(row,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n")
        if not ok or not nocache or not one:report["accounting_failures"].append([suite,label,trial])
        replay_widths.update(x["tokens"] for x in replays)
        report["replay_widths"]={str(k):v for k,v in sorted(replay_widths.items())}
        report["completed_calls"]+=1;report["completed_by_suite"][suite]+=1
        if suite=="long" or report["completed_calls"]%10==0 or not ok or not all(x["output_exact"] for x in checks):
            save()
            print("GRAPH_REGRESSION_CASE",suite,label,trial,"exact",sum(x["output_exact"] for x in checks),"/",len(names),
                  "steps",len(steps),"replays",len(replays),"route",ok,"completed",report["completed_calls"],583,flush=True)
    report["installed_source_unchanged"]=all(
        (not (base/rel).exists()) if h["baseline"] is None else sha(base/rel)==h["baseline"]
        for rel,h in files.items()) and all(sha(base/rel)==h for rel,h in dependencies.items()) and all(sha(base/rel)==h for rel,h in graph_sources.items())
    report["records_sha256"]=sha(records_path);report["records_bytes"]=records_path.stat().st_size
    report["status"]="completed"
    report["pass_gate"]=(report["completed_calls"]==len(plan) and not report["accounting_failures"]
        and report["summary"]["output_exact"]==report["summary"]["comparisons"]==1162
        and set(replay_widths)=={1,2,3,4} and report["installed_source_unchanged"])
    save();print("GRAPH_REGRESSION_DONE",report["summary"],report["replay_widths"],report["pass_gate"],flush=True)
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
