"""V5 experimental decode-only CUDA Graph opt-in layered on V4.

Only the policy guard changes. No new kernel or global capability override.
The separate flag permits FULL_DECODE_ONLY, compilation NONE and exact
request capture sizes 1/2/3/4 on the existing long-context configuration.
"""
import argparse
import difflib
import json
from pathlib import Path

import build_qwen4_bi_long_candidate as prior

ROOT=prior.ROOT
REL="vllm/v1/qwen4_bi.py"
PINNED="fbc4e4cfa7b5ae8889e32865c24a0e4b2695725e45a6777b5f60553220e49c02"
sha=prior.sha
once=prior.once

def transform(s):
    s=once(s,"def require_config(config, global_bi):",
        """def decode_graph_enabled(config):
    extra=getattr(config, "additional_config", None)
    return isinstance(extra,dict) and extra.get("qwen4_sm120_bi_decode_graph") is True


def require_execution_mode(config):
    model=config.model_config
    if not decode_graph_enabled(config):
        return model.enforce_eager
    compilation=config.compilation_config
    sched=config.scheduler_config
    return (
        not model.enforce_eager
        and config.additional_config.get("qwen4_sm120_bi_long_context") is True
        and str(compilation.cudagraph_mode).split(".")[-1]=="FULL_DECODE_ONLY"
        and int(compilation.mode)==0
        and compilation.prefill_cudagraph_capture_token_sizes==[]
        and compilation.decode_cudagraph_capture_request_sizes==[1,2,3,4]
        and sched.max_num_seqs==4
        and sched.max_num_batched_tokens==256
        and sched.long_prefill_token_threshold==128
        and 1<=model.max_model_len<=16384
    )


def require_config(config, global_bi):""")
    s=once(s,"    if not enabled(config):\n        return False",
        """    if not enabled(config):
        if decode_graph_enabled(config):
            raise ValueError("Decode graph requires the main Qwen4 BI opt-in")
        return False""")
    s=once(s,'        (model.enforce_eager, "Eager mode is required"),',
        '        (require_execution_mode(config), "Eager or explicitly opted-in bounded FULL_DECODE_ONLY is required"),')
    return s

def build(output,patch_path=None):
    manifest=prior.build(output)
    p=output/REL
    raw=p.read_bytes()
    if sha(raw)!=PINNED:raise ValueError("V4 policy digest mismatch")
    old=raw.decode("utf-8")
    new=transform(old)
    compile(new,REL,"exec")
    p.write_bytes(new.encode("utf-8"))
    manifest["files"][REL]["candidate"]=sha(p.read_bytes())
    manifest["scope"]="experimental V5: separate decode-only CUDA Graph opt-in; otherwise V4"
    (output/"manifest.json").write_bytes((json.dumps(manifest,indent=2)+"\n").encode())
    if patch_path is not None:
        patch_path.write_bytes("".join(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),
            fromfile="a/"+REL,tofile="b/"+REL)).encode())
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path);p.add_argument("--patch",type=Path);a=p.parse_args()
    print(json.dumps(build(a.output,a.patch),indent=2))
