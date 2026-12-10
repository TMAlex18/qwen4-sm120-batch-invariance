"""Prepare a separate HC-down + 258 decode-only Graph candidate.

Only policy changes relative to the unaccepted HC-down Eager overlay. Do not
launch until its full-model numerical and warmed performance gates pass.
"""
import argparse,difflib,json
from pathlib import Path
import build_qwen4_bi_hc_down_candidate as hc
ROOT=hc.ROOT
REL=hc.POLICY
PINNED="83d902c33ef613f214166f1f47028aa2986f9516f549db3fe8785b66bdd25875"
sha=hc.sha
once=hc.once
def transform(s):
    s=once(s,"def require_config(config, global_bi):",'''def decode_graph_enabled(config):
    extra = getattr(config, "additional_config", None)
    return isinstance(extra, dict) and extra.get("qwen4_sm120_bi_decode_graph") is True


def require_execution_mode(config):
    model = config.model_config
    if not decode_graph_enabled(config):
        return model.enforce_eager
    compilation = config.compilation_config
    sched = config.scheduler_config
    return (
        hc_down_enabled(config)
        and not model.enforce_eager
        and config.additional_config.get("qwen4_sm120_bi_long_context") is True
        and str(compilation.cudagraph_mode).split(".")[-1] == "FULL_DECODE_ONLY"
        and int(compilation.mode) == 0
        and compilation.prefill_cudagraph_capture_token_sizes == []
        and compilation.decode_cudagraph_capture_request_sizes == [1, 2, 3, 4]
        and sched.max_num_seqs == 4
        and sched.max_num_batched_tokens == 258
        and sched.max_num_scheduled_tokens in (None, 258)
        and sched.long_prefill_token_threshold == 128
        and not sched.long_prefill_token_threshold_adaptive
        and 1 <= model.max_model_len <= 16384
    )


def require_config(config, global_bi):''')
    s=once(s,'        if hc_down_enabled(config):\n            raise ValueError("HC down tile requires the main Qwen4 BI opt-in")',
        '''        if hc_down_enabled(config) or decode_graph_enabled(config):
            raise ValueError("HC down/Graph requires the main Qwen4 BI opt-in")''')
    s=once(s,'        (model.enforce_eager, "Eager mode is required"),',
        '        (require_execution_mode(config), "Eager or explicitly opted-in HC down decode Graph is required"),')
    s=once(s,'            and not config.additional_config.get("qwen4_sm120_bi_decode_graph", False)',
        '''            and (not config.additional_config.get("qwen4_sm120_bi_decode_graph", False)
                 or decode_graph_enabled(config))''')
    return s
def build(output,patch_path=None):
    manifest=hc.build(output)
    p=output/REL;raw=p.read_bytes()
    if sha(raw)!=PINNED:raise ValueError("HC Eager policy identity")
    old=raw.decode("utf8");new=transform(old);compile(new,REL,"exec")
    p.write_bytes(new.encode())
    manifest["files"][REL]["candidate"]=sha(p.read_bytes())
    manifest["scope"]="provisional HC down-only 258; exact-shape FULL_DECODE_ONLY opt-in; pending full model gates"
    (output/"manifest.json").write_bytes((json.dumps(manifest,indent=2)+"\n").encode())
    if patch_path is not None:
        patch_path.write_bytes("".join(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),fromfile="a/"+REL,tofile="b/"+REL)).encode())
    return manifest
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);p.add_argument("--patch",type=Path);p.add_argument("--zip",type=Path)
    a=p.parse_args();assert not a.output.exists()
    m=build(a.output,a.patch)
    if a.zip:hc.archive(a.output,a.zip);print("ARCHIVE_SHA",sha(a.zip.read_bytes()))
    print("POLICY_SHA",m["files"][REL]["candidate"])
