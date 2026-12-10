"""Validate the process-local GDN integration probe (no complete engine)."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PROBE_SHA="70448ea548f09198e6039250739953228b43a93601a8c7d1c0b48ef54017c0fc"
FIXTURE_SHA="69ac07b2d8edbcededb68e0f1d8c6baf109211ffa85850bd89e3ec15fb12455a"
GUARDS={"non_opt_in_rejected","scheduler_policy_linked","new_single_token_prefill","resumed_single","misaligned_resume"}
EXPECTED={
 "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py":("7c174c46867216771c1d05eee0c49358f295bb662850e518a42ec5e4030032b1","cde5b072e28a166a5c0613d00fd3a827e6cd31c37d3dd8dc983e8dd3c5837b99"),
 "vllm/v1/attention/backends/gdn_attn.py":("7d21df1536efe8cf88bde2757f6cb1d8e87c666cedd030db50532eb1c1bbe91e","9e1cd19e8252683b6ea53f00629d0f1d11be58bd8d92772966710fb98d6687b8"),
 "vllm/v1/attention/selector.py":("b0a898629f620e52f6195aecd56787c22fb79f1dbf7062188edbbb3812030081","d2bcb62b0bddbc0d54669b58218a9d5d466d2ae96c0f16a705f1f37cf71f7437"),
 "vllm/v1/core/sched/scheduler.py":("7b5133b17505030b2e06d97a2716beef4f3d75a9cc180f78657a78fbe9045078","2c594bc1ebd474189f65a4c5fd44c50d6c75e191dacdca60bd3f67785d6b32bb"),
 "vllm/v1/qwen4_bi.py":(None,"fbc4e4cfa7b5ae8889e32865c24a0e4b2695725e45a6777b5f60553220e49c02"),
}
def require(ok,msg):
    if not ok:raise ValueError(msg)
def validate(doc):
    require("error" not in doc,"worker error")
    require(doc["probe_sha256"]==PROBE_SHA and doc["fixture_sha256"]==FIXTURE_SHA,"probe/fixture hash mismatch")
    require(doc["capability"]==[12,0] and "RTX PRO 6000" in doc["device"],"hardware")
    require(doc["overlay"]=={k:{"baseline":a,"candidate":b} for k,(a,b) in EXPECTED.items()},"overlay hash mismatch")
    require(doc["installed_source_unchanged"] is True,"source integrity")
    require(set(doc["guard_checks"])==GUARDS and all(v is True for v in doc["guard_checks"].values()),"guard coverage")
    expected=[]
    for group,order in (("decode",[0,1]),("prefill",[2,3]),("mixed",[0,1,2,3])):
        for condition in ("batch","repeat","reordered","relocated","strided_SD","companions_changed"):
            ids=order[:1] if condition=="companions_changed" else (
                ([1,0,3,2] if group=="mixed" else list(reversed(order))) if condition=="reordered" else order)
            expected.extend((group,condition,i) for i in ids)
    rows=doc["rows"]
    require(expected==[(r["group"],r["condition"],r["request"]) for r in rows],"row coverage")
    for r in rows:
        require(r["slots_untouched"] is True,"cache corruption")
        require(set(r["checks"])=={"output","recurrent_state","conv_state"},"field coverage")
        for k,d in r["checks"].items():
            require(d["exact"] is True and d["finite"] is True and d["rel_l2"]==0.0,"nonexact "+k)
    require(doc["pass_gate"] is True,"reported gate failed")
    return {"exact_rows":len(rows),"exact_tensor_checks":3*len(rows),"guard_checks":len(GUARDS),"pass_gate":True}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path);a=p.parse_args()
    try:print(json.dumps(validate(json.loads(a.report.read_bytes())),indent=2))
    except (ValueError,KeyError,TypeError,OSError) as exc:p.exit(1,"INVALID REPORT: "+str(exc)+"\n")
