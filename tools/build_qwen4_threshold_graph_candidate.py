"""Policy-only Graph extension of the accepted strict Eager overlay."""
import argparse,difflib,json,tempfile
from pathlib import Path
import build_qwen4_threshold_candidate_v2 as eager
import build_qwen4_hc_down_graph_candidate as hc_graph
ROOT=eager.ROOT
REL=eager.POLICY
sha=eager.sha
PINNED="b0edfa3024080204460bc838bad717d9fe752309499500ce751205c7cbaecab3"
HC_GRAPH_SHA="a4ed2542636ade6835bab28e117f7798f44c9990f092e34d7aae312283a0597c"
def build(output,patch_path=None):
    m=eager.build(output);p=output/REL;raw=p.read_bytes()
    assert sha(raw)==PINNED
    with tempfile.TemporaryDirectory() as t:
        r=Path(t)/"hcgraph";hc_graph.build(r)
        source=(r/REL).read_bytes();assert sha(source)==HC_GRAPH_SHA
    # Compose the accepted HC Graph policy and the existing threshold guards.
    s=source.decode("utf8")
    s=eager.old.replace(s,"def require_config(config, global_bi):",'''def threshold_enabled(config):
    extra = getattr(config, "additional_config", None)
    return isinstance(extra, dict) and extra.get("qwen4_sm120_bi_threshold") is True


def require_config(config, global_bi):''')
    s=eager.old.replace(s,"if hc_down_enabled(config) or decode_graph_enabled(config):",
                         "if hc_down_enabled(config) or decode_graph_enabled(config) or threshold_enabled(config):")
    s=eager.old.replace(s,'    if hc_down_enabled(config):\n        if not (','''    if threshold_enabled(config) and not hc_down_enabled(config):
        raise ValueError("Experimental threshold requires bounded HC down 258")
    if hc_down_enabled(config):
        if not (''')
    compile(s,REL,"exec");assert not eager.unresolved(s)-eager.unresolved(source.decode("utf8"))
    p.write_bytes(s.encode());m["files"][REL]["candidate"]=sha(p.read_bytes())
    m["scope"]="strict threshold HC258; exact-shape decode-only Graph candidate; full graph gate required"
    (output/"manifest.json").write_bytes((json.dumps(m,indent=2)+"\n").encode())
    if patch_path:patch_path.write_bytes("".join(difflib.unified_diff(raw.decode().splitlines(keepends=True),s.splitlines(keepends=True),fromfile="a/"+REL,tofile="b/"+REL)).encode())
    return m
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--patch",type=Path);p.add_argument("--zip",type=Path);a=p.parse_args()
    assert not a.output.exists()
    m=build(a.output,a.patch)
    if a.zip:eager.old.hc.archive(a.output,a.zip);print("ARCHIVE_SHA",sha(a.zip.read_bytes()))
    print("POLICY_SHA",m["files"][REL]["candidate"])
