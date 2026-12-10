"""Scoped strict threshold selector on the accepted HC Eager 258 reference."""
import argparse,difflib,json
from pathlib import Path
import build_qwen4_bi_hc_down_candidate as hc
ROOT=hc.ROOT
POLICY=hc.POLICY
LAYER="vllm/models/qwen4_exp/nvidia/qsa_indexer.py"
OPS="vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"
HELPER="vllm/v1/qwen4_bi_qsa_threshold_safe.py"
FLAG="qwen4_sm120_bi_threshold"
SAFE_SHA="a39429d1d0ab3909054378429fd3f3df44e2caf41e7c887931891a6d431e838b"
BASE={POLICY:"83d902c33ef613f214166f1f47028aa2986f9516f549db3fe8785b66bdd25875",
      LAYER:"37bc450946c569c143afbfad0208cbfb584707d1300010740606da0ebf414526",
      OPS:"48bdf08fd86137ba5cf9121e91669d2ab2178ab9573b34d28bb1efd7db478f5e"}
sha=hc.sha
def replace(s,a,b,n=1):
    if s.count(a)!=n:raise ValueError("source anchor count: "+a[:100])
    return s.replace(a,b)
def policy(s):
    s=replace(s,"def require_config(config, global_bi):",'''def threshold_enabled(config):
    extra = getattr(config, "additional_config", None)
    return isinstance(extra, dict) and extra.get("qwen4_sm120_bi_threshold") is True


def require_config(config, global_bi):''')
    s=replace(s,'        if hc_down_enabled(config):\n            raise ValueError("HC down tile requires the main Qwen4 BI opt-in")',
              '        if hc_down_enabled(config) or threshold_enabled(config):\n            raise ValueError("HC down/threshold requires the main Qwen4 BI opt-in")')
    s=replace(s,'    if hc_down_enabled(config):\n        if not (','''    if threshold_enabled(config) and not hc_down_enabled(config):
        raise ValueError("Experimental threshold requires bounded HC down 258")
    if hc_down_enabled(config):
        if not (''')
    return s
def layer(s):
    s=replace(s,'        self._qwen4_sm120_bi_long = self._qwen4_sm120_bi and long_indexer_enabled(vllm_config)',
              '''        self._qwen4_sm120_bi_long = self._qwen4_sm120_bi and long_indexer_enabled(vllm_config)
        from vllm.v1.qwen4_bi import threshold_enabled, require_config

        self._qwen4_sm120_bi_threshold = threshold_enabled(vllm_config)
        if self._qwen4_sm120_bi_threshold and not (
            require_config(vllm_config, envs.VLLM_BATCH_INVARIANT)
            and self._qwen4_sm120_bi_long
        ):
            raise ValueError("Unsupported Qwen4 threshold indexer configuration")''')
    return replace(s,'                bi_canonical=self._qwen4_sm120_bi_long,','                bi_canonical=self._qwen4_sm120_bi_long,\n                bi_threshold=self._qwen4_sm120_bi_threshold,',2)
def ops(s):
    s=replace(s,'    bi_canonical: bool = False,','    bi_canonical: bool = False,\n    bi_threshold: bool = False,',3)
    s=replace(s,'    if bi_canonical:\n        if (','''    if bi_threshold and not bi_canonical:
        raise ValueError("Threshold requires canonical Qwen4 BI")
    if bi_canonical:
        if (''')
    s=replace(s,'        from vllm.v1.qwen4_bi_qsa_topk import canonical_qsa_topk','''        if bi_threshold:
            if logits.shape[0] > 258:
                raise ValueError("Unsupported Qwen4 threshold row count")
            from vllm.v1.qwen4_bi_qsa_threshold_safe import strict_select

            strict_select(logits, visible_blocks, block_indices)
            return
        from vllm.v1.qwen4_bi_qsa_topk import canonical_qsa_topk''')
    s=replace(s,'    if bi_canonical and (','''    if bi_threshold and (not bi_canonical or q.shape[0] > 258):
        raise ValueError("Unsupported Qwen4 threshold geometry")
    if bi_canonical and (''',2)
    s=replace(s,'bi_canonical=bi_canonical,','bi_canonical=bi_canonical,\n        bi_threshold=bi_threshold,',2)
    s=replace(s,'            bi_canonical=bi_canonical,\n        bi_threshold=bi_threshold,','            bi_canonical=bi_canonical,\n            bi_threshold=bi_threshold,')
    return s
def build(output,patch_path=None):
    m=hc.build(output);diff=[]
    assert len(m["files"])==14
    for n,fn in ((POLICY,policy),(LAYER,layer),(OPS,ops)):
        p=output/n;raw=p.read_bytes()
        if sha(raw)!=BASE[n]:raise ValueError("base hash "+n)
        old=raw.decode("utf8");new=fn(old);compile(new,n,"exec")
        p.write_bytes(new.encode());m["files"][n]["candidate"]=sha(p.read_bytes())
        diff.extend(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),fromfile="a/"+n,tofile="b/"+n))
    p=ROOT/"prototypes"/HELPER;raw=p.read_bytes();assert sha(raw)==SAFE_SHA
    compile(raw,HELPER,"exec");(output/HELPER).write_bytes(raw)
    m["files"][HELPER]=dict(baseline=None,candidate=SAFE_SHA)
    diff.extend(difflib.unified_diff([],raw.decode().splitlines(keepends=True),fromfile="/dev/null",tofile="b/"+HELPER))
    m["scope"]="experimental HC Eager 258 strict threshold; separate full-model gate required"
    (output/"manifest.json").write_bytes((json.dumps(m,indent=2)+"\n").encode())
    if patch_path:patch_path.write_bytes("".join(diff).encode())
    return m
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--patch",type=Path);p.add_argument("--zip",type=Path);a=p.parse_args()
    assert not a.output.exists()
    m=build(a.output,a.patch)
    if a.zip:hc.archive(a.output,a.zip);print("ARCHIVE_SHA",sha(a.zip.read_bytes()))
    for n in (POLICY,LAYER,OPS,HELPER):print(n,m["files"][n]["candidate"])
