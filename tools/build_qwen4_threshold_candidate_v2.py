"""Repair the missing indexer envs import; preserve the original failed overlay."""
import argparse,builtins,difflib,json,symtable
from pathlib import Path
import build_qwen4_threshold_candidate as old
ROOT=old.ROOT
POLICY,LAYER,OPS,HELPER=old.POLICY,old.LAYER,old.OPS,old.HELPER
FLAG=old.FLAG
sha=old.sha
BASE_LAYER="6acbfc336f6002b2fc0d51a4c8015f68caa69b89eb80167e2585b66611d99798"

def unresolved(source):
    table=symtable.symtable(source,"<candidate>","exec")
    known={s.get_name() for s in table.get_symbols() if s.is_imported() or s.is_assigned() or s.is_namespace()}
    known.update(dir(builtins))
    known.update(("__name__","__file__","__package__","__spec__","__loader__","__builtins__","__annotations__"))
    missing=set()
    def walk(t):
        for s in t.get_symbols():
            if s.is_global() and s.is_referenced() and s.get_name() not in known:
                missing.add(s.get_name())
        for child in t.get_children():walk(child)
    walk(table)
    return missing

def build(output,patch_path=None):
    m=old.build(output)
    p=output/LAYER;raw=p.read_bytes()
    assert sha(raw)==BASE_LAYER
    previous=raw.decode("utf8")
    fixed=old.replace(previous,"from vllm.config import VllmConfig","import vllm.envs as envs\nfrom vllm.config import VllmConfig")
    compile(fixed,LAYER,"exec")
    assert "envs" in unresolved(previous) and "envs" not in unresolved(fixed)
    # No introduced unresolved globals relative to the accepted parent, for
    # every modified source. This is not a full Python linter or runtime proof.
    p.write_bytes(fixed.encode());m["files"][LAYER]["candidate"]=sha(p.read_bytes())
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        ref=Path(t)/"reference";old.hc.build(ref)
        for rel in (POLICY,LAYER,OPS):
            assert not unresolved((output/rel).read_text(encoding="utf8"))-unresolved((ref/rel).read_text(encoding="utf8")),rel
        assert not unresolved((output/HELPER).read_text(encoding="utf8"))
    m["scope"]="experimental HC Eager 258 strict threshold; repaired indexer import; full model gate pending"
    (output/"manifest.json").write_bytes((json.dumps(m,indent=2)+"\n").encode())
    if patch_path:patch_path.write_bytes("".join(difflib.unified_diff(previous.splitlines(keepends=True),fixed.splitlines(keepends=True),fromfile="a/"+LAYER,tofile="b/"+LAYER)).encode())
    return m

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--patch",type=Path);p.add_argument("--zip",type=Path);a=p.parse_args()
    assert not a.output.exists()
    m=build(a.output,a.patch)
    if a.zip:old.hc.archive(a.output,a.zip);print("ARCHIVE_SHA",sha(a.zip.read_bytes()))
    print("LAYER_SHA",m["files"][LAYER]["candidate"])
