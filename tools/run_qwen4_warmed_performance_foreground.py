"""Stage/recover one foreground performance arm on an explicitly restored G4.

Run with the local colab-cli Python environment. No GPU allocation, login
automation or silent retry. A recovered arm is never relaunched.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
import qwen4_warmed_performance_foreground_v2 as fg
import check_qwen4_warmed_performance as checker

STAGE="/content/g4-restore-stage/"
BASE="/content/qwen4-tools/baseline/"
PROBE=ROOT/"experiments/qwen4_warmed_performance_v1.py"
PLAN=ROOT/"benchmarks/full-model-bi/qwen4_warmed_performance_plan_v1.json"
RUNNER=ROOT/"experiments/qwen4_warmed_performance_foreground_v2.py"
ARCHIVES={
    4:ROOT/"artifacts/qwen4-full-bi-long-smoke-v1/qwen4-full-bi-overlay-v4.zip",
    5:ROOT/"artifacts/qwen4-decode-graph-smoke-v1/qwen4-full-bi-overlay-v5.zip",
}
def verify_local_inputs():
    assert fg.sha(PROBE)==fg.PROBE_SHA and fg.sha(PLAN)==fg.PLAN_SHA
    for version,p in ARCHIVES.items():assert fg.sha(p)==fg.ARCHIVES[version],p
def recover(client,remote,local,run_id):
    """Copy only complete arms; validate report/log hashes before acceptance."""
    with tempfile.TemporaryDirectory(dir=local) as td:
        p=Path(td)/"supervisor.json"
        try:client().download(remote+"/supervisor.json",str(p))
        except FileNotFoundError:return None
        d=fg.load(p)
        assert d["run_id"]==run_id and d["mode_order"]==list(fg.MODES)
        assert isinstance(d["identity"],dict)
        previous=local/"supervisor.json"
        if previous.exists():
            old=fg.load(previous)
            assert d["identity"]==old["identity"],"runtime identity changed"
            prior=[r for r in old["runs"] if r["status"]=="completed"]
            assert d["runs"][:len(prior)]==prior,"completed journal changed"
        for i,row in enumerate(d["runs"]):
            assert row["mode"]==fg.MODES[i]
            if row["status"]!="completed":continue
            mode=row["mode"]
            assert row["returncode"]==0 and row["completed_timed"]==70
            for ext,key in ((".json","report_sha256"),(".log","log_sha256")):
                dst=local/(mode+ext)
                if not dst.exists():
                    temp=Path(td)/(mode+ext)
                    client().download(remote+"/"+temp.name,str(temp))
                    assert fg.sha(temp)==row[key],"remote file digest mismatch"
                    temp.replace(dst)
                assert fg.sha(dst)==row[key],"local file digest mismatch"
            # Recompute independent per-mode validation before next arm.
            with tempfile.TemporaryDirectory() as out:
                builder=checker.v5 if mode=="bi_graph" else checker.v4
                manifest=builder.build(Path(out)/"overlay")
                result,_=checker.validate(local/(mode+".json"),checker.build(),mode,manifest,local/(mode+".log"))
            assert result["log_check"]["timed_jit_warnings"]==0,"timed JIT warnings; preserve evidence"
            fg.save(local/(mode+"_validation.json"),result)
        fg.save(previous,d)
    print("PERF_RECOVERED_STATUS",d["status"],[(r["mode"],r["status"]) for r in d["runs"]],flush=True)
    return d
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session",default="qwen4-g4")
    p.add_argument("--endpoint",required=True,help="Exact current G4 endpoint from colab sessions")
    p.add_argument("--run-id",required=True)
    p.add_argument("--mode",choices=fg.MODES)
    p.add_argument("--recover-only",action="store_true")
    a=p.parse_args()
    if not a.recover_only and not a.mode:p.error("--mode required for execution")
    name=fg.run_name(a.run_id)
    local=ROOT/"artifacts"/name;local.mkdir(parents=True,exist_ok=True)
    remote=BASE+name
    from colab_cli.common import state
    from colab_cli.contents import ContentsClient
    def client():
        s=state.get_session(a.session)
        assert s.endpoint==a.endpoint and s.endpoint.startswith("gpu-g4-"),"session endpoint changed"
        return ContentsClient(s)
    d=recover(client,remote,local,a.run_id)
    if a.recover_only:
        if d is None:raise RuntimeError("No journal found; verify runtime and run ID")
        return
    if d:
        if any(r["mode"]==a.mode and r["status"]=="completed" for r in d["runs"]):
            print("ARM_ALREADY_RECOVERED",a.mode,flush=True);return
        assert d["status"]=="ready" and a.mode==fg.MODES[len(d["runs"])],"previous arm unfinished/failed or wrong order"
    else:
        assert not (local/"supervisor.json").exists(),"local evidence exists but remote journal absent; refuse duplicate"
        assert a.mode=="off_eager","new suite must start with pristine arm"
        verify_local_inputs()
        for file,name in ((PROBE,PROBE.name),(PLAN,"qwen4_warmed_performance_plan_v1.json"),
                          (RUNNER,RUNNER.name),*((v,f"qwen4-full-bi-overlay-v{k}.zip") for k,v in ARCHIVES.items())):
            client().upload(str(file),STAGE+name);print("STAGED",name,flush=True)
    # Guard that subsequent arms also execute the exact local runner.
    payload="from pathlib import Path\nimport hashlib,subprocess,sys\np=Path("+repr(STAGE+RUNNER.name)+")\nassert hashlib.sha256(p.read_bytes()).hexdigest()=="+repr(fg.sha(RUNNER))+"\nsubprocess.run([sys.executable,str(p),"+repr(a.run_id)+","+repr(a.mode)+"],check=True,timeout=1860)\n"
    cli=[sys.executable,"-c","from colab_cli.cli import main; main()"]
    with tempfile.TemporaryDirectory(dir=local) as td:
        script=Path(td)/"foreground.py";script.write_bytes(payload.encode())
        result=subprocess.run(cli+["exec","-s",a.session,"-f",str(script),"--timeout","1900"],
            env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1"))
    print("FOREGROUND_CLI_EXIT",result.returncode,flush=True)
    d=recover(client,remote,local,a.run_id)
    assert d and any(r["mode"]==a.mode and r["status"]=="completed" for r in d["runs"]),(
        "No completed arm recovered. Inspect the real journal; do not blindly retry.")
    if d["status"]=="completed":
        result=checker.main(local)
        fg.save(local/"validation.json",result)
        print("PERF_SUITE_VALIDATED",result["graph_sequence_parity"],result["timed_jit_log_check"],flush=True)
        assert result["graph_sequence_parity"] and result["timed_jit_log_check"]

if __name__=="__main__":main()
