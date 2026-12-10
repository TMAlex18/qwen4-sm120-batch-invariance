"""Stage and run the bounded three-arm current diagnostic suite on a restored G4."""
import argparse,hashlib,json,os,subprocess,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
from check_qwen4_component_reprofile import validate_arm,validate as summarize,frozen_plan
from check_qwen4_threshold_graph_performance import validate as validate_strict_graph
from colab_cli.common import state
from colab_cli.contents import ContentsClient
import requests
STAGE="/content/g4-restore-stage/"
REMOTE="/content/qwen4-tools/baseline/qwen4-component-reprofile-v2"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ready_prefix(work,local,remote,names,identity,plan_sha,modes):
    # Resume only a completed, independently verified prefix. A remote
    # running/failed/ambiguous arm is never relaunched in place.
    if not (remote==local and remote["schema"]==2 and remote["status"]=="ready"
            and remote["identity"]==identity and remote["plan_sha256"]==plan_sha
            and remote["modes"]==list(modes)):
        raise ValueError("remote/local ready journal mismatch")
    n=len(remote["runs"])
    if not 0<n<len(modes) or [x["mode"] for x in remote["runs"]]!=list(modes[:n]):
        raise ValueError("not a completed proper prefix")
    expected={"journal.json"}
    for m,row in zip(modes,remote["runs"]):
        if not (row["status"]==row["report_status"]=="completed" and row["returncode"]==0 and row["profile_count"]==16):
            raise ValueError("prior arm incomplete")
        for ext,k in ((".json","report_sha256"),(".log","log_sha256")):
            f=work/(m+ext);expected.add(f.name)
            if not f.is_file() or sha(f)!=row[k]:raise ValueError("prior arm bytes")
        report=validate_arm(work,m)
        if report!=json.loads((work/(m+"_validation.json")).read_bytes()):raise ValueError("prior independent validation")
    if set(names)!=expected:raise ValueError("unexpected remote files; inspect before resume")
    return n

def main():
    p=argparse.ArgumentParser();p.add_argument("--endpoint",required=True);p.add_argument("--gpu-uuid",required=True);p.add_argument("--boot-id",required=True);p.add_argument("--resume-preflight",action="store_true");p.add_argument("--resume-ready",action="store_true")
    a=p.parse_args();work=ROOT/"artifacts/component-reprofile-v2"
    assert not (a.resume_preflight and a.resume_ready)
    if a.resume_preflight:
        assert {f.name for f in work.iterdir()}=={"status.json"}
        old=json.loads((work/"status.json").read_bytes());assert old["phase"]=="stopped_for_inspection" and old["endpoint"]==a.endpoint
        saved=work.with_name(work.name+"-preflight-failed-"+str(int(old["updated_unix"])))
        assert not saved.exists();work.rename(saved)
    if a.resume_ready:
        old=json.loads((work/"status.json").read_bytes())
        assert old["phase"]=="stopped_for_inspection" and old["endpoint"]==a.endpoint
        saved=work/("status-before-resume-"+str(int(old["updated_unix"]))+".json")
        assert not saved.exists();saved.write_bytes((work/"status.json").read_bytes())
    else:work.mkdir(exist_ok=False)
    session="qwen4-g4";modes=("bi_eager","bi_graph","off_eager")
    worker=ROOT/"experiments/qwen4_component_reprofile_v2.py";launch=ROOT/"experiments/qwen4_component_reprofile_foreground_v2.py"
    selection=ROOT/"benchmarks/performance-sm120/qwen4_reprofile_plan_v2.json"
    assert sha(selection)=="7e20267e3ec5de155f0eb97df6c7fd5b5cbf9f6a4cddb672c4d6a03a8abc0555"
    def status(phase,**fields):
        tmp=work/"status.tmp";tmp.write_text(json.dumps(dict(phase=phase,endpoint=a.endpoint,updated_unix=time.time(),**fields),indent=2),encoding="utf-8");tmp.replace(work/"status.json")
        print("PROFILE_WORKFLOW",phase,fields,flush=True)
    def client():
        s=state.get_session(session);assert s.endpoint==a.endpoint and s.endpoint.startswith("gpu-g4-");return ContentsClient(s)
    def read_only(fn):
        for attempt in range(3):
            try:return fn()
            except requests.exceptions.RequestException as e:
                print("READ_ONLY_RETRY",type(e).__name__,attempt+1,flush=True)
                if attempt==2:raise RuntimeError("remote read failed") from None
                time.sleep(3*(attempt+1))
    def download(name):
        path=work/name;tmp=work/(name+".download")
        read_only(lambda:client().download(REMOTE+"/"+name,str(tmp)))
        tmp.replace(path);return path
    try:
        status("preflight")
        frozen_plan()
        prev=ROOT/"artifacts/threshold-graph-performance-v1"
        r=validate_strict_graph(prev,ROOT/"artifacts/threshold-graph-regression-v1",ROOT/"artifacts/threshold-performance-v1")
        assert r["pass_gate"] and r==json.loads((prev/"validation.json").read_bytes())
        assert r["identity"]["gpu_uuid"]==a.gpu_uuid and r["identity"]["boot_id"]==a.boot_id
        dirs=read_only(lambda:client().list_dir("/content/qwen4-tools/baseline"))["content"]
        exists=any(x["name"]=="qwen4-component-reprofile-v2" for x in dirs)
        start=0
        if a.resume_ready:
            assert exists,"missing remote suite"
            local=json.loads((work/"journal.json").read_bytes())
            with tempfile.TemporaryDirectory() as t:
                f=Path(t)/"journal.json"
                read_only(lambda:client().download(REMOTE+"/journal.json",str(f)))
                remote=json.loads(f.read_bytes())
            remote_names={x["name"] for x in read_only(lambda:client().list_dir(REMOTE))["content"]}
            start=ready_prefix(work,local,remote,remote_names,r["identity"],sha(selection),modes)
            status("resume_ready_verified",completed=list(modes[:start]),remaining=list(modes[start:]))
        else:assert not exists,"existing remote profile; no duplicate"
        names={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
        for file in (worker,launch,selection):
            if file.name in names:
                assert a.resume_preflight or a.resume_ready
                print("PROFILE_REUSE_PENDING_HASH",file.name,sha(file),flush=True);continue
            assert not a.resume_ready,"missing pinned staged file; inspect"
            try:client().upload(str(file),STAGE+file.name)
            except requests.exceptions.RequestException as exc:
                print("UPLOAD_TRANSPORT_ERROR",file.name,type(exc).__name__,flush=True)
                found={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
                if file.name not in found:raise RuntimeError("upload incomplete; resume preflight only") from None
            print("PROFILE_STAGED",file.name,sha(file),flush=True)
        # Ensure the reused foreground helper is the exact local accepted version.
        fgsha=sha(ROOT/"experiments/qwen4_warmed_performance_foreground_v2.py")
        for mode in modes[start:]:
            status("running_"+mode)
            payload="from pathlib import Path\nimport hashlib,subprocess,sys\n"
            for n,h in ((worker.name,sha(worker)),(selection.name,sha(selection)),(launch.name,sha(launch)),("qwen4_warmed_performance_foreground_v2.py",fgsha)):
                payload+="assert hashlib.sha256(Path("+repr(STAGE+n)+").read_bytes()).hexdigest()=="+repr(h)+"\n"
            payload+="subprocess.run([sys.executable,"+repr(STAGE+launch.name)+","+repr(mode)+","+repr(a.gpu_uuid)+","+repr(a.boot_id)+","+repr(sha(worker))+"],check=True,timeout=1860)\n"
            script=work/(mode+"-launch.py")
            if script.exists():
                assert a.resume_ready and script.read_bytes()==payload.encode()
            else:script.write_bytes(payload.encode())
            result=subprocess.run([sys.executable,"-c","from colab_cli.cli import main; main()","exec","-s",session,"-f",str(script),"--timeout","1900"],
                env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1"),timeout=2020)
            print("PROFILE_CLI_EXIT",mode,result.returncode,flush=True)
            journal=json.loads(download("journal.json").read_bytes())
            assert journal["identity"]["gpu_uuid"]==a.gpu_uuid and journal["identity"]["boot_id"]==a.boot_id
            row=next((x for x in journal["runs"] if x["mode"]==mode),None)
            if row is None:
                raise RuntimeError("transport returned without journal entry; inspect remote ready state")
            if row["status"]!="completed":
                for name in (mode+".json",mode+".log"):
                    try:download(name)
                    except Exception as exc:print("PARTIAL_RECOVERY_ERROR",name,type(exc).__name__,flush=True)
                raise RuntimeError("remote arm incomplete; inspect before retry")
            assert row["returncode"]==0 and row["profile_count"]==16
            for ext,k in ((".json","report_sha256"),(".log","log_sha256")):
                f=download(mode+ext);assert sha(f)==row[k]
            report=validate_arm(work,mode)
            (work/(mode+"_validation.json")).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
            status("validated_"+mode,steps=report["selected_steps"])
        out=summarize(work);(work/"validation.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")
        status("completed",matched=out["comparisons"]["strict_eager_vs_off"]["pair_count"])
    except BaseException as e:
        status("stopped_for_inspection",error_type=type(e).__name__)
        raise RuntimeError("reprofile stopped; inspect local/remote evidence") from None
if __name__=="__main__":main()
