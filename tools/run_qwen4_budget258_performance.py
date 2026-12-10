"""Run the budget-258 arm on the accepted G4; no allocation or retry of inference."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from colab_cli.common import state
from colab_cli.contents import ContentsClient
import requests
from check_qwen4_budget258_performance import validate
ROOT=Path(__file__).resolve().parents[1]
STAGE="/content/g4-restore-stage/"
REMOTE="/content/qwen4-tools/baseline/qwen4-budget258-performance-v1"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--endpoint",required=True);a=p.parse_args()
    baseline=json.loads((ROOT/"benchmarks/performance-sm120/g4-r2-20261210/supervisor.json").read_bytes())
    identity=baseline["identity"];uuid=identity["gpu_uuid"];boot=identity["boot_id"]
    work=ROOT/"artifacts/budget258-performance-v1";work.mkdir(exist_ok=False)
    worker=ROOT/"experiments/qwen4_budget258_performance_v1.py";launch=ROOT/"experiments/qwen4_budget258_foreground_v1.py"
    fg=ROOT/"experiments/qwen4_warmed_performance_foreground_v2.py"
    session="qwen4-g4"
    def status(phase,**fields):
        tmp=work/"status.tmp";tmp.write_text(json.dumps(dict(phase=phase,endpoint=a.endpoint,updated_unix=time.time(),**fields),indent=2),encoding="utf8");tmp.replace(work/"status.json")
        print("BUDGET258_WORKFLOW",phase,fields,flush=True)
    def client():
        s=state.get_session(session);assert s.endpoint==a.endpoint and s.endpoint.startswith("gpu-g4-")
        return ContentsClient(s)
    def read_only(fn):
        for i in range(3):
            try:return fn()
            except requests.exceptions.RequestException as e:
                print("READ_ONLY_RETRY",type(e).__name__,i+1,flush=True)
                if i==2:raise RuntimeError("read failed") from None
                time.sleep(3*(i+1))
    def download(name):
        p=work/name;tmp=work/(name+".download")
        read_only(lambda:client().download(REMOTE+"/"+name,str(tmp)))
        tmp.replace(p);return p
    try:
        status("preflight")
        dirs=read_only(lambda:client().list_dir("/content/qwen4-tools/baseline"))["content"]
        assert not any(x["name"]=="qwen4-budget258-performance-v1" for x in dirs),"existing remote experiment"
        profile=read_only(lambda:client().list_dir("/content/qwen4-tools/baseline/qwen4-component-profile-v1"))["content"]
        assert any(x["name"]=="bi_eager.json" for x in profile)
        # The full profiling gate must already have passed locally.
        pv=json.loads((ROOT/"artifacts/component-profile-v1/validation.json").read_bytes())
        assert len(pv["matched"])==23 and pv["identity"]==identity
        names={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
        for file in (worker,launch):
            assert file.name not in names
            client().upload(str(file),STAGE+file.name)
            print("BUDGET258_STAGED",file.name,sha(file),flush=True)
        payload="from pathlib import Path\nimport hashlib,subprocess,sys\n"
        for file in (launch,fg):
            payload+="assert hashlib.sha256(Path("+repr(STAGE+file.name)+").read_bytes()).hexdigest()=="+repr(sha(file))+"\n"
        payload+="subprocess.run([sys.executable,"+repr(STAGE+launch.name)+","+repr(uuid)+","+repr(boot)+","+repr(sha(worker))+"],check=True,timeout=1860)\n"
        script=work/"launch.py";script.write_bytes(payload.encode())
        status("running")
        result=subprocess.run([sys.executable,"-c","from colab_cli.cli import main; main()","exec","-s",session,"-f",str(script),"--timeout","1900"],
            env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1"),timeout=2020)
        print("BUDGET258_CLI_EXIT",result.returncode,flush=True)
        journal=json.loads(download("journal.json").read_bytes());assert journal["identity"]==identity
        row=journal["run"]
        if journal["status"]!="completed":
            for n in ("bi_eager.json","bi_eager.log"):
                try:download(n)
                except Exception as exc:print("PARTIAL_RECOVERY_ERROR",n,type(exc).__name__,flush=True)
            raise RuntimeError("incomplete arm; inspect before retry")
        assert row["returncode"]==0 and row["completed_timed"]==70
        for n,k in (("bi_eager.json","report_sha256"),("bi_eager.log","log_sha256")):
            assert sha(download(n))==row[k]
        summary=validate(work)
        (work/"validation.json").write_bytes((json.dumps(summary,indent=2,allow_nan=False)+"\n").encode())
        status("validated" if summary["pass_gate"] else "valid_failed_gate",exact_groups=summary["exact_groups"],groups=summary["groups"],timed_jit_warnings=summary["timed_jit_warnings"])
        sys.exit(0 if summary["pass_gate"] else 2)
    except Exception as e:
        status("stopped_for_inspection",error_type=type(e).__name__)
        raise
if __name__=="__main__":main()
