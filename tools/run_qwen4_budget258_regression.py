"""Wait for a real validated budget-258 performance arm, then run one regression.

Local bounded workflow, no simulated activity, no allocation or execution retry.
"""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from colab_cli.common import state
from colab_cli.contents import ContentsClient
import requests
from check_qwen4_budget258_performance import validate as validate_perf
from check_qwen4_budget258_regression import validate
ROOT=Path(__file__).resolve().parents[1]
STAGE="/content/g4-restore-stage/"
REMOTE="/content/qwen4-tools/baseline/qwen4-budget258-regression-v1"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def main():
    p=argparse.ArgumentParser();p.add_argument("--endpoint",required=True);p.add_argument("--wait-seconds",type=int,default=1800);a=p.parse_args()
    assert 0<=a.wait_seconds<=1800
    baseline=load(ROOT/"benchmarks/performance-sm120/g4-r2-20261210/supervisor.json")
    identity=baseline["identity"];uuid=identity["gpu_uuid"];boot=identity["boot_id"]
    previous=ROOT/"artifacts/budget258-performance-v1"
    work=ROOT/"artifacts/budget258-regression-v1";work.mkdir(exist_ok=False)
    worker=ROOT/"experiments/qwen4_budget258_regression_v1.py"
    launch=ROOT/"experiments/qwen4_budget258_regression_foreground_v1.py"
    parent=ROOT/"experiments/qwen4_full_bi_v4_regression_v1.py"
    cases=ROOT/"benchmarks/baseline/cases.json"
    plan=ROOT/"benchmarks/full-model-bi/qwen4_v4_regression_plan_v1.json"
    fg=ROOT/"experiments/qwen4_warmed_performance_foreground_v2.py"
    session="qwen4-g4"
    def status(phase,**fields):
        tmp=work/"status.tmp";tmp.write_text(json.dumps(dict(phase=phase,endpoint=a.endpoint,updated_unix=time.time(),**fields),indent=2),encoding="utf8");tmp.replace(work/"status.json")
        print("BUDGET258_REGRESSION_WORKFLOW",phase,fields,flush=True)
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
        deadline=time.monotonic()+a.wait_seconds
        while True:
            phase=load(previous/"status.json")["phase"]
            if phase=="validated":break
            if phase in ("stopped_for_inspection","valid_failed_gate"):
                status("prerequisite_failed",previous_phase=phase);return 2
            if time.monotonic()>=deadline:
                status("prerequisite_timeout",previous_phase=phase);return 1
            status("awaiting_performance_gate",previous_phase=phase)
            time.sleep(min(30,max(0,deadline-time.monotonic())))
        perf=validate_perf(previous)
        assert perf["pass_gate"] and perf==load(previous/"validation.json") and perf["identity"]==identity
        performance_sha=perf["candidate_report_sha256"]
        status("preflight",performance_report_sha256=performance_sha)
        dirs=read_only(lambda:client().list_dir("/content/qwen4-tools/baseline"))["content"]
        assert not any(x["name"]=="qwen4-budget258-regression-v1" for x in dirs),"existing remote regression"
        names={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
        for file,name in ((worker,worker.name),(launch,launch.name),(parent,parent.name),(cases,"qwen4_budget258_regression_cases.json"),(plan,plan.name)):
            if name in names:
                # Never overwrite potentially active staged files; reuse only exact bytes.
                p0=work/("existing-"+name)
                read_only(lambda:client().download(STAGE+name,str(p0)))
                assert sha(p0)==sha(file),name
                p0.unlink()
            else:client().upload(str(file),STAGE+name)
            print("REGRESSION_STAGED",name,sha(file),flush=True)
        payload="from pathlib import Path\nimport hashlib,subprocess,sys\n"
        for file in (launch,fg):
            payload+="assert hashlib.sha256(Path("+repr(STAGE+file.name)+").read_bytes()).hexdigest()=="+repr(sha(file))+"\n"
        payload+="subprocess.run([sys.executable,"+repr(STAGE+launch.name)+","+repr(uuid)+","+repr(boot)+","+repr(sha(worker))+","+repr(performance_sha)+"],check=True,timeout=2760)\n"
        script=work/"launch.py";script.write_bytes(payload.encode())
        status("running")
        result=subprocess.run([sys.executable,"-c","from colab_cli.cli import main; main()","exec","-s",session,"-f",str(script),"--timeout","2800"],
            env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1"),timeout=2920)
        print("REGRESSION_CLI_EXIT",result.returncode,flush=True)
        journal=load(download("journal.json"));assert journal["identity"]==identity
        if journal["status"]!="completed":
            for n in ("report.json","report_records.jsonl","worker.log"):
                try:download(n)
                except Exception as exc:print("PARTIAL_RECOVERY_ERROR",n,type(exc).__name__,flush=True)
            raise RuntimeError("incomplete regression; inspect before retry")
        assert journal["returncode"]==0 and journal["completed_calls"]==583
        for n,k in (("report.json","report_sha256"),("report_records.jsonl","records_sha256"),("worker.log","log_sha256")):
            assert sha(download(n))==journal[k]
        summary=validate(work,previous)
        (work/"validation.json").write_bytes((json.dumps(summary,indent=2,allow_nan=False)+"\n").encode())
        status("validated" if summary["gate_pass"] else "valid_failed_gate",exact_outputs=summary["prior_v4_comparison"]["output_exact"],comparisons=1162)
        return 0 if summary["gate_pass"] else 2
    except Exception as e:
        status("stopped_for_inspection",error_type=type(e).__name__)
        raise
if __name__=="__main__":sys.exit(main())
