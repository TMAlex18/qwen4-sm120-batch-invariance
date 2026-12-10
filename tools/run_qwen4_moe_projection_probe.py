"""Run one actual projection probe after passing MoE isolation."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from colab_cli.common import state
from colab_cli.contents import ContentsClient
import requests
from check_qwen4_moe_actual_probe import validate as validate_prior
from check_qwen4_moe_projection_probe import validate
ROOT=Path(__file__).resolve().parents[1]
STAGE="/content/g4-restore-stage/"
REMOTE="/content/qwen4-tools/baseline/qwen4-moe-projection-probe-v1"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def main():
    p=argparse.ArgumentParser();p.add_argument("--endpoint",required=True);p.add_argument("--wait-seconds",type=int,default=2820);p.add_argument("--resume-preflight",action="store_true");a=p.parse_args()
    assert 0<=a.wait_seconds<=2820
    identity=load(ROOT/"benchmarks/performance-sm120/g4-r2-20261210/supervisor.json")["identity"]
    prev=ROOT/"artifacts/moe-actual-probe-v1";work=ROOT/"artifacts/moe-projection-probe-v1"
    if a.resume_preflight:
        assert {f.name for f in work.iterdir()}=={"status.json"}
        old=load(work/"status.json");assert old["phase"]=="stopped_for_inspection" and old["endpoint"]==a.endpoint
        saved=work.with_name(work.name+"-preflight-failed-"+str(int(old["updated_unix"])))
        assert not saved.exists();work.rename(saved)
    work.mkdir(exist_ok=False)
    worker=ROOT/"experiments/qwen4_moe_projection_probe_v1.py";launch=ROOT/"experiments/qwen4_moe_projection_probe_foreground_v1.py"
    reglaunch=ROOT/"experiments/qwen4_threshold_regression_foreground_v3.py";fg=ROOT/"experiments/qwen4_warmed_performance_foreground_v2.py"
    session="qwen4-g4"
    def status(phase,**fields):
        tmp=work/"status.tmp";tmp.write_text(json.dumps(dict(phase=phase,endpoint=a.endpoint,updated_unix=time.time(),**fields),indent=2),encoding="utf8");tmp.replace(work/"status.json")
        print("MOE_PROJECTION_WORKFLOW",phase,fields,flush=True)
    def client():
        s=state.get_session(session);assert s.endpoint==a.endpoint and s.endpoint.startswith("gpu-g4-");return ContentsClient(s)
    def read_only(fn):
        for i in range(3):
            try:return fn()
            except requests.exceptions.RequestException as e:
                print("READ_ONLY_RETRY",type(e).__name__,i+1,flush=True)
                if i==2:raise RuntimeError("read failed") from None
                time.sleep(3*(i+1))
    def download(name):
        dest=work/name;tmp=work/(name+".download")
        read_only(lambda:client().download(REMOTE+"/"+name,str(tmp)));tmp.replace(dest);return dest
    try:
        assert load(prev/"status.json")["phase"]=="validated"
        r=validate_prior(prev);assert r["gate_pass"] and r==load(prev/"validation.json") and r["identity"]==identity
        prior_validation_sha=sha(prev/"validation.json")
        assert prior_validation_sha==sha(ROOT/"benchmarks/performance-sm120/moe-actual-probe-v1/validation.json")
        status("preflight",prior_moe_report_sha256=r["report_sha256"],prior_moe_validation_sha256=prior_validation_sha)
        dirs=read_only(lambda:client().list_dir("/content/qwen4-tools/baseline"))["content"]
        assert not any(x["name"]=="qwen4-moe-projection-probe-v1" for x in dirs)
        names={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
        for file in (worker,launch):
            if file.name in names:
                assert a.resume_preflight
                print("MOE_PROJECTION_REUSE_PENDING_HASH",file.name,sha(file),flush=True);continue
            try:client().upload(str(file),STAGE+file.name)
            except requests.exceptions.RequestException as e:
                print("UPLOAD_TRANSPORT_ERROR",file.name,type(e).__name__,flush=True)
                found={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
                if file.name not in found:raise RuntimeError("upload incomplete; resume preflight only") from None
            print("MOE_PROJECTION_STAGED",file.name,sha(file),flush=True)
        payload="from pathlib import Path\nimport hashlib,subprocess,sys\n"
        for file in (worker,launch,reglaunch,fg,ROOT/"experiments/qwen4_moe_actual_probe_v1.py"):
            payload+="assert hashlib.sha256(Path("+repr(STAGE+file.name)+").read_bytes()).hexdigest()=="+repr(sha(file))+"\n"
        args=[STAGE+launch.name,identity["gpu_uuid"],identity["boot_id"],sha(worker),prior_validation_sha]
        payload+="subprocess.run([sys.executable]+"+repr(args)+",check=True,timeout=2460)\n"
        script=work/"launch.py";script.write_bytes(payload.encode());status("running")
        result=subprocess.run([sys.executable,"-c","from colab_cli.cli import main; main()","exec","-s",session,"-f",str(script),"--timeout","2500"],
            env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1"),timeout=2620)
        print("MOE_PROJECTION_CLI_EXIT",result.returncode,flush=True)
        j=load(download("journal.json"));assert j["identity"]==identity and j["prior_moe_validation_sha256"]==prior_validation_sha
        row=j
        if j["status"]!="completed":
            for n in ("report.json","worker.log"):
                try:download(n)
                except Exception as e:print("PARTIAL_RECOVERY_ERROR",n,type(e).__name__,flush=True)
            raise RuntimeError("incomplete performance arm; inspect")
        for n,k in (("report.json","report_sha256"),("worker.log","log_sha256")):assert sha(download(n))==row[k]
        d=validate(work);(work/"validation.json").write_bytes((json.dumps(d,indent=2,allow_nan=False)+"\n").encode())
        status("validated" if d["gate_pass"] else "valid_failed_gate",fixtures=d["fixtures"],projection_fixtures=d["projection_fixtures"])
        return 0 if d["gate_pass"] else 2
    except Exception as e:
        status("stopped_for_inspection",error_type=type(e).__name__);raise RuntimeError("projection probe stopped; inspect evidence") from None
if __name__=="__main__":sys.exit(main())
