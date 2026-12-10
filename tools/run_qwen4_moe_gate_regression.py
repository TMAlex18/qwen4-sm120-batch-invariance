"""Run one scoped MoE gate-only regression; revalidate prior evidence."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from colab_cli.common import state
from colab_cli.contents import ContentsClient
import requests
from check_qwen4_moe_gate_exhaustive import validate as validate_isolation
from check_qwen4_moe_projection_probe import validate as validate_projection
from check_qwen4_threshold_regression_v3 import validate as validate_strict
from check_qwen4_moe_gate_regression import validate
ROOT=Path(__file__).resolve().parents[1]
STAGE="/content/g4-restore-stage/"
REMOTE="/content/qwen4-tools/baseline/qwen4-moe-gate-regression-v1"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def main():
    p=argparse.ArgumentParser();p.add_argument("--endpoint",required=True);p.add_argument("--resume-preflight",action="store_true");a=p.parse_args()
    identity=load(ROOT/"benchmarks/performance-sm120/g4-r2-20261210/supervisor.json")["identity"]
    work=ROOT/"artifacts/moe-gate-regression-v1"
    if a.resume_preflight:
        assert {f.name for f in work.iterdir()}=={"status.json"}
        prior=load(work/"status.json");assert prior["phase"]=="stopped_for_inspection" and prior["endpoint"]==a.endpoint
        saved=work.with_name(work.name+"-preflight-failed-"+str(int(prior["updated_unix"])))
        assert not saved.exists();work.rename(saved)
    work.mkdir(exist_ok=False)
    worker=ROOT/"experiments/qwen4_moe_gate_regression_v1.py";launch=ROOT/"experiments/qwen4_moe_gate_regression_foreground_v1.py"
    archive=ROOT/"artifacts/qwen4-moe-gate-overlay-v1.zip"
    fg=ROOT/"experiments/qwen4_warmed_performance_foreground_v2.py";session="qwen4-g4"
    def status(phase,**fields):
        tmp=work/"status.tmp";tmp.write_text(json.dumps(dict(phase=phase,endpoint=a.endpoint,updated_unix=time.time(),**fields),indent=2),encoding="utf8");tmp.replace(work/"status.json")
        print("MOE_GATE_MODEL_WORKFLOW",phase,fields,flush=True)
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
        status("preflight")
        iso=validate_isolation(ROOT/"artifacts/moe-gate-exhaustive-v1")
        assert iso["gate_pass"] and iso==load(ROOT/"artifacts/moe-gate-exhaustive-v1/validation.json") and iso["identity"]==identity
        assert iso["eager_exact"]==3096 and iso["graph_exact"]==120 and len(iso["graph_timings"])==24 and all(x["speedup"]>1 for x in iso["graph_timings"])
        p=validate_projection(ROOT/"artifacts/moe-projection-probe-v1")
        assert p["gate_pass"] and p==load(ROOT/"artifacts/moe-projection-probe-v1/validation.json") and p["identity"]==identity
        for kind in ("shared_expert_gate","router_gate"):
            a0=p["summary"][kind]["m16n32"]
            assert a0["checks"]==a0["exact"]==153 and a0["eligible_fixtures"]==a0["faster"]==27 and a0["min_speedup"]>2.2
        old=validate_strict(ROOT/"artifacts/threshold-regression-v3")
        assert old["gate_pass"] and old==load(ROOT/"artifacts/threshold-regression-v3/validation.json") and old["identity"]==identity
        dirs=read_only(lambda:client().list_dir("/content/qwen4-tools/baseline"))["content"]
        assert not any(x["name"]=="qwen4-moe-gate-regression-v1" for x in dirs)
        names={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
        staged=(worker,launch,archive)
        for file in staged:
            if file.name in names:
                assert a.resume_preflight
                print("MOE_GATE_MODEL_REUSE_PENDING_HASH",file.name,sha(file),flush=True);continue
            try:client().upload(str(file),STAGE+file.name)
            except requests.exceptions.RequestException as e:
                print("UPLOAD_TRANSPORT_ERROR",file.name,type(e).__name__,flush=True)
                found={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
                if file.name not in found:raise RuntimeError("upload incomplete; resume preflight only") from None
            print("MOE_GATE_MODEL_STAGED",file.name,sha(file),flush=True)
        payload="from pathlib import Path\nimport hashlib,subprocess,sys\n"
        for file in (*staged,fg,ROOT/"experiments/qwen4_threshold_regression_v3.py"):
            payload+="assert hashlib.sha256(Path("+repr(STAGE+file.name)+").read_bytes()).hexdigest()=="+repr(sha(file))+"\n"
        args=[STAGE+launch.name,identity["gpu_uuid"],identity["boot_id"],sha(worker)]
        payload+="subprocess.run([sys.executable]+"+repr(args)+",check=True,timeout=2760)\n"
        script=work/"launch.py";script.write_bytes(payload.encode());status("running")
        result=subprocess.run([sys.executable,"-c","from colab_cli.cli import main; main()","exec","-s",session,"-f",str(script),"--timeout","2800"],
            env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1"),timeout=2920)
        print("MOE_GATE_MODEL_CLI_EXIT",result.returncode,flush=True)
        j=load(download("journal.json"));assert j["identity"]==identity
        if j["status"]!="completed":
            for n in ("report.json","report_records.jsonl","worker.log"):
                try:download(n)
                except Exception as e:print("PARTIAL_RECOVERY_ERROR",n,type(e).__name__,flush=True)
            raise RuntimeError("incomplete regression; inspect")
        for n,k in (("report.json","report_sha256"),("report_records.jsonl","records_sha256"),("worker.log","log_sha256")):
            assert sha(download(n))==j[k]
        d=validate(work);(work/"validation.json").write_bytes((json.dumps(d,indent=2,allow_nan=False)+"\n").encode())
        status("validated" if d["gate_pass"] else "valid_failed_gate",exact_outputs=d["prior_strict_comparison"]["output_exact"],comparisons=1162,gate_calls=d["actual_gate_routes"]["router_gate_calls"]+d["actual_gate_routes"]["shared_gate_calls"],routing_checks=d["actual_gate_routes"]["route_exact"])
        return 0 if d["gate_pass"] else 2
    except Exception as e:
        status("stopped_for_inspection",error_type=type(e).__name__);raise RuntimeError("MoE gate regression stopped; inspect evidence") from None
if __name__=="__main__":sys.exit(main())
