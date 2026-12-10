"""Run one scoped strict threshold model regression; gate on actual prior evidence, no reruns."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from colab_cli.common import state
from colab_cli.contents import ContentsClient
import requests
from check_qsa_threshold_joint_probe import validate as validate_isolation
from check_qsa_threshold_strict_benchmark import validate as validate_perf
from check_qwen4_hc_down_regression import validate as validate_hc
from check_qwen4_threshold_regression_v2 import validate
ROOT=Path(__file__).resolve().parents[1]
STAGE="/content/g4-restore-stage/"
REMOTE="/content/qwen4-tools/baseline/qwen4-threshold-regression-v2"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def main():
    p=argparse.ArgumentParser();p.add_argument("--endpoint",required=True);p.add_argument("--resume-preflight",action="store_true");a=p.parse_args()
    identity=load(ROOT/"benchmarks/performance-sm120/g4-r2-20261210/supervisor.json")["identity"]
    work=ROOT/"artifacts/threshold-regression-v2"
    if a.resume_preflight:
        assert {f.name for f in work.iterdir()}=={"status.json"}
        prior=load(work/"status.json");assert prior["phase"]=="stopped_for_inspection" and prior["endpoint"]==a.endpoint
        saved=work.with_name(work.name+"-preflight-failed-"+str(int(prior["updated_unix"])))
        assert not saved.exists();work.rename(saved)
    work.mkdir(exist_ok=False)
    worker=ROOT/"experiments/qwen4_threshold_regression_v2.py";launch=ROOT/"experiments/qwen4_threshold_regression_foreground_v2.py"
    archive=ROOT/"artifacts/qwen4-strict-threshold-overlay-v1.zip"
    fg=ROOT/"experiments/qwen4_warmed_performance_foreground_v2.py";session="qwen4-g4"
    def status(phase,**fields):
        tmp=work/"status.tmp";tmp.write_text(json.dumps(dict(phase=phase,endpoint=a.endpoint,updated_unix=time.time(),**fields),indent=2),encoding="utf8");tmp.replace(work/"status.json")
        print("THRESHOLD_MODEL_WORKFLOW",phase,fields,flush=True)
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
        iso=validate_isolation(ROOT/"artifacts/qsa-threshold-joint-probe-v1")
        assert iso["gate_pass"] and iso==load(ROOT/"artifacts/qsa-threshold-joint-probe-v1/validation.json") and iso["identity"]==identity
        b=validate_perf(ROOT/"artifacts/qsa-threshold-strict-benchmark-v1")
        assert b["gate_pass"] and b==load(ROOT/"artifacts/qsa-threshold-strict-benchmark-v1/validation.json") and b["identity"]==identity
        assert all(r["strict_speedup"]>1 for r in b["rows"])
        assert all(r["graph_strict_speedup"]>1 for r in b["rows"] if r["graph_strict_speedup"] is not None)
        h=validate_hc(ROOT/"artifacts/hc-down-regression-v1")
        assert h["gate_pass"] and h==load(ROOT/"artifacts/hc-down-regression-v1/validation.json") and h["identity"]==identity
        dirs=read_only(lambda:client().list_dir("/content/qwen4-tools/baseline"))["content"]
        assert not any(x["name"]=="qwen4-threshold-regression-v2" for x in dirs)
        names={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
        staged=(worker,launch,archive)
        for file in staged:
            if file.name in names:
                assert a.resume_preflight
                print("THRESHOLD_MODEL_REUSE_PENDING_HASH",file.name,sha(file),flush=True);continue
            try:client().upload(str(file),STAGE+file.name)
            except requests.exceptions.RequestException as e:
                print("UPLOAD_TRANSPORT_ERROR",file.name,type(e).__name__,flush=True)
                found={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
                if file.name not in found:raise RuntimeError("upload incomplete; resume preflight only") from None
            print("THRESHOLD_MODEL_STAGED",file.name,sha(file),flush=True)
        payload="from pathlib import Path\nimport hashlib,subprocess,sys\n"
        for file in (*staged,fg):
            payload+="assert hashlib.sha256(Path("+repr(STAGE+file.name)+").read_bytes()).hexdigest()=="+repr(sha(file))+"\n"
        args=[STAGE+launch.name,identity["gpu_uuid"],identity["boot_id"],sha(worker)]
        payload+="subprocess.run([sys.executable]+"+repr(args)+",check=True,timeout=2760)\n"
        script=work/"launch.py";script.write_bytes(payload.encode());status("running")
        result=subprocess.run([sys.executable,"-c","from colab_cli.cli import main; main()","exec","-s",session,"-f",str(script),"--timeout","2800"],
            env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1"),timeout=2920)
        print("THRESHOLD_MODEL_CLI_EXIT",result.returncode,flush=True)
        j=load(download("journal.json"));assert j["identity"]==identity
        if j["status"]!="completed":
            for n in ("report.json","report_records.jsonl","worker.log"):
                try:download(n)
                except Exception as e:print("PARTIAL_RECOVERY_ERROR",n,type(e).__name__,flush=True)
            raise RuntimeError("incomplete regression; inspect")
        for n,k in (("report.json","report_sha256"),("report_records.jsonl","records_sha256"),("worker.log","log_sha256")):
            assert sha(download(n))==j[k]
        d=validate(work);(work/"validation.json").write_bytes((json.dumps(d,indent=2,allow_nan=False)+"\n").encode())
        status("validated" if d["gate_pass"] else "valid_failed_gate",exact_outputs=d["prior_hc_comparison"]["output_exact"],comparisons=1162,threshold_rows=d["actual_threshold_routes"]["total_rows"],recovered_rows=d["actual_threshold_routes"]["recovered_rows"])
        return 0 if d["gate_pass"] else 2
    except Exception as e:
        status("stopped_for_inspection",error_type=type(e).__name__);raise RuntimeError("threshold regression stopped; inspect evidence") from None
if __name__=="__main__":sys.exit(main())
