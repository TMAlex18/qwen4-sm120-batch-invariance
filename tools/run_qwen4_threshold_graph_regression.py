"""Conditionally stage and execute the strict threshold Graph numerical gate once."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from colab_cli.common import state
from colab_cli.contents import ContentsClient
import requests
from check_qwen4_threshold_performance import validate as validate_perf
from check_qwen4_threshold_graph_regression import validate
ROOT=Path(__file__).resolve().parents[1]
STAGE="/content/g4-restore-stage/"
REMOTE="/content/qwen4-tools/baseline/qwen4-threshold-graph-regression-v1"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def main():
    p=argparse.ArgumentParser();p.add_argument("--endpoint",required=True);p.add_argument("--wait-seconds",type=int,default=2020);p.add_argument("--resume-preflight",action="store_true");a=p.parse_args()
    assert 0<=a.wait_seconds<=2020
    identity=load(ROOT/"benchmarks/performance-sm120/g4-r2-20261210/supervisor.json")["identity"]
    prev=ROOT/"artifacts/threshold-performance-v1";reg=ROOT/"artifacts/threshold-regression-v3";work=ROOT/"artifacts/threshold-graph-regression-v1"
    if a.resume_preflight:
        assert {f.name for f in work.iterdir()}=={"status.json"}
        prior=load(work/"status.json");assert prior["phase"]=="stopped_for_inspection" and prior["endpoint"]==a.endpoint
        saved=work.with_name(work.name+"-preflight-failed-"+str(int(prior["updated_unix"])))
        assert not saved.exists();work.rename(saved)
    work.mkdir(exist_ok=False)
    worker=ROOT/"experiments/qwen4_threshold_graph_regression_v1.py";launch=ROOT/"experiments/qwen4_threshold_graph_regression_foreground_v1.py"
    parent=ROOT/"experiments/qwen4_full_bi_decode_graph_regression_v1.py";plan=ROOT/"benchmarks/full-model-bi/qwen4_hc_down_graph258_plan_v1.json"
    archive=ROOT/"artifacts/qwen4-strict-threshold-graph-overlay-v1.zip";fg=ROOT/"experiments/qwen4_warmed_performance_foreground_v2.py";session="qwen4-g4"
    def status(phase,**fields):
        tmp=work/"status.tmp";tmp.write_text(json.dumps(dict(phase=phase,endpoint=a.endpoint,updated_unix=time.time(),**fields),indent=2),encoding="utf8");tmp.replace(work/"status.json")
        print("THRESHOLD_GRAPH_WORKFLOW",phase,fields,flush=True)
    def client():
        s=state.get_session(session);assert s.endpoint==a.endpoint and s.endpoint.startswith("gpu-g4-");return ContentsClient(s)
    def read_only(fn):
        for i in range(3):
            try:return fn()
            except requests.exceptions.RequestException as e:
                print("READ_ONLY_RETRY",type(e).__name__,i+1,flush=True)
                if i==2:raise RuntimeError("remote read failed") from None
                time.sleep(3*(i+1))
    def download(name):
        dest=work/name;tmp=work/(name+".download")
        read_only(lambda:client().download(REMOTE+"/"+name,str(tmp)));tmp.replace(dest);return dest
    try:
        deadline=time.monotonic()+a.wait_seconds
        while True:
            phase=load(prev/"status.json")["phase"]
            if phase=="validated":break
            if phase in ("stopped_for_inspection","valid_failed_gate","prerequisite_failed","prerequisite_timeout"):
                status("prerequisite_failed",previous_phase=phase);return 2
            if time.monotonic()>=deadline:status("prerequisite_timeout",previous_phase=phase);return 1
            status("awaiting_eager_performance_gate",previous_phase=phase)
            time.sleep(min(30,max(0,deadline-time.monotonic())))
        d=validate_perf(prev,reg);assert d["pass_gate"] and d==load(prev/"validation.json") and d["identity"]==identity
        perf_sha=d["candidate_report_sha256"];status("preflight",performance_report_sha256=perf_sha)
        dirs=read_only(lambda:client().list_dir("/content/qwen4-tools/baseline"))["content"]
        assert not any(x["name"]=="qwen4-threshold-graph-regression-v1" for x in dirs)
        names={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
        staged=(worker,launch,archive)
        reused=(parent,plan,ROOT/"experiments/qwen4_hc_down_graph_regression_v1.py",ROOT/"experiments/qwen4_threshold_regression_v3.py")
        assert all(f.name in names for f in reused)
        for f in staged:
            if f.name in names:
                assert a.resume_preflight
                print("THRESHOLD_GRAPH_REUSE_PENDING_HASH",f.name,sha(f),flush=True);continue
            try:client().upload(str(f),STAGE+f.name)
            except requests.exceptions.RequestException as exc:
                print("UPLOAD_TRANSPORT_ERROR",f.name,type(exc).__name__,flush=True)
                found={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
                if f.name not in found:raise RuntimeError("upload incomplete; resume preflight only") from None
            print("THRESHOLD_GRAPH_STAGED",f.name,sha(f),flush=True)
        payload="from pathlib import Path\nimport hashlib,subprocess,sys\n"
        for f in (*staged,*reused,fg):
            payload+="assert hashlib.sha256(Path("+repr(STAGE+f.name)+").read_bytes()).hexdigest()=="+repr(sha(f))+"\n"
        args=[STAGE+launch.name,identity["gpu_uuid"],identity["boot_id"],sha(worker),perf_sha]
        payload+="subprocess.run([sys.executable]+"+repr(args)+",check=True,timeout=2760)\n"
        script=work/"launch.py";script.write_bytes(payload.encode());status("running")
        result=subprocess.run([sys.executable,"-c","from colab_cli.cli import main; main()","exec","-s",session,"-f",str(script),"--timeout","2800"],
            env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1"),timeout=2920)
        print("THRESHOLD_GRAPH_CLI_EXIT",result.returncode,flush=True)
        j=load(download("journal.json"));assert j["identity"]==identity and j["performance_report_sha256"]==perf_sha
        if j["status"]!="completed":
            for n in ("report.json","report_records.jsonl","worker.log"):
                try:download(n)
                except Exception as e:print("PARTIAL_RECOVERY_ERROR",n,type(e).__name__,flush=True)
            raise RuntimeError("incomplete Graph regression; inspect")
        for n,k in (("report.json","report_sha256"),("report_records.jsonl","records_sha256"),("worker.log","log_sha256")):assert sha(download(n))==j[k]
        d=validate(work,prev);(work/"validation.json").write_bytes((json.dumps(d,indent=2,allow_nan=False)+"\n").encode())
        status("validated" if d["gate_pass"] else "valid_failed_gate",exact_outputs=d["graph_gate"]["output_exact"],replays=d["graph_gate"]["graph_replay_steps"])
        return 0 if d["gate_pass"] else 2
    except Exception as e:
        status("stopped_for_inspection",error_type=type(e).__name__);raise RuntimeError("strict graph stopped; inspect evidence") from None
if __name__=="__main__":sys.exit(main())
