"""Stage and run the joint fused prepare, strict threshold selection and fixed-2 attention gate once on the accepted G4."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from colab_cli.common import state
from colab_cli.contents import ContentsClient
import requests
from check_qsa_threshold_safe_probe import validate as validate_prior
from check_qsa_threshold_joint_probe import validate
ROOT=Path(__file__).resolve().parents[1]
STAGE="/content/g4-restore-stage/"
REMOTE="/content/qwen4-tools/baseline/qsa-threshold-joint-probe-v1"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def main():
    p=argparse.ArgumentParser();p.add_argument("--endpoint",required=True);p.add_argument("--resume-preflight",action="store_true");a=p.parse_args()
    identity=load(ROOT/"benchmarks/performance-sm120/g4-r2-20261210/supervisor.json")["identity"]
    previous=ROOT/"artifacts/qsa-threshold-safe-probe-v1";work=ROOT/"artifacts/qsa-threshold-joint-probe-v1"
    if a.resume_preflight:
        assert {f.name for f in work.iterdir()}<={"status.json","qsa_threshold_fixed2_reference.py"} and (work/"status.json").is_file()
        old=load(work/"status.json")
        assert old["phase"]=="stopped_for_inspection" and old["endpoint"]==a.endpoint
        saved=work.with_name(work.name+"-preflight-failed-"+str(int(old["updated_unix"])))
        assert not saved.exists();work.rename(saved)
    work.mkdir(exist_ok=False)
    worker=ROOT/"experiments/qsa_threshold_joint_probe_v1.py";launch=ROOT/"experiments/qsa_threshold_joint_probe_foreground_v1.py"
    fg=ROOT/"experiments/qwen4_warmed_performance_foreground_v2.py";session="qwen4-g4"
    def status(phase,**fields):
        tmp=work/"status.tmp";tmp.write_text(json.dumps(dict(phase=phase,endpoint=a.endpoint,updated_unix=time.time(),**fields),indent=2),encoding="utf8");tmp.replace(work/"status.json")
        print("TOPK_JOINT_WORKFLOW",phase,fields,flush=True)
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
        status("preflight")
        prior=validate_prior(previous)
        assert prior==load(previous/"validation.json") and prior["gate_pass"] and prior["identity"]==identity
        prior_sha=sha(previous/"report.json");assert prior_sha==load(previous/"journal.json")["report_sha256"]
        dirs=read_only(lambda:client().list_dir("/content/qwen4-tools/baseline"))["content"]
        assert not any(x["name"]=="qsa-threshold-joint-probe-v1" for x in dirs)
        names={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
        parent=ROOT/"experiments/qsa_indexer_long_integration_probe_v1.py"
        # Use the accepted HC overlay's byte-exact fixed-2 source. Rebuild
        # independently if the local generated overlay is absent.
        attn_source=ROOT/"artifacts/qwen4-hc-down-graph-overlay-v1/vllm/models/qwen4_exp/nvidia/ops/qsa.py"
        assert sha(attn_source)=="777c56279906b2ccdb4a2d699fa48fef432f4685c7651b1d7103168be4f01bef"
        attn=work/"qsa_threshold_fixed2_reference.py";attn.write_bytes(attn_source.read_bytes())
        staged=(worker,launch,attn)+(() if parent.name in names else (parent,))
        reused=(ROOT/"prototypes/vllm/v1/qwen4_bi_qsa_topk.py",ROOT/"prototypes/vllm/v1/qwen4_bi_qsa_threshold_safe.py")+((parent,) if parent.name in names else ())
        assert all(f.name in names for f in reused)
        for file in staged:
            if file.name in names:
                assert a.resume_preflight,"existing staged file; inspect"
                print("TOPK_JOINT_REUSE_PENDING_HASH",file.name,sha(file),flush=True)
                continue
            try:client().upload(str(file),STAGE+file.name)
            except requests.exceptions.RequestException as e:
                # Never retry an ambiguous write blindly; inspect existence,
                # and require the exact remote bytes before any execution.
                print("UPLOAD_TRANSPORT_ERROR",file.name,type(e).__name__,flush=True)
                found={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
                if file.name not in found:
                    raise RuntimeError("upload incomplete; resume preflight only") from None
            print("TOPK_JOINT_STAGED",file.name,sha(file),flush=True)
        payload="from pathlib import Path\nimport hashlib,subprocess,sys\n"
        for file in (*staged,*reused,fg):
            payload+="assert hashlib.sha256(Path("+repr(STAGE+file.name)+").read_bytes()).hexdigest()=="+repr(sha(file))+"\n"
        args=[STAGE+launch.name,identity["gpu_uuid"],identity["boot_id"],sha(worker),prior_sha]
        payload+="subprocess.run([sys.executable]+"+repr(args)+",check=True,timeout=960)\n"
        script=work/"launch.py";script.write_bytes(payload.encode());status("running")
        result=subprocess.run([sys.executable,"-c","from colab_cli.cli import main; main()","exec","-s",session,"-f",str(script),"--timeout","1000"],
            env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1"),timeout=1120)
        print("TOPK_JOINT_CLI_EXIT",result.returncode,flush=True)
        j=load(download("journal.json"));assert j["identity"]==identity and j["prior_report_sha256"]==prior_sha
        if j["status"]!="completed":
            for n in ("report.json","worker.log"):
                try:download(n)
                except Exception as e:print("PARTIAL_RECOVERY_ERROR",n,type(e).__name__,flush=True)
            raise RuntimeError("incomplete isolation probe; inspect")
        for n,k in (("report.json","report_sha256"),("worker.log","log_sha256")):assert sha(download(n))==j[k]
        d=validate(work);(work/"validation.json").write_bytes((json.dumps(d,indent=2,allow_nan=False)+"\n").encode())
        status("validated" if d["gate_pass"] else "valid_failed_gate",actual_rows=d["actual_rows"],exact_rows=d["exact_rows"],fallback_rows=d["fallback_rows"])
        return 0 if d["gate_pass"] else 2
    except Exception as e:
        status("stopped_for_inspection",error_type=type(e).__name__);raise RuntimeError("benchmark stopped; inspect local/remote evidence") from None
if __name__=="__main__":sys.exit(main())
