"""Stage and run the bounded two-arm diagnostic suite on a restored G4."""
import argparse,hashlib,json,os,subprocess,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
from check_qwen4_component_profile import validate,main as summarize
from colab_cli.common import state
from colab_cli.contents import ContentsClient
import requests
STAGE="/content/g4-restore-stage/"
REMOTE="/content/qwen4-tools/baseline/qwen4-component-profile-v1"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--endpoint",required=True);p.add_argument("--gpu-uuid",required=True);p.add_argument("--boot-id",required=True)
    a=p.parse_args();work=ROOT/"artifacts/component-profile-v1";work.mkdir(exist_ok=False)
    session="qwen4-g4";modes=("off_eager","bi_eager")
    worker=ROOT/"experiments/qwen4_component_profile_v1.py";launch=ROOT/"experiments/qwen4_component_profile_foreground_v1.py"
    selection=ROOT/"benchmarks/performance-sm120/qwen4_component_profile_plan_v1.json"
    assert sha(selection)=="8cf40c4ce9288fb3d777d8cc4c9a740c9217b6e6a575c965f519180fac32b523"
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
        dirs=read_only(lambda:client().list_dir("/content/qwen4-tools/baseline"))["content"]
        assert not any(x["name"]=="qwen4-component-profile-v1" for x in dirs),"existing remote profile; no duplicate"
        names={x["name"] for x in read_only(lambda:client().list_dir(STAGE.rstrip("/")))["content"]}
        for file in (worker,launch,selection):
            assert file.name not in names,"existing staged diagnostic file; inspect"
            client().upload(str(file),STAGE+file.name)
            print("PROFILE_STAGED",file.name,sha(file),flush=True)
        # Ensure the reused foreground helper is the exact local accepted version.
        fgsha=sha(ROOT/"experiments/qwen4_warmed_performance_foreground_v2.py")
        for mode in modes:
            status("running_"+mode)
            payload="from pathlib import Path\nimport hashlib,subprocess,sys\n"
            for n,h in ((launch.name,sha(launch)),("qwen4_warmed_performance_foreground_v2.py",fgsha)):
                payload+="assert hashlib.sha256(Path("+repr(STAGE+n)+").read_bytes()).hexdigest()=="+repr(h)+"\n"
            payload+="subprocess.run([sys.executable,"+repr(STAGE+launch.name)+","+repr(mode)+","+repr(a.gpu_uuid)+","+repr(a.boot_id)+","+repr(sha(worker))+"],check=True,timeout=1860)\n"
            script=work/(mode+"-launch.py");script.write_bytes(payload.encode())
            result=subprocess.run([sys.executable,"-c","from colab_cli.cli import main; main()","exec","-s",session,"-f",str(script),"--timeout","1900"],
                env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1"),timeout=2020)
            print("PROFILE_CLI_EXIT",mode,result.returncode,flush=True)
            journal=json.loads(download("journal.json").read_bytes())
            assert journal["identity"]["gpu_uuid"]==a.gpu_uuid and journal["identity"]["boot_id"]==a.boot_id
            row=next(x for x in journal["runs"] if x["mode"]==mode)
            if row["status"]!="completed":
                for name in (mode+".json",mode+".log"):
                    try:download(name)
                    except Exception as exc:print("PARTIAL_RECOVERY_ERROR",name,type(exc).__name__,flush=True)
                raise RuntimeError("remote arm incomplete; inspect before retry")
            assert row["returncode"]==0 and row["profile_count"]==6
            for ext,k in ((".json","report_sha256"),(".log","log_sha256")):
                f=download(mode+ext);assert sha(f)==row[k]
            report,_=validate(work/(mode+".json"),mode)
            (work/(mode+"_validation.json")).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
            status("validated_"+mode,steps=report["selected_steps"])
        out=summarize(work);(work/"validation.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")
        status("completed",matched=len(out["matched"]))
    except BaseException as e:
        status("stopped_for_inspection",error_type=type(e).__name__)
        raise
if __name__=="__main__":main()
