"""Run one bounded real strict threshold decode-only Graph regression, after Eager gates."""
import argparse,fcntl,os,signal,subprocess,time,zipfile
from pathlib import Path
import qwen4_warmed_performance_foreground_v2 as fg
ARCHIVE_SHA="8a9e15d55a3065a61abbdbc2116547406ecfb5ef5f31a6f31594aff837a837f3"
EAGER_REPORT_SHA="da8f76f4920bc3c09eeb26985a7c837258b5e33a3164da349ba49f70c42a2ef0"
EAGER_RECORDS_SHA="3ab5d7e5ee82ba8d4b0a04ce1ab1d55f18f78fd4cc6a6e5548c64078880f9063"
def stage_overlay(stage):
    folder=stage/"qwen4-strict-threshold-graph-overlay-v1";archive=folder.with_suffix(".zip")
    assert fg.sha(archive)==ARCHIVE_SHA
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        assert len(names)==16 and len(set(names))==16 and all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in names)
        if not folder.exists():folder.mkdir();z.extractall(folder)
        assert all((folder/n).is_file() and (folder/n).read_bytes()==z.read(n) for n in names)
    return folder
def run(uuid,boot,worker_sha,performance_sha):
    root=Path("/content/qwen4-tools");stage=Path("/content/g4-restore-stage");env=root/"vllm-env"
    work=root/"baseline/qwen4-threshold-graph-regression-v1"
    worker=stage/"qwen4_threshold_graph_regression_v1.py"
    parent=stage/"qwen4_full_bi_decode_graph_regression_v1.py"
    cases=stage/"qwen4_budget258_regression_cases.json";plan=stage/"qwen4_hc_down_graph258_plan_v1.json"
    for p,h in ((worker,worker_sha),(parent,"9685eaf34629219321ff75044aa0293024f9da53857935187b14bf35acf404df"),
                (stage/"qwen4_hc_down_regression_v1.py","d877c18c3a3781a199e71c6463e25e4caf5153c39b07aa1510bc6da1d8f24e0a"),
                (stage/"qwen4_hc_down_graph_regression_v1.py","3c8e957996736a6d22c6610201ee4980084337ad3dfe1e1828cf8e273c29493e"),
                (stage/"qwen4_threshold_regression_v3.py","8bb4b3f15004e1a9a5b4a99ef55ff73a5aebfeedce5be992aea3c0ac9d561134"),
                (stage/"qwen4_budget258_regression_v1.py","0ef2a96fc9cc98b918070288ad030f0c2284bb05134780a2fb27a6fed96866ea"),
                (cases,"08f294ce0afb1caeda1daac50b7200ae588a1b983e0176f7ca6848b80e6bef56"),
                (plan,"63254ff23ad307c9e4be7f51049905906e53cc88e8db9f8c5f88f99f7e01124b")):assert fg.sha(p)==h,p
    assert len(list(Path("/content/Qwen4-35B-A3B").glob("*.safetensors")))==33
    with (root/"baseline/.warmed-performance.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=fg.device_identity();assert identity["gpu_uuid"]==uuid and identity["boot_id"]==boot
        p=root/"baseline/qwen4-threshold-regression-v3";j=fg.load(p/"journal.json")
        assert j["identity"]==identity and j["status"]=="completed" and j["returncode"]==0 and j["completed_calls"]==583
        assert fg.sha(p/"report.json")==j["report_sha256"]==EAGER_REPORT_SHA
        assert fg.sha(p/"report_records.jsonl")==j["records_sha256"]==EAGER_RECORDS_SHA
        p=root/"baseline/qwen4-threshold-performance-v1";j=fg.load(p/"journal.json")
        assert j["identity"]==identity and j["status"]=="completed" and j["run"]["returncode"]==0 and j["run"]["completed_timed"]==70
        assert j["regression_report_sha256"]==EAGER_REPORT_SHA and fg.sha(p/"bi_eager.json")==j["run"]["report_sha256"]==performance_sha
        assert fg.sha(p/"bi_eager.log")==j["run"]["log_sha256"]
        assert not work.exists(),"existing Graph regression; inspect"
        overlay=stage_overlay(stage);work.mkdir()
        journal=work/"journal.json";report=work/"report.json";records=work/"report_records.jsonl";log=work/"worker.log"
        d=dict(schema=1,status="running",identity=identity,reference_report_sha256=EAGER_REPORT_SHA,performance_report_sha256=performance_sha,started_unix=time.time())
        fg.save(journal,d)
        cuda=env/"lib/python3.13/site-packages/nvidia/cu13";lib=cuda/"lib"
        E=dict(os.environ,PATH=str(env/"bin")+":"+str(cuda/"bin")+":"+os.environ["PATH"],CUDA_HOME=str(cuda),
            LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia",LD_LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia:"+os.environ.get("LD_LIBRARY_PATH",""),
            PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="2",VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_USE_BREAKABLE_CUDAGRAPH="0",VLLM_BATCH_INVARIANT="1")
        proc=None;rc=-1;start=time.monotonic();pos=0
        try:
            with log.open("x",encoding="utf8") as f:
                proc=subprocess.Popen([str(env/"bin/python"),str(worker),str(overlay),str(cases),str(report),str(plan)],env=E,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            d["worker_pid"]=proc.pid;fg.save(journal,d);print("THRESHOLD_GRAPH_STARTED",proc.pid,flush=True)
            while proc.poll() is None:
                if time.monotonic()-start>2700:d["timed_out"]=True;raise TimeoutError("HC Graph regression deadline")
                with log.open(encoding="utf8",errors="replace") as f:
                    f.seek(pos);chunk=f.read();pos=f.tell()
                lines=[l for l in chunk.splitlines() if l.startswith(("MODEL_GRAPH_CAPTURE","BI_ENGINE_READY","GRAPH_REGRESSION_CASE","GRAPH_REGRESSION_DONE"))]
                if lines:print("\n".join(lines[-20:]),flush=True)
                time.sleep(5)
            rc=proc.returncode
        finally:
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=10)
                rc=proc.returncode
            d.update(returncode=rc,elapsed_seconds=time.monotonic()-start,finished_unix=time.time())
            if report.is_file():
                r=fg.load(report);d.update(report_sha256=fg.sha(report),report_status=r.get("status"),completed_calls=r.get("completed_calls",0))
            if records.is_file():d["records_sha256"]=fg.sha(records)
            if log.is_file():d["log_sha256"]=fg.sha(log)
            ok=rc==0 and d.get("report_status")=="completed" and d.get("completed_calls")==583 and "records_sha256" in d and "log_sha256" in d and not d.get("timed_out",False)
            d["status"]="completed" if ok else "failed";fg.save(journal,d);print("THRESHOLD_GRAPH_FINISHED",d["status"],d.get("completed_calls"),flush=True)
        assert ok,"incomplete Graph run; preserve partial evidence"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("uuid");p.add_argument("boot");p.add_argument("worker_sha");p.add_argument("performance_sha")
    a=p.parse_args();run(a.uuid,a.boot,a.worker_sha,a.performance_sha)
