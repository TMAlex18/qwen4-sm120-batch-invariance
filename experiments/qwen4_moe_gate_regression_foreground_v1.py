"""One bounded foreground MoE gate-only full-model numerical regression."""
import argparse,fcntl,hashlib,json,os,signal,subprocess,time,zipfile
from pathlib import Path
import qwen4_warmed_performance_foreground_v2 as fg
ARCHIVE_SHA="1240de138f4aa8378979b7908e4bc867092d96a2d446952f440ea9e7475a0d64"
REF_SHA="da8f76f4920bc3c09eeb26985a7c837258b5e33a3164da349ba49f70c42a2ef0"
REF_RECORDS="3ab5d7e5ee82ba8d4b0a04ce1ab1d55f18f78fd4cc6a6e5548c64078880f9063"
ISO_SHA="44a849bb11674f747a775b83b1ff401d102e36c32e94546c2f3be343e4d60a33"
PROJ_SHA="c4a4947124ecb14ffedbb5382db1f27a8367c749687e9b53ce3d7cc11c84a411"
def stage_overlay(stage):
    folder=stage/"qwen4-moe-gate-overlay-v1";archive=folder.with_suffix(".zip")
    assert fg.sha(archive)==ARCHIVE_SHA
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        assert len(names)==18 and len(set(names))==18 and all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in names)
        if not folder.exists():
            folder.mkdir();z.extractall(folder)
        assert all((folder/n).is_file() and (folder/n).read_bytes()==z.read(n) for n in names)
    return folder
def run(uuid,boot,worker_sha):
    root=Path("/content/qwen4-tools");stage=Path("/content/g4-restore-stage");env=root/"vllm-env"
    work=root/"baseline/qwen4-moe-gate-regression-v1"
    worker=stage/"qwen4_moe_gate_regression_v1.py";parent=stage/"qwen4_full_bi_v4_regression_v1.py"
    budget=stage/"qwen4_budget258_regression_v1.py";cases=stage/"qwen4_budget258_regression_cases.json";plan=stage/"qwen4_v4_regression_plan_v1.json"
    assert fg.sha(stage/"qwen4_threshold_regression_v3.py")=="8bb4b3f15004e1a9a5b4a99ef55ff73a5aebfeedce5be992aea3c0ac9d561134"
    assert fg.sha(worker)==worker_sha and fg.sha(stage/"qwen4_hc_down_regression_v1.py")=="d877c18c3a3781a199e71c6463e25e4caf5153c39b07aa1510bc6da1d8f24e0a"
    assert fg.sha(parent)=="17ccade2ac96d9f2c7272b956ce057079f63cb99d2fa073f7efef8e1045c4bfa"
    assert fg.sha(budget)=="0ef2a96fc9cc98b918070288ad030f0c2284bb05134780a2fb27a6fed96866ea"
    assert fg.sha(cases)=="08f294ce0afb1caeda1daac50b7200ae588a1b983e0176f7ca6848b80e6bef56"
    assert fg.sha(plan)=="d36d2ad57598df5da159d83b8bf308f95a45e865dfa056aaf31d64cd5b892907"
    assert len(list(Path("/content/Qwen4-35B-A3B").glob("*.safetensors")))==33
    with (root/"baseline/.warmed-performance.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=fg.device_identity();assert identity["gpu_uuid"]==uuid and identity["boot_id"]==boot
        for name,h in (("qwen4-threshold-regression-v3",REF_SHA),("qwen4-moe-gate-exhaustive-v1",ISO_SHA),("qwen4-moe-projection-probe-v1",PROJ_SHA)):
            p=root/"baseline"/name;j=fg.load(p/"journal.json")
            assert j["identity"]==identity and j["status"]=="completed" and j["returncode"]==0
            assert fg.sha(p/"report.json")==j["report_sha256"]==h
            assert fg.sha(p/"worker.log")==j["log_sha256"]
            if name=="qwen4-threshold-regression-v3":assert fg.sha(p/"report_records.jsonl")==j["records_sha256"]==REF_RECORDS
        assert not work.exists(),"existing regression; inspect"
        overlay=stage_overlay(stage);work.mkdir()
        journal=work/"journal.json";report=work/"report.json";records=work/"report_records.jsonl";log=work/"worker.log"
        d=dict(schema=1,status="running",identity=identity,reference_report_sha256=REF_SHA,isolation_report_sha256=ISO_SHA,projection_report_sha256=PROJ_SHA,started_unix=time.time())
        fg.save(journal,d)
        cuda=env/"lib/python3.13/site-packages/nvidia/cu13";lib=cuda/"lib"
        E=dict(os.environ,PATH=str(env/"bin")+":"+str(cuda/"bin")+":"+os.environ["PATH"],
            CUDA_HOME=str(cuda),LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia",LD_LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia:"+os.environ.get("LD_LIBRARY_PATH",""),
            PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="2",VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_USE_BREAKABLE_CUDAGRAPH="0",VLLM_BATCH_INVARIANT="1")
        proc=None;rc=-1;start=time.monotonic();pos=0
        try:
            with log.open("x",encoding="utf8") as f:
                proc=subprocess.Popen([str(env/"bin/python"),str(worker),str(overlay),str(cases),str(report),str(plan)],env=E,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            d["worker_pid"]=proc.pid;fg.save(journal,d);print("MOE_GATE_MODEL_STARTED",proc.pid,flush=True)
            while proc.poll() is None:
                if time.monotonic()-start>2700:d["timed_out"]=True;raise TimeoutError("MoE gate regression deadline")
                with log.open(encoding="utf8",errors="replace") as f:
                    f.seek(pos);chunk=f.read();pos=f.tell()
                lines=[l for l in chunk.splitlines() if l.startswith(("BI_ENGINE_READY","V4_REGRESSION_PROGRESS","V4_REGRESSION_DONE"))]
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
            d["status"]="completed" if ok else "failed";fg.save(journal,d);print("MOE_GATE_MODEL_FINISHED",d["status"],d.get("completed_calls"),flush=True)
        assert ok,"incomplete regression; preserve partial evidence"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("uuid");p.add_argument("boot");p.add_argument("worker_sha")
    a=p.parse_args();run(a.uuid,a.boot,a.worker_sha)
