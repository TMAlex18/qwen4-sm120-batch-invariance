"""One bounded foreground strict threshold full-model numerical regression."""
import argparse,fcntl,hashlib,json,os,signal,subprocess,time,zipfile
from pathlib import Path
import qwen4_warmed_performance_foreground_v2 as fg
ARCHIVE_SHA="34246f5f0f903c83c052cebbdb1850e8cde4f7f39657d5fae81fa197913d81d6"
REF_SHA="f6a736a336481a9051a7e365cdab7a39aa84eac01461777c12f415e0b1abf816"
REF_RECORDS="264679a56a5e41452319bb6d99f73d8d8e23168bc5df1eee565da2d2ee857cec"
ISO_SHA="18315a096eff1b285e5d46e5964d4dedf86fafc68b0fc04842aaf2406c9ec0d2"
PERF_SHA="c10202be3031b3e5321be718c7ff89f269ad62b75a99c4e6d49108c670fdb513"
def stage_overlay(stage):
    folder=stage/"qwen4-strict-threshold-overlay-v2";archive=folder.with_suffix(".zip")
    assert fg.sha(archive)==ARCHIVE_SHA
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        assert len(names)==16 and len(set(names))==16 and all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in names)
        if not folder.exists():
            folder.mkdir();z.extractall(folder)
        assert all((folder/n).is_file() and (folder/n).read_bytes()==z.read(n) for n in names)
    return folder
def run(uuid,boot,worker_sha):
    root=Path("/content/qwen4-tools");stage=Path("/content/g4-restore-stage");env=root/"vllm-env"
    work=root/"baseline/qwen4-threshold-regression-v3"
    worker=stage/"qwen4_threshold_regression_v3.py";parent=stage/"qwen4_full_bi_v4_regression_v1.py"
    budget=stage/"qwen4_budget258_regression_v1.py";cases=stage/"qwen4_budget258_regression_cases.json";plan=stage/"qwen4_v4_regression_plan_v1.json"
    assert fg.sha(worker)==worker_sha and fg.sha(stage/"qwen4_hc_down_regression_v1.py")=="d877c18c3a3781a199e71c6463e25e4caf5153c39b07aa1510bc6da1d8f24e0a"
    assert fg.sha(parent)=="17ccade2ac96d9f2c7272b956ce057079f63cb99d2fa073f7efef8e1045c4bfa"
    assert fg.sha(budget)=="0ef2a96fc9cc98b918070288ad030f0c2284bb05134780a2fb27a6fed96866ea"
    assert fg.sha(cases)=="08f294ce0afb1caeda1daac50b7200ae588a1b983e0176f7ca6848b80e6bef56"
    assert fg.sha(plan)=="d36d2ad57598df5da159d83b8bf308f95a45e865dfa056aaf31d64cd5b892907"
    assert len(list(Path("/content/Qwen4-35B-A3B").glob("*.safetensors")))==33
    with (root/"baseline/.warmed-performance.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=fg.device_identity();assert identity["gpu_uuid"]==uuid and identity["boot_id"]==boot
        for name,h in (("qwen4-hc-down-regression-v1",REF_SHA),("qsa-threshold-joint-probe-v1",ISO_SHA),("qsa-threshold-strict-benchmark-v1",PERF_SHA)):
            p=root/"baseline"/name;j=fg.load(p/"journal.json")
            assert j["identity"]==identity and j["status"]=="completed" and j["returncode"]==0
            assert fg.sha(p/"report.json")==j["report_sha256"]==h
            if name=="qwen4-hc-down-regression-v1":assert fg.sha(p/"report_records.jsonl")==j["records_sha256"]==REF_RECORDS
        assert not work.exists(),"existing regression; inspect"
        overlay=stage_overlay(stage);work.mkdir()
        journal=work/"journal.json";report=work/"report.json";records=work/"report_records.jsonl";log=work/"worker.log"
        d=dict(schema=1,status="running",identity=identity,reference_report_sha256=REF_SHA,isolation_report_sha256=ISO_SHA,performance_report_sha256=PERF_SHA,started_unix=time.time())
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
            d["worker_pid"]=proc.pid;fg.save(journal,d);print("THRESHOLD_MODEL_STARTED",proc.pid,flush=True)
            while proc.poll() is None:
                if time.monotonic()-start>2700:d["timed_out"]=True;raise TimeoutError("threshold regression deadline")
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
            d["status"]="completed" if ok else "failed";fg.save(journal,d);print("THRESHOLD_MODEL_FINISHED",d["status"],d.get("completed_calls"),flush=True)
        assert ok,"incomplete regression; preserve partial evidence"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("uuid");p.add_argument("boot");p.add_argument("worker_sha")
    a=p.parse_args();run(a.uuid,a.boot,a.worker_sha)
