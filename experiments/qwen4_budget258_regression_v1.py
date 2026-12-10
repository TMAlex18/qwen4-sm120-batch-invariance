"""Run the complete frozen V4 numerical gate at budget 258, Eager only."""
import hashlib,sys
from pathlib import Path
SELF=Path(__file__).resolve()
PARENT=SELF.with_name("qwen4_full_bi_v4_regression_v1.py")
PARENT_SHA="17ccade2ac96d9f2c7272b956ce057079f63cb99d2fa073f7efef8e1045c4bfa"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(source):
    changes=[
        ('max_num_seqs=4,max_num_batched_tokens=256,','max_num_seqs=4,max_num_batched_tokens=258,'),
        ('def save():','report.update(budget_candidate=258,budget_regression_worker_sha256=BUDGET_WORKER_SHA)\ndef save():'),
        ('    report["load_seconds"]=time.monotonic()-started','''    assert c.scheduler_config.max_num_batched_tokens==258
    report["resolved_scheduler"]=dict(
        max_num_scheduled_tokens=c.scheduler_config.max_num_scheduled_tokens,
        long_prefill_token_threshold_adaptive=c.scheduler_config.long_prefill_token_threshold_adaptive)
    assert report["resolved_scheduler"]["max_num_scheduled_tokens"] in (None,258)
    assert type(report["resolved_scheduler"]["long_prefill_token_threshold_adaptive"]) is bool
    report["load_seconds"]=time.monotonic()-started'''),
        ('        if recording:\n            trace["schedule_calls"]+=1','''        if recording:
            assert self.max_num_scheduled_tokens==258
            assert self.adaptive_long_prefill_threshold==report["resolved_scheduler"]["long_prefill_token_threshold_adaptive"]
            trace["schedule_calls"]+=1'''),
        ('            steps.append(step)','''            assert sum(r[-1] for r in step)<=258
            steps.append(step)'''),
        ('scope="real checkpoint V4 frozen short-context and diverse 16K long-generation regression; Top-20 only"','scope="real checkpoint V4 Eager budget-258 candidate; frozen 583-call regression; Top-20 only"'),
    ]
    for a,b in changes:
        assert source.count(a)==1,a
        source=source.replace(a,b)
    return source
def main():
    assert len(sys.argv)==5
    assert sha(PARENT)==PARENT_SHA
    source=transform(PARENT.read_text(encoding="utf8"))
    exec(compile(source,str(PARENT),"exec"),dict(__name__="__main__",__file__=str(PARENT),BUDGET_WORKER_SHA=sha(SELF)))
if __name__=="__main__":main()
