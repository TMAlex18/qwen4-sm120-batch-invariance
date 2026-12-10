"""Run the frozen Eager benchmark with only the scheduler budget changed to 258."""
import hashlib,sys
from pathlib import Path
SELF=Path(__file__).resolve()
PARENT=SELF.with_name("qwen4_warmed_performance_v1.py")
PARENT_SHA="0794876fe12ee0e59d4487c6997f16cbfd5b1ccb132a2e907c1bb57e381174fd"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(source):
    replacements=[
        ('max_num_batched_tokens=256,','max_num_batched_tokens=258,'),
        ('a["max_num_batched_tokens"]==256','a["max_num_batched_tokens"]==258'),
        ('def save():','report.update(budget_worker_sha256=BUDGET_WORKER_SHA, budget_candidate=258)\ndef save():'),
        ('    a=report["actual_config"]','''    a=report["actual_config"]
    report["resolved_scheduler"]=dict(
        max_num_scheduled_tokens=c.scheduler_config.max_num_scheduled_tokens,
        long_prefill_token_threshold_adaptive=c.scheduler_config.long_prefill_token_threshold_adaptive)
    assert report["resolved_scheduler"]["max_num_scheduled_tokens"] in (None,258)
    assert type(report["resolved_scheduler"]["long_prefill_token_threshold_adaptive"]) is bool'''),
        ('            before={k:(r.num_computed_tokens,r.num_prompt_tokens) for k,r in self.requests.items()}','''            assert self.max_num_scheduled_tokens==258
            assert self.adaptive_long_prefill_threshold==report["resolved_scheduler"]["long_prefill_token_threshold_adaptive"]
            before={k:(r.num_computed_tokens,r.num_prompt_tokens) for k,r in self.requests.items()}'''),
        ('            if step:steps.append(step)','''            if step:
                assert sum(r[-1] for r in step)<=258
                steps.append(step)'''),
    ]
    for a,b in replacements:
        assert source.count(a)==1,a
        source=source.replace(a,b)
    return source
def main():
    assert len(sys.argv)==5 and sys.argv[4]=="bi_eager"
    assert sha(PARENT)==PARENT_SHA
    source=transform(PARENT.read_text(encoding="utf-8"))
    exec(compile(source,str(PARENT),"exec"),dict(__name__="__main__",__file__=str(PARENT),BUDGET_WORKER_SHA=sha(SELF)))
if __name__=="__main__":main()
