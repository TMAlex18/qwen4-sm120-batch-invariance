"""Deterministic CPU validation of the finite-score cutoff contract."""
import argparse,hashlib,itertools,json,math,random,struct,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"prototypes"))
import qsa_threshold_reference as ref

WIDTHS=(1,271,272,511,512,513,544,816,1088,1360,2048,2176,4096,4352,4896)
PATTERNS=("unique","quantized","equal","signed_zero","extremes","near_tie","random")
SEED=202612103

def f32(x):return struct.unpack("<f",struct.pack("<f",x))[0]
def scores_for(pattern,n,rng):
    if pattern=="unique":return [f32(i-n/2) for i in rng.sample(range(n),n)]
    if pattern=="quantized":return [f32(rng.randint(-8,8)/8) for _ in range(n)]
    if pattern=="equal":return [f32(-.125)]*n
    if pattern=="signed_zero":return [-0.0 if i%2 else 0.0 for i in range(n)]
    if pattern=="extremes":
        values=[-f32(3.4028234663852886e38),-1.0,-f32(2**-149),-0.0,0.0,f32(2**-149),1.0,f32(3.4028234663852886e38)]
        return [rng.choice(values) for _ in range(n)]
    if pattern=="near_tie":return [f32(1+rng.randint(-4,4)*2**-23) for _ in range(n)]
    return [f32(rng.uniform(-16,16)) for _ in range(n)]

def build():
    rng=random.Random(SEED);checks=0;competitive=0;poison=0;malformed=0;tie_rows=0;small=0;padded=0
    patterns={p:0 for p in PATTERNS}
    for w in WIDTHS:
        for v in sorted({0,1,min(w,511),min(w,512),min(w,513),w}):
            for pattern in PATTERNS:
                a=scores_for(pattern,v,rng);tail=[(float("nan"),float("inf"),-float("inf"),f32(3.4028234663852886e38))[i%4] for i in range(w-v)]
                scores=a+tail
                expected=ref.oracle(scores,v)
                assert ref.threshold_select(scores,v)==expected
                checks+=1;patterns[pattern]+=1;poison+=v<w;competitive+=v>512
                if v>512:
                    cut=sorted(a,reverse=True)[511]
                    assert ref.from_cutoff(scores,v,cut)==expected
                    tie_rows+=sum(x==cut for x in a)>1
                    # Wrong thresholds outside the score range, plus nonfinite
                    # inputs, must be rejected; do not assume adjacent FP32 values
                    # are necessarily wrong.
                    for bad in (min(a)-max(1.,abs(min(a))),max(a)+max(1.,abs(max(a))),float("nan"),float("inf"),-float("inf")):
                        try:ref.from_cutoff(scores,v,bad)
                        except ValueError:malformed+=1
                        else:raise AssertionError("wrong cutoff accepted")
                if w<4896:
                    assert ref.threshold_select(scores+[float("nan")]*(4896-w),v)==expected
                    padded+=1
    # Exhaustive small discrete-score proof check of the certificate + compaction.
    for n in range(1,7):
        for a in itertools.product((-1.,-0.,1.),repeat=n):
            for k in range(1,n+1):
                assert ref.threshold_select(list(a),n,k)==ref.oracle(list(a),n,k);small+=1
    for bad in (float("nan"),float("inf"),-float("inf")):
        for f in (ref.oracle,ref.threshold_select):
            try:f([0.,bad,1.],3)
            except ValueError:malformed+=1
            else:raise AssertionError("nonfinite valid score accepted")
    return dict(schema=1,scope="CPU semantic checks only; no CUDA, actual scorer or timing evidence",
        seed=SEED,widths=list(WIDTHS),patterns=patterns,rows=checks,competitive_rows=competitive,
        invalid_tail_poison_rows=poison,competitive_tie_rows=tie_rows,padded_width_checks=padded,
        exhaustive_small_checks=small,malformed_rejections=malformed,exact=True)
def encode(d):return (json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);a=p.parse_args();d=build()
    with a.output.open("xb") as f:f.write(encode(d))
    print(json.dumps(d));print("REPORT_SHA",hashlib.sha256(a.output.read_bytes()).hexdigest())
