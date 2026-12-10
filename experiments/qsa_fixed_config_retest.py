"""Independent synthetic BF16 QSA topology retest; never alters serving code."""
from pathlib import Path
import hashlib, json, math, random, statistics, sys
import torch

source, setup, candidate_path, report_path = map(Path, sys.argv[1:5])
sha = lambda p: hashlib.file_digest(Path(p).open('rb'), 'sha256').hexdigest()
assert not report_path.exists()
assert sha(source) == '5234a9f92f30cf2cf6f633183bc134c16ad626be0ff6448feaba3f75b3cd9f09'
text = source.read_text(encoding='utf-8')
marker = '\ntry:\n with torch.inference_mode():'
assert text.count(marker) == 1
argv = sys.argv[:]
sys.argv = [str(source), str(setup), str(candidate_path), str(report_path)]
ns = {'__name__': 'qsa_retest_setup', '__file__': str(source)}
try:
    exec(compile(text.split(marker, 1)[0], str(source), 'exec'), ns)
finally:
    sys.argv = argv
original, candidate, dispatch = (ns[k] for k in ('original', 'candidate', 'dispatch'))
select, ref, call, bits, samples, allocation, make_input = (ns[k] for k in ('select','ref','call','bits','samples','allocation','make_input'))
fixture = ns['ns']
PAGE, H, KV, DIM = (fixture[k] for k in ('PAGE','H','KV','DIM'))
configs = ns['configs']
seed = 20261206
rng = random.Random(seed)
torch.manual_seed(seed)
torch.set_float32_matmul_precision('highest')

def context(length):
    pages = math.ceil(length / PAGE)
    rand = fixture['rand']
    k = rand((4 * pages, PAGE, KV, DIM)); v = rand(k.shape)
    table = [[i * pages + j for j in range(pages)] for i in range(4)]
    q = rand((4, min(length, 128), H, DIM)); g = rand(q.shape)
    return k, v, table, q, g

def choose(label):
    if label == 'baseline':
        candidate._select_config = dispatch
        return False
    select(configs[label])
    return True

report = {'device': torch.cuda.get_device_name(), 'seed': seed,
          'source_sha256': fixture['BASE_SHA'], 'candidate_sha256': fixture['CANDIDATE_SHA'],
          'prior_probe_sha256': sha(source), 'setup_sha256': sha(setup),
          'scope': 'synthetic BF16 selected K/V; no serving configuration changed',
          'timing': 'five randomized paired blocks, ten calls per label per block, warmup excluded',
          'reference_rel_l2_limit': .015, 'configs': configs, 'rows': []}

def save():
    tmp = report_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.replace(report_path)

try:
    with torch.inference_mode():
        for length in (127, 1088, 1089, 8193):
            ctx = context(length)
            serial = make_input(ctx, length, 1, False)
            refs = {}
            for label in configs:
                refs[label] = call(candidate, serial, choose(label)).clone()
            torch.cuda.synchronize()
            shapes = [(True, n) for n in (1, 32, 128, 256, 512) if n <= 4*min(length,128)] + [(False,1),(False,4)]
            rng.shuffle(shapes)
            for prefill, n in shapes:
                data = make_input(ctx, length, n, prefill); target = data[2]
                expected = ref(ctx, data, length)
                base = call(candidate,data,choose('baseline')); old = call(original,data,False)
                torch.cuda.synchronize(); assert bits(base,old)
                labels = ['baseline', *configs]
                checks = {}; timings = {k: [] for k in labels}; peaks = {}
                for label in labels:
                    bi = choose(label); out = call(candidate,data,bi); repeat = call(candidate,data,bi)
                    torch.cuda.synchronize()
                    if label != 'baseline':
                        rel = float(torch.linalg.vector_norm(out[target].float()-expected)/torch.linalg.vector_norm(expected).clamp_min(1e-12))
                        checks[label] = {'exact_target':bits(out[target:target+1],refs[label]),'exact_repeat':bits(out,repeat),'finite':bool(torch.isfinite(out).all()),'reference_rel_l2':rel}
                    for _ in range(3):call(candidate,data,bi)
                    torch.cuda.synchronize();peaks[label]=allocation(data,bi)
                    del out,repeat
                for _ in range(5):
                    order = labels[:]; rng.shuffle(order)
                    for label in order:
                        timings[label].append(samples(data,choose(label),10))
                for label in configs:
                    ratios=[a/b for a,b in zip(timings[label],timings['baseline'])]
                    report['rows'].append({'context':length,'mode':'prefill' if prefill else 'decode','query_rows':n,'config':label,**checks[label], 'latency_samples_us':timings[label], 'baseline_samples_us':timings['baseline'], 'paired_ratio':statistics.median(ratios),'peak_increment_bytes':peaks[label],'baseline_peak_increment_bytes':peaks['baseline']})
                save();print('RETEST_CASE',length,prefill,n,flush=True)
                del data,base,old,expected
            del ctx,serial,refs
finally:
    candidate._select_config=dispatch
report['installed_source_unchanged']=sha(original.__file__)==fixture['BASE_SHA']
report['summary']={}
for label in configs:
    rows=[r for r in report['rows'] if r['config']==label];pf=[r for r in rows if r['mode']=='prefill'];de=[r for r in rows if r['mode']=='decode']
    z={'n':len(rows),'exact':sum(r['exact_target'] and r['exact_repeat'] and r['finite'] for r in rows),'max_reference_rel_l2':max(r['reference_rel_l2'] for r in rows),'max_peak_mib':max(r['peak_increment_bytes']/2**20 for r in rows),'prefill_median_ratio':statistics.median(r['paired_ratio'] for r in pf),'prefill_max_ratio':max(r['paired_ratio'] for r in pf),'decode_median_ratio':statistics.median(r['paired_ratio'] for r in de)}
    report['summary'][label]=z;print('RETEST_RESULT',label,json.dumps(z),flush=True)
report['pass']=report['installed_source_unchanged'] and all(z['exact']==z['n'] and z['max_reference_rel_l2']<=.015 for z in report['summary'].values())
save();print('RETEST_DONE',len(report['rows']),report['pass'],flush=True)
