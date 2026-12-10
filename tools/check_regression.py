"""Offline validation of ordinary-workload regression records; no GPU needed."""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
import math
import statistics
import struct
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1] / 'benchmarks' / 'baseline'

class InvalidRun(ValueError):
    pass

def require(ok, message):
    if not ok:
        raise InvalidRun(message)

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def make_plan(cases):
    names = [c['name'] for c in cases]
    require(len(names) == len(set(names)), 'duplicate case name')
    groups = {f: [c['name'] for c in cases if c['family'] == f]
              for f in ('primary', 'boundary', 'fixed_prefix')}
    require([len(v) for v in groups.values()] == [8, 40, 23], 'unexpected case counts')
    primary, boundary, fixed = groups.values()
    plan = {}
    def add(label, names, limit, trial):
        key = (label, trial)
        require(key not in plan, 'duplicate plan key')
        plan[key] = (names, limit)
    for trial in range(1, 6):
        for k in primary:
            for bs in (1, 2, 3, 4):
                add(f'homogeneous/{k}/{bs}', [k] * bs, 1, trial)
        for order in (primary[:4], primary[4:], primary[:4][::-1], primary[4:][::-1]):
            add('mixed/' + ','.join(order), order, 1, trial)
    for trial in range(1, 4):
        for k in boundary:
            for bs in (1, 2):
                add(f'boundary/{k}/{bs}', [k] * bs, 1, trial)
    for k in fixed:
        for bs in (1, 2):
            add(f'prefix/{k}/{bs}', [k] * bs, 1, 1)
    for trial in (1, 2):
        for k in primary:
            for bs in (1, 2, 4):
                add(f'generate/{k}/{bs}', [k] * bs, 64, trial)
    require(len(plan) == 514, 'unexpected plan size')
    return plan

def validate_output(out, limit):
    ids, steps = out['ids'], out['top']
    require(isinstance(ids, list) and 0 < len(ids) <= limit and len(ids) == len(steps), 'invalid output length')
    for token, step in zip(ids, steps):
        require(type(token) is int and token >= 0, 'invalid generated token')
        require(isinstance(step, dict) and len(step) == 20 and str(token) in step, 'invalid top-20 dictionary')
        require(all(k.isascii() and k.isdigit() and str(int(k)) == k and type(v) in (int, float) and math.isfinite(v) for k, v in step.items()), 'invalid logprob')

def validate_round(path, cases):
    plan = make_plan(cases)
    lengths = {c['name']: len(c['ids']) for c in cases}
    records = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            require(line.endswith('\n'), 'incomplete JSONL record')
            r = json.loads(line)
            key = (r['condition'], r['trial'])
            require(key in plan and key not in records, f'unexpected/duplicate condition: {key}')
            names, limit = plan[key]
            require((r['names'], r['limit']) == (names, limit), 'workload identity mismatch')
            require(len(r['outputs']) == len(names), 'output count mismatch')
            for out in r['outputs']:
                validate_output(out, limit)
            if limit == 1:
                m = r['metrics']; prompt_count = sum(lengths[n] for n in names)
                require(r['one_iteration_verified'] is True and m['iterations'] == 1, 'single-iteration check failed')
                require(m['vllm:prefix_cache_hits'] == 0 and m['vllm:spec_decode_num_draft_tokens'] == 0, 'unexpected cache hits or drafts')
                require(m['iteration_tokens'] == prompt_count + len(names), 'iteration token accounting mismatch')
                require(m['vllm:prefix_cache_queries'] in (0, prompt_count), 'prefix query accounting mismatch')
            records[key] = r
    require(set(records) == set(plan), f'incomplete workload: {len(records)}/{len(plan)}')
    require(sum(r['limit'] == 1 for r in records.values()) == 466, 'single-token count mismatch')
    require(sum(len(r['outputs']) for r in records.values()) == 1021, 'total output count mismatch')
    return records

def exact_step(a, b):
    # Compare finite decoded JSON floats, including sign of zero. Not a claim
    # about inaccessible original tensor bytes or unreported vocabulary logits.
    return a.keys() == b.keys() and all(struct.pack('>d', a[k]) == struct.pack('>d', b[k]) for k in a)

def exact_output(a, b):
    return a['ids'] == b['ids'] and len(a['top']) == len(b['top']) and all(exact_step(x, y) for x, y in zip(a['top'], b['top']))

def first_metrics(a, b):
    x, y = a['top'][0], b['top'][0]; common = set(x) & set(y)
    return (a['ids'][0] == b['ids'][0], exact_step(x, y), len(common),
            statistics.mean(abs(x[k] - y[k]) for k in common) if common else None)

def aggregate(pairs):
    n = len(pairs)
    return {'n': n, 'top1': sum(p[0] for p in pairs), 'exact_top20': sum(p[1] for p in pairs),
            'mean_overlap': statistics.mean(p[2] for p in pairs) if n else None,
            'mean_common_logprob_mae': statistics.mean(p[3] for p in pairs if p[3] is not None) if any(p[3] is not None for p in pairs) else None}

def summarize(records):
    refs = {}; long_refs = {}; groups = collections.defaultdict(list); repeats = collections.defaultdict(list)
    for r in records.values():
        repeats[r['condition']].append(r)
        if len(r['names']) == 1:
            (refs if r['limit'] == 1 else long_refs).setdefault(r['names'][0], r['outputs'][0])
    long_count = long_exact = long_token_exact = 0
    for r in records.values():
        bs = len(r['names'])
        for name, out in zip(r['names'], r['outputs']):
            if r['limit'] == 1:
                groups[bs].append(first_metrics(refs[name], out))
            else:
                ref = long_refs[name]; long_count += 1
                long_token_exact += ref['ids'] == out['ids']; long_exact += exact_output(ref, out)
    repeated = [rr for rr in repeats.values() if len(rr) > 1]
    repeat_exact = sum(all(all(exact_output(a, b) for a, b in zip(rr[0]['outputs'], r['outputs'])) for r in rr[1:]) for rr in repeated)
    return {'single_token': {str(bs): aggregate(v) for bs, v in sorted(groups.items())},
            'long_generation_vs_serial': {'n': long_count, 'exact_token_ids': long_token_exact, 'exact_output': long_exact},
            'repeated_conditions': {'n': len(repeated), 'exact_output': repeat_exact}}

def compare_modes(a, b):
    require(a.keys() == b.keys(), 'round plans differ')
    groups = collections.defaultdict(list); n = same = exact = 0
    for k, r in a.items():
        for x, y in zip(r['outputs'], b[k]['outputs']):
            if r['limit'] == 1:
                groups[len(r['names'])].append(first_metrics(x, y))
            else:
                n += 1; same += x['ids'] == y['ids']; exact += exact_output(x, y)
    return {'single_token': {str(bs): aggregate(v) for bs, v in sorted(groups.items())},
            'long_generation': {'n': n, 'exact_token_ids': same, 'exact_output': exact}}

def check_lock(raw):
    for line in (BASELINE / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, name = line.split(maxsplit=1)
        if name not in ('eager.jsonl', 'graph.jsonl'):
            continue
        with (raw / name).open('rb') as f:
            require(hashlib.file_digest(f, 'sha256').hexdigest() == digest, f'hash mismatch: {name}')

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw_dir', type=Path)
    p.add_argument('--verify-baseline', action='store_true')
    p.add_argument('--require-invariant', action='store_true', help='return 2 when observed outputs differ from serial references')
    args = p.parse_args(argv)
    try:
        cases = read_json(BASELINE / 'cases.json')
        require(read_json(args.raw_dir / 'cases.json') == cases, 'input suite mismatch')
        if args.verify_baseline:
            check_lock(args.raw_dir)
        rounds = {m: validate_round(args.raw_dir / (m + '.jsonl'), cases) for m in ('eager', 'graph')}
        report = {'modes': {m: summarize(r) for m, r in rounds.items()}, 'cross_mode': compare_modes(*rounds.values())}
        ok = all(all(x['exact_top20'] == x['n'] and x['top1'] == x['n'] for x in m['single_token'].values()) and m['long_generation_vs_serial']['exact_output'] == m['long_generation_vs_serial']['n'] and m['repeated_conditions']['exact_output'] == m['repeated_conditions']['n'] for m in report['modes'].values())
        report['observed_batch_invariance'] = ok
        print(json.dumps(report, indent=2, allow_nan=False))
        return 2 if args.require_invariant and not ok else 0
    except (OSError, KeyError, TypeError, ValueError) as e:
        print(f'INVALID RUN: {e}', file=sys.stderr)
        return 1

if __name__ == '__main__':
    raise SystemExit(main())
