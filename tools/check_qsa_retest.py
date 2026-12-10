"""Validate archived fixed-topology synthetic QSA retest without a GPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

EXPECTED_SHA256 = '45db1720838d45028e364a8f72826eeeb837441edfef67ff8002f6818768d26c'
EXPECTED_CONFIGS = {'fixed33', 'fixed8', 'fixed4', 'fixed2'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(path):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == EXPECTED_SHA256, 'report hash mismatch')
    report = json.loads(raw)
    require(report['pass'] is True and report['installed_source_unchanged'] is True, 'report gate failed')
    rows = report['rows']
    require(set(report['summary']) == EXPECTED_CONFIGS and len(rows) == 108, 'incomplete report')
    expected = set()
    for length in (127, 1088, 1089, 8193):
        for n in (1, 32, 128, 256, 512):
            if n <= 4 * min(length, 128):
                expected.add((length, 'prefill', n))
        for n in (1, 4):
            expected.add((length, 'decode', n))
    seen = set()
    for row in rows:
        key = (row['context'], row['mode'], row['query_rows'], row['config'])
        require(key not in seen, 'duplicate row')
        seen.add(key)
        a, b = row['latency_samples_us'], row['baseline_samples_us']
        require(len(a) == len(b) == 5 and all(math.isfinite(v) and v > 0 for v in a+b), 'invalid timing')
        require(math.isclose(row['paired_ratio'], statistics.median(x/y for x,y in zip(a,b)), rel_tol=1e-12), 'paired ratio mismatch')
        require(row['exact_target'] is True and row['exact_repeat'] is True and row['finite'] is True, 'correctness failure')
        require(0 <= row['reference_rel_l2'] <= .015, 'reference error outside gate')
        require(all(isinstance(row[k], int) and row[k] >= 0 for k in ('peak_increment_bytes', 'baseline_peak_increment_bytes')), 'invalid allocation')
    require(seen == {(*k, c) for k in expected for c in EXPECTED_CONFIGS}, 'coverage mismatch')
    result = {}
    for label in sorted(EXPECTED_CONFIGS):
        group = [r for r in rows if r['config'] == label]
        pre = [r for r in group if r['mode'] == 'prefill']
        dec = [r for r in group if r['mode'] == 'decode']
        s = report['summary'][label]
        require(len(group) == s['n'] == s['exact'] == 27, 'count mismatch')
        computed = dict(prefill_median_ratio=statistics.median(r['paired_ratio'] for r in pre), prefill_max_ratio=max(r['paired_ratio'] for r in pre), decode_median_ratio=statistics.median(r['paired_ratio'] for r in dec), max_peak_mib=max(r['peak_increment_bytes'] for r in group)/2**20, max_reference_rel_l2=max(r['reference_rel_l2'] for r in group))
        require(all(math.isclose(v, s[k], rel_tol=1e-12) for k,v in computed.items()), 'summary mismatch')
        result[label] = {k: round(v, 6) for k,v in computed.items()}
    return {'pass': True, 'rows': len(rows), 'summary': result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', nargs='?', type=Path, default=Path(__file__).resolve().parents[1]/'benchmarks/qsa-sm120/qsa_fixed_config_retest_v1.json')
    args = parser.parse_args()
    try:
        print(json.dumps(validate(args.report), indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f'FAIL: {exc}\n')
