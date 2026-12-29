"""Compare disjoint production segments of the eight selected R18 thermal histories."""
import argparse
import hashlib
from itertools import combinations
import json
from math import fsum, hypot
from pathlib import Path
from statistics import fmean, stdev

import cmc_release
import spin_glass_equilibration as ea
from spin_glass_audit import compare, parse_rows, unique_fields, validate

REPORT = '25633d29b0ddc882a20f8188894f8eb6d2ad321e2ebe7383d227f4eb0a26812a'
OFFSETS = ea.OFFSETS[:2]
INTERVALS = ((0, 128), (128, 256), (512, 640))


def checked(path, digest):
    raw = path.read_bytes()
    validate(hashlib.sha256(raw).hexdigest() == digest, f'changed input {path}')
    return raw


def histories(root):
    raw = checked(root/'cmc-1226-r18/ea-report.json', REPORT)
    archive = json.loads(raw, object_pairs_hook=unique_fields)
    original = cmc_release.read(root, 'cmc-1226-r11/glass.json')
    decision = ea.release(original, len(archive['original_zero']))
    validate(decision == (archive['release_pass'], archive['r11_joint_unique'], archive['r11_required']),
             'inconsistent R11 decision')
    data = {}
    for path, offset, n, seeds in ea.sources():
        name = str(path.relative_to(ea.TARGET))
        raw = checked(root/name, archive['sha256'][name])
        if offset not in OFFSETS:
            continue
        rows = parse_rows([json.loads(line, object_pairs_hook=unique_fields)
                           for line in raw.splitlines()], name)
        validate([r['disorder_seed'] for r in rows] == list(seeds), name)
        for d, r in zip(seeds, rows, strict=True):
            validate((r['thermal_seed'], r['blocks'], r['block_size'], r['warmup'], r['l']) ==
                     (d+offset, n, 512, 65536, 10), name)
            data[d, offset, n] = r
    return data


def segment(m, n, a, b):
    if not m:
        return b['mean'], b['thermal_stderr']
    tail = ea.drift(m, n, a, b)
    return tail['segment_mean'], tail['added_block_se']


def reconstruct(data):
    values = {}
    checks = 0
    for d in ea.DISORDERS:
        for offset in OFFSETS:
            ea.check_prefix(data[d, offset, 256], data[d, offset, 512])
            for m, n in INTERVALS:
                b = data[d, offset, n]
                a = data.get((d, offset, m))
                if m:
                    ea.check_prefix(a, b)
                for j, last in enumerate(b['temperatures']):
                    beta = last['beta']
                    first = a['temperatures'][j] if m else {}
                    for field in ea.FIELDS:
                        values[d, offset, n, beta, field] = segment(m, n, first.get(field), last[field])
                    hist = last['overlap_histogram']
                    if m:
                        hist = [y-x for x, y in zip(first['overlap_histogram'], hist, strict=True)]
                    validate(sum(hist) == 65536 and min(hist) >= 0, 'segment counts')
                    for power, field in ((2, 'overlap_squared'), (4, 'overlap_fourth')):
                        exact = fsum(c*(2*i/b['sites']-1)**power for i, c in enumerate(hist) if c)/65536
                        validate(compare(exact, values[d, offset, n, beta, field][0]), (d, offset, n, beta, field))
                        checks += 1
    return values, checks


def contrasts(values):
    ends = [n for _, n in INTERVALS]
    for j in range(49):
        beta = j/40
        for field in ea.FIELDS:
            def point(d, offset, n):
                return values[d, offset, n, beta, field]

            for d in ea.DISORDERS:
                for offset in OFFSETS:
                    for m, n in combinations(ends, 2):
                        x, sx = point(d, offset, m)
                        y, sy = point(d, offset, n)
                        yield 'within', beta, field, [d, d+offset, m, n], y-x, sx+sy
                for n in ends:
                    (x, sx), (y, sy) = [point(d, o, n) for o in OFFSETS]
                    yield 'between', beta, field, [d, n], y-x, hypot(sx, sy)
            for m in ends[:2]:
                deltas = [fmean(point(d, o, 640)[0]-point(d, o, m)[0] for o in OFFSETS)
                          for d in ea.DISORDERS]
                yield 'paired', beta, field, [m, 640], fmean(deltas), stdev(deltas)/len(deltas)**0.5


def screen(rows):
    result = {}
    for kind, limit in [('within', 1), ('between', 3), ('paired', 3)]:
        group = [r for r in rows if r['kind'] == kind]
        flags = [r for r in group if abs(r['delta']) > limit*r['scale']]
        worst = max(group, key=lambda r: abs(r['delta'])/r['scale'] if r['scale'] else
                    (float('inf') if r['delta'] else 0))
        result[kind] = dict(total=len(group), flagged=len(flags), worst=worst,
                            by_field={k: sum(r['field'] == k for r in flags) for k in ea.FIELDS})
    return result


def analyze(root):
    data = histories(root)
    values, checks = reconstruct(data)
    trips = [data[1110424, 50000, n]['ladders'][0]['round_trips'][3] for n in (128, 256, 512, 640)]
    rows = [dict(kind=k, beta=b, field=f, indices=i, delta=x, scale=s)
            for k, b, f, i, x, s in contrasts(values)]
    full = screen(rows)
    return dict(scope='selected histories, nominal block errors, unadjusted comparisons',
                publishable=False, diagnostic_passed=not any(g['flagged'] for g in full.values()),
                cumulative_trips=trips, added_trips=[b-a for a, b in zip(trips, trips[1:])],
                histogram_checks=checks, intervals=INTERVALS, all=full,
                cold=screen([r for r in rows if r['beta'] >= 1]), contrasts=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=ea.TARGET)
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()
    try:
        result = analyze(args.root)
        print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, LookupError, TypeError, ArithmeticError, RecursionError) as error:
        parser.error(str(error))
    raise SystemExit(int(args.strict and not result['diagnostic_passed']))
