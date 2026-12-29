"""R18 finite Gibbs reconstruction. All logarithms are natural."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

from gibbs_audit import finite_number, unique_record


def grid(m):
    return [125 + 50*(i+.5)/m for i in range(m)]


def stitch(histograms, z):
    """Divide by the volume-specific empty weight and remove activity."""
    if not math.isfinite(z) or z <= 0:
        raise ValueError('invalid activity')
    q = [0.0]
    for lo, hi in histograms:
        if not all(math.isfinite(x) and x > 0 for x in (lo, hi)):
            raise ValueError('broken window')
        q.append(q[-1] + math.log(hi) - math.log(lo) - math.log(z))
    return q


def joint(a, b):
    """Uniform dv midpoint weights cancel in the global normalization."""
    if len(a) != len(b) or any(len(row) != 9 for row in a+b):
        raise ValueError('incomplete grid')
    logs = [[x+y for x, y in zip(left, reversed(right))]
            for left, right in zip(a, reversed(b))]
    peak = max(map(max, logs))
    weights = [[math.exp(x-peak) for x in row] for row in logs]
    total = math.fsum(map(math.fsum, weights))
    return [[x/total for x in row] for row in weights]


NAMES = ('max', 'min', 'side', 'n0', 'v0', 'gap', 'empty')
TARGETS = {'n0': 4, 'v0': 150, 'gap': 0}


def observables(p):
    sums = dict.fromkeys(NAMES, 0.)
    side_mass = [0.]*len(p)
    for i, (v, row) in enumerate(zip(grid(len(p)), p)):
        for n, prob in enumerate(row):
            x, y = n/v, (8-n)/(300-v)
            side_mass[i if x >= y else -1-i] += prob
            side = (v if x >= y else 300-v)**(1/3)
            values = (max(x, y), min(x, y), side, n, v, x-y, n in (0, 8))
            for key, value in zip(NAMES, values):
                sums[key] += prob*value
    return sums, side_mass


def screen_link(r, seed, v, k):
    if (type(r['seed']) is not int or type(r['k']) is not int
            or (r['seed'], r['v'], r['k'], r['z']) != (seed, v, k, .025)
            or not finite_number(r['seconds']) or r['seconds'] < 0):
        raise ValueError(f'invalid metadata {seed}')
    h, c = r['hist'], r['crossings']
    if (len(h) != 2 or len(c) != 2 or not all(type(x) is int and x >= 0 for x in h+c)
            or sum(h) != 500000 or abs(c[0]-c[1]) > 1 or c[0] > h[1] or c[1] > h[0]):
        raise ValueError(f'invalid window {seed}')


    if min(c) == 0:
        return None
    return math.log(h[1]) - math.log(h[0])


def validate_window(r, seed, v, k):
    if screen_link(r, seed, v, k) is None:
        raise ValueError(f'disconnected window {seed}')


def coverage(root):
    links, broken, low = [], [], []
    for i in range(16):
        records = records_for(root / f'partition-coverage-{i}.jsonl', 16)
        v = 125+695*(i+.5)/16
        for k in (0, 40, 100, 140, 147, 160, 175, 188):
            seeds = [2200000 + 10000*b + 256*i + k for b in (0, 1)]
            ratios = [screen_link(records[s], s, v, k) for s in seeds]
            crossings = [min(records[s]['crossings']) for s in seeds]
            broken.extend(s for s, r in zip(seeds, ratios) if r is None)
            low.extend(s for s, n in zip(seeds, crossings) if n < 100)
            links.append(dict(v=v, k=k, seeds=seeds, log_ratios=ratios, crossings=crossings,
                              difference=None if None in ratios else ratios[0]-ratios[1]))
    return dict(windows=2*len(links), broken=broken, below_100=low, links=links,
                scope='N=189 selected links only. No density estimate.', passed=not low)


def records_for(path, expected):
    rows = [json.loads(line, object_pairs_hook=unique_record) for line in path.read_text().splitlines()]
    records = {r['seed']: r for r in rows}
    if len(rows) != expected or len(records) != expected:
        raise ValueError(f'incomplete or duplicated group {path.name}')
    return records


def reconstruct(records, g, m):
    banks = []
    for bank in range(2):
        rows = []
        for i, v in enumerate(grid(m)):
            links = []
            for k in range(8):
                base = (2100000 + 1000*g + 256*bank if m == 32 else
                        1800000 + 10000*g + 200*m + 200*bank)
                seed = base + 8*i + k
                r = records[seed]
                validate_window(r, seed, v, k)
                links.append(r['hist'])
            rows.append(stitch(links, .025))
        banks.append(rows)
    p = joint(*banks)
    stats, mass = observables(p)
    return {'stats': stats, 'joint': p, 'v': grid(m), 'dense_side_mass': mass,
            'side': [v**(1/3) for v in grid(m)]}


def estimate(xs):
    return mean(xs), stdev(xs)/math.sqrt(len(xs))


def reference(root):
    groups = []
    windows = []
    for g in range(8):
        records = records_for(root / f'partition-{g}.jsonl', 385)
        direct = records.pop(1900000+g)
        if (len(direct['direct']) != 7 or not all(map(finite_number, direct['direct']))
                or type(direct['flips']) is not int or not 0 <= direct['flips'] < 200000):
            raise ValueError(f'invalid control {g}')
        windows.extend(records.values())
        groups.append({'coarse': reconstruct(records, g, 8),
                       'fine': reconstruct(records, g, 16),
                       'direct': {'stats': dict(zip(NAMES, direct['direct'])),
                                  'flips': direct['flips']}})
    return groups, windows


def analyze(root):
    groups, windows = reference(root)
    print('windows', len(windows), 'min occupancy', min(min(r['hist']) for r in windows),
          'min crossings', min(min(r['crossings']) for r in windows),
          'below 100', [r['seed'] for r in windows if min(r['crossings']) < 100],
          'sum window seconds', sum(r['seconds'] for r in windows))
    print('metric coarse fine direct fine-coarse fine-direct (mean +/- SE, * beyond 3 SE)')
    for key in NAMES:
        c, f, d = [[g[method]['stats'][key] for g in groups]
                   for method in ('coarse', 'fine', 'direct')]
        pairs = [estimate(x) for x in (c, f, d)]
        pairs.append(estimate([x-y for x, y in zip(f, c)]))
        pairs.append((mean(f)-mean(d), math.hypot(pairs[1][1], pairs[2][1])))
        fields = []
        for i, (mu, se) in enumerate(pairs):
            ref = TARGETS.get(key) if i < 3 else 0
            flag = '*' if ref is not None and abs(mu-ref) > 3*se else ''
            fields.append(f'{mu:.9g} +/- {se:.4g}{flag}')
        print(key, ' | '.join(fields))
    (root / 'partition-joint.json').write_text(json.dumps(groups, allow_nan=False)+'\n')


def ideal_bias(m):
    table = [[math.comb(8, n)*(v/300)**n*(1-v/300)**(8-n)/m for n in range(9)] for v in grid(m)]
    var = math.fsum(p*(n-4)**2 for row in table for n, p in enumerate(row))
    return var - (2 + 56*(50/300)**2/12)


def confirm(root):
    previous, windows = reference(root)
    groups = []
    for g in range(8):
        records = records_for(root / f'partition-32-{g}.jsonl', 512)
        groups.append(reconstruct(records, g, 32))
        windows.extend(records.values())
    if len({r['seed'] for r in windows}) != 7168:
        raise ValueError('reused window seed')
    contrasts = {name: {} for name in ('16-8', '32-16', '32-direct', 'symmetry')}
    stats = {}
    for k in NAMES:
        coarse, fine, direct = [[g[t]['stats'][k] for g in previous] for t in ('coarse','fine','direct')]
        x = [g['stats'][k] for g in groups]
        mu, se = estimate(x)
        stats[k] = dict(mean=mu, se=se)
        for name, left, right in [('16-8', fine, coarse), ('32-16', x, fine), ('32-direct', x, direct)]:
            delta, error = estimate([a-b for a,b in zip(left,right,strict=True)])
            if name == '32-direct':
                error = math.hypot(se, estimate(direct)[1])
            contrasts[name][k] = dict(delta=delta, se=error, flag=abs(delta)>3*error)
        if k in TARGETS:
            delta = mu-TARGETS[k]
            contrasts['symmetry'][k] = dict(delta=delta, se=se, flag=abs(delta)>3*se)
    low = [r['seed'] for r in windows if min(r['crossings']) < 100]
    flagged = [f'{name}/{k}' for name, table in contrasts.items() for k, r in table.items() if r['flag']]
    return dict(windows=len(windows), min_crossings=min(min(r['crossings']) for r in windows),
                low=low, stats=stats, contrasts=contrasts, flags=flagged, passed=not (low or flagged),
                ideal_variance_error={m:ideal_bias(m) for m in (8,16,32)}, groups=groups)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--confirm', action='store_true')
    mode.add_argument('--coverage', action='store_true')
    args = parser.parse_args()
    try:
        if args.confirm or args.coverage:
            result = coverage(args.root) if args.coverage else confirm(args.root)
            print(json.dumps(result, allow_nan=False))
            sys.exit(int(not result['passed']))
        analyze(args.root)
    except (ArithmeticError, ValueError, OSError, KeyError, IndexError, TypeError, RecursionError) as exc:
        parser.error(str(exc))
