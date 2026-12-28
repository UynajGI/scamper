"""Paired open-boundary crossing and horizontal torus wrapping on archived fields."""
import argparse
import hashlib
import json
import os
import sys
from multiprocessing import Pool

if __name__ == '__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import perc_branches as branches
import perc_influence as grid
import perc_replication as replication
import perc_shift_audit as original

ROOT = grid.TARGET / 'cmc-1226-r18'
SIDES = replication.SIZES
NAMES = ('open_q10', 'open_mean', 'wrap_q10', 'wrap_mean')


def check(pair, p):
    if (not len(p) or pair.shape != (len(p), 2) or not np.array_equal(pair[:, 0], p)
            or not np.all((pair > 0) & (pair < 1))
            or any(len(np.unique(col)) != len(p) for col in pair.T)):
        raise ValueError('missing, invalid or unpaired first threshold')


def statistics(side, pair, count, cohort):
    base = {14: 0x122609a500000000, 15: 0x12270f1500000000}[cohort]
    batches = []
    for ids in grid.index_batches(len(pair), count, base + 256*side + 255, [cohort, side]):
        stats = []
        for col in pair.T:
            data = col[ids]
            stats.extend((np.quantile(data, .1, axis=1), data.mean(axis=1)))
        batches.append(np.column_stack(stats))
    return np.vstack(batches)


def sample(side, cohort):
    folder = ROOT / 'pooled' if cohort == 14 else ROOT
    pair = np.loadtxt(folder / f'paired-{side}.csv', delimiter=',', comments=None)
    if cohort == 14:
        x = grid.fields(side, True)
        check(pair, x[:, 0])
        data = grid.paired_draws(x, 2000, 0x122609a500000000 + 256*side + 255, [14, side])
    else:
        x = np.loadtxt(replication.ROOT / 'fine' / f'perc-{side}.csv', delimiter=',', comments=None)
        n = {512: 16384, 1024: 6144}.get(side, 32768)
        replication.validate(x, grid.fields(side)[:, 0], side, n)
        check(pair, x[:, 0])
        data = replication.bootstrap(side, x, 2000)
    draws = data['refinement']
    stats = statistics(side, pair, 2000, cohort)
    if not np.array_equal(stats[:, 0], draws[:, 0]):
        raise ValueError('unpaired bootstrap draws')
    return np.column_stack((stats, draws[:, 1]))


def fixed(rows):
    branches.prediction.validate(rows, SIDES[-len(rows):])
    y, sides, (weights,) = original.whiten(rows, 'R10')
    chi, pc, var, amp = original.solve(y, [[s**(-.75)*w for s, w in zip(sides, weights)], weights])
    dof = len(rows)-2
    return dict(lmin=sides[0], nu=4/3, chi2=chi, dof=dof, reduced=chi/dof,
                pc=pc, se=var**.5, amplitude=amp[0])


def differences(values):
    result = {}
    for i, j in ((2, 0), (3, 1), (1, 0), (3, 2)):
        d = values[:, i] - values[:, j]
        result[f'{NAMES[i]}_minus_{NAMES[j]}'] = dict(delta=float(d[0]), se=float(d[1:].std(ddof=1)))
    return result


def analyze(samples, count, reference):
    draws = [sample[:count+1] for sample in samples]
    out = dict(differences={s: differences(x) for s, x in zip(SIDES, draws, strict=True)})
    for i, name in enumerate(NAMES):
        rows = [grid.summary(s, x[:, [i, 4]]) for s, x in zip(SIDES, draws, strict=True)]
        if i == 0 and rows != reference['rows']:
            raise ValueError('historical covariance mismatch')
        fit = original.window(rows, 'R10')
        joint = original.window(rows, 'joint')
        if i == 0 and (fit != reference['R10'] or joint != reference['joint']):
            raise ValueError('historical profile mismatch')
        out[name] = dict(rows=rows, single=fit, joint=joint, fixed=[fixed(rows[j:]) for j in range(3)])
    out['peak'] = original.window(out['open_q10']['rows'], 'peak')
    if out['peak'] != reference['peak']:
        raise ValueError('historical peak mismatch')
    out['original_passed'] = all(x['stable'] for x in (out['peak'], out['open_q10']['single'],
                                                        out['open_q10']['joint']))
    return out


def report(cohort):
    path, digest = {
        14: (branches.prediction.R14, '3e4111804a4068e3dad85f036a46a36a1f6bb438e892bd3590f514860f51ee1a'),
        15: (branches.prediction.R15, branches.R15),
    }[cohort]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('historical report changed')
    old = json.loads(raw)
    with Pool(3) as pool:
        samples = pool.starmap(sample, [(s, cohort) for s in SIDES])
    out = {}
    for n in (200, 2000):
        if cohort == 14:
            rows = old[str(n)]['samples'][:6]
            ref = dict(rows=rows, **{m: original.window(rows, m) for m in ('peak', 'joint', 'R10')})
        else:
            ref = old[str(n)]['refinement']
        out[n] = analyze(samples, n, ref)
    out['scope'] = f'R{cohort} fine grid only. Alternatives descriptive. Historical decisions retained.'
    out['passed'] = all(out[n]['original_passed'] for n in (200, 2000))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=(14, 15), type=int, default=15)
    try:
        result = report(parser.parse_args().cohort)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, ArithmeticError, TypeError, KeyError, IndexError) as exc:
        print(f'invalid paired analysis: {exc}', file=sys.stderr)
        sys.exit(2)
    sys.exit(int(not result['passed']))
