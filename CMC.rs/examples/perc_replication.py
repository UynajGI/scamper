"""Independent six-size replication of the C04 small-size window."""
import json
import math
import os
import sys
from multiprocessing import Pool

if __name__ == '__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import perc_influence as influence

ROOT = influence.TARGET / 'cmc-1226-r15'
SIZES = influence.SIDES[:6]


def validate(x, old, side, n):
    if x.shape != (n, 882) or old.shape != (n,):
        raise ValueError(f'wrong number of fields or nodes at {side}')
    p, m = x[:, 0], x[:, 1:]
    if (not np.all((0 < p) & (p < 1)) or len(np.unique(p)) != n or np.intersect1d(p, old).size
            or not np.all((0 <= m) & (m <= side**2) & (m == np.floor(m)))
            or np.any(m[:, 1:] < m[:, :-1])):
        raise ValueError(f'invalid or reused field at {side}')


def bootstrap(side, data, count):
    return influence.paired_draws(data, count, 0x12270f1500000000 + 256*side + 255, [15, side])


def sample(side):
    x = np.loadtxt(ROOT / 'fine' / f'perc-{side}.csv', delimiter=',')
    n = {512: 16384, 1024: 6144}.get(side, 32768)
    old = influence.fields(side)
    validate(x, old[:, 0], side, n)
    return bootstrap(side, x, 2000)


def compare(rows, old):
    contrasts = []
    for row, ref in zip(rows, old, strict=True):
        if row['side'] != ref['side']:
            raise ValueError('unmatched sides')
        z = [(a-b)/math.hypot(s, t) for a, b, s, t in zip(
            row['point'], ref['point'], row['sd'], ref['sd'], strict=True)]
        contrasts.append(dict(side=row['side'], z=z))
    return contrasts


def report():
    ref = json.loads(influence.OUTPUT.with_name('perc-grid.json').read_text())
    with Pool(3) as pool:
        samples = pool.map(sample, SIZES)
    out = dict(scope='Independent six-size replication only. All earlier decisions retained.', passed=True)
    for count in (200, 2000):
        result = {}
        for branch in ('holdout', 'refinement'):
            rows = [influence.summary(s, x[branch][:count+1])
                    for s, x in zip(SIZES, samples, strict=True)]
            models = {m: influence.original.window(rows, m) for m in ('R10', 'peak', 'joint')}
            for i, fit in enumerate(models['joint']['fits']):
                check = influence.fit(rows[i:])
                for key in ('nu', 'pc', 'chi2', 'reduced', 'whitened_residuals'):
                    np.testing.assert_allclose(fit[key], check[key], atol=1e-8, rtol=0)
                if fit['closed'] != check['closed']:
                    raise ValueError('inconsistent joint profile closure')
            out['passed'] &= all(model['stable'] for model in models.values())
            if branch == 'refinement':
                result['vs_r14'] = compare(rows, ref[str(count)]['samples'][:6])
            result[branch] = dict(rows=rows, **models)
        out[str(count)] = result
    return out


if __name__ == '__main__':
    try:
        result = report()
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, ArithmeticError, KeyError, TypeError, IndexError, AssertionError) as exc:
        print(f'invalid replication: {exc}', file=sys.stderr)
        sys.exit(2)
    sys.exit(int(not result['passed']))
