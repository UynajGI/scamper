"""Independent correlation controls on either side of the extended Harris boundary."""
import argparse
import hashlib
import json
import math
import os
import sys
from itertools import combinations
from multiprocessing import Pool

if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import perc_influence as grid
import perc_prediction as prediction
import perc_replication as replication
import perc_shift_audit as original

SIDES = replication.SIZES
NU = prediction.NU
BASE = {125: 0x12270f1701250000, 175: 0x12270f1701750000}
REFERENCE = {125: 8/5, 150: 4/3, 175: 4/3}
ROOT = grid.TARGET / 'cmc-1226-r17'
R15 = '9b0e6eaff166c0fcf8435a16180702e5409ac1f865d9075cac79c7491b0aeece'


def costs(rows, model, exponents):
    prediction.validate(rows, SIDES[-len(rows):])
    if (model not in ('R10', 'peak', 'joint') or len(rows) < 4
            or not np.all(np.isfinite(exponents) & (exponents > 0))):
        raise ValueError('invalid model or exponent')
    y, sides, columns = original.whiten(rows, model)
    intercept = list(map(sum, zip(*columns)))
    result = []
    for nu in exponents.tolist():
        scale = [s**(-1/nu) for s in sides]
        design = [[u*v for u, v in zip(scale, col)] for col in columns]
        result.append(original.solve(y, design + [intercept])[0])
    return np.asarray(result)


def compare(a, b):
    def closed(x):
        if x.shape != NU.shape or not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError('invalid chi-square profile')
        ids = np.flatnonzero(x-x.min() <= original.DELTA)
        return bool(0 < ids[0] < ids[-1] < len(NU)-1 and ids[-1]-ids[0]+1 == len(ids))
    valid = all([closed(a), closed(b), closed(a+b)])
    delta = float(((a-a.min()) + (b-b.min())).min())
    return dict(common_nu=float(NU[(a+b).argmin()]), delta_chi2=delta, closed=valid,
                nominal_p=math.erfc(math.sqrt(delta/2)), separated=valid and delta > original.DELTA)


def sample(side):
    previous = np.loadtxt(replication.ROOT / 'fine' / f'perc-{side}.csv', delimiter=',', comments=None, usecols=0)
    n = {512: 16384, 1024: 6144}.get(side, 32768)
    if (previous.shape != (n,) or not np.all((previous > 0) & (previous < 1))
            or len(np.unique(previous)) != n):
        raise ValueError(f'invalid reference thresholds at L={side}')
    result = {}
    lower = None
    for branch, base in BASE.items():
        x = np.loadtxt(ROOT / f'a{branch}' / f'perc-{side}.csv', delimiter=',', comments=None)
        replication.validate(x, previous, side, n)
        if lower is not None and np.intersect1d(lower, x[:, 0]).size:
            raise ValueError('shared field between controls')
        lower = x[:, 0].copy()
        draws = grid.paired_draws(x, 2000, base+256*side+255, [17, branch, side])
        result[branch] = {count: {name: grid.summary(side, draws[name][:count+1])
                                 for name in ('holdout', 'refinement')} for count in (200, 2000)}
        del x
    return result


def evaluate(rows, model):
    if set(rows) != set(REFERENCE):
        raise ValueError('incomplete correlation controls')
    profiles, gates = {}, {}
    for key, data in rows.items():
        prediction.validate(data, SIDES)
        fits, curves = [], []
        for i in range(3):
            subset = data[i:]
            ref = REFERENCE[key]
            lines = original.scan(subset, model)
            dof = 2*len(subset)-4 if model == 'joint' else len(subset)-3
            fit = original.profile(lines, dof)
            test = float(costs(subset, model, np.array([ref]))[0])
            delta = max(0., test-fit['chi2'])
            fit.update(lmin=SIDES[i], benchmark=ref, fixed_chi2=test, delta_chi2=delta,
                       nominal_p=math.erfc(math.sqrt(delta/2)))
            fits.append(fit)
            curves.append(np.array([line[0] for line in lines]))
        gates[key] = original.stability(fits)
        profiles[key] = curves
    contrasts = {f'{a}-{b}': [compare(x, y) for x, y in zip(profiles[a], profiles[b], strict=True)]
                 for a, b in combinations(sorted(rows), 2)}
    return dict(gates=gates, contrasts=contrasts, stable=all(g['stable'] for g in gates.values()))


def report():
    raw = (replication.ROOT / 'perc.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != R15:
        raise ValueError('R15 report changed')
    old = json.loads(raw)
    with Pool(4) as pool:
        samples = pool.map(sample, SIDES)
    out = dict(scope='Finite-window stability only. Profile contrasts are nominal and share data. '
                     'The a=1.5 reference is a benchmark. All earlier decisions retained.', passed=True)
    for count in (200, 2000):
        out[count] = {}
        for name in ('holdout', 'refinement'):
            ref = old[str(count)][name]
            rows = {key: [s[key][count][name] for s in samples] for key in BASE}
            rows[150] = ref['rows']
            result = dict(rows=rows)
            for model in ('R10', 'peak', 'joint'):
                result[model] = evaluate(rows, model)
                gate = result[model]['gates'][150]
                for a, b in zip(gate['fits'], ref[model]['fits'], strict=True):
                    if any(a[k] != b[k] for k in ('chi2', 'nu', 'pc', 'nu95', 'pc95', 'closed')):
                        raise ValueError('inconsistent boundary control')
                out['passed'] &= result[model]['stable']
            out[count][name] = result
    return out


if __name__ == '__main__':
    try:
        result = report()
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, ArithmeticError, KeyError, TypeError, IndexError) as exc:
        print(f'invalid controls: {exc}', file=sys.stderr)
        sys.exit(2)
    sys.exit(int(not result['passed']))
