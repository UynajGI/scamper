"""Replay historical gates and calibrate joint finite-size fits on pooled fields."""
import hashlib
import json
import os
import sys
from multiprocessing import Pool

if __name__ == '__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
from cmc_release import DIGEST, MODELS, history
import perc_influence as grid
import perc_replication as independent
import perc_shift_audit as original

def batches(side, n, count):
    rng = np.random.default_rng([19, side])
    for start in range(0, count+1, 50):
        yield np.array([rng.integers(n, size=n) if i else np.arange(n)
                        for i in range(start, min(start+50, count+1))])


def sample(side):
    data = grid.fields(side, True)
    if len(np.unique(data[:, 0])) != len(data):
        raise ValueError('duplicate pooled fields')
    if side in independent.SIZES:
        other = np.loadtxt(independent.ROOT / 'fine' / f'perc-{side}.csv', delimiter=',', comments=None)
        independent.validate(other, data[:, 0], side, len(data))
        data = np.vstack((data, other))
    p, m = data[:, 0], data[:, 1:]
    n = len(data)
    centered = m - m.mean(axis=0)
    moments = np.hstack((centered, centered**2))
    out = []
    for ids in batches(side, n, 2000):
        weights = np.array([np.bincount(row, minlength=n) for row in ids], dtype=float)
        sums, squares = np.hsplit(weights @ moments, 2)
        chi = squares - sums**2/n
        out.append(np.column_stack((np.quantile(p[ids], .1, axis=1),
                                    grid.peaks(chi[:, ::8], .004), grid.peaks(chi, .0005))))
    return n, np.vstack(out)


def calibrate(rows, samples, fit):
    sides = np.array([r['side'] for r in rows])
    if (len(rows) != len(samples) or len(rows) < 4 or not np.all(np.diff(sides) > 0)
            or any(x.shape != (2001, 2) or not np.isfinite(x).all()
                   or grid.summary(r['side'], x) != r for r, x in zip(rows, samples))):
        raise ValueError('unpaired or incomplete bootstrap')
    cov = np.array([[[r['sd'][0]**2, r['cov']], [r['cov'], r['sd'][1]**2]] for r in rows])
    w = np.linalg.inv(np.linalg.cholesky(cov))
    raw = np.stack(samples, axis=1)
    center = sides[:, None]**(-1/fit['nu'])*np.array(fit['amplitudes'])
    # Subtract a common intercept for conditioning. Projection still fits a free intercept.
    y = raw - fit['pc']
    y[1:] = raw[1:] - raw[1:].mean(axis=0) + center
    y = (w @ y[..., None]).reshape(len(y), -1)
    design = np.empty((len(grid.NU), len(rows), 2, 3))
    design[..., :2] = w * (sides[None, :]**(-1/grid.NU[:, None]))[..., None, None]
    design[..., 2] = w.sum(axis=2)
    q, _ = np.linalg.qr(design.reshape(len(grid.NU), -1, 3))
    proj = q.transpose(0, 2, 1).reshape(-1, y.shape[1])
    index = original.NUS.index(fit['nu'])
    costs = []
    for block in np.array_split(y, 16):
        scores = (proj @ block.T).reshape(len(q), 3, -1)
        residual = (block**2).sum(axis=1) - (scores**2).sum(axis=1)
        costs.append(np.column_stack((residual.min(axis=0), residual[index])))
    minima, fixed = np.vstack(costs).T
    if not np.allclose([minima[0], fixed[0]], fit['chi2'], atol=1e-7, rtol=0):
        raise ValueError('joint profile mismatch')
    exceedances = int(np.count_nonzero(minima[1:] >= fit['chi2']))
    return dict(exceedances=exceedances, p=(exceedances+1)/len(minima),
                coverage=float(np.mean(fixed[1:] - minima[1:] <= original.DELTA)),
                chi2_95=float(np.quantile(minima[1:], .95)))


def analyze(samples):
    if len(samples) not in (len(independent.SIZES), len(grid.SIDES)):
        raise ValueError('incomplete size ladder')
    rows = [grid.summary(s, x) for s, x in zip(grid.SIDES[:len(samples)], samples, strict=True)]
    diagnostics = []
    for r, x in zip(rows, samples):
        z = (x[1:, 1] - x[0, 1])/r['sd'][1]
        diagnostics.append(dict(side=r['side'], bias_se=float(z.mean()),
                                skew=float(((z-z.mean())**3).mean()),
                                tails=np.quantile(z, [.025, .975]).tolist()))
    out = dict(rows=rows, peaks=diagnostics)
    for key, start in [('fixed', 0), ('shifted', 2)]:
        if len(rows)-start < 6:
            continue
        out[key] = {model: original.window(rows[start:], model) for model in MODELS}
        for i, fit in enumerate(out[key]['joint']['fits'], start):
            fit['calibration'] = calibrate(rows[i:], samples[i:], fit)
    out['passed'] = all(out[key][m]['stable'] for key in ('fixed', 'shifted') if key in out for m in MODELS)
    return out


def report():
    raw = grid.SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('changed historical input')
    gates = history(json.loads(raw))
    with Pool(6) as pool:
        sizes, samples = zip(*pool.map(sample, grid.SIDES))
        coarse, fine = pool.map(analyze, [[x[:, [0, j]] for x in samples] for j in (1, 2)])
    return dict(original=gates, counts=sizes, draws=2000, coarse=coarse, fine=fine,
                passed=all(gates.values()) and coarse['passed'] and fine['passed'])


if __name__ == '__main__':
    try:
        if len(sys.argv) != 1:
            raise ValueError('no arguments expected')
        result = report()
        print(json.dumps(result, allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, np.linalg.LinAlgError) as exc:
        print(f'invalid calibration: {exc}', file=sys.stderr)
        sys.exit(2)
    sys.exit(int(not result['passed']))
