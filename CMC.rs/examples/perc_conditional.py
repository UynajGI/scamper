"""Integrate the independent Gaussian spatial mean in the open crossing CDF."""
import argparse
import json
import math
import os
import subprocess
from multiprocessing import Pool
from statistics import NormalDist

if __name__ == '__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import perc_calibration as calibration
import perc_influence as grid
import perc_replication as independent

ROOT = grid.TARGET / 'cmc-1226-r20'
NORMAL = NormalDist()


def sigma(side):
    x = np.arange(side)
    r = np.minimum(x, side-x).astype(float)**2
    spectrum = np.fft.fft2((1+r[:, None]+r)**(-.75)).real.clip(min=0.)
    return math.sqrt(spectrum[0, 0]/spectrum.sum())


def validate(data, modes, bank):
    if (data.ndim != 2 or not data.size or not np.all((data[:, 0] > 0) & (data[:, 0] < 1))
            or len(np.unique(data[:, 0])) != len(data)
            or modes.shape != (len(data), 3) or not np.isfinite(modes).all()
            or not np.all(modes[:, 0] == bank) or not np.all(modes[:, 1] == data[0, 0])
            or len(np.unique(modes[:, 2])) != len(data)):
        raise ValueError('mismatched field and Gaussian replay')


def direct(x, weights):
    lo, hi = x.min()-10, x.max()+10
    for _ in range(55):
        mid = (lo+hi)/2
        cdf = np.fromiter(map(NORMAL.cdf, x-mid), dtype=float, count=len(x))
        if weights @ cdf > .1*len(x):
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def crossings(residuals, scale, weights):
    n = len(residuals)
    if (not n or not 0 < scale < math.inf or weights.ndim != 2 or weights.shape[1] != n
            or np.any(weights < 0) or np.any(weights.sum(axis=1) != n)
            or not np.isfinite(residuals).all()):
        raise ValueError('invalid Gaussian mixture')
    x = residuals/scale
    center = direct(x, np.ones(n))
    t = x-center
    # Expand Phi(t-h) about the full-sample root. Large shifts use direct bisection.
    c = [np.fromiter(map(NORMAL.cdf, t), dtype=float, count=n)-.1,
         -np.exp(-.5*t**2)/math.sqrt(math.tau)]
    for k in range(1, 20):
        c.append((t*c[k] - (k-1)*c[k-1]/k)/(k+1))
    coefficients = (weights @ np.column_stack(c)).T/n
    derivative = np.polynomial.polynomial.polyder(coefficients)
    evaluate = np.polynomial.polynomial.polyval
    h = np.zeros(len(weights))
    for _ in range(6):
        f = evaluate(h, coefficients, tensor=False)
        slope = evaluate(h, derivative, tensor=False)
        h = np.clip(h-f/np.minimum(-1e-12, slope), -.5, .5)
    invalid = (np.abs(h) >= .5) | (np.abs(evaluate(h, coefficients, tensor=False)) > 1e-14)
    for i in np.flatnonzero(invalid):
        h[i] = direct(x, weights[i])-center
    return scale*(center+h)


def transform(values, option):
    result = subprocess.run([grid.TARGET/'release/examples/perc_shift', option],
                            input='\n'.join(map(str, values)), text=True, capture_output=True)
    if result.returncode:
        raise ValueError(f'{option}: {result.stderr}')
    y = np.fromstring(result.stdout, sep='\n')
    if y.shape != values.shape or not np.isfinite(y).all():
        raise ValueError('invalid transformed coordinates')
    return y


def estimate(data, draws, side, scale, bank):
    p, m = data[:, 0], data[:, 1:]
    n = len(data)
    u = transform(p, '--threshold')
    difference = np.abs(u-np.fromiter(map(NORMAL.inv_cdf, 1-p), dtype=float, count=n))
    residuals = u-scale*draws
    centered = m-m.mean(axis=0)
    moments = np.hstack((centered, centered**2))
    if bank == 'pooled':
        batches = calibration.batches(side, n, 2000)
    else:
        rng = np.random.default_rng([20, bank, side])
        batches = (np.array([rng.integers(n, size=n) if i else np.arange(n)
                            for i in range(start, min(start+100, 2001))])
                   for start in range(0, 2001, 100))
    values = []
    mixture = []
    for ids in batches:
        weights = np.array([np.bincount(row, minlength=n) for row in ids], dtype=float)
        sums, squares = np.hsplit(weights @ moments, 2)
        chi = squares-sums**2/n
        mixture.append(weights)
        values.append(np.column_stack((np.quantile(p[ids], .1, axis=1),
                                       grid.peaks(chi[:, ::8], .004), grid.peaks(chi, .0005))))
    result = np.vstack(values)
    cuts = crossings(residuals, scale, np.vstack(mixture))
    q = transform(cuts, '--probability')
    raw = result[:, 0].copy()
    result[:, 0] = q
    sd = q[1:].std(ddof=1)
    delta = q-raw
    diagnostics = dict(side=side, fields=n, sigma=scale, raw=float(raw[0]), conditional=float(q[0]),
                       max_inverse_difference=float(difference.max()),
                       sd_ratio=float(sd/raw[1:].std(ddof=1)),
                       paired_z=float(delta[0]/delta[1:].std(ddof=1)),
                       residual_correlation=float(np.corrcoef(draws, residuals)[0, 1]))
    return diagnostics, result


def sample(side):
    modes = np.loadtxt(ROOT/f'means-{side}.csv', delimiter=',', comments=None, ndmin=2)
    old = grid.fields(side, True)
    n = len(old)
    validate(old, modes[:n], 0)
    scale = sigma(side)
    out = {}
    if side in independent.SIZES:
        other = np.loadtxt(independent.ROOT/'fine'/f'perc-{side}.csv', delimiter=',', comments=None)
        independent.validate(other, old[:, 0], side, n)
        validate(other, modes[n:], 1)
        out['R14'] = estimate(old, modes[:n, 2], side, scale, 14)
        out['R15'] = estimate(other, modes[n:, 2], side, scale, 15)
        old = np.vstack((old, other))
    elif len(old) != len(modes):
        raise ValueError('wrong inventory')
    out['pooled'] = estimate(old, modes[:, 2], side, scale, 'pooled')
    return out


def report():
    with Pool(4) as pool:
        records = pool.map(sample, grid.SIDES)
        result = {}
        for name in ('R14', 'R15', 'pooled'):
            sides = grid.SIDES if name == 'pooled' else independent.SIZES
            diagnostics, samples = zip(*(r[name] for side, r in zip(grid.SIDES, records, strict=True)
                                         if side in sides))
            coarse, fine = pool.map(calibration.analyze, [[x[:, [0, j]] for x in samples] for j in (1, 2)])
            result[name] = dict(diagnostics=diagnostics, coarse=coarse, fine=fine,
                                passed=coarse['passed'] and fine['passed'])
    result['passed'] = all(entry['passed'] for entry in result.values())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        result = report()
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, LookupError, ArithmeticError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    raise SystemExit(int(not result['passed']))
