"""Diagnostic only. Fit t_i(L) = t_c + A_i L^(-1/nu) for t=p or Phi^-1(p).

A power in the Gaussian field induces curvature in probability space. Compare
both hypotheses on identical paired observations, without changing R11 gates.
Run with Python >=3.12 and -B. No sampling or refitting on prediction targets.
"""
import json
import math
from pathlib import Path
from statistics import NormalDist

import perc_shift_audit as audit

TARGET = Path(__file__).resolve().parents[2] / 'target'
SOURCE = TARGET / 'cmc-1226-r11/strict-final.json'
OUTPUT = TARGET / 'cmc-1226-r12/perc-joint-diagnostic.json'
SIDES = audit.SIDES[2:] + (2048, 4096)
NORMAL = NormalDist()


def gaussian(row):
    """Apply J Sigma J^T with diagonal J_ii = 1 / phi(z_i)."""
    z = [NORMAL.inv_cdf(p) for p in row['point']]
    jac = [1 / NORMAL.pdf(x) for x in z]
    sd = [s*j for s, j in zip(row['sd'], jac, strict=True)]
    cov = row['cov'] * math.prod(jac)
    rho = cov / math.prod(sd)
    if not abs(rho) < 1 or not math.isclose(rho, row['rho'], abs_tol=1e-14):
        raise ValueError('invalid paired covariance')
    return dict(side=row['side'], point=z, sd=sd, cov=cov, rho=rho)


def fit(rows, scale):
    if scale not in ('p', 'z'):
        raise ValueError('expected p or z')
    data = [gaussian(r) for r in rows] if scale == 'z' else rows
    lines = audit.scan(data, 'joint')
    if scale == 'z':
        # profile checks 0 < low < high < 1. Use an affine coordinate for
        # the intercept so every candidate interval fits inside that domain.
        # Scaling the conditional variance too preserves interval overlap.
        span = 4 * max(abs(c) + math.sqrt(audit.DELTA*v) for _, c, v, _ in lines)
        lines = [(cost, .5+c/span, v/span**2, a) for cost, c, v, a in lines]
    result = audit.profile(lines, 2*len(data)-4)
    center = result['pc']
    if scale == 'z':
        center = (center-.5)*span
        bounds = [(x-.5)*span for x in result['pc95']]
        result.update(zc=center, zc95=bounds, pc=NORMAL.cdf(center),
                      pc95=[NORMAL.cdf(x) for x in bounds])
    y, sides, cols = audit.whiten(data, 'joint')
    result['lmin'] = data[0]['side']
    result['whitened_residuals'] = [
        value - sum(weights)*center - math.sumprod(weights, result['amplitudes'])*s**(-1/result['nu'])
        for value, weights, s in zip(y, zip(*cols), sides)]
    return result


def predict(training, extra, scale):
    for row in extra:
        for f in training:
            for i, amplitude in enumerate(f['amplitudes']):
                value = f[scale+'c'] + amplitude * row['side']**(-1/f['nu'])
                p = NORMAL.cdf(value) if scale == 'z' else value
                error = row['point'][i] - p
                yield dict(side=row['side'], model='joint', lmin=f['lmin'],
                           observable=('R10', 'peak')[i], predicted=p, residual=error,
                           absolute_error=abs(error), residual_over_observed_sd=error/row['sd'][i])


def compare(source):
    original = dict(primary_large_R10=source['primary_large_R10'], strict=audit.strict_passes(source))
    out = dict(scope='Diagnostic only. No change to R11 decisions or selection of cuts.',
               coordinates='Amplitudes and whitened residuals in fitted scale. Stability uses pc=Phi(zc) for z.',
               prediction_scope='Train through 1024. Errors in p, observed minus predicted. SD excludes fit uncertainty.',
               delta=audit.DELTA, original=original)
    baseline = source['samples']['pooled'][2:]
    for scale in ('p', 'z'):
        training = [fit(baseline[i:], scale) for i in range(3)]
        out.setdefault('training', {})[scale] = training
        for grid in ('holdout', 'refinement'):
            original[grid] = source[grid]['stable']
            extra = source[grid]['samples']
            rows = baseline + extra
            if tuple(r['side'] for r in rows) != SIDES:
                raise ValueError('unexpected grid sizes')
            fits = [fit(rows[i:], scale) for i in range(5)]
            predictions = list(predict(training, extra, scale))
            result = dict(fits=fits, predictions=predictions,
                          mae=math.fsum(p['absolute_error'] for p in predictions)/len(predictions))
            for name, start in [('fixed', 0), ('shifted', 2)]:
                summary = audit.stability(fits[start:start+3])
                summary['lmins'] = [f['lmin'] for f in summary.pop('fits')]
                result[name] = summary
            out.setdefault(grid, {})[scale] = result
    return out


if __name__ == '__main__':
    report = compare(json.loads(SOURCE.read_text()))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(report['scope'], report['original'])
    for grid in ('holdout', 'refinement'):
        for scale, data in report[grid].items():
            print(grid, scale, 'chi2/dof', [round(f['reduced'], 4) for f in data['fits']],
                  'fixed/shifted stable', data['fixed']['stable'], data['shifted']['stable'],
                  'prediction MAE', data['mae'])
