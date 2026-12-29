"""Retrospective C05 influence and cross-prediction from pinned chain summaries."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


R20 = 'cmc-1226-r20/collective.json'
R15 = 'cmc-1226-r15/gibbs.json'
DIGESTS = {
    R20: 'aa189eb8d897b632d27bc9cd7331b05ba7af1d9cffdba6b52aa08e5fa3f3845c',
    R15: '234298de945da41fe6d337ff44697817b452891af8ae1182174ee4a483aba96d',
}
SIZES = (637, 407, 280, 152)
EXTERNAL = (189, 243)


def load(path, name):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError(f'{path}: SHA-256 mismatch for {name}')
    return json.loads(raw)


def check(actual, expected, label):
    for key, value in actual.items():
        if not math.isclose(value, expected[key], rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f'{label}: {key} {value} differs from archive {expected[key]}')


def points(archive, sizes, phase, reference):
    rows = []
    for n in sizes:
        values = [r['means'][phase] for r in archive['runs'] if r['particles'] == n]
        if len(values) != 32 // len(sizes):
            raise ValueError(f'unexpected chain count at N={n}')
        mean = np.mean(values)
        se = np.std(values, ddof=1) / math.sqrt(len(values))
        check(dict(mean=mean, se=se, z=mean/se), reference[str(n)], f'phase {phase}, N={n}')
        rows.append((mean, se))
    return np.array(rows).T


def design(sizes):
    return np.column_stack((np.ones(len(sizes)), 1 / np.asarray(sizes)))


def fit(x, y, se):
    # The chain SEs set the absolute scale. Do not rescale by reduced chi-square.
    q, r = np.linalg.qr(x / se[:, None])
    beta = np.linalg.solve(r, q.T @ (y / se))
    inverse = np.linalg.solve(r, np.eye(2))
    cov = inverse @ inverse.T
    residual = (y - x @ beta) / se
    stats = dict(intercept=beta[0], slope=beta[1], se=math.sqrt(cov[0, 0]),
                 chi2=residual @ residual, dof=len(y)-2)
    return stats, beta, cov


def influence(y, se, archive, diagnostics):
    x = design(SIZES)
    full, beta, cov = fit(x, y, se)
    check(full, archive['fit'], 'full fit')
    p_value = math.exp(-full['chi2']/2)  # two degrees of freedom
    check(dict(p_value=p_value), diagnostics, 'full fit')
    details = {}
    for i, n in enumerate(SIZES):
        keep = np.arange(len(y)) != i
        omitted, b, c = fit(x[keep], y[keep], se[keep])
        check(omitted, archive['omit'][str(n)], f'omit {n}')
        delta = omitted['intercept'] - full['intercept']
        shift = abs(delta) / full['se']
        check({str(n): shift}, diagnostics['omit_shift_se'], 'intercept shift')
        h = (x[i] @ cov @ x[i]) / se[i]**2
        residual = (y[i] - x[i] @ beta) / se[i]
        predicted = x[i] @ b
        variance = x[i] @ c @ x[i]
        error = y[i] - predicted
        error_se = math.sqrt(se[i]**2 + variance)
        details[n] = dict(mean=y[i], se=se[i], residual_over_se=residual, leverage=h,
                          standardized_residual=residual/math.sqrt(1-h),
                          loo=dict(fit=omitted, predicted=predicted, prediction_variance=variance,
                                   error=error, error_se=error_se, z=error/error_se,
                                   intercept_delta=delta, omit_shift_se=shift))
    return dict(fit=full, p_value=p_value, sizes=details), beta, cov


def cross_prediction(beta, cov, y, se):
    x = design(EXTERNAL)
    predicted = x @ beta
    error = y - predicted
    shared = x @ cov @ x.T
    total = shared + np.diag(se**2)
    chi2 = error @ np.linalg.solve(total, error)
    details = {}
    for i, n in enumerate(EXTERNAL):
        error_se = math.sqrt(total[i, i])
        details[n] = dict(mean=y[i], se=se[i], predicted=predicted[i], error=error[i],
                          error_se=error_se, z=error[i]/error_se)
    return dict(order=EXTERNAL, sizes=details, prediction_covariance=shared.tolist(),
                error_covariance=total.tolist(), chi2=chi2, dof=2, p_value=math.exp(-chi2/2))


def diagnose(target, *, r20=None, r15=None):
    train = load(r20 or target/R20, R20)
    external = load(r15 or target/R15, R15)
    phases, cross = {}, {}
    for i, name in enumerate(('low_density', 'high_density')):
        archive = train['phases'][i]
        y, se = points(train, SIZES, i, archive['points'])
        phases[name], beta, cov = influence(y, se, archive, train['diagnostics'][i])
        reference = external['phases'][name]['six_linear']['points']
        obs, obs_se = points(external, EXTERNAL, i, reference)
        cross[name] = cross_prediction(beta, cov, obs, obs_se)
    original = {k: train[k] for k in ('alpha', 'chi2_limit', 'max_shift_se', 'ess_threshold',
                                      'contrast_limit_se', 'passed', 'publishable', 'reasons')}
    return dict(scope='Retrospective diagnostic only. Errors are observed minus predicted. '
                      'R15 does not change the R20 decision.', sha256=DIGESTS,
                archive_verified=True, original=original, phases=phases, r15_prediction=cross)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, default=Path('target'))
    parser.add_argument('--r20', type=Path)
    parser.add_argument('--r15', type=Path)
    args = parser.parse_args()
    try:
        report = diagnose(args.target, r20=args.r20, r15=args.r15)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, ArithmeticError, np.linalg.LinAlgError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
