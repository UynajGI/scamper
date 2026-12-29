"""C04 supplementary predictions on the two frozen fine-grid cohorts."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

if __name__ == '__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import perc_shift_audit as original

TARGET = Path(__file__).resolve().parents[2] / 'target'
R14 = TARGET / 'cmc-1226-r14/perc-grid.json'
R15 = TARGET / 'cmc-1226-r15/perc.json'
SIDES = tuple(32 << i for i in range(8))
NU = np.asarray(original.NUS)


def validate(rows, sides):
    for row, side in zip(rows, sides, strict=True):
        x, y = row['point']
        a, b = row['sd']
        c, rho = row['cov'], row['rho']
        if (type(row['side']) is not int or row['side'] != side
                or not all(type(v) in (int, float) and math.isfinite(v) for v in (x, y, a, b, c, rho))
                or not (0 < x < 1 and 0 < y < 1 and a > 0 and b > 0 and abs(c) < a*b
                        and abs(rho) < 1 and math.isclose(c/(a*b), rho, abs_tol=1e-14))):
            raise ValueError(f'invalid paired observation at L={side}')


def blocks(rows):
    sides = np.array([r['side'] for r in rows])
    points = np.array([r['point'] for r in rows])
    cov = np.array([[[r['sd'][0]**2, r['cov']], [r['cov'], r['sd'][1]**2]] for r in rows])
    return sides, points, np.linalg.inv(np.linalg.cholesky(cov))


def correction(sides, omega):
    if omega == 'inverse-log':
        return 1 / np.log(sides)
    if type(omega) not in (int, float) or not math.isfinite(omega) or omega <= 0:
        raise ValueError('invalid scaling correction')
    return sides**(-float(omega))


def fit(rows, omega):
    sides, points, w = blocks(rows)
    y = (w @ points[..., None]).ravel()
    shift = sides[None, :] ** (-1/NU[:, None])
    columns = [shift[..., None, None] * w]
    if omega is not None:
        columns.append(columns[0] * correction(sides, omega)[:, None, None])
    columns.append(np.broadcast_to(w.sum(axis=2)[..., None], columns[0].shape[:-1]+(1,)))
    design = np.concatenate(columns, axis=-1).reshape(len(NU), len(y), -1)
    inverse = np.linalg.pinv(design)
    beta = inverse @ y
    residual = y - (design @ beta[..., None])[..., 0]
    costs = (residual**2).sum(axis=1)
    variance = (inverse[:, -1]**2).sum(axis=1)
    lines = list(zip(costs.tolist(), beta[:, -1].tolist(), variance.tolist(), beta[:, :-1].tolist()))
    result = original.profile(lines, len(y)-design.shape[-1]-1)
    result.update(lmin=int(sides.min()), whitened_residuals=residual[costs.argmin()].tolist())
    return result


def losses(rows, model, omega):
    sides, points, w = blocks(rows)
    amp = np.asarray(model['amplitudes'])
    scale = sides[:, None] ** (-1/model['nu'])
    prediction = model['pc'] + scale * amp[:2]
    if len(amp) != (2 if omega is None else 4):
        raise ValueError('inconsistent correction amplitudes')
    if omega is not None:
        prediction += scale * correction(sides[:, None], omega) * amp[2:]
    residual = points - prediction
    z = (w @ residual[..., None])[..., 0]
    return [dict(side=int(s), prediction=p.tolist(), residual=d.tolist(), whitened=r.tolist(),
                 chi2=float(r @ r)) for s, p, d, r in zip(sides, prediction, residual, z)]


def predict(train, test, base, omega):
    by_size = losses(test, base, omega)
    conditional = sum(r['chi2'] for r in by_size)
    refit = fit(train + test, omega)
    delta = refit['chi2'] - base['chi2']
    penalty = sum(r['chi2'] for r in losses(train, refit, omega)) - base['chi2']
    remaining = sum(r['chi2'] for r in losses(test, refit, omega))
    if (min(penalty, delta, conditional-delta) < -1e-8
            or not math.isclose(delta, penalty+remaining, rel_tol=0, abs_tol=1e-8)):
        raise ValueError('inconsistent joint refit')
    # Survival function for even df. Each held-out pair adds two free means
    # under the saturated alternative, with the training law still fitted.
    x = delta/2
    p = math.exp(-x)*sum(x**i/math.factorial(i) for i in range(len(test)))
    closed = all(f['closed'] and not f['boundary'] for f in (base, refit))
    return dict(by_size=by_size, conditional_chi2=conditional, refit=refit,
                training_penalty=penalty, test_at_refit=remaining, delta_chi2=delta,
                nominal_df=2*len(test), nominal_p=p, closed=closed, passed=closed and p >= .05)


def read_report(path):
    def unique_fields(pairs):
        record = dict(pairs)
        if len(record) != len(pairs):
            raise ValueError(f'duplicate field in {path}')
        return record

    def finite_float(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f'non-finite number in {path}')
        return value

    try:
        return json.loads(path.read_text(), object_pairs_hook=unique_fields,
                          parse_constant=finite_float, parse_float=finite_float)
    except RecursionError as exc:
        raise ValueError(f'excessive JSON nesting in {path}') from exc


def report(path14, path15, inverse_log):
    old, new = read_report(path14), read_report(path15)
    out = dict(scope='Supplementary only. All original decisions retained. Draw counts are nested.',
               sources=[str(path14), str(path15)],
               law='pc + L^(-1/nu) (A + B L^(-0.5)), B absent for leading. Order R10, peak.',
               grid=[.4, 6., .001], profile_delta=original.DELTA,
               training_gate='Lmin 32,64,128 all closed, interior, reduced <=3, spans nu <=.5, pc <=.015',
               prediction='Conditional sum of paired Mahalanobis losses. Delta = joint minimum minus training minimum. Nominal chi-square assumes fixed covariance and regular interior fits. Open profiles invalidate inference.',
               decision='Diagnostic conjunction of training stability and closed predictions with nominal p >= .05. Shared tests are dependent. No model selection.', passed=True)
    exponent = 'inverse-log' if inverse_log else .5
    if inverse_log:
        out.update(scope='Post hoc inverse-log sensitivity on previously inspected data. Original gates retained.',
                   law='pc + L^(-1/nu) (A + B/ln(L)), B absent for leading. Order R10, peak.')
    previous = None
    for count in ('200', '2000'):
        a, b = old[count]['samples'], new[count]['refinement']['rows']
        validate(a, SIDES)
        validate(b, SIDES[:6])
        points = [r['point'] for r in a+b]
        if previous is not None and previous != points:
            raise ValueError('point estimates changed across bootstrap counts')
        previous = points
        result = out[count] = {}
        for name, omega in [('leading', None), ('corrected', exponent)]:
            runs = result[name] = {}
            for label, train, other in [('R14', a[:6], b), ('R15', b, a[:6]), ('pooled', a[:6]+b, None)]:
                fits = [fit([r for r in train if r['side'] >= s], omega) for s in SIDES[:3]]
                gate = original.stability(fits)
                run = runs[label] = dict(training=gate, large=predict(train, a[6:], fits[0], omega))
                if other is not None:
                    run['cross'] = predict(train, other, fits[0], omega)
                run['passed'] = gate['stable'] and run['large']['passed'] and (
                    other is None or run['cross']['passed'])
                out['passed'] &= run['passed']
        result['corrected_minus_leading'] = {
            label: {key: result['corrected'][label][key]['conditional_chi2']-run[key]['conditional_chi2']
                    for key in ('cross', 'large') if key in run}
            for label, run in result['leading'].items()}
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('r14', nargs='?', type=Path, default=R14)
    parser.add_argument('r15', nargs='?', type=Path, default=R15)
    parser.add_argument('--inverse-log', action='store_true', help='test an additive inverse-log correction')
    args = parser.parse_args()
    try:
        with np.errstate(invalid='raise', divide='raise', over='raise'):
            result = report(args.r14, args.r15, args.inverse_log)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, ArithmeticError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
        print(f'invalid prediction: {exc}', file=sys.stderr)
        sys.exit(2)
    sys.exit(int(not result['passed']))
