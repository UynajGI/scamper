"""Post-hoc finite-size diagnostics. Run with python3 -B gibbs_size_diagnostic.py."""
import json
import math
from pathlib import Path
from statistics import fmean

from gibbs_audit import finite_number, fit


TARGET = Path(__file__).resolve().parents[2] / 'target'
FILES = {'r6': ('size.json', 'size'), 'r9': ('gibbs-final.json', 'ninth'),
         'r10': ('gibbs.json', 'tenth'), 'r11': ('confirm.json', 'confirm')}
SIZES = (152, 280, 407, 637)
PHASES = ('low_density', 'high_density')


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON key')
    return result


def validate(points):
    if set(points) != set(SIZES) or any(type(n) is not int for n in points):
        raise ValueError('expected four matched sizes')
    for p in points.values():
        if not isinstance(p, dict) or not finite_number(p.get('mean')) or not finite_number(p.get('se')) or p['se'] <= 0:
            raise ValueError('expected finite mean and positive finite SE')
        variance = p['se'] * p['se']
        if not 0 < variance < math.inf or not math.isfinite(1 / variance):
            raise ValueError('unrepresentable weight')


def replay(phase):
    if set(phase['points']) != set(map(str, SIZES)) or set(phase['omit']) != set(phase['points']):
        raise ValueError('unexpected archived size grid')
    points = {int(n): p for n, p in phase['points'].items()}
    validate(points)

    def check(saved, omitted=None):
        actual = fit([(n, p) for n, p in points.items() if n != omitted])
        for key, value in actual.items():
            if not finite_number(saved.get(key)) or not math.isclose(
                    value, saved[key], rel_tol=1e-11, abs_tol=1e-14):
                raise ValueError(f'linear replay mismatch for {key}, omitted={omitted}')
        return actual

    return points, dict(fit=check(phase['fit']),
                        omit={n: check(phase['omit'][str(n)], n) for n in SIZES})


def pool(batches):
    if not batches:
        raise ValueError('missing training batches')
    for points in batches.values():
        validate(points)
    pooled = {}
    for n in SIZES:
        rows = [points[n] for points in batches.values()]
        weights = [1 / p['se'] ** 2 for p in rows]
        mean = fmean([p['mean'] for p in rows], weights)
        pooled[n] = dict(mean=mean, se=1 / math.sqrt(sum(weights)), dof=len(rows) - 1,
                         chi2=sum(((p['mean'] - mean) / p['se']) ** 2 for p in rows))
    validate(pooled)
    return pooled


def model(points, degree):
    """Inverse-variance WLS in an orthogonal basis. SEs condition on quoted variances."""
    validate(points)
    return regression(points, degree, SIZES)[0]


def regression(points, degree, sizes):
    if degree not in (1, 2) or len(points) <= degree or set(sizes) != set(points) or len(sizes) != len(points):
        raise ValueError('expected linear or quadratic fit with distinct sizes')
    linear = fit(list(points.items()))
    w = [1 / points[n]['se'] ** 2 for n in sizes]
    x = [1 / n for n in sizes]
    y = [points[n]['mean'] for n in sizes]
    mx, my = fmean(x, w), fmean(y, w)
    u = [v - mx for v in x]
    variance = fmean([v ** 2 for v in u], w)
    if variance <= 0:
        raise ValueError('singular linear design')
    skew = fmean([v ** 3 for v in u], w) / variance

    def quadratic(v):
        return v * (v - skew) - variance

    def covariance(a, b):
        return ((1 + (a-mx)*(b-mx)/variance) / sum(w)
                + c_var * quadratic(a-mx) * quadratic(b-mx))

    c = c_var = 0.0
    if degree == 2:
        q = [quadratic(v) for v in u]
        norm = sum(a * b ** 2 for a, b in zip(w, q))
        if not 0 < norm < math.inf:
            raise ValueError('singular quadratic design')
        c_var = 1 / norm
        c = c_var * math.fsum(a * b * (v - my) for a, b, v in zip(w, q, y))

    def predict(t):
        v = t - mx
        mean = my + linear['slope'] * v + c * quadratic(v)
        se = math.sqrt((1 + v * v / variance) / sum(w) + c_var * quadratic(v) ** 2)
        return dict(mean=mean, se=se)

    predictions = {n: predict(1 / n) for n in sizes}
    residuals = {n: (points[n]['mean'] - p['mean']) / points[n]['se']
                 for n, p in predictions.items()}
    limit = predict(0)
    result = dict(intercept=limit['mean'], se=limit['se'], slope=linear['slope'] - c * (2 * mx + skew),
                  predictions=predictions, pooled_residual_z=residuals,
                  chi2=sum(z * z for z in residuals.values()), dof=len(points) - degree - 1)
    if degree == 2:
        result.update(curvature=c, curvature_se=math.sqrt(c_var))
    return result, predict, covariance


def errors(rows):
    return dict(count=len(rows), rmse=math.sqrt(fmean(r['error'] ** 2 for r in rows)),
                mae=fmean(abs(r['error']) for r in rows),
                rms_z=math.sqrt(fmean(r['z'] ** 2 for r in rows)))


def diagnose(batches):
    if len(batches) < 2:
        raise ValueError('need independent batches for validation')
    pooled = pool(batches)
    heterogeneity = sum(p['chi2'] for p in pooled.values())
    df = sum(p['dof'] for p in pooled.values())
    result = dict(batches=list(batches), pooled=pooled, between_chi2=heterogeneity, between_dof=df)
    for degree, name in enumerate(('linear', 'quadratic'), 1):
        full = model(pooled, degree)
        folds, rows = {}, []
        for held, test in batches.items():
            train = {k: v for k, v in batches.items() if k != held}
            fitted = model(pool(train), degree)
            predictions = fitted['predictions']
            for n, pred in predictions.items():
                error = test[n]['mean'] - pred['mean']
                se = math.hypot(test[n]['se'], pred['se'])
                pred.update(error=error, error_se=se, z=error / se)
            rows.extend(predictions.values())
            folds[held] = dict(training=list(train), fit=fitted, **errors(list(predictions.values())))
        limits = [fold['fit']['intercept'] for fold in folds.values()]
        center = fmean(limits)
        result[name] = dict(fit=full, total_chi2=heterogeneity + full['chi2'],
                            total_dof=df + full['dof'], folds=folds, cv=errors(rows),
                            intercept_jackknife_se=math.sqrt((len(limits) - 1) * fmean(
                                (v - center) ** 2 for v in limits)))
    return result


def report(root=TARGET):
    originals = {}
    data = {phase: {} for phase in PHASES}
    for key, (filename, batch) in FILES.items():
        path = Path(f'cmc-1226-{key}') / filename
        raw = json.loads((root / path).read_text(encoding='utf-8'), object_pairs_hook=unique_keys)
        if raw['batch'] != batch or len(raw['phases']) != 2:
            raise ValueError(f'unexpected batch or phases in {path}')
        decision = {k: raw[k] for k in ('failed', 'publishable', 'size_fit_passed', 'reasons',
                                        'diagnostics', 'ninth_reasons', 'tenth_reasons') if k in raw}
        checked = {}
        for name, phase in zip(PHASES, raw['phases']):
            data[name][key], checked[name] = replay(phase)
        originals[key] = dict(source=str(path), warmup=16384 if key == 'r6' else 81920,
                              original=decision, linear_replay=checked)
    return dict(scope='Post hoc only. All original decisions stand. No model selection or release gate.',
                protocol='r6 has shorter warmup and includes r4 summaries at 152, 280, 407. '
                         'Only top-level phase points are used. r10/r11 measure twice as long at 637.',
                method='Inverse-variance fits in 1/N. Fit chi2 uses pooled means only. Total adds '
                       'within-size batch heterogeneity. SEs assume independent quoted errors, '
                       'without overdispersion correction. Jackknife deletes whole batches (few folds). '
                       'CV errors are held minus predicted. z includes both SEs in quadrature. '
                       'Overlapping folds and shared fits make z scores dependent.',
                originals=originals, all_batches={k: diagnose(v) for k, v in data.items()},
                r9_to_r11={k: diagnose({b: p for b, p in v.items() if b != 'r6'}) for k, v in data.items()})


if __name__ == '__main__':
    text = json.dumps(report(), indent=2, allow_nan=False)
    output = TARGET / 'cmc-1226-r12' / 'size-diagnostic.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + '\n', encoding='utf-8')
