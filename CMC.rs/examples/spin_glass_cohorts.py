"""R16 C07 whole-disorder compatibility diagnostic. --strict preserves R11 gates."""
import argparse
import json

import spin_glass_combined as combined

np = combined.np
SEED = 20261227
REPEATS = 5000


def resample(x, side, rng):
    n = len(x)
    # One multiplicity per disorder for all temperatures and both ratios.
    counts = rng.multinomial(n, np.full(n, 1 / n), size=REPEATS)
    means = (counts @ x.reshape(n, -1) / n).reshape(REPEATS, 8, 3)
    return combined.noise.ratios(means, side)


def cohort(rows, rng):
    n = len(rows[8])
    point = np.zeros((8, 2))
    cov = np.zeros((16, 16))
    draws = np.zeros((REPEATS, 8, 2))
    for side, sign in [(8, 1), (10, -1)]:
        x = rows[side]
        combined.audit.validate(x.shape == (n, 8, 3), 'unexpected disorder shape')
        center = x.mean(axis=0)
        point += sign * combined.noise.ratios(center, side)
        scores = combined.noise.project(center, x - center, side).reshape(n, 16)
        cov += np.cov(scores.T) / n
        draws += sign * resample(x, side, rng)
    combined.audit.validate(np.isfinite(draws).all(), 'invalid resampled curve')
    cold = []
    for k, name in enumerate(combined.audit.OBSERVABLES):
        tail = draws[:, -1, k]
        cold.append(dict(name=name, need=-int(np.sign(point[-2, k])),
                         observed=int(np.sign(point[-1, k])), negative=int((tail < 0).sum()),
                         zero=int((tail == 0).sum()), positive=int((tail > 0).sum())))
    report = dict(disorders_per_size=n, delta=point.tolist(), covariance=cov.tolist(),
                  se=np.sqrt(cov.diagonal()).reshape(8, 2).tolist(), cold=cold)
    return report, point, cov, draws - point


def metric(cov):
    values, axes = np.linalg.eigh(cov)
    rank = int(np.linalg.matrix_rank(cov))
    eps = np.finfo(float).eps
    if rank != 16 or values[0] <= np.sqrt(eps) * values[-1]:
        raise ValueError(f'unsafe covariance rank={rank}, spectrum={values}')
    return axes / np.sqrt(values), dict(rank=rank, eigenvalues=values.tolist(),
                                        condition=float(values[-1] / values[0]))


def analyze(samples, checks):
    archive = json.loads((combined.ROOT / 'glass.json').read_text(),
                         object_pairs_hook=combined.audit.unique_fields)
    original = {g: archive[g]['crossing_decision'] for g in combined.noise.GRIDS}
    original['publishable'] = archive['publishable']
    rng = np.random.default_rng(SEED)
    matched = {s: (samples['R6'][s] + samples['R10'][s]) / 2 for s in (8, 10)}
    paired, a, va, da = cohort(matched, rng)
    independent, b, vb, db = cohort(samples['R11'], rng)
    transform, test = metric(va + vb)
    statistic = np.sum(((a - b).ravel() @ transform)**2)
    null = np.sum(((da - db).reshape(REPEATS, 16) @ transform)**2, axis=1)
    exceed = int((null >= statistic).sum())
    p = (exceed + 1) / (REPEATS + 1)
    test.update(chi_square=float(statistic), seed=SEED, repeats=REPEATS, exceed=exceed,
                p=p, mc_se=float(np.sqrt(p * (1 - p) / REPEATS)),
                difference=(a - b).tolist(), se=np.sqrt((va + vb).diagonal()).reshape(8, 2).tolist())
    return dict(scope='R16 diagnostic only. No new crossing decision.',
                order='L8 minus L10, beta major, Binder then xi/L. Test paired minus independent.',
                beta=combined.BETA, cold_sign='Need opposite sign to beta 1.1 for a strict final interval reversal.',
                bootstrap='Multinomial whole disorders in paired L8,L10 then R11 L8,L10. '
                          'Recompute ratios, subtract observed contrast, fixed influence covariance.',
                paired=paired, independent=independent, test=test, **checks,
                thermal_passed=combined.audit.thermal_passes(checks['R10']),
                independent_R11=original, publishable=original['publishable'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()
    if np is None:
        parser.error('NumPy unavailable')
    if not combined.available():
        parser.error('R6/R10/R11 archives unavailable')
    try:
        with np.errstate(divide='raise', invalid='raise', over='raise'):
            report = analyze(*combined.load())
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, LookupError, TypeError, ArithmeticError, AssertionError,
            np.linalg.LinAlgError) as error:
        parser.error(str(error))
    return int(args.strict and not report['publishable'])


if __name__ == '__main__':
    raise SystemExit(main())
