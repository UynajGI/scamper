"""R14 C07 post hoc diagnostic. Run with python -B spin_glass_noise.py.

R11 supplies all point estimates and total sampling covariance. R6 and R10
share disorders and measurement lengths but not warmups. Half their centered
contrast covariance estimates one history's thermal covariance only assuming
independent thermal streams and comparable equilibration and disorder laws.
A common bias is invisible. No matched rows enter the crossing bootstrap.
"""
import json
import sys
from math import erfc, sqrt
from random import Random

try:
    import numpy as np
except ModuleNotFoundError:
    if __name__ == '__main__':
        print('SKIP: NumPy unavailable', file=sys.stderr)
        raise SystemExit(0)
    raise

import spin_glass_audit as audit
from spin_glass_precision import BETA, INPUT_ERRORS, ROOT, read_archive


REFERENCE = ROOT.parent / 'cmc-1226-r6'
MATCHED = ROOT.parent / 'cmc-1226-r10'
SIZES = (6, 8, 10)
NAMES = ('binder', 'xi_over_l')
GRIDS = {'original': 2, 'extended': 0}


def available():
    return ((ROOT / 'glass.json').is_file() and (ROOT / 'design.txt').is_file()
            and (ROOT / 'ea').is_dir() and MATCHED.is_dir() and REFERENCE.is_dir()
            and all(any(REFERENCE.glob(f'more-{l}-*.jsonl')) and
                    any(MATCHED.glob(f'paired-{l}-*.jsonl')) for l in SIZES))


def contrasts(seen):
    for side, old in audit.historical_rows(REFERENCE, True):
        rows = [r for i in range(32) for r in audit.read(MATCHED / f'paired-{side}-{i}.jsonl')]
        resolution = audit.BUDGETS[side][0]
        grid = [i / resolution for i in range(12 * resolution // 10 + 1)]
        for i, (a, b) in enumerate(zip(rows, old, strict=True)):
            audit.validate_pair(side, i, a, b, 10)
            for row in (a, b):
                audit.register_history(row, seen)
                audit.validate([s['beta'] for s in row['temperatures']] == grid, (side, i))
        new, ref = [np.array([audit.moment_rows(group, grid.index(beta)) for beta in BETA])
                    for group in (rows, old)]
        yield side, (new - ref).transpose(1, 0, 2)


def ratios(x, side):
    q, fourth, sk = np.moveaxis(x, -1, 0)
    binder = 1.5 - .5 * fourth / q**2
    xi = np.sqrt((side**3 * q - sk) / sk) / (2 * side * np.sin(np.pi / side))
    return np.stack((binder, xi), axis=-1)


def project(center, dx, side):
    """Linearize both ratios at the R11 moment means, including cross terms."""
    q, fourth, sk = center.T
    dq, df, ds = np.moveaxis(dx, -1, 0)
    db = (fourth * dq / q - .5 * df) / q**2
    xi = ratios(center, side)[:, 1]
    dxi = .5 * xi * (dq / q - ds / sk) / (1 - sk / (side**3 * q))
    return np.stack((db, dxi), axis=-1)


def components(scores, paired):
    n = len(scores)
    return np.cov(scores.T) / n, np.cov(paired.T) / (2 * n)


def roots(grid, diff):
    if not np.isfinite(diff).all():
        return None
    result = [b for b, d in zip(grid, diff, strict=True) if d == 0]
    for a, b, x, y in zip(grid, grid[1:], diff, diff[1:]):
        if x * y < 0:
            result.append(float((a * y - b * x) / (y - x)))
    return sorted(result)


def replay(samples, archive):
    """Independent resampling using row multiplicities and shared L8 draws."""
    rng = Random(20261226)
    draws = {}
    for l, x in samples.items():
        np.testing.assert_allclose(ratios(x.mean(axis=0), l),
                                   [audit.evaluate(col, l) for col in x.transpose(1, 0, 2)],
                                   rtol=0, atol=1e-13)
        draws[l] = np.empty((2001, len(BETA), 2))
        draws[l][0] = ratios(x.mean(axis=0), l)
    for i in range(1, 2001):
        for l in SIZES:
            x = samples[l]
            weights = np.bincount(rng.choices(range(512), k=512), minlength=512)
            draws[l][i] = ratios((weights @ x.reshape(512, -1)).reshape(-1, 3) / 512, l)
    result = {}
    for grid, start in GRIDS.items():
        expected = archive[grid]
        audit.validate(expected['beta'] == BETA[start:] and expected['seed'] == 20261226
                       and expected['repeats'] == 2000, grid)
        joint = np.ones(2000, dtype=bool)
        stats = {}
        for a, b in [(6, 8), (8, 10)]:
            for k, name in enumerate(NAMES):
                key = f'{a}-{b}/{name}'
                ref = expected['comparisons'][key]
                paths = [roots(BETA[start:], d) for d in (draws[a] - draws[b])[:, start:, k]]
                counts = np.array([-1 if p is None else len(p) for p in paths[1:]])
                joint &= counts == 1
                row = dict(none=int(sum(counts == 0)), unique=int(sum(counts == 1)),
                           multiple=int(sum(counts > 1)), invalid=int(sum(counts < 0)))
                audit.validate(all(ref[t] == v for t, v in row.items()), key)
                q = np.percentile([p[0] for p in paths[1:] if p and len(p) == 1], [2.5, 50, 97.5])
                np.testing.assert_allclose(q, ref['conditional_percentiles'], rtol=0, atol=1e-11)
                np.testing.assert_allclose(paths[0], ref['roots'], rtol=0, atol=1e-11)
                stats[key] = dict(**row, roots=paths[0], conditional_percentiles=q.tolist())
        decision = audit.crossing_decision(stats, 2000, int(joint.sum()))
        audit.validate(decision == expected['crossing_decision'], grid)
        result[grid] = dict(**decision, comparisons=stats)
    return result


def analyze(archive=None):
    if archive is None:
        archive = read_archive()
    seen = {}
    raw, checks = audit.eleven_samples(ROOT, seen)
    samples = {l: np.asarray(x) for l, x in raw.items()}
    result = dict(**checks, **replay(samples, archive), beta=BETA, disorders_per_size=512,
                  calibration_pairs_per_size=128, definition='L8 - L10; reverse sign in delta_10_minus_8',
                  order='beta major, binder then xi_over_l', sizes={})
    total, thermal = np.zeros((2, 16, 16))
    points = {}
    for side, dx in contrasts(seen):
        x = samples[side]
        center = x.mean(axis=0)
        points[side] = ratios(center, side)
        scores = project(center, x - center, side).reshape(len(x), -1)
        paired = project(center, dx, side).reshape(len(dx), -1)
        v, h = components(scores, paired)
        result['sizes'][side] = dict(points=points[side].tolist(), total_cov=v.tolist(),
                                    thermal_cov=h.tolist(), paired_mean=paired.mean(axis=0).tolist(),
                                    paired_se=(paired.std(axis=0, ddof=1) / np.sqrt(len(dx))).tolist())
        if side in (8, 10):
            total += v
            thermal += h
    floor = total - thermal
    result.update(total_cov=total.tolist(), thermal_cov=thermal.tolist(), floor_cov=floor.tolist(),
                  min_floor_eigenvalue=float(np.linalg.eigvalsh(floor).min()), difference={})
    for k, name in enumerate(NAMES):
        rows = []
        for j, beta in enumerate(BETA):
            i = 2 * j + k
            d = points[8][j, k] - points[10][j, k]
            v, h = total[i, i], thermal[i, i]
            limit = np.sqrt(v - h) if v >= h else None
            rows.append(dict(beta=beta, delta=d, delta_10_minus_8=-d, total_se=np.sqrt(v),
                             thermal_se=np.sqrt(h), thermal_fraction=h / v, floor_se=limit,
                             floor_z=abs(d) / limit if limit else None,
                             se_reduction=1 - limit / np.sqrt(v) if limit is not None else None))
        result['difference'][name] = rows
    # Under continuous Gaussian marginal fluctuations, a unique linear
    # crossing requires opposite endpoint signs almost surely. Union bound
    # for equal-sign centers, without assuming independent endpoints.
    bounds = {}
    for grid, start in GRIDS.items():
        bounds[grid] = {}
        for name, rows in result['difference'].items():
            ends = (rows[start], rows[-1])
            bound = None
            if ends[0]['delta'] * ends[1]['delta'] > 0 and all(r['floor_z'] for r in ends):
                bound = sum(.5 * erfc(r['floor_z'] / sqrt(2)) for r in ends)
            bounds[grid][name] = bound
    result['fixed_center_gaussian_floor_unique_upper_bound'] = bounds
    return result


if __name__ == '__main__':
    try:
        archive = read_archive() if ROOT.exists() else None
        if not available():
            print('SKIP: R6/R10/R11 archives unavailable', file=sys.stderr)
            raise SystemExit(0)
        print(json.dumps(analyze(archive), indent=2, allow_nan=False))
    except INPUT_ERRORS + (AssertionError,) as error:
        print(f'error: {error}', file=sys.stderr)
        raise SystemExit(2)
