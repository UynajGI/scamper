"""Post hoc R11 precision diagnostic. Run with python3 -B spin_glass_precision.py.

The extended grid contains the original grid as its last six slots. Pointwise
SEs and overlapping sensitivity splits have no role in the crossing decision.
"""
import json
from math import fsum, sqrt
from pathlib import Path
from statistics import fmean

import spin_glass_audit as audit
from spin_glass_quotient import original_decision


ROOT = Path(__file__).resolve().parents[2] / 'target' / 'cmc-1226-r11'
BETA = [i / 10 for i in range(5, 13)]


INPUT_ERRORS = (OSError, ValueError, LookupError, TypeError, ArithmeticError, AttributeError,
                RecursionError)


def read_archive():
    archive = json.loads((ROOT / 'glass.json').read_text(encoding='utf-8'),
                         object_pairs_hook=audit.unique_fields)
    audit.validate(archive['cohort'] == 11, 'unexpected R11 cohort')
    original_decision(archive)
    return archive


def jackknife(rows, side):
    """Return plug-in estimates and delete-one covariance by observable."""
    n = len(rows)
    audit.validate(n >= 2 and all(len(row) == len(BETA) for row in rows), side)
    points = []
    deletions = []
    for column in zip(*rows):
        points.append(audit.evaluate(column, side))
        totals = tuple(map(fsum, zip(*column)))
        # Column order is identical at each beta, so index i always omits
        # the same disorder. Recompute both ratios from the remaining means.
        leave = []
        for moments in column:
            means = tuple((s - x) / (n - 1) for s, x in zip(totals, moments))
            leave.append(audit.evaluate([means], side))
        deletions.append(leave)

    result = {}
    for k, name in enumerate(audit.OBSERVABLES):
        residuals = []
        for column in deletions:
            center = fmean(v[k] for v in column)
            residuals.append([v[k] - center for v in column])
        covariance = [[(n - 1) / n * fsum(x * y for x, y in zip(a, b))
                       for b in residuals] for a in residuals]
        result[name] = ([p[k] for p in points], covariance)
    return result


def difference(samples):
    left, right = [jackknife(samples[l], l) for l in (8, 10)]
    result = {}
    for name in audit.OBSERVABLES:
        a, ca = left[name]
        b, cb = right[name]
        delta = [x - y for x, y in zip(a, b)]
        # Independent sizes: no pairing of equal seed offsets across sizes.
        cov = [[x + y for x, y in zip(u, v)] for u, v in zip(ca, cb)]
        se = [sqrt(row[i]) for i, row in enumerate(cov)]
        correlation = [[x / (se[i] * se[j]) for j, x in enumerate(row)]
                       for i, row in enumerate(cov)]
        result[name] = dict(delta=delta, se=se, correlation=correlation)
    return result


def diagnose(samples):
    # eleven_samples validates ascending disorder_seed = 1100000 + 1000*L + i.
    splits = dict(first=slice(256), last=slice(256, 512),
                  even=slice(0, 512, 2), odd=slice(1, 512, 2))
    result = dict(beta=BETA, delta_definition='L8 - L10', full=difference(samples))
    for key, indices in splits.items():
        result[key] = difference({l: samples[l][indices] for l in (8, 10)})
    return result


def main():
    archive = read_archive()
    samples, checks = audit.eleven_samples(ROOT, {})
    # Keep the separate R10 thermal prerequisite as recorded, without adding
    # any of its histories or the follow-up runs to the R11 sample.
    thermal = archive['thermal_passed']
    eligible = thermal and checks['mixing_passed'] and checks['hot_limits_passed']
    primary = audit.both_grids(samples, eligible)
    for key, value in primary.items():
        audit.validate(json.loads(json.dumps(value)) == archive[key], ('R11 mismatch', key))
    report = dict(cohort=11, disorders_per_size=512, thermal_passed_archived=thermal,
                  **checks, **primary, diagnostic=diagnose(samples))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except INPUT_ERRORS as error:
        import sys
        print(f'error: {error}', file=sys.stderr)
        raise SystemExit(2)
