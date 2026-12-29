"""R15 C07 diagnostic. Run python -B spin_glass_combined.py --strict.

Exit 0 for success, 1 for failed strict gates, 2 for input or audit errors.
The independent R11 decision remains separate from all pooled diagnostics.
"""
import argparse
import json
from random import Random

import spin_glass_audit as audit
from spin_glass_precision import BETA, ROOT

try:
    import numpy as np
except ImportError:
    np = None
else:
    import spin_glass_noise as noise


SEED = 20261226
REPEATS = 2000


def available():
    if np is None or not noise.available():
        return False
    counts = {'more-6': 64, 'more-8': 63, 'extend-8': 1,
              'more-10': 24, 'extend-10': 8, 'balance-10': 32}
    return (all(len(list(noise.REFERENCE.glob(f'{prefix}-*.jsonl'))) >= n
                for prefix, n in counts.items()) and
            all((root / f'{prefix}-{side}-{i}.jsonl').is_file()
                for root, prefix, n in [(noise.MATCHED, 'paired', 32), (ROOT / 'ea', 'ea', 128)]
                for side in audit.BUDGETS for i in range(n)))


def load():
    # Both readers enforce the exact, disjoint seed ranges. Share one digest
    # registry across all sizes and cohorts, including both thermal histories.
    seen = {}
    independent, eleven = audit.eleven_samples(ROOT, seen)
    paired, ten = audit.thermal_checks(noise.MATCHED, noise.REFERENCE, 10, seen)
    audit.validate(len(seen) == 3 * (512 + 2 * 128), 'incomplete histories')
    reference, mixing = {}, {}
    for side, rows in audit.historical_rows(noise.REFERENCE, True):
        stride = audit.BUDGETS[side][0] // 10
        curves = [audit.moment_rows(rows, j * stride) for j in range(5, 13)]
        reference[side] = np.asarray(curves).transpose(1, 0, 2)
        ladders = [ladder for row in rows for ladder in row['ladders']]
        trips = [t for ladder in ladders for t in ladder['round_trips']]
        minimum = min(e['acceptance_rate'] for ladder in ladders for e in ladder['exchanges'])
        mixing[side] = audit.mixing_summary(side, trips, minimum, audit.moment_rows(rows, 0),
                                            reference[side].tolist())
    samples = dict(R6=reference, R10={s: np.asarray(x) for s, x in paired.items()},
                   R11={s: np.asarray(x) for s, x in independent.items()})
    checks = dict(R6=audit.mixing_checks(mixing), R10=ten, R11=eleven,
                  distinct_histories=len(seen))
    return samples, checks


def bootstrap(samples):
    """Row zero is the plug-in estimate. Each later row is one joint draw."""
    rng = Random(SEED)
    weights = {(s, n): np.ones((REPEATS + 1, n)) for s in noise.SIZES for n in (128, 512)}
    for i in range(1, REPEATS + 1):
        for (_, n), w in weights.items():
            w[i] = np.bincount(rng.choices(range(n), k=n), minlength=n)
    draws = {'mean': {}, 'R6': {}, 'R10': {}}
    for side in noise.SIZES:
        a, b, c = (samples[key][side] for key in ('R6', 'R10', 'R11'))
        common = weights[side, 512] @ c.reshape(512, -1)
        for mode, x in [('mean', (a + b) / 2), ('R6', a), ('R10', b)]:
            sums = common + weights[side, 128] @ x.reshape(128, -1)
            with np.errstate(invalid='ignore', divide='ignore'):
                draws[mode][side] = noise.ratios(sums.reshape(-1, len(BETA), 3) / 640, side)
    return draws


def summarize(curves, start):
    grid = BETA[start:]
    joint = np.ones(REPEATS, dtype=bool)
    stats = {}
    for a, b in audit.SIZE_PAIRS:
        for k, name in enumerate(audit.OBSERVABLES):
            left, right = (curves[s][:, start:, k].tolist() for s in (a, b))
            point, *paths = [audit.crossings(grid, x, y) for x, y in zip(left, right, strict=True)]
            counts = np.array([-1 if p is None else len(p) for p in paths])
            joint &= counts == 1
            singles = [p[0] for p in paths if p and len(p) == 1]
            cold = curves[a][:, -1, k] - curves[b][:, -1, k]
            stats[f'{a}-{b}/{name}'] = dict(
                roots=point, none=int((counts == 0).sum()), invalid=int((counts < 0).sum()),
                multiple=int((counts > 1).sum()), unique=len(singles),
                conditional_percentiles=(np.percentile(singles, [2.5, 50, 97.5]).tolist()
                                         if len(singles) >= 2 else None),
                cold_delta=float(cold[0]) if np.isfinite(cold[0]) else None,
                cold_se=float(cold[1:].std(ddof=1)) if np.isfinite(cold[1:]).all() else None)
    count = int(joint.sum())
    return dict(beta=grid, repeats=REPEATS, seed=SEED, comparisons=stats,
                joint_unique_rate=count / REPEATS,
                crossing_decision=audit.crossing_decision(stats, REPEATS, count))


def analyze(samples, checks):
    archive = json.loads((ROOT / 'glass.json').read_text(encoding='utf-8'),
                         object_pairs_hook=audit.unique_fields)
    replay = noise.replay(samples['R11'], archive)
    thermal = audit.thermal_passes(checks['R10'])
    independent = {g: archive[g]['crossing_decision'] for g in replay}
    independent['publishable'] = (thermal and checks['R11']['mixing_passed'] and
                                   checks['R11']['hot_limits_passed'] and
                                   all(r['publishable'] for r in replay.values()))
    audit.validate(independent['publishable'] == archive['publishable'], 'R11 decision mismatch')
    eligible = thermal and all(checks[k]['mixing_passed'] and checks[k]['hot_limits_passed']
                               for k in ('R6', 'R10', 'R11'))
    analyses = {}
    for mode, curves in bootstrap(samples).items():
        grids = {g: summarize(curves, i) for g, i in noise.GRIDS.items()}
        passed = all(v['crossing_decision']['publishable'] for v in grids.values())
        analyses[mode] = dict(**grids, publishable=eligible and passed)
    return dict(scope='R15 C07 existing-data diagnostic only. Independent R11 decision stands.',
                primary='mean', sensitivity=['R6', 'R10'], disorders_per_size=640,
                sampling='Random(seed).choices per draw in L6,L8,L10 order, 128 paired then 512 R11. '
                         'Same indices across modes, temperatures, observables and both size pairs. '
                         'Mean averages matched moments before pooling. Each disorder weighs 1/640.',
                cold='beta=1.2, smaller L minus larger L, bootstrap SD (ddof=1) over all draws',
                **checks, thermal_passed=thermal, eligible=eligible, independent_R11=independent,
                analyses=analyses, publishable=analyses['mean']['publishable'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()
    if np is None:
        parser.error('NumPy unavailable')
    try:
        report = analyze(*load())
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, LookupError, TypeError, ArithmeticError, AttributeError,
            AssertionError) as error:
        parser.error(str(error))
    return int(args.strict and not report['publishable'])


if __name__ == '__main__':
    raise SystemExit(main())
