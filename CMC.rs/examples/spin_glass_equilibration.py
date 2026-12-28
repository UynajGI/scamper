"""R18 C07 production doubling audit. See target/cmc-1226-r18/ea-design.txt."""

import argparse
import hashlib
import json
from itertools import combinations
from math import hypot, sqrt
from pathlib import Path
import sys

from spin_glass_audit import read, unique_fields, validate
from spin_glass_quotient import original_decision


TARGET = Path(__file__).resolve().parents[2] / 'target'
R11 = TARGET / 'cmc-1226-r11'
R18 = TARGET / 'cmc-1226-r18'
DISORDERS = range(1110424, 1110428)
OFFSETS = (50000, 200000, 300000, 400000)
LENGTHS = (128, 256, 512)
FIELDS = ('energy', 'overlap_squared', 'overlap_fourth', 'sk_min')


def sources():
    yield R11 / 'ea/ea-10-106.jsonl', 50000, 256, DISORDERS
    for offset in OFFSETS:
        for d in DISORDERS[::2]:
            pair = range(d, d + 2)
            yield R11 / f'extended-{offset}-{d}.jsonl', offset, 640, pair
            if offset in OFFSETS[:2]:
                for n in LENGTHS:
                    if (offset, n) != (50000, 256):
                        yield R18 / f'ea-{offset}-{n}-{d}.jsonl', offset, n, pair


def check_prefix(a, b):
    """Necessary cumulative conditions. Aggregates cannot prove path identity."""
    key = (a['disorder_seed'], a['thermal_seed'], a['blocks'], b['blocks'])
    validate(a['blocks'] < b['blocks'] and all(a[k] == b[k] for k in (
        'l', 'warmup', 'block_size', 'disorder_seed', 'thermal_seed', 'positive_bonds')), key)
    for left, right in zip(a['ladders'], b['ladders']):
        validate(all(x <= y for x, y in zip(left['round_trips'], right['round_trips'])), key)
        for x, y in zip(left['exchanges'], right['exchanges']):
            validate(0 <= y['accepted'] - x['accepted'] <= y['attempts'] - x['attempts'], key)
    for x, y in zip(a['temperatures'], b['temperatures']):
        validate(x['beta'] == y['beta'] and all(i <= j for i, j in zip(
            x['overlap_histogram'], y['overlap_histogram'])), (key, x['beta']))


def drift(m, n, a, b):
    # For exchangeable blocks Cov(mean_m, mean_n) = Var(mean_n).
    # Use the n-block sample variance for both terms of the contrast.
    delta = b['mean'] - a['mean']
    factor = n / (n - m)
    se = b['thermal_stderr'] * sqrt((n - m) / m)
    bound = a['thermal_stderr'] + b['thermal_stderr']
    # Subtract the prefix and between-group sums of squares to recover
    # the added blocks' own marginal SE, without assuming equal variance.
    added = n - m
    total = n * (n - 1) * b['thermal_stderr'] ** 2
    within = total - m * (m - 1) * a['thermal_stderr'] ** 2 - m * factor * delta ** 2
    validate(within >= -1e-9 * total, ('inconsistent block sums of squares', m, n, a, b))
    added_se = sqrt(max(0, within) / (added * (added - 1)))
    return dict(delta=delta, nested_se=se, se_bound=bound, disjoint=abs(delta) > bound,
                added_block_se=added_se,
                nominal_gt2=abs(delta) > 2 * se, z=delta / se if se else None,
                segment_mean=a['mean'] + factor * delta, segment_drift=factor * delta,
                segment_se=factor * se, segment_se_bound=factor * bound)


def load():
    data, bonds, hashes, skipped = {}, {}, {}, []
    for path, offset, n, seeds in sources():
        name = str(path.relative_to(TARGET))
        if offset in OFFSETS[2:] and not path.exists():
            skipped.append(name)
            continue
        rows = read(path)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        validate(sorted(r['disorder_seed'] for r in rows) == list(seeds), name)
        for r in rows:
            d = r['disorder_seed']
            validate((r['thermal_seed'], r['l'], r['warmup'], r['blocks'], r['block_size'])
                     == (d + offset, 10, 65536, n, 512), name)
            validate(bonds.setdefault(d, r['positive_bonds']) == r['positive_bonds'], name)
            validate([s['beta'] for s in r['temperatures']] == [i / 40 for i in range(49)], name)
            data[d, offset, n] = r
    return data, hashes, skipped


def release(archive, selected_zeros):
    validate(archive['cohort'] == 11 and selected_zeros <= archive['mixing']['10']['zero_trips'],
             'R11 sample inconsistent with global trip count')
    decision = original_decision(archive)
    windows = [decision[name] for name in ('original', 'extended')]
    required = windows[0]['minimum_unique']
    validate(required == windows[1]['minimum_unique'], 'different R11 thresholds')
    return decision['publishable'], [w['joint_unique'] for w in windows], required


def audit():
    data, hashes, skipped = load()
    checkpoints, comparisons, independent = [], [], []
    zeros, original = [], []
    for (d, offset, n), r in sorted(data.items()):
        trips = [a['round_trips'] for a in r['ladders']]
        acceptance = min(e['acceptance_rate'] for a in r['ladders'] for e in a['exchanges'])
        checkpoints.append(dict(d=d, thermal=d + offset, blocks=n, trips=trips,
                                min_acceptance=acceptance,
                                estimates=[{k: s[k] for k in ('beta', *FIELDS)}
                                           for s in r['temperatures']]))
        for ladder, counts in enumerate(trips):
            for walker, count in enumerate(counts):
                if count == 0 and n in LENGTHS:
                    zeros.append([d, d + offset, n, ladder, walker])
                    if (offset, n) == (50000, 256):
                        original.append([d, ladder, walker])

    for d in DISORDERS:
        for offset in OFFSETS[:2]:
            for m, n in [*combinations(LENGTHS, 2), (512, 640)]:
                a, b = data[d, offset, m], data[d, offset, n]
                check_prefix(a, b)
                for x, y in zip(a['temperatures'], b['temperatures']):
                    for k in FIELDS:
                        comparisons.append(dict(d=d, thermal=d + offset, beta=x['beta'], field=k,
                                                m=m, n=n, **drift(m, n, x[k], y[k])))
        available = [o for o in OFFSETS if (d, o, 640) in data]
        for p, q in combinations(available, 2):
            for x, y in zip(data[d, p, 640]['temperatures'], data[d, q, 640]['temperatures']):
                for k in FIELDS:
                    delta = y[k]['mean'] - x[k]['mean']
                    se = hypot(x[k]['thermal_stderr'], y[k]['thermal_stderr'])
                    independent.append(dict(d=d, thermal=[d+p, d+q], beta=x['beta'], field=k,
                                            delta=delta, se=se, z=delta / se if se else None))

    strict = [c for c in comparisons if c['n'] in LENGTHS]
    disjoint = sum(c['disjoint'] for c in strict)
    raw = (R11 / 'glass.json').read_bytes()
    validate(hashlib.sha256(raw).hexdigest() ==
             'ccd66a702f540324fd882d45d6032544aae2e81af6e580641e83e2ea9502af9c', 'changed R11 report')
    passed, unique, required = release(json.loads(raw, object_pairs_hook=unique_fields), len(original))
    return dict(release_pass=passed, r11_joint_unique=unique, r11_required=required,
                strict_pass=not (zeros or disjoint), original_zero=original, strict_zero=zeros,
                strict_pairs=len(strict), disjoint=disjoint,
                nominal_gt2=sum(c['nominal_gt2'] for c in strict),
                limitations='No ordered blocks. Serial dependence may inflate marginal SEs. '
                            'Bound conditional on marginal SEs. Correlated unadjusted screens. '
                            'Four selected disorders only. No equilibrium or crossing inference.',
                sha256=hashes, skipped=skipped, checkpoints=checkpoints,
                comparisons=comparisons, independent_640=independent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true', help='exit 1 on disjoint intervals or zero trips')
    args = parser.parse_args()
    try:
        result = audit()
        print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, KeyError, IndexError, TypeError, ArithmeticError,
            RecursionError) as error:
        parser.error(str(error))
    return int(args.strict and not result['strict_pass'])


if __name__ == '__main__':
    sys.exit(main())
