"""C07 R20 independent diagnostic. Use --strict to exit 1 on failed gates, 2 on bad input."""
import argparse
import hashlib
import json
from pathlib import Path

import spin_glass_audit as audit
from cmc_release import read
from spin_glass_quotient import original_decision


def previous(root):
    return original_decision(read(root, 'cmc-1226-r11/glass.json'))


ROOT = Path(__file__).resolve().parents[2] / 'target' / 'cmc-1226-r20'
DESIGN = '3137a48c693701d07d50576a278021f2532ef8014077fdeea3656d676961cac2'
OFFSETS = (50000, 200000)
FIELDS = ('overlap_squared', 'overlap_fourth', 'sk_min', 'energy')


def inventory(root):
    directory = root / 'ea'
    paths = {(side, offset): [directory / f'ea-{side}-{offset}-{g}.jsonl' for g in range(8)]
             for side in audit.BUDGETS for offset in OFFSETS}
    expected = {p for group in paths.values() for p in group}
    actual = set(directory.glob('*.jsonl'))
    audit.validate(actual == expected, ('file set', sorted(expected - actual)[:1],
                                       sorted(actual - expected)[:1]))
    design = (root / 'independent-design.txt').read_bytes()
    audit.validate(hashlib.sha256(design).hexdigest() == DESIGN, 'unexpected R20 design')
    return paths


def read_group(path, side, offset, group, seen):
    rows = audit.read(path)
    audit.validate(len(rows) == 4, path)
    resolution, blocks = audit.BUDGETS[side]
    schedule = [i / resolution for i in range(12 * resolution // 10 + 1)]
    for i, row in enumerate(rows, start=4 * group):
        seed = 2600000 + 1000 * side + i
        expected = dict(l=side, disorder_seed=seed, thermal_seed=seed + offset,
                        warmup=blocks * 256, blocks=blocks, block_size=512)
        for key, value in expected.items():
            audit.validate(row[key] == value, (path, i, key))
        slots = row['temperatures']
        audit.validate([s['beta'] for s in slots] == schedule, (path, i, 'schedule'))
        for s in slots:
            n = side**3
            audit.validate(0 <= s['sk_min']['mean'] <= n and abs(s['energy']['mean']) <= 3 * n
                           and audit.compare(s['s0']['thermal_stderr'],
                                             n * s['overlap_squared']['thermal_stderr']),
                           (path, i, s['beta'], 'measurements'))
        audit.register_history(row, seen)
    return rows


def summarize_history(side, rows):
    trips, minimum, ladders = [], 1.0, []
    for row in rows:
        for index, ladder in enumerate(row['ladders']):
            counts = ladder['round_trips']
            rate = min(e['acceptance_rate'] for e in ladder['exchanges'])
            trips.extend(counts)
            minimum = min(minimum, rate)
            ladders.append(dict(disorder_seed=row['disorder_seed'], thermal_seed=row['thermal_seed'],
                                ladder=index, min_trips=min(counts), zero_trips=counts.count(0),
                                min_acceptance=rate))
    cold = [[x] for x in audit.moment_rows(rows, -1)]
    return dict(ladders=ladders, **audit.mixing_summary(side, trips, minimum,
                                                       audit.moment_rows(rows, 0), cold))


def paired_curves(side, first, second):
    for a, b in zip(first, second, strict=True):
        audit.validate(a['positive_bonds'] == b['positive_bonds'], (a['disorder_seed'], 'bonds'))
    curves = [[] for _ in first]
    full, paired = [], {}
    stride = audit.BUDGETS[side][0] // 10
    for j, slot in enumerate(first[0]['temperatures']):
        beta = slot['beta']
        columns = [[tuple(row['temperatures'][j][k]['mean'] for k in FIELDS) for row in rows]
                   for rows in (second, first)]
        result = audit.slot_contrasts(side, *columns)
        full.append(dict(beta=beta, **result))
        if j >= 5 * stride and j % stride == 0:
            for curve, a, b in zip(curves, *columns, strict=True):
                curve.append(tuple((x + y) / 2 for x, y in zip(a[:3], b[:3], strict=True)))
            for name in audit.OBSERVABLES:
                paired[f'{side}/{beta}/{name}'] = result[name]
    return curves, full, paired


def analyze(root):
    paths = inventory(root)
    seen, samples, full, paired, histories = {}, {}, {}, {}, {}
    reasons = []
    for side in audit.BUDGETS:
        groups = []
        for offset in OFFSETS:
            rows = [row for g, path in enumerate(paths[side, offset])
                    for row in read_group(path, side, offset, g, seen)]
            groups.append(rows)
            key = f'{side}/{offset}'
            summary = histories[key] = summarize_history(side, rows)
            if summary['zero_trips']:
                reasons.append(f'{key}: {summary["zero_trips"]} walkers without a round trip')
            if summary['min_acceptance'] < 0.10:
                reasons.append(f'{key}: acceptance below 0.10')
            for name in ('beta_zero_q2', 'beta_zero_sk'):
                if not summary[name]['consistent']:
                    reasons.append(f'{key}/{name}: outside 3 SE')
        samples[side], full[side], checks = paired_curves(side, *groups)
        paired.update(checks)
    audit.validate(len(seen) == 192 and len(paired) == 48, 'incomplete histories')
    failed = [k for k, v in paired.items() if v is None or not v['consistent']]
    reasons.extend(f'{k}: undefined or outside 3 paired SE' for k in failed)
    mixing = audit.mixing_checks(histories)
    eligible = mixing['mixing_passed'] and mixing['hot_limits_passed'] and not failed
    grids = audit.both_grids(samples, eligible)
    passed = grids.pop('publishable')
    for window, grid in grids.items():
        reasons.extend(f'{window}: {r}' for r in grid['crossing_decision']['reasons'])
    earlier = previous(root.parent)
    return dict(scope='R20 independent diagnostic with frozen R11 checks.',
                independent_R11=earlier, publishable=passed and earlier['publishable'],
                diagnostic_passed=passed, reasons=reasons,
                disorders_per_size=32, distinct_histories=len(seen), offsets=OFFSETS,
                contrast='D+200000 minus D+50000', all_slots=full, paired=paired,
                failed_pairs=failed, thermal_passed=eligible, **mixing, **grids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()
    try:
        report = analyze(args.root)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, LookupError, TypeError, ArithmeticError, AttributeError,
            RecursionError) as error:
        parser.error(str(error))
    return int(args.strict and not report['diagnostic_passed'])


if __name__ == '__main__':
    raise SystemExit(main())
