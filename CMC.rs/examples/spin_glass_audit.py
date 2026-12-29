import argparse
import hashlib
import json
from math import fsum, isclose, isfinite, pi, sin, sqrt
from pathlib import Path
from random import Random
from statistics import fmean, quantiles, stdev


def validate(condition, detail):
    if not condition:
        raise ValueError(detail)


def evaluate(rows, side):
    q2, q4, sk = map(fmean, zip(*rows))
    binder = (3 - q4 / q2**2) / 2 if q2 else None
    x = side**3 * q2 / sk - 1 if sk else -1
    xi = sqrt(x) / (2 * side * sin(pi / side)) if x >= 0 else None
    return binder, xi


def ratios(moments, side):
    values = evaluate(moments, side)
    deletions = [evaluate(moments[:i] + moments[i + 1:], side) for i in range(len(moments))]
    estimates = {}
    for name, value, subs in zip(('binder', 'xi_over_l'), values, zip(*deletions)):
        error = None
        if value is not None and None not in subs:
            center = fmean(subs)
            error = sqrt((len(subs) - 1) / len(subs) * fsum((v - center)**2 for v in subs))
        estimates[name] = dict(mean=value, jackknife_stderr=error)
    return estimates


def compare(left, right):
    if left is None or right is None:
        return left is right
    return isclose(left, right, rel_tol=1e-8, abs_tol=1e-9)


def validate_ladder(ladder, slots, steps, path):
    trips = ladder['round_trips']
    validate(slots >= 2 and len(trips) == slots and len(ladder['exchanges']) == slots - 1, path)
    validate(all(type(t) is int and 0 <= t <= steps // (2 * (slots - 1)) for t in trips), path)
    # Each completed hot-cold-hot trip uses every edge in both directions.
    # An accepted swap transports at most one walker in each direction.
    minimum = sum(trips)
    for i, edge in enumerate(ladder['exchanges']):
        attempts, accepted = edge['attempts'], edge['accepted']
        validate(type(attempts) is int and attempts == (steps + 1 - i % 2) // 2, path)
        validate(type(accepted) is int and minimum <= accepted <= attempts, path)
        expected = accepted / attempts if attempts else None
        validate(expected == edge['acceptance_rate'] and type(edge['acceptance_rate']) is not bool, path)


def unique_fields(items):
    fields = dict(items)
    validate(len(fields) == len(items), 'duplicate JSON field')
    return fields


def read(path):
    with path.open(encoding='utf-8') as stream:
        return parse_rows([json.loads(line, object_pairs_hook=unique_fields) for line in stream], path)


def parse_rows(rows, path):
    samples = [r for r in rows if r['kind'] == 'sample']
    validate(len(samples) >= 2, path)
    side = samples[0]['l']
    validate(type(side) is int and side >= 2, path)
    sites = side**3
    schedule = [item['beta'] for item in samples[0]['temperatures']]
    validate(len(rows) == len(samples) + len(schedule), path)
    fields = ('energy', 'sk_min', 's0', 'overlap_squared', 'overlap_fourth')
    for row in samples:
        validate(all(type(row[k]) is int and row[k] >= 0 for k in
                     ('sites', 'l', 'blocks', 'block_size', 'warmup', 'thermal_seed',
                      'disorder_seed', 'positive_bonds', 'negative_bonds')), path)
        validate(row['sites'] == sites and row['l'] == side and finite(row['j']) and row['j'] == 1
                 and row['positive_bonds'] + row['negative_bonds'] == 3 * sites, path)
        validate(all(finite(s['beta']) for s in row['temperatures']) and
                 [s['beta'] for s in row['temperatures']] == schedule, path)
        sweeps = row['blocks'] * row['block_size']
        for s in row['temperatures']:
            hist = s['overlap_histogram']
            validate(len(hist) == sites + 1 and sum(hist) == sweeps
                     and all(type(n) is int and n >= 0 for n in hist), path)
            validate(all(finite(s[k]['mean']) and finite(s[k]['thermal_stderr'])
                         and s[k]['thermal_stderr'] >= 0 for k in fields), path)
            for power, key in [(2, 'overlap_squared'), (4, 'overlap_fourth')]:
                exact = fsum(n * (2 * i / sites - 1)**power for i, n in enumerate(hist)) / sweeps
                validate(compare(exact, s[key]['mean']), (path, key, s['beta']))
            q2 = s['overlap_squared']
            validate(compare(s['s0']['mean'], sites * q2['mean']), path)
            validate(s['s0']['thermal_stderr'] == sites * q2['thermal_stderr'],
                     (path, 's0', 'thermal_stderr', s['beta']))
            validate(abs(s['energy']['mean']) <= 3 * sites, (path, 'energy', s['beta']))
            # Parseval bound from cubic_ratios: ±k coincide only at L=2.
            modes = 3 if side == 2 else 6
            sk = s['sk_min']['mean']
            validate(sk >= 0 and q2['mean'] + modes * sk / sites <= 1 + 1e-10,
                     (path, 'sk_min', s['beta']))
        validate(len(row['ladders']) == 2, path)
        for ladder in row['ladders']:
            validate_ladder(ladder, len(schedule), sweeps + row['warmup'], path)
    for i, aggregate in enumerate(rows[len(samples):]):
        n = len(samples)
        validate(aggregate['kind'] == 'disorder_average' and finite(aggregate['beta'])
                 and aggregate['beta'] == schedule[i] and type(aggregate['l']) is int
                 and aggregate['l'] == side and type(aggregate['samples']) is int
                 and aggregate['samples'] == n, path)
        slots = [row['temperatures'][i] for row in samples]
        hist = aggregate['overlap_histogram']
        validate(all(type(x) is int for x in hist) and hist ==
                 list(map(sum, zip(*(s['overlap_histogram'] for s in slots)))), (path, i, 'histogram'))
        for key in fields:
            means = [s[key]['mean'] for s in slots]
            thermal = sqrt(fsum(s[key]['thermal_stderr']**2 for s in slots)) / n
            disorder = sqrt(max(0, stdev(means)**2 / n - thermal**2))
            for name, value in [('mean', fmean(means)), ('thermal_stderr', thermal),
                                ('disorder_stderr', disorder)]:
                actual = aggregate[key][name]
                validate(finite(actual) and compare(value, actual), (path, i, key, name))
        for name, estimate in ratios(moment_rows(samples, i), side).items():
            for key, value in estimate.items():
                actual = aggregate[name][key]
                validate((actual is None or finite(actual)) and compare(value, actual),
                         (path, i, name, key, value, actual))
    return samples


def moment_rows(samples, index):
    return [[s['temperatures'][index][key]['mean'] for key in
             ('overlap_squared', 'overlap_fourth', 'sk_min')] for s in samples]


def report(paths):
    samples = [s for path in paths for s in read(path)]
    side = samples[0]['l']
    for key in ('disorder_seed', 'thermal_seed'):
        validate(len({s[key] for s in samples}) == len(samples), f'duplicate {key}')
    for key in ('l', 'warmup', 'blocks', 'block_size', 'j'):
        validate(len({s[key] for s in samples}) == 1, f'inconsistent {key}')
    schedule = [item['beta'] for item in samples[0]['temperatures']]
    validate(all([item['beta'] for item in s['temperatures']] == schedule for s in samples), 'beta mismatch')
    trips = [(s['disorder_seed'], k, i, n) for s in samples for k, a in enumerate(s['ladders'])
             for i, n in enumerate(a['round_trips'])]
    acceptance = min(e['acceptance_rate'] for s in samples for a in s['ladders'] for e in a['exchanges'])
    result = []
    for i, beta in enumerate(schedule):
        moments = moment_rows(samples, i)
        q2, _, sk = zip(*moments)
        result.append(dict(beta=beta, q2=fmean(q2), q2_se=stdev(q2)/sqrt(len(q2)),
                           sk=fmean(sk), sk_se=stdev(sk)/sqrt(len(sk)), **ratios(moments, side)))
    return dict(l=side, samples=len(samples), walkers=len(trips), min_acceptance=acceptance,
                blocks=samples[0]['blocks'], min_trips=min(t[3] for t in trips),
                max_trips=max(t[3] for t in trips), zero_trips=[t[:3] for t in trips if t[3] == 0],
                temperatures=result)


def finite(x):
    return type(x) in (int, float) and isfinite(x)


def crossings(grid, left, right):
    validate(2 <= len(grid) == len(left) == len(right), 'grid mismatch')
    validate(all(map(finite, grid)) and all(a < b for a, b in zip(grid, grid[1:])), 'invalid grid')
    if not all(map(finite, left)) or not all(map(finite, right)):
        return None
    diff = [a - b for a, b in zip(left, right)]
    roots = []
    for i, d in enumerate(diff):
        if d == 0:
            roots.append(grid[i])
        elif i and d * diff[i - 1] < 0:
            roots.append(grid[i - 1] + (grid[i] - grid[i - 1]) * diff[i - 1] / (diff[i - 1] - d))
    return roots


SIZE_PAIRS = ((6, 8), (8, 10))
OBSERVABLES = ('binder', 'xi_over_l')


def crossing_decision(stats, repeats, joint_unique):
    """Screen finite-size beta crossings. Conditional overlap is only a consistency check."""
    required = [f'{a}-{b}/{name}' for a, b in SIZE_PAIRS for name in OBSERVABLES]
    validate(set(stats) == set(required), 'incomplete or unexpected comparisons')
    validate(type(repeats) is int and repeats >= 2, 'invalid repeats')
    minimum = (95 * repeats + 99) // 100
    reasons = []
    ranges = []
    failures = 0
    for key in required:
        row = stats[key]
        counts = [row.get(k) for k in ('none', 'unique', 'multiple', 'invalid')]
        validate(all(type(n) is int and n >= 0 for n in counts) and sum(counts) == repeats, key)
        unique = row['unique']
        failures += repeats - unique
        roots = row.get('roots')
        validate('roots' in row and (roots is None or
                 isinstance(roots, list) and all(map(finite, roots))), key)
        if roots is None or len(roots) != 1:
            reasons.append(f'{key}: point estimate lacks a unique crossing')
        if unique < minimum:
            reasons.append(f'{key}: fewer than 95% valid unique crossings')
        q = row.get('conditional_percentiles')
        if q is None:
            reasons.append(f'{key}: missing conditional percentiles')
            continue
        validate(unique >= 2 and isinstance(q, list) and len(q) == 3 and
                 all(map(finite, q)) and q[0] <= q[1] <= q[2], key)
        ranges.append(q)
        if roots and len(roots) == 1 and not q[0] <= roots[0] <= q[2]:
            reasons.append(f'{key}: point outside conditional percentile range')

    validate(type(joint_unique) is int and max(0, repeats - failures) <= joint_unique <=
             min(row['unique'] for row in stats.values()), 'invalid joint count')
    if joint_unique < minimum:
        reasons.append('fewer than 95% of draws have unique crossings in all comparisons')
    compatible = None
    if len(ranges) == len(required):
        compatible = max(q[0] for q in ranges) <= min(q[2] for q in ranges)
        if not compatible:
            reasons.append('no common overlap across size pairs and observables')
    return dict(scope='finite-size beta crossings only', publishable=not reasons, reasons=reasons,
                minimum_unique=minimum, joint_unique=joint_unique, conditional_overlap=compatible,
                percentiles='2.5, 50, 97.5 conditional on one valid root per comparison; '
                            'not unconditional confidence intervals')


def round_six(root, balanced):
    grid = [i / 10 for i in range(7, 13)]
    return compare_grids(grid, historical_samples(root, grid, balanced), balanced, True)


def historical_rows(root, balanced):
    for side, count, blocks in [(6, 128, 64), (8, 128, 160), (10, 128 if balanced else 64, 256)]:
        first = 130000 + side * 1000
        paths = sorted(root.glob(f'more-{side}-*.jsonl'))
        if side != 6:
            paths.extend(sorted(root.glob(f'extend-{side}-*.jsonl')))
        if balanced and side == 10:
            paths.extend(sorted(root.glob('balance-10-*.jsonl')))
        rows = sorted((s for p in paths for s in read(p)), key=lambda r: r['disorder_seed'])
        validate([r['disorder_seed'] for r in rows] == list(range(first, first + count)), side)
        for r in rows:
            validate(r['l'] == side and r['blocks'] == blocks and r['block_size'] == 512
                     and r['warmup'] == 8192 and r['thermal_seed'] == r['disorder_seed'] + 30000,
                     r['disorder_seed'])
        yield side, rows


def historical_samples(root, grid, balanced):
    samples = {}
    for side, rows in historical_rows(root, balanced):
        samples[side] = []
        for r in rows:
            values = {s['beta']: (s['overlap_squared']['mean'], s['overlap_fourth']['mean'],
                                  s['sk_min']['mean']) for s in r['temperatures']}
            validate(len(values) == len(r['temperatures']) and all(beta in values for beta in grid),
                     'duplicate or missing beta')
            validate(all(finite(x) for row in values.values() for x in row), 'nonfinite moment')
            samples[side].append([values[beta] for beta in grid])

    return samples


def compare_grids(grid, samples, balanced, legacy):
    validate(set(samples) == {6, 8, 10} and all(len(rows) >= 2 for rows in samples.values()), 'sizes')
    if balanced:
        validate(len({len(rows) for rows in samples.values()}) == 1, 'unbalanced samples')

    def compare_sizes(draws):
        curves = {l: list(zip(*(evaluate(column, l) for column in zip(*rows))))
                  for l, rows in draws.items()}
        return {f'{a}-{b}/{name}': crossings(grid, curves[a][i], curves[b][i])
                for a, b in SIZE_PAIRS for i, name in enumerate(OBSERVABLES)}

    seed, repeats = 20261226, 2000
    rng = Random(seed)
    extra = Random(seed + 1)
    original = compare_sizes(samples)
    single = {k: [] for k in original}
    stats = {k: dict(roots=v, none=0, unique=0, multiple=0, invalid=0) for k, v in original.items()}
    joint_unique = 0
    for _ in range(repeats):
        # Each draw retains the temperature correlations of one disorder realization.
        resampled = {l: rng.choices(rows, k=64 if legacy and l == 10 else len(rows))
                     for l, rows in samples.items()}
        if legacy and balanced:
            # Keep the L=6 and 8 resamples identical across the two analyses.
            resampled[10].extend(extra.choices(samples[10], k=64))
        draw = compare_sizes(resampled)
        joint_unique += all(v is not None and len(v) == 1 for v in draw.values())
        for k, roots in draw.items():
            if roots is None:
                stats[k]['invalid'] += 1
            elif len(roots) == 1:
                stats[k]['unique'] += 1
                single[k].append(roots[0])
            else:
                stats[k]['multiple' if roots else 'none'] += 1
    for k, values in single.items():
        if len(values) >= 2:
            q = quantiles(values, n=40, method='inclusive')
            stats[k]['conditional_percentiles'] = [q[0], q[19], q[-1]]
    result = dict(beta=grid, seed=seed, repeats=repeats, comparisons=stats)
    if balanced:
        if legacy:
            result['extra_seed'] = seed + 1
        result['samples'] = {l: len(rows) for l, rows in samples.items()}
        result['crossing_decision'] = crossing_decision(stats, repeats, joint_unique)
    return result


def ratio_differences(side, short, long):
    n = len(short)
    validate(n == len(long) and n >= 3, 'paired disorder count')

    def contrast(a, b):
        x, y = evaluate(a, side), evaluate(b, side)
        return [None if u is None or v is None else u - v for u, v in zip(x, y)]

    differences = contrast(short, long)
    deleted = [contrast(short[:i] + short[i+1:], long[:i] + long[i+1:]) for i in range(n)]
    result = []
    for delta, values in zip(differences, zip(*deleted)):
        if delta is None or None in values:
            result.append(None)
            continue
        se = stdev(values) * (n - 1) / sqrt(n)
        result.append(dict(difference=delta, se=se, consistent=abs(delta) <= 3 * se))
    return result


def paired_difference(side, short, long):
    result = ratio_differences(side, short, long)
    validate(None not in result, 'undefined paired ratio')
    return result


def slot_contrasts(side, current, reference):
    validate(len(current) == len(reference) >= 3, 'paired disorder count')
    differences = {}
    for i, key in enumerate(('overlap_squared', 'overlap_fourth', 'sk_min', 'energy')):
        values = [a[i] - b[i] for a, b in zip(current, reference, strict=True)]
        delta, se = fmean(values), stdev(values) / sqrt(len(values))
        differences[key] = dict(difference=delta, se=se, consistent=abs(delta) <= 3 * se)
    ratios = ratio_differences(side, [x[:3] for x in current], [x[:3] for x in reference])
    differences.update(zip(OBSERVABLES, ratios, strict=True))
    return differences


def beta_zero_check(values, exact):
    mean = fmean(values)
    se = stdev(values) / sqrt(len(values))
    return dict(mean=mean, se=se, exact=exact, z=(mean - exact) / se if se else None,
                consistent=abs(mean - exact) <= 3 * se)


def mixing_passes(summary):
    return summary['zero_trips'] == 0 and summary['min_acceptance'] >= 0.10


def ninth_samples(root, grid, paired):
    samples = {}
    summary = {}
    for side in (6, 8, 10):
        count, tag = (128, 'paired') if paired else (1536, 'ea')
        first = 130000 + 1000 * side if paired else 950000 + 2000 * side
        offset = 90000 if paired else 50000
        paths = [root / f'{tag}-{side}-{i}.jsonl' for i in range(count // 4)]
        validate(set(paths) == set(root.glob(f'{tag}-{side}-*.jsonl')), (tag, side, 'file set'))
        samples[side] = []
        trips = zero = incomplete = 0
        hot_q2, hot_sk = [], []
        minimum = 1.0
        for path in paths:
            batch = read(path)
            validate(len(batch) == 4, path)
            for r in batch:
                seed = first + len(samples[side])
                validate(r['l'] == side and r['disorder_seed'] == seed
                         and r['thermal_seed'] == seed + offset and r['blocks'] == 16
                         and r['block_size'] == 512 and r['warmup'] == 4096, path)
                resolution = {6: 20, 8: 30, 10: 40}[side]
                validate([s['beta'] for s in r['temperatures']] ==
                         [i / resolution for i in range(12 * resolution // 10 + 1)], path)
                rows = [tuple(s[key]['mean'] for key in ('overlap_squared', 'overlap_fourth', 'sk_min'))
                        for s in r['temperatures'] if s['beta'] in grid]
                validate(len(rows) == len(grid) and all(finite(x) for row in rows for x in row), path)
                samples[side].append(rows)
                hot_q2.append(r['temperatures'][0]['overlap_squared']['mean'])
                hot_sk.append(r['temperatures'][0]['sk_min']['mean'])
                for ladder in r['ladders']:
                    rt = ladder['round_trips']
                    validate(all(type(t) is int and t >= 0 for t in rt), path)
                    trips += len(rt)
                    zero += rt.count(0)
                    incomplete += sum(rt) == 0
                    minimum = min(minimum, *(e['acceptance_rate'] for e in ladder['exchanges']))
        summary[side] = dict(walkers=trips, zero_trips=zero, ladders_without_trips=incomplete,
                             min_acceptance=minimum, beta_zero_q2=beta_zero_check(hot_q2, side**-3),
                             beta_zero_sk=beta_zero_check(hot_sk, 1),
                             cold_ratios=ratios([row[-1] for row in samples[side]], side))
    return samples, summary


def ninth(root, reference):
    grid = [i / 10 for i in range(5, 13)]
    old = historical_samples(reference, grid, True)
    paired, control = ninth_samples(root, grid, True)
    checks = {}
    for side, short in paired.items():
        for beta, a, b in zip(grid, zip(*short), zip(*old[side]), strict=True):
            for name, estimate in zip(OBSERVABLES, paired_difference(side, a, b)):
                checks[f'{side}/{beta}/{name}'] = estimate
    samples, mixing = ninth_samples(root, grid, False)
    extended = compare_grids(grid, samples, True, False)
    original = compare_grids(grid[2:], {l: [r[2:] for r in rows] for l, rows in samples.items()},
                             True, False)
    failed = [k for k, v in checks.items() if not v['consistent']]
    ready = all(x['crossing_decision']['publishable'] for x in (original, extended))
    diagnostics = [s for group in (mixing, control) for s in group.values()]
    mixed = all(map(mixing_passes, diagnostics))
    return dict(original=original, extended=extended, paired=checks, failed_pairs=failed,
                mixing=mixing, control_mixing=control, mixing_passed=mixed,
                all_walkers_returned=all(s['zero_trips'] == 0 for s in diagnostics),
                publishable=ready and not failed and mixed)


BUDGETS = {6: (20, 64), 8: (30, 160), 10: (40, 256)}


def validate_pair(side, index, current, reference, cohort):
    validate(cohort in (9, 10), cohort)
    seed = 130000 + 1000 * side + index
    _, blocks = BUDGETS[side]
    for row, offset, warmup, count in [
            (reference, 30000, 8192, blocks),
            (current, 150000, blocks * 256, blocks) if cohort == 10 else (current, 90000, 4096, 16)]:
        validate(row['l'] == side and row['disorder_seed'] == seed
                 and row['thermal_seed'] == seed + offset and row['blocks'] == count
                 and row['block_size'] == 512 and row['warmup'] == warmup
                 and row['positive_bonds'] + row['negative_bonds'] == 3 * side**3
                 and row['positive_bonds'] == reference['positive_bonds'], (side, seed))


def register_history(row, seen):
    digest = hashlib.blake2b(digest_size=32)
    for temperature in row['temperatures']:
        values = [float(temperature[k]['mean']) for k in
                  ('overlap_squared', 'overlap_fourth', 'sk_min', 'energy')]
        digest.update(json.dumps([values, temperature['overlap_histogram']]).encode())
    key = digest.digest()
    if key in seen:
        raise ValueError(f"duplicate thermal histories for seeds {seen[key]} and {row['thermal_seed']}")
    seen[key] = row['thermal_seed']


def mixing_summary(side, trips, minimum, hot, curves):
    return dict(walkers=len(trips), zero_trips=trips.count(0), min_trips=min(trips),
                max_trips=max(trips), min_acceptance=minimum,
                beta_zero_q2=beta_zero_check([x[0] for x in hot], side**-3),
                beta_zero_sk=beta_zero_check([x[2] for x in hot], 1),
                cold_ratios=ratios([row[-1] for row in curves], side))


def mixing_checks(mixing):
    return dict(mixing=mixing, mixing_passed=all(map(mixing_passes, mixing.values())),
                hot_limits_passed=all(m[k]['consistent'] for m in mixing.values()
                                      for k in ('beta_zero_q2', 'beta_zero_sk')))


def thermal_checks(root, reference, cohort, seen):
    grid = [i / 10 for i in range(5, 13)]
    samples, checks, full, mixing = {}, {}, {}, {}
    for side, old in historical_rows(reference, True):
        paths = [root / f'paired-{side}-{k}.jsonl' for k in range(32)]
        validate(set(paths) == set(root.glob(f'paired-{side}-*.jsonl')), (side, 'file set'))
        rows = []
        for path in paths:
            group = read(path)
            validate(len(group) == 4, path)
            rows.extend(group)
        resolution, _ = BUDGETS[side]
        schedule = [i / resolution for i in range(12 * resolution // 10 + 1)]
        for i, (a, b) in enumerate(zip(rows, old, strict=True)):
            validate_pair(side, i, a, b, cohort)
            for row in (a, b):
                register_history(row, seen)
                validate([r['beta'] for r in row['temperatures']] == schedule, (side, i))
        samples[side] = [[] for _ in rows]
        full[side] = []
        for j, beta in enumerate(schedule):
            columns = [[tuple(r['temperatures'][j][k]['mean'] for k in
                              ('overlap_squared', 'overlap_fourth', 'sk_min', 'energy'))
                        for r in group] for group in (rows, old)]
            validate(all(finite(x) for col in columns for row in col for x in row), (side, beta))
            result = slot_contrasts(side, *columns)
            full[side].append(dict(beta=beta, **result))
            if beta == 0:
                hot = columns[0]
            if beta in grid:
                for k, values in enumerate(columns[0]):
                    samples[side][k].append(values[:3])
                for name in OBSERVABLES:
                    checks[f'{side}/{beta}/{name}'] = result[name]
        ladders = [ladder for row in rows for ladder in row['ladders']]
        trips = [n for ladder in ladders for n in ladder['round_trips']]
        minimum = min(e['acceptance_rate'] for ladder in ladders for e in ladder['exchanges'])
        mixing[side] = mixing_summary(side, trips, minimum, hot, samples[side])
    validate(len(checks) == 48, 'incomplete paired grid')
    failed = [k for k, v in checks.items() if v is None or not v['consistent']]
    return samples, dict(cohort=cohort, disorders_per_size=128, paired=checks, failed_pairs=failed,
                         all_slots=full, **mixing_checks(mixing))


def thermal_passes(checks):
    return (checks['cohort'] == 10 and checks['mixing_passed'] and checks['hot_limits_passed']
            and not checks['failed_pairs'])


def both_grids(samples, eligible):
    grid = [i / 10 for i in range(5, 13)]
    extended = compare_grids(grid, samples, True, False)
    original = compare_grids(grid[2:], {l: [r[2:] for r in rows] for l, rows in samples.items()},
                             True, False)
    ready = all(x['crossing_decision']['publishable'] for x in (original, extended))
    return dict(original=original, extended=extended, publishable=eligible and ready)


def all_slots(root, reference, cohort):
    samples, checks = thermal_checks(root, reference, cohort, {})
    return dict(**checks, **both_grids(samples, thermal_passes(checks)))


ELEVEN_DESIGN = (
    'EA independent 512 disorders each L=6,8,10. D=1100000+1000*L+i, i=0..511, T=D+50000. '
    'Use R10 budgets and full grids (warmup=blocks*256, 64/160/256 blocks of 512 sweeps). '
    '4 per ea/ea-L-group.jsonl. Same 2000 whole-curve bootstrap, seed 20261226, 1900 simultaneous '
    'unique, point and compatibility, both grids; all walkers at least one return, min acceptance '
    '.10, beta zero hot checks 3 SE. R10 matched thermal test remains prerequisite and separate. '
    'No pooling.')


def validate_eleven(side, index, row):
    resolution, blocks = BUDGETS[side]
    seed = 1100000 + 1000 * side + index
    expected = dict(l=side, disorder_seed=seed, thermal_seed=seed + 50000, blocks=blocks,
                    block_size=512, warmup=blocks * 256)
    for key, value in expected.items():
        validate(type(row[key]) is int and row[key] == value, (side, index, key))
    validate(row['positive_bonds'] + row['negative_bonds'] == 3 * side**3, (side, index, 'bonds'))
    schedule = [i / resolution for i in range(12 * resolution // 10 + 1)]
    validate([s['beta'] for s in row['temperatures']] == schedule, (side, index, 'beta grid'))


def eleven_samples(root, seen):
    directory = root / 'ea'
    paths = {l: [directory / f'ea-{l}-{i}.jsonl' for i in range(128)] for l in BUDGETS}
    expected = {p for group in paths.values() for p in group}
    actual = set(directory.glob('ea-*.jsonl'))
    validate(actual == expected, ('R11 file set', sorted(expected - actual)[:1], sorted(actual - expected)[:1]))
    design = (root / 'design.txt').read_text(encoding='utf-8').splitlines()
    validate([s.strip() for s in design if s.strip().startswith('EA ')] == [ELEVEN_DESIGN],
             'unexpected R11 EA design')
    samples, mixing = {}, {}
    for side, files in paths.items():
        curves, trips, hot = [], [], []
        minimum = 1.0
        stride = BUDGETS[side][0] // 10
        for path in files:
            batch = read(path)
            validate(len(batch) == 4, path)
            for row in batch:
                validate_eleven(side, len(curves), row)
                register_history(row, seen)
                slots = row['temperatures']
                keys = ('overlap_squared', 'overlap_fourth', 'sk_min')
                hot.append(tuple(slots[0][k]['mean'] for k in keys))
                curves.append([tuple(s[k]['mean'] for k in keys) for s in slots[5 * stride::stride]])
                for ladder in row['ladders']:
                    trips.extend(ladder['round_trips'])
                    minimum = min(minimum, *(e['acceptance_rate'] for e in ladder['exchanges']))
        validate(len(curves) == 512, side)
        samples[side] = curves
        mixing[side] = mixing_summary(side, trips, minimum, hot, curves)
    return samples, mixing_checks(mixing)


def round_eleven(root, reference, matched):
    seen = {}
    samples, checks = eleven_samples(root, seen)
    _, thermal = thermal_checks(matched, reference, 10, seen)
    passed = thermal_passes(thermal)
    eligible = passed and checks['mixing_passed'] and checks['hot_limits_passed']
    return dict(cohort=11, disorders_per_size=512, thermal_reference=thermal, thermal_passed=passed,
                **checks, **both_grids(samples, eligible))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--strict', action='store_true',
                        help='exit 1 if balanced finite-size crossings fail the publication checks')
    parser.add_argument('--round-six', type=Path)
    parser.add_argument('--round-eleven', type=Path,
                        help='independent long chains, default references in sibling cmc-1226-r6 and cmc-1226-r10')
    replication = parser.add_mutually_exclusive_group()
    replication.add_argument('--round-nine', type=Path)
    replication.add_argument('--round-ten', type=Path)
    replication.add_argument('--paired-nine', type=Path)
    parser.add_argument('--balanced', action='store_true')
    parser.add_argument('paths', nargs='*', type=Path)
    args = parser.parse_args()
    if args.round_eleven:
        if args.paths or args.round_nine or args.paired_nine or not args.balanced:
            parser.error('--round-eleven requires --balanced and separate R6/R10 references')
        args.round_six = args.round_six or args.round_eleven.parent / 'cmc-1226-r6'
        args.round_ten = args.round_ten or args.round_eleven.parent / 'cmc-1226-r10'
    elif bool(args.round_six) == bool(args.paths) or (args.balanced and not args.round_six):
        parser.error('supply trajectory files, --round-six DIRECTORY or --round-eleven DIRECTORY --balanced')
    if args.strict and not args.balanced:
        parser.error('--strict requires --balanced')
    replicated = args.round_eleven or args.round_nine or args.round_ten or args.paired_nine
    if replicated and not args.balanced:
        parser.error('replication requires --round-six DIRECTORY --balanced')
    try:
        if args.round_eleven:
            result = round_eleven(args.round_eleven, args.round_six, args.round_ten)
        elif args.round_ten or args.paired_nine:
            result = all_slots(replicated, args.round_six, 10 if args.round_ten else 9)
        elif args.round_nine:
            result = ninth(args.round_nine, args.round_six)
        else:
            result = round_six(args.round_six, args.balanced) if args.round_six else report(args.paths)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, LookupError, TypeError, ArithmeticError, AttributeError,
            RecursionError) as error:
        parser.error(str(error))
    if args.strict and not (result if replicated else result['crossing_decision'])['publishable']:
        raise SystemExit(1)
