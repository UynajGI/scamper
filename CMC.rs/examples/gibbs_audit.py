import argparse
import cmath
import gzip
import hashlib
import struct
import json
import math
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean, stdev


MIN_LJ_VOLUME = (5. / (1. + 16. * math.ulp(1.)))**3


def require(condition, source):
    if not condition:
        raise ValueError(f"invalid Gibbs trajectory or metadata in {source}")


def spectral_ess(values):
    n = len(values)
    if n < 2 or min(values) == max(values):
        return None
    # Padding avoids wraparound. With a real input, the power spectrum is even,
    # so a second forward transform gives the unnormalized autocovariances.
    size = 1 << (2 * n - 2).bit_length()
    roots = [cmath.rect(1, -math.tau * k / size) for k in range(size // 2)]

    def fft(series):
        if len(series) == 1:
            return series
        even = fft(series[::2])
        odd = fft(series[1::2])
        stride = size // len(series)
        half = len(even)
        for k, value in enumerate(even):
            rotated = odd[k] * roots[k * stride]
            series[k] = value + rotated
            series[half + k] = value - rotated
        return series

    mean = fmean(values)
    centered = [v - mean for v in values] + [0.] * (size - n)
    power = [abs(z)**2 for z in fft(centered)]
    del centered
    cov = fft(power)
    pairs = []
    for lag in range(0, n - 1, 2):
        pair = cov[lag].real + cov[lag + 1].real
        if pair <= 0:
            break
        pairs.append(pair)
    return n / max(1., 2 * math.fsum(pairs) / cov[0].real - 1)


def unique_record(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError('duplicate field in Gibbs trajectory or metadata')
    return row


def read_chain(job, *, strict=False, trials=4):
    path, seed, n, warmup, steps, initial, density, check_ess = job
    require(type(trials) is int and trials in (1, 4), path)
    decoder = json.JSONDecoder(object_pairs_hook=unique_record)
    traces = [[], []] if check_ess else None
    digest = hashlib.blake2b(digest_size=32) if strict else None
    total = 5 * n
    sums = [[0.0, 0.0], [0.0, 0.0]]
    counts = [0, 0]
    tempered = path.name.startswith('pt-')
    old_walker = previous = None
    changes_on_exchange = changes_of_walker = 0
    flips = ties = longest = residence = 0
    last = None
    net_transfers = odd_transfers = volume_moves = 0
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for step in range(steps):
            row = decoder.decode(next(stream, ''))
            if strict:
                require(isinstance(row, dict) and {'step', 'n', 'v', 'rho'} <= row.keys(), path)
            particles, volume, rho = row['n'], row['v'], row['rho']
            require(row['step'] == step and len(particles) == len(volume) == len(rho) == 2, path)
            if strict:
                require(type(row['step']) is int and 'walker' not in row
                        and all(isinstance(v, list) for v in (particles, volume, rho))
                        and all(finite_number(v) for v in volume + rho), path)
            require(sum(particles) == n and abs(sum(volume) - total) <= 1e-9, path)
            for i in range(2):
                require(type(particles[i]) is int and particles[i] >= 0 and volume[i] >= MIN_LJ_VOLUME, path)
                require(abs(particles[i] / volume[i] - rho[i]) <= 1e-14, path)
            if strict:
                log_ratio = math.log(volume[0]) - math.log(volume[1])
                if last is not None:
                    old_n, old_v, old_ratio = last
                    moved = abs(particles[0] - old_n)
                    require(moved <= 16 and abs(log_ratio - old_ratio) <= .08 + 1e-12, (path, step))
                    net_transfers += moved
                    odd_transfers += moved % 2
                    volume_moves += old_v != volume
                last = particles[0], volume, log_ratio
                boxes = sorted(zip(particles, volume, strict=True))
                for count, v in boxes:
                    digest.update(struct.pack('<Qd', count, v))
            walker = row.get('walker')
            if tempered:
                require(type(walker) is int and 0 <= walker < 7, path)
                if old_walker is not None and old_walker != walker:
                    require(step % 2 == 0, path)
                    changes_of_walker += 1
            dense = int(rho[1] > rho[0])
            if rho[1] == rho[0]:
                ties += 1
            else:
                if previous is not None and previous != dense:
                    flips += 1
                    changes_on_exchange += int(walker != old_walker)
                    residence = 0
                previous = dense
                counts[dense] += 1
                residence += 1
                longest = max(longest, residence)
            old_walker = walker
            half = sums[step >= steps // 2]
            half[0] += rho[1 - dense]
            half[1] += rho[dense]
            if traces is not None:
                traces[0].append(rho[1 - dense])
                traces[1].append(rho[dense])
        summary = decoder.decode(next(stream, ''))
        require(not stream.read().strip(), path)
    expected = dict(seed=seed, particles=n, trials=trials, steps=steps, warmup=warmup,
                    initial_dense=initial, initial_density=density)
    if tempered:
        expected.update(temperatures=[0.91, 0.94, 0.97, 1., 1.03, 1.06, 1.10],
                        cold_dense_steps=counts, cold_label_swaps=flips)
        require(ties == 0 and len(summary['exchanges']) == 6, path)
        require(len(summary['round_trips']) == len(summary['walker_label_swaps']) == 7, path)
        for key in ('walker_label_swaps', 'round_trips'):
            require(all(type(x) is int and 0 <= x <= steps + warmup for x in summary[key]), path)
        for attempts, accepted in summary['exchanges']:
            require(attempts == (steps + warmup) // 2 and 0 <= accepted <= attempts, path)
        require(0 <= summary['exchanges'][0][1] - changes_of_walker <= warmup // 2 + 1, path)
        summary.update(label_swaps=flips, on_exchange=changes_on_exchange,
                       walker_changes=changes_of_walker)
    else:
        expected.update(volume=total, temperature=0.91, dense_steps=counts,
                        label_swaps=flips, tied_steps=ties, longest_residence=longest)
    require(expected.items() <= summary.items(), path)
    if strict:
        summary['trajectory'] = digest.digest()
        rates = summary.get('acceptance')
        require(isinstance(rates, list) and len(rates) == 3, path)
        for rate, attempts in zip(rates, (n * steps, 16 * steps, steps), strict=True):
            require(finite_number(rate) and 0 <= rate <= 1, path)
            count = rate * attempts
            require(abs(count - round(count)) <= 4 * math.ulp(count), path)
        # The first measured sweep has no recorded predecessor.
        require(net_transfers <= round(rates[1] * 16 * steps) <= 16 * steps - odd_transfers, path)
        require(volume_moves <= round(rates[2] * steps) <= volume_moves + 1, path)
        require(all(type(summary[k]) is int for k, v in expected.items()
                    if type(v) is int and k != 'volume')
                and all(type(x) is int for x in summary['dense_steps'])
                and finite_number(summary['total_seconds']) and summary['total_seconds'] >= 0
                and all(isinstance(summary[k], list) and len(summary[k]) == 2 for k in ('means', 'ess'))
                and all(finite_number(v) for v in summary['means'])
                and all(v is None or finite_number(v) for v in summary['ess']), path)
    for i in range(2):
        require(abs(sum(h[i] for h in sums) / steps - summary['means'][i]) < 1e-12, path)
    if traces is not None:
        summary['spectral_ess'] = [spectral_ess(trace) for trace in traces]
        for actual, expected_ess in zip(summary['spectral_ess'], summary['ess'], strict=True):
            if actual is None or expected_ess is None:
                require(actual is expected_ess, path)
            else:
                require(math.isclose(actual, expected_ess, rel_tol=1e-9), path)
    summary['halves'] = [[v / (steps // 2) for v in h] for h in sums]
    return summary


def estimate(values):
    avg, se = fmean(values), stdev(values) / math.sqrt(len(values))
    return dict(mean=avg, se=se, z=avg / se if se else None)


def paired(rows, phase):
    def contrast(values):
        a, b, c, d = values
        return dict(pooled=fmean(values), density=(a + b - c - d) / 2,
                    orientation=(a - b + c - d) / 2, interaction=a - b - c + d)

    stats = []
    for start in range(0, len(rows), 4):
        group = rows[start:start + 4]
        result = contrast([s['means'][phase] for s in group])
        early, late = [contrast([s['halves'][i][phase] for s in group]) for i in range(2)]
        result.update(early=early['density'], late=late['density'],
                      late_minus_early=late['density'] - early['density'])
        stats.append(result)
    return {k: estimate([s[k] for s in stats]) for k in stats[0]}


MIN_ESS = 32
ALPHA = 0.05
# Four independent size estimates minus two fitted parameters. For df=2,
# the chi-square upper tail is exactly exp(-chi2 / 2).
CHI2_LIMIT = -2 * math.log(ALPHA)
MAX_SHIFT_SE = 2.0


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def fit(points):
    if (len(points) < 2 or len({n for n, _ in points}) != len(points)
            or any(type(n) is not int or n <= 0 or not finite_number(s['mean'])
                   or not finite_number(s['se']) or s['se'] <= 0 for n, s in points)):
        raise ValueError('fit requires distinct positive sizes, finite means and positive finite SEs')
    weights = [1 / s['se'] ** 2 for _, s in points]
    x = [1 / n for n, _ in points]
    y = [s['mean'] for _, s in points]
    mx, my = fmean(x, weights), fmean(y, weights)
    xx = sum(w * (u - mx) ** 2 for u, w in zip(x, weights))
    slope = sum(w * (u - mx) * (v - my) for u, v, w in zip(x, y, weights)) / xx
    intercept = my - slope * mx
    return dict(intercept=intercept, se=math.sqrt(1 / sum(weights) + mx ** 2 / xx),
                slope=slope, dof=len(x) - 2,
                chi2=sum(w * (v - intercept - slope * u) ** 2 for u, v, w in zip(x, y, weights)))


def size_groups(root, rows):
    groups = {}
    for n, first in [(152, 62000), (280, 62100), (407, 61000)]:
        groups[n] = []
        for seed in range(first, first + 8):
            path = root / 'cmc-1226-r4' / f'lj-{seed}.summary'
            s = json.loads(path.read_text(encoding='utf-8'))
            require(s['particles'] == n and s['temperature'] == 0.91 and s['trials'] == 4
                    and s['warmup'] == 16384 and s['steps'] == 196608 and s['seed'] == seed, path)
            groups[n].append(s)
    groups[637] = rows
    return groups


def measurement_steps(batch, n):
    return 393216 if batch in ('tenth', 'augmented', 'confirm') and n == 637 else 196608


def size_audit(groups, *, batch='size'):
    if set(groups) != {152, 280, 407, 637}:
        raise ValueError('expected four matched sizes')
    reasons, phases, diagnostics = [], [], []
    for n, chains in groups.items():
        expected = 32 if n == 280 and batch == 'augmented' else 8
        require(len(chains) == len({s['seed'] for s in chains}) == expected, n)
        for s in chains:
            require(s['particles'] == n and s['steps'] == measurement_steps(batch, n)
                    and isinstance(s['means'], list) and isinstance(s['ess'], list)
                    and len(s['means']) == len(s['ess']) == 2
                    and all(finite_number(v) for v in s['means'])
                    and 0 <= s['means'][0] <= s['means'][1], s['seed'])
            for i, ess in enumerate(s['ess']):
                require(ess is None or finite_number(ess), s['seed'])
                if ess is None or not MIN_ESS <= ess <= s['steps']:
                    reasons.append(dict(code='ess', phase=i, size=n, seed=s['seed'],
                                        ess=ess, minimum=MIN_ESS, maximum=s['steps']))
    for i in range(2):
        points = [(n, estimate([s['means'][i] for s in chains])) for n, chains in groups.items()]
        full = fit(points)
        omit = {n: fit([p for p in points if p[0] != n]) for n, _ in points}
        phases.append(dict(points=dict(points), fit=full, omit=omit))
        p_value = math.exp(-full['chi2'] / 2)
        if full['chi2'] > CHI2_LIMIT:
            reasons.append(dict(code='chi2', phase=i, chi2=full['chi2'], p_value=p_value,
                                limit=CHI2_LIMIT))
        # Sensitivity relative to the quoted full-fit error, not an independent-sample test.
        shifts = {n: abs(f['intercept'] - full['intercept']) / full['se'] for n, f in omit.items()}
        diagnostics.append(dict(p_value=p_value, omit_shift_se=shifts))
        for n, shift in shifts.items():
            if shift > MAX_SHIFT_SE:
                reasons.append(dict(code='leave_one_out', phase=i, omitted_size=n,
                                    shift_se=shift, limit=MAX_SHIFT_SE))
    return phases, dict(publishable=not reasons, reasons=reasons, diagnostics=diagnostics,
                        ess_threshold=MIN_ESS, alpha=ALPHA, chi2_limit=CHI2_LIMIT,
                        max_shift_se=MAX_SHIFT_SE)


def read_ninth(job):
    return read_chain((*job, True), strict=True)


def ninth_contrasts(chains, phase):
    # Halves share a chain. The two initial orientations use independent seeds.
    early, late = [[s['halves'][h][phase] for s in chains] for h in range(2)]
    starts = [estimate([s['means'][phase] for s in chains if s['initial_dense'] == box])
              for box in range(2)]
    delta = starts[1]['mean'] - starts[0]['mean']
    se = math.hypot(starts[0]['se'], starts[1]['se'])
    return dict(early=estimate(early), late=estimate(late),
                late_minus_early=estimate([b - a for a, b in zip(early, late)]),
                initial_dense=starts,
                initial_1_minus_0=dict(mean=delta, se=se, z=delta / se if se else None))


REPLICATIONS = {'ninth': ('cmc-1226-r9', 910000), 'tenth': ('cmc-1226-r10', 1010000),
                'confirm': ('cmc-1226-r11', 1240000)}


def check_replication(decision, phases, reference, cohort):
    require(len(phases) == len(reference) == 2, 'expected two phases')
    checks = []
    for i, (new, old) in enumerate(zip(phases, reference, strict=True)):
        delta = new['fit']['intercept'] - old['fit']['intercept']
        se = math.hypot(new['fit']['se'], old['fit']['se'])
        require(math.isfinite(delta) and math.isfinite(se) and se > 0, 'invalid fit uncertainty')
        check = dict(phase=i, difference=delta, se=se, z=delta / se, limit=3)
        checks.append(check)
        if abs(delta) > 3 * se:
            decision['reasons'].append(dict(code='replication', reference=cohort, **check))
    decision[f'versus_{cohort}'] = checks
    decision['publishable'] = not decision['reasons']


def jobs(root, batch):
    if batch == 'contrast':
        for seed in range(1021000, 1021024):
            path = root / 'cmc-1226-r10' / 'contrast' / f'lj-{seed}.jsonl.gz'
            yield path, seed, 280, 81920, 196608, seed % 2, 0.625
        return
    if batch in REPLICATIONS:
        folder, first = REPLICATIONS[batch]
        for i in range(32):
            seed = first + i
            n = (637, 407, 280, 152)[i // 8]
            path = root / folder / f'lj-{seed}.jsonl.gz'
            yield path, seed, n, 81920, measurement_steps(batch, n), i % 2, 0.625
        return
    if batch == 'retest':
        yield root / 'cmc-1226-r6' / 'size-retest-64013.jsonl.gz', 64013, 637, 16384, 262144, 1, 0.625
        return
    if batch == 'pt':
        for seed in range(64200, 64208):
            yield root / 'cmc-1226-r6' / f'pt-{seed}.jsonl.gz', seed, 152, 16384, 65536, seed % 2, 0.625
        return
    if batch == 'size':
        for seed in range(64000, 64008):
            yield root / 'cmc-1226-r6' / f'size-{seed}.jsonl.gz', seed, 637, 16384, 196608, seed % 2, 0.625
        return
    starts, folder, prefix, warmup = {
        'baseline': ([63000, 63100], 'cmc-1226-r5', 'lj', 16384),
        'long': ([64100], 'cmc-1226-r6', 'long', 81920),
    }[batch]
    for start in starts:
        for seed in range(start, start + 16):
            for density in (0.625, 0.42):
                for box in (0, 1):
                    path = root / folder / f'{prefix}-{seed}-{density}-{box}.jsonl.gz'
                    yield path, seed, 152, warmup, 131072, box, density


def main():
    parser = argparse.ArgumentParser(
        epilog='Exit 0: passed, 1: rejected (descriptive only), 2: invalid input or arguments.')
    parser.add_argument('batch', choices=['baseline', 'long', 'size', 'pt', 'retest', 'contrast', *REPLICATIONS])
    parser.add_argument('--root', type=Path, default=Path('target'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--check-ess', action='store_true')
    args = parser.parse_args()
    try:
        report = audit(args)
        output = json.dumps(report, allow_nan=False, indent=2)
    except (OSError, EOFError, ValueError, TypeError, LookupError, ArithmeticError,
            zlib.error, AttributeError) as exc:
        print(json.dumps(dict(batch=args.batch, publishable=False,
                              reasons=[dict(code='invalid_input', detail=str(exc) or type(exc).__name__)])))
        return 2
    print(output)
    return int(bool(report['failed']) or not report.get('publishable', True)
               or not report.get('diagnostic_passed', True))


def register_chains(rows, seen):
    for row in rows:
        key = row['trajectory']
        if key in seen:
            raise ValueError(f"duplicate Gibbs trajectory for seeds {seen[key]} and {row['seed']}")
        seen[key] = row['seed']


def contrast_followup(rows, extra):
    previous = [s for s in rows if s['particles'] == 280]
    require(len(previous) == 8 and len(extra) == 24, 'contrast samples')
    reasons, phases = [], []
    for chain in extra:
        for phase, ess in enumerate(chain['ess']):
            if ess is None or not MIN_ESS <= ess <= chain['steps']:
                reasons.append(dict(code='ess', phase=phase, seed=chain['seed'], ess=ess))
    for i in range(2):
        old, new = [ninth_contrasts(group, i) for group in (previous, extra)]
        old['mean'], new['mean'] = [estimate([s['means'][i] for s in group])
                                    for group in (previous, extra)]
        changes = {}
        for key in ('late_minus_early', 'initial_1_minus_0', 'mean'):
            a, b = old[key], new[key]
            if key != 'mean' and abs(b['mean']) > 3 * b['se']:
                reasons.append(dict(code=key, phase=i, **b))
            delta = b['mean'] - a['mean']
            se = math.hypot(a['se'], b['se'])
            changes[key] = dict(difference=delta, se=se, z=delta / se if se else None)
            if abs(delta) > 3 * se:
                reasons.append(dict(code='change_' + key, phase=i, **changes[key]))
        phases.append(dict(previous=old, new=new, changes=changes))
    return dict(chains=len(extra), phases=phases, reasons=reasons, passed=not reasons,
                min_ess=[min(s['ess'][i] or 0 for s in extra) for i in range(2)])


def audit(args):
    seen = {}
    batch = 'tenth' if args.batch == 'contrast' else args.batch
    rows = read_batch(args, batch, seen)
    result = summarize(rows, batch, args.root, args.check_ess)
    if batch not in ('tenth', 'confirm'):
        return result
    references = ('ninth', 'tenth') if batch == 'confirm' else ('ninth',)
    baselines = {name: summarize(read_batch(args, name, seen), name, args.root, True)
                 for name in references}
    for cohort, baseline in baselines.items():
        check_replication(result, result['phases'], baseline['phases'], cohort)
        result[f'{cohort}_reasons'] = baseline['reasons']
    if args.batch == 'contrast':
        extra = read_batch(args, 'contrast', seen)
        followup = contrast_followup(rows, extra)
        augmented = summarize(rows + extra, 'augmented', args.root, True)
        check_replication(augmented, augmented['phases'], baselines['ninth']['phases'], 'ninth')
        result.update(followup=followup, augmented=augmented,
                      diagnostic_passed=followup['passed'] and augmented['publishable'])
    return result


def read_batch(args, batch, seen):
    batch_jobs = list(jobs(args.root, batch))
    strict = batch in REPLICATIONS or batch == 'contrast'
    if strict:
        folder = batch_jobs[0][0].parent
        expected = {job[0] for job in batch_jobs}
        actual = set(folder.glob('lj-*.jsonl.gz'))
        if actual != expected:
            raise ValueError(f'missing={sorted(expected - actual)}, extra={sorted(actual - expected)}')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if strict:
            rows = list(pool.map(read_ninth, batch_jobs))
            register_chains(rows, seen)
        else:
            rows = list(pool.map(read_chain, ((*job, args.check_ess) for job in batch_jobs)))
    return rows


def summarize(rows, batch, root, check_ess):
    for s in rows:
        require(len(s['ess']) == len(s['means']) == 2, s['seed'])
    failed = [(s['seed'], s['initial_density'], s['initial_dense'], s['ess']) for s in rows
              if any(x is None or not math.isfinite(x) or not MIN_ESS <= x <= s['steps'] for x in s['ess'])]
    if batch == 'retest':
        phases = [dict(mean=v, halves=[h[i] for h in rows[0]['halves']])
                  for i, v in enumerate(rows[0]['means'])]
    elif batch == 'pt':
        phases = [estimate([s['means'][i] for s in rows]) for i in range(2)]
    elif batch in REPLICATIONS or batch == 'augmented':
        groups = {}
        for s in rows:
            groups.setdefault(s['particles'], []).append(s)
        phases, decision = size_audit(groups, batch=batch)
        decision.update(size_fit_passed=decision['publishable'], contrast_limit_se=3,
                        scope='density-sorted phases at T*=0.91')
        for i, phase in enumerate(phases):
            phase['contrasts'] = {n: ninth_contrasts(chains, i) for n, chains in groups.items()}
            for n, stats in phase['contrasts'].items():
                for code in ('late_minus_early', 'initial_1_minus_0'):
                    delta = stats[code]
                    if abs(delta['mean']) > decision['contrast_limit_se'] * delta['se']:
                        decision['reasons'].append(dict(code=code, phase=i, size=n, **delta))
        decision['publishable'] = not decision['reasons']
    elif batch == 'size':
        phases, decision = size_audit(size_groups(root, rows))
    else:
        phases = [paired(rows, i) for i in range(2)]
    report = dict(batch=batch, chains=len(rows), seeds=len({s['seed'] for s in rows}),
                  samples=sum(s['steps'] for s in rows), reversals=sum(s['label_swaps'] for s in rows),
                  min_ess=[min(s['ess'][i] or 0 for s in rows) for i in range(2)], failed=failed,
                  elapsed_sum=sum(s['total_seconds'] for s in rows), phases=phases)
    if batch in ('size', 'augmented') or batch in REPLICATIONS:
        report.update(decision)
    if batch == 'pt':
        report.update(on_exchange=sum(s['on_exchange'] for s in rows),
                      walker_changes=sum(s['walker_changes'] for s in rows),
                      walker_flips=sum(sum(s['walker_label_swaps']) for s in rows),
                      min_walker_flips=min(min(s['walker_label_swaps']) for s in rows),
                      min_trips=min(min(s['round_trips']) for s in rows),
                      max_trips=max(max(s['round_trips']) for s in rows),
                      min_acceptance=min(a / n for s in rows for n, a in s['exchanges']),
                      cold_box0=estimate([s['cold_dense_steps'][0] / s['steps'] for s in rows]))
    if batch in REPLICATIONS or check_ess:
        report['spectral_ess'] = [dict(seed=s['seed'], initial_dense=s['initial_dense'],
                                       initial_density=s['initial_density'], ess=s['spectral_ess'])
                                  for s in rows]
    return report


if __name__ == '__main__':
    raise SystemExit(main())
