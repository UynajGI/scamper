"""Audit cold-slot Gibbs tempering measurements. Exit 0 pass, 1 failed gates, 2 invalid input."""
import argparse
import gzip
import hashlib
import json
import math
import struct
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from gibbs_audit import (MIN_LJ_VOLUME, estimate, finite_number, ninth_contrasts, register_chains,
                         require, spectral_ess)


@dataclass
class Job:
    path: Path
    seed: int
    warmup: int
    steps: int
    temperatures: list


def jobs(root, legacy):
    if legacy:
        for seed in range(64200, 64208):
            yield Job(root / 'cmc-1226-r6' / f'pt-{seed}.jsonl.gz', seed, 16384, 65536,
                      [.91, .94, .97, 1., 1.03, 1.06, 1.10])
        return
    for j, cold in enumerate((85, 91, 97)):
        ladder = [t / 100 for t in range(cold, 107, 3)] + [1.10, 1.15, 1.21, 1.30]
        for seed in range(1200000 + 100*j, 1200008 + 100*j):
            yield Job(root / 'cmc-1226-r11/pt' / f'pt-{seed}.jsonl.gz', seed, 32768, 131072, ladder)


class ColdEvents:
    def __init__(self, size):
        self.last = [None] * size
        self.previous = None
        self.counts = [0, 0]
        self.changes = self.swaps = self.consecutive = 0
        self.returns = [[0, 0] for _ in range(size)]
        self.flips = [0] * size

    def observe(self, step, walker, gap):
        require(type(walker) is int and 0 <= walker < len(self.last) and gap != 0, step)
        self.counts[int(gap < 0)] += 1
        if self.previous is not None:
            changed = (self.last[self.previous] < 0) != (gap < 0)
            self.swaps += changed
            if self.previous == walker:
                self.consecutive += changed
                self.flips[walker] += changed
            else:
                # Even warmup, edge 0 attempted on even sweeps, recorded after exchange.
                require(step % 2 == 0, step)
                self.changes += 1
                old = self.last[walker]
                if old is not None and (old < 0) != (gap < 0):
                    self.flips[walker] += 1
                    if min(abs(old), abs(gap)) >= .30:
                        self.returns[walker][int(old < 0)] += 1
        # Last sample before departure and first on arrival, including weak samples.
        self.last[walker] = gap
        self.previous = walker


def unique_fields(pairs):
    record = dict(pairs)
    require(len(record) == len(pairs), 'duplicate JSON field')
    return record


def vector(data, length, predicate):
    return isinstance(data, list) and len(data) == length and all(map(predicate, data))


def count(x):
    return type(x) is int and x >= 0


def validate_summary(job, s, events, means, ess):
    path = job.path
    size = len(job.temperatures)
    total = job.warmup + job.steps
    expected = dict(seed=job.seed, particles=152, trials=4, steps=job.steps, warmup=job.warmup,
                    initial_dense=job.seed % 2, cold_label_swaps=events.swaps)
    require(isinstance(s, dict) and all(count(s[k]) and s[k] == v for k, v in expected.items()), path)
    require(s['initial_density'] == .625 and s['temperatures'] == job.temperatures
            and vector(s['temperatures'], size, finite_number)
            and finite_number(s['total_seconds']) and s['total_seconds'] >= 0
            and vector(s['cold_dense_steps'], 2, count) and s['cold_dense_steps'] == events.counts, path)
    require(vector(s['means'], 2, finite_number) and vector(s['ess'], 2, lambda x: x is None or finite_number(x)), path)
    for i, value in enumerate(ess):
        require(abs(means[i] - s['means'][i]) < 1e-12, path)
        reported = s['ess'][i]
        require(value is reported if None in (value, reported) else
                math.isclose(value, reported, rel_tol=1e-9), path)
    require(vector(s['walker_label_swaps'], size, count) and vector(s['round_trips'], size, count), path)
    for observed, reported in zip(events.flips, s['walker_label_swaps']):
        require(observed <= reported < job.steps, path)
    trips = s['round_trips']
    require(max(trips) * 2 * (size - 1) <= total, path)
    require(vector(s['exchanges'], size - 1, lambda pair: vector(pair, 2, count)), path)
    for attempts, accepted in s['exchanges']:
        require(attempts == total // 2 and sum(trips) <= accepted <= attempts, path)
    # The first measurement has no visible predecessor.
    require(0 <= s['exchanges'][0][1] - events.changes <= job.warmup // 2 + 1, path)


def read_ladder(job):
    try:
        return replay(job)
    except (OSError, EOFError, ValueError, TypeError, LookupError, ArithmeticError,
            zlib.error, RecursionError) as exc:
        raise ValueError(f'{job.path}: {exc or type(exc).__name__}') from exc


def replay(job):
    path = job.path
    events = ColdEvents(len(job.temperatures))
    traces = [[], []]
    digest = hashlib.blake2b(digest_size=32)
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for step in range(job.steps):
            row = json.loads(next(stream, ''), object_pairs_hook=unique_fields)
            require(isinstance(row, dict) and count(row['step']) and row['step'] == step, path)
            n, v, rho = row['n'], row['v'], row['rho']
            require(vector(n, 2, count) and sum(n) == 152 and vector(v, 2, finite_number)
                    and min(v) >= MIN_LJ_VOLUME and abs(sum(v) - 760) <= 1e-9
                    and vector(rho, 2, finite_number) and min(rho) >= 0, path)
            for i in range(2):
                require(abs(n[i] / v[i] - rho[i]) <= 1e-14, path)
            for particles, volume in sorted(zip(n, v)):
                digest.update(struct.pack('<Qd', particles, volume))
            events.observe(step, row['walker'], rho[0] - rho[1])
            traces[0].append(min(rho))
            traces[1].append(max(rho))
        s = json.loads(next(stream, ''), object_pairs_hook=unique_fields)
        require(not stream.read().strip(), path)
    means = list(map(fmean, traces))
    ess = list(map(spectral_ess, traces))
    validate_summary(job, s, events, means, ess)
    half = job.steps // 2
    halves = [[fmean(t[start:start+half]) for t in traces] for start in (0, half)]
    return dict(seed=job.seed, initial_dense=s['initial_dense'], temperatures=job.temperatures,
                trajectory=digest.hexdigest(), means=means, halves=halves, ess=ess,
                cold_box0=events.counts[0] / job.steps, walker_changes=events.changes,
                cold_label_swaps=events.swaps, on_exchange=events.swaps - events.consecutive,
                consecutive=events.consecutive, returns=events.returns,
                directions=list(map(sum, zip(*events.returns))), round_trips=s['round_trips'],
                exchanges=s['exchanges'], min_acceptance=min(a/n for n, a in s['exchanges']))


def summarize(rows):
    reasons = []
    for row in rows:
        for code, passed in [('both_directions', all(row['directions'])),
                             ('round_trips', all(row['round_trips'])),
                             ('exchange', row['min_acceptance'] >= .1)]:
            if not passed:
                reasons.append(dict(code=code, seed=row['seed']))
        for phase, ess in enumerate(row['ess']):
            if ess is None or ess < 32:
                reasons.append(dict(code='ess', seed=row['seed'], phase=phase))
    phases = []
    for i in range(2):
        contrasts = ninth_contrasts(rows, i)
        for code in ('initial_1_minus_0', 'late_minus_early'):
            delta = contrasts[code]
            if abs(delta['mean']) > 3 * delta['se']:
                reasons.append(dict(code=code, phase=i))
        phases.append(dict(**estimate([r['means'][i] for r in rows]), contrasts=contrasts))
    occupation = estimate([r['cold_box0'] - .5 for r in rows])
    if abs(occupation['mean']) > 3 * occupation['se']:
        reasons.append(dict(code='occupation_minus_half'))
    totals = {k: sum(r[k] for r in rows) for k in ('cold_label_swaps', 'consecutive', 'on_exchange', 'walker_changes')}
    return dict(cold=rows[0]['temperatures'][0], ladders=rows, phases=phases,
                occupation_minus_half=occupation, directions=list(map(sum, zip(*(r['directions'] for r in rows)))),
                reasons=reasons, passed=not reasons, **totals)


def compare(root, group):
    path = root / 'cmc-1226-r10/gibbs.json'
    data = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique_fields)
    require(data['batch'] == 'tenth' and vector(data['phases'], 2, lambda p: isinstance(p, dict)), path)
    comparisons = []
    for phase, prior in zip(group['phases'], data['phases']):
        point = prior['points']['152']
        require(finite_number(point['mean']) and finite_number(point['se']) and point['se'] >= 0, path)
        delta = phase['mean'] - point['mean']
        se = math.hypot(phase['se'], point['se'])
        comparisons.append(dict(reference=point['mean'], reference_se=point['se'], difference=delta,
                                se=se, z=delta/se if se else None, within_3se=abs(delta) <= 3*se))
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--root', type=Path, default=Path('target'))
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--legacy', action='store_true', help='post hoc replay of eight R6 ladders')
    args = parser.parse_args()
    try:
        require(args.workers > 0, 'workers')
        batch = list(jobs(args.root, args.legacy))
        with ProcessPoolExecutor(max_workers=min(args.workers, len(batch))) as pool:
            rows = list(pool.map(read_ladder, batch))
        register_chains(rows, {})
        groups = [summarize(rows[i:i+8]) for i in range(0, len(rows), 8)]
        if not args.legacy:
            groups[1]['descriptive_vs_r10_n152'] = compare(args.root, groups[1])
        passed = all(g['passed'] for g in groups)
        report = dict(batch='r6_post_hoc' if args.legacy else 'r11', passed=passed,
                      scope='tempered cold endpoints only', constant_temperature_evidence=False,
                      direction_order=['0_to_1', '1_to_0'], phase_order=['low', 'high'], groups=groups)
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(not passed)
    except (OSError, EOFError, ValueError, TypeError, LookupError, ArithmeticError,
            zlib.error, RuntimeError) as exc:
        print(json.dumps(dict(passed=False, code='invalid_input', detail=str(exc) or type(exc).__name__)))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
