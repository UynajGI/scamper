import argparse
import gzip
import hashlib
import json
import math
import struct
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from gibbs_audit import (MIN_ESS, MIN_LJ_VOLUME, check_replication, estimate, finite_number,
                         measurement_steps, ninth_contrasts, require, size_audit, spectral_ess)
from gibbs_bias_audit import assess, check_step, densities, passages, pilots, reference
from gibbs_tempering_audit import unique_fields

STEPS = 262144
FIRST = (1500000, 1510000)


def value(boxes, bias):
    (n, v), (m, w) = boxes
    t = min(abs(n/v-m/w)*50, 30)
    i = min(int(t), 29)
    return bias[i]*(1-(t-i)) + bias[i+1]*(t-i)


def physical_densities(boxes, previous, step, particles):
    (n, v), (m, w) = boxes
    require(type(n) is type(m) is int and n+m == particles and min(n, m) >= 0
            and finite_number(v) and finite_number(w) and min(v, w) >= MIN_LJ_VOLUME
            and abs(v+w-5*particles) <= 1e-9, step)
    if previous is not None:
        require(abs(n-previous[0][0]) <= 16 and
                abs(math.log(v/w)-math.log(previous[0][1]/previous[1][1])) <= .08+1e-12, step)
    return n/v, m/w


def check(row, step, previous, bias, anchored=False, particles=None):
    index, before, counts, trial, after, u, keep = row
    if particles is None:
        x, y = densities(before, previous, step)
        a, b = check_step((index, after, u, keep), step, None, bias)
    else:
        require(type(index) is int and index == step and finite_number(u) and 0 <= u < 1
                and keep is True and anchored, step)
        x, y = physical_densities(before, previous, step, particles)
        a, b = physical_densities(after, None, step, particles)
    (n, v), (m, w) = before
    c, d = counts
    require(type(c) is type(d) is int and 0 <= c <= n and 0 <= d <= m, step)
    if anchored and n and m:
        require(c > 0 and d > 0, step)
    eligible = 0 < c < n and 0 < d < m and c != d and n-c != m-d
    require(eligible == (trial is not None), step)
    result = before
    if eligible:
        proposed = [[m-d+c, w], [n-c+d, v]]
        de, log_ratio, draw, accept = trial
        require(all(map(finite_number, (de, log_ratio, draw))) and 0 <= draw < 1, step)
        expected = -(1/.91)*de + value(proposed, bias) - value(before, bias)
        if anchored:
            expected += math.log((n*m)/((m-d+c)*(n-c+d)))
        require(math.isclose(log_ratio, expected, abs_tol=1e-11, rel_tol=1e-13), step)
        require(accept is (draw == 0 or math.log(draw) < log_ratio), step)
        if accept:
            result = proposed
    require(after == result, step)
    strong = (x-y >= .30 and b-a >= .30) or (y-x >= .30 and a-b >= .30)
    return (a, b), x-y, int(x < y) if strong else None


def read(job):
    path, seed, bias, anchored, *sizes = job
    particles = sizes[0] if sizes else None
    steps = measurement_steps('confirm', particles) if sizes else STEPS
    with gzip.open(path, 'rb') as src:
        header = json.loads(next(src, b''), object_pairs_hook=unique_fields)
        expected = dict(seed=seed, bias=bias, warmup=32768, steps=STEPS, radius=.9)
        if sizes:
            expected.update(particles=particles, initial_dense=seed%2, initial_density=.625,
                            warmup=81920, steps=steps)
        if anchored:
            expected['anchored'] = True
        require(header == expected and all(type(header[k]) is type(v) for k, v in expected.items())
                and all(map(finite_number, header['bias'])), path)
        return read_rows(src, seed, bias, anchored, particles, steps)


def read_rows(src, seed, bias, anchored, particles, steps):
    digest = hashlib.blake2b(digest_size=32)
    direct, local = [0, 0], [0, 0]
    previous = last = None
    data, gaps, selected = [], [], []
    attempts = accepted = 0
    for step in range(steps):
        try:
            row = json.loads(next(src, b''))
            (a, b), gap, direction = check(row, step, previous, bias, anchored, particles)
        except (TypeError, ValueError, LookupError, ArithmeticError) as error:
            raise ValueError(f'seed {seed}, step {step}: {error}') from error
        # Only the interval from the previous output to 'before' is local.
        if last is not None and gap*last < 0:
            local[int(last < 0)] += 1
        if direction is not None:
            direct[direction] += 1
        if row[3] is not None:
            attempts += 1
            accepted += row[3][-1]
        previous = row[4]
        # Preserve R14's last nonzero sign across ties only in legacy mode.
        last = a-b if particles is not None else (a-b) or gap or last
        for n, v in sorted(previous):
            digest.update(struct.pack('<Qd', n, v))
        gaps.append(a-b)
        if row[-1]:
            selected.append(a-b)
            data.append((min(a,b), max(a,b), float(a>b)))
    metadata = {}
    if particles is not None:
        require(not src.read(1) and len(data) == steps, seed)
        metadata.update(particles=particles, steps=steps, warmup=81920)
    else:
        require(not src.read().strip() and len(data) >= 2, seed)
    half = len(data)//2
    return dict(**metadata, seed=seed, initial_dense=seed%2, trajectory=digest.hexdigest(),
                eligible=attempts, accepted=accepted, direct=direct, local_flips=local,
                retained=len(data), raw_passages=passages(gaps), retained_passages=passages(selected),
                means=list(map(fmean, zip(*data))), ess=[spectral_ess(list(v)) for v in zip(*data)],
                halves=[list(map(fmean, zip(*part))) for part in (data[:half], data[half:])])


def audit(target, workers, anchored):
    source = target/'cmc-1226-r12'
    frozen = pilots(source)
    require(frozen == json.loads((source/'frozen.json').read_text()), source)
    method = 'anchored' if anchored else 'collective'
    folder = target/'cmc-1226-r14'/method
    seeds = (1520000, 1530000) if anchored else FIRST
    work = [(folder/f'g-{s}.jsonl.gz', s, bias, anchored) for f, bias in zip(seeds, ([0.]*31, frozen))
            for s in range(f, f+8)]
    require(set(folder.glob('*.jsonl.gz')) == {job[0] for job in work}, 'inventory')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(read, work))
    require(len({r['trajectory'] for r in runs}) == 16, 'duplicate trajectory')
    report = {}
    for label, group in [('physical', runs[:8]), ('auxiliary', runs[8:])]:
        result = assess(group, reference(target), f'{method} {label} N=152')
        for r in group:
            if not min(r['direct']):
                result['reasons'].append(['collective_directions', r['seed']])
        result['passed'] = not result['reasons']
        result['min_ess'] = [min(r['ess'][i] or 0 for r in group) for i in range(3)]
        for key in ('direct', 'local_flips', 'retained_passages'):
            result[key] = list(map(sum, zip(*(r[key] for r in group))))
        report[label] = result
    return report


SIZES = (637, 407, 280, 152)


def four_jobs(target):
    folder = target/'cmc-1226-r20/collective'
    for i, n in enumerate(SIZES):
        for seed in range(2500000+8*i, 2500008+8*i):
            yield folder/f'g-{seed}.jsonl.gz', seed, [0.]*31, True, n


def references(target):
    result = {}
    for batch, name, digest in (
            ('tenth', 'cmc-1226-r10/gibbs.json',
             '9fa907780609a838595fb3d7ab071610c298f6a079292a84b799cb038bcaa8d7'),
            ('confirm', 'cmc-1226-r11/confirm.json',
             '9290d7fcaf418b843b792f658fc324a44abdc9dbc0c5fb1c32f6d4f1d5c6e991')):
        raw = (target/name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, name)
        result[batch] = json.loads(raw)
    return result


def four_decision(runs, refs):
    groups = {n: [r for r in runs if r['particles'] == n] for n in SIZES}
    # The historical fit checks both density ESS values and all size deletions.
    density = {n: [dict(r, means=r['means'][:2], ess=r['ess'][:2]) for r in group]
               for n, group in groups.items()}
    phases, decision = size_audit(density, batch='confirm')
    reasons = decision['reasons']
    summaries = {}
    for n, group in groups.items():
        for r in group:
            for key, code in [('direct', 'collective_directions'),
                              ('retained_passages', 'directions')]:
                if not min(r[key]):
                    reasons.append(dict(code=code, size=n, seed=r['seed'], counts=r[key]))
            ess = r['ess'][2]
            if ess is None or not MIN_ESS <= ess <= r['steps']:
                reasons.append(dict(code='ess', phase=2, size=n, seed=r['seed'],
                                    ess=ess, minimum=MIN_ESS, maximum=r['steps']))
        checks = []
        for i in range(3):
            point = estimate([r['means'][i] for r in group])
            stats = ninth_contrasts(group, i)
            ref = refs['confirm']['phases'][i]['points'][str(n)] if i < 2 else dict(mean=.5, se=0.)
            stats['reference'] = dict(mean=point['mean']-ref['mean'],
                                      se=math.hypot(point['se'], ref['se']))
            for key in ('late_minus_early', 'initial_1_minus_0', 'reference'):
                delta = stats[key]
                if abs(delta['mean']) > 3*delta['se']:
                    reasons.append(dict(code=key, phase=i, size=n, limit=3, **delta))
            checks.append(dict(estimate=point, contrasts=stats))
        summary = dict(checks=checks, min_ess=[min(r['ess'][i] or 0 for r in group)
                                             for i in range(3)])
        for key in ('direct', 'local_flips', 'retained_passages'):
            summary[key] = list(map(sum, zip(*(r[key] for r in group))))
        summaries[n] = summary
    for batch in ('tenth', 'confirm'):
        check_replication(decision, phases, refs[batch]['phases'], batch)
        decision[f'{batch}_reasons'] = refs[batch]['reasons']
    decision['publishable'] = not reasons and all(
        ref['publishable'] and ref['reversals'] > 0 for ref in refs.values())
    return dict(batch='four-size', passed=not reasons, contrast_limit_se=3,
                sizes=summaries, phases=phases, runs=runs, **decision)


def four_audit(target, workers):
    work = list(four_jobs(target))
    folder = work[0][0].parent
    require(set(folder.iterdir()) == {job[0] for job in work}, 'four-size inventory')
    refs = references(target)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(read, work))
    require(len({r['trajectory'] for r in runs}) == 32, 'duplicate trajectory')
    return four_decision(runs, refs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('target', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--anchored', action='store_true')
    mode.add_argument('--four-size', action='store_true')
    args = parser.parse_args()
    try:
        if args.four_size:
            result = four_audit(args.target, args.workers)
            passed = result['passed']
        else:
            result = audit(args.target, args.workers, args.anchored)
            passed = all(v['passed'] for v in result.values())
        print(json.dumps(result, allow_nan=False, indent=2))
    except (OSError, EOFError, ValueError, TypeError, LookupError, ArithmeticError, zlib.error, RecursionError) as error:
        parser.error(str(error))
    raise SystemExit(int(not passed))
