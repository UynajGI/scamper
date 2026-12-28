"""Verify spin_glass_3d --trace JSONL. All indices start at zero.

Round rows follow swaps, including warmup. Production correlations use FFT
and the initial positive sequence of adjacent lag pairs, tau = 1/2 + sum rho.
Walker time is in sweeps, observable time in original production blocks.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from spin_glass_audit import read, unique_fields, validate
from spin_glass_equilibration import FIELDS, R11, R18


def replay(path):
    n = path.shape[1]
    ids = np.arange(n)
    validate(np.all(np.sort(path, axis=1) == ids), 'invalid permutation')
    previous = np.vstack((ids, path[:-1]))
    delta = path - previous
    parity = np.arange(len(path))[:, None] % 2 if n > 2 else 0
    validate(np.all((delta == 0) | (delta == 1 - 2 * ((previous + parity) % 2))),
             'illegal exchange')
    counts = np.bincount(previous[delta == 1], minlength=n - 1)
    trips = []
    for i, walker in enumerate(path.T):
        endpoints = walker[(walker == 0) | (walker == n - 1)]
        if i == 0:
            endpoints = np.r_[0, endpoints]
        # Ignore an initial cold visit before the first hot visit.
        hot = np.flatnonzero(endpoints == 0)
        trips.append(int(np.count_nonzero(np.diff(hot) > 1)))
    return trips, counts.tolist()


def verify_blocks(values, summary):
    mean = root = 0.
    for k, value in enumerate(values, 1):
        delta = float(value) - mean
        mean += delta / k
        root = math.hypot(root, delta * math.sqrt((k - 1) / k))
    stderr = root / math.sqrt(k * (k - 1))
    validate(mean == summary['mean'] and math.isclose(
        stderr, summary['thermal_stderr'], rel_tol=2e-14, abs_tol=0.),
        ('block mismatch', mean, stderr, summary))
    return mean, stderr


def correlation(x):
    if x.min() == x.max():
        return dict(tau_int=None, lag1=None, window=0, effective=None)
    n = len(x)
    size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(x - x.mean(), size)
    rho = np.fft.irfft(abs(spectrum)**2, size)[:n]
    rho /= rho[0]
    pairs = rho[:n // 2 * 2].reshape(-1, 2).sum(axis=1)
    stop = np.flatnonzero(pairs <= 0)
    count = int(stop[0]) if len(stop) else len(pairs)
    tau = max(0.5, float(pairs[:count].sum()) - 0.5)
    return dict(tau_int=tau, lag1=float(rho[1]), window=max(0, 2 * count - 1),
                effective=n / (2 * tau))


def observable(values, summary, size):
    mean, stderr = verify_blocks(values, summary)
    errors = []
    width = 1
    while len(values) // width >= 2:
        count = len(values) // width
        groups = values[:count * width].reshape(count, width).mean(axis=1)
        errors.append(dict(sweeps=width * size, groups=count,
                           stderr=float(groups.std(ddof=1) / math.sqrt(count))))
        width *= 2
    return dict(mean=mean, thermal_stderr=stderr, blocking=errors, **correlation(values))


def load_trace(stream, sample):
    warm, size, blocks = (sample[k] for k in ('warmup', 'block_size', 'blocks'))
    betas = [t['beta'] for t in sample['temperatures']]
    n = len(betas)
    expected = {k: sample[k] for k in ('l', 'disorder_seed', 'thermal_seed',
                                       'warmup', 'block_size', 'blocks')}
    expected.update(betas=betas, production_start=warm)
    header = json.loads(stream.readline(), object_pairs_hook=unique_fields)
    validate(header == expected and blocks >= 2 and size > 0, 'trace header')
    steps = warm + size * blocks
    paths = np.empty((steps, 2, n), dtype=np.int16)
    values = np.empty((blocks, n, 4))
    for step in range(steps):
        tag, index, ladders = json.loads(stream.readline())
        validate(tag == 'round' and type(index) is int and index == step and
                 isinstance(ladders, list) and len(ladders) == 2 and all(
                     isinstance(row, list) and len(row) == n and
                     all(type(v) is int and 0 <= v < n for v in row) for row in ladders),
                 ('round', step))
        paths[step] = ladders
        if step < warm or (step + 1 - warm) % size:
            continue
        block = (step - warm) // size
        for slot in range(n):
            tag, b, i, row = json.loads(stream.readline())
            validate((tag, b, i) == ('block', block, slot) and type(b) is type(i) is int
                     and isinstance(row, list) and len(row) == 4 and all(
                         type(x) in (float, int) and math.isfinite(x) for x in row),
                     ('block', block, slot))
            values[b, i] = row
    validate(not stream.readline(), 'trailing trace data')
    return expected, paths, values


def analyze(sample, directory):
    path = directory / f"{sample['disorder_seed']}-{sample['thermal_seed']}.jsonl"
    with path.open() as stream:
        result, paths, values = load_trace(stream, sample)
    result['ladders'] = []
    for i, ladder in enumerate(sample['ladders']):
        trips, accepted = replay(paths[:, i])
        validate(trips == ladder['round_trips'] and accepted == [
            e['accepted'] for e in ladder['exchanges']], (path, i, 'ladder mismatch'))
        walkers = [correlation(x) for x in paths[sample['warmup']:, i].T]
        slowest = max((j for j, w in enumerate(walkers) if w['tau_int'] is not None),
                      key=lambda j: walkers[j]['tau_int'], default=None)
        result['ladders'].append(dict(round_trips=trips, accepted=accepted,
                                      walkers=walkers, slowest_walker=slowest))
    result['temperatures'] = [dict(beta=t['beta'], **{
        field: observable(values[:, i, j], t[field], sample['block_size'])
        for j, field in enumerate(FIELDS)}) for i, t in enumerate(sample['temperatures'])]
    return result


def audit(summary, directory, historical=False):
    samples = read(summary)
    for key in ('disorder_seed', 'thermal_seed'):
        validate(len({s[key] for s in samples}) == len(samples), key)
    for key in ('warmup', 'blocks', 'block_size'):
        validate(all(s[key] == samples[0][key] for s in samples), key)
    if historical:
        originals = []
        for path, seed in [(R11 / 'ea/ea-10-106.jsonl', 1110424),
                           (R18 / 'ea-200000-256-1110426.jsonl', 1110426)]:
            originals.extend(s for s in read(path) if s['disorder_seed'] == seed)
        validate(len(originals) == 2 and sorted(samples, key=lambda s: s['disorder_seed'])
                 == originals, 'historical sample mismatch')
    return dict(historical_checked=historical, walker_unit='sweeps', observable_unit='blocks',
                samples=[analyze(s, directory) for s in samples])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--historical', action='store_true')
    args = parser.parse_args()
    try:
        print(json.dumps(audit(**vars(args)), allow_nan=False))
    except (OSError, ValueError, KeyError, IndexError, TypeError, ArithmeticError,
            RecursionError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
