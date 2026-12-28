import argparse
import gzip
import hashlib
import json
import math
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from gibbs_audit import estimate, require
from gibbs_bias_audit import check_step, densities, design, pilots
from gibbs_tempering_audit import unique_fields


def opportunities(n, v):
    # Each ordinary substep preserves the equilibrium measure. Count proposals
    # that can reach the opposite sign even if every such move were accepted.
    excess = 5*n-v
    if excess == 0:
        return 16., 1.
    transfers = 8. if abs(excess) <= 5 else 0.
    if n == 0 or n == 152:
        return transfers, 0.
    distance = abs(math.log(n/(152-n))-math.log(v/(760.-v)))
    return transfers, max(0., (.08-distance)/.16)


def weight(gap, knots):
    x = min(50*abs(gap), 30.)
    i = min(int(x), 29)
    return math.exp(-knots[i] * (i+1-x) - knots[i+1] * (x-i))


def read(job):
    folder, seed, steps, knots, fingerprint = job
    path = folder / f'bias-{seed}.jsonl.gz'
    digest = hashlib.blake2b(digest_size=32)
    normalizer = particle = volume = 0.
    previous = None
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        header = json.loads(next(stream, ''), object_pairs_hook=unique_fields)
        require(header == dict(seed=seed, warmup=32768, steps=steps, bias=knots), path)
        for i in range(steps):
            row = json.loads(next(stream, ''))
            a, b = check_step(row, i, previous, knots)
            previous = row[1]
            digest.update(json.dumps(sorted(previous)).encode())
            w = weight(a-b, knots)
            transfer, resize = opportunities(*previous[0])
            normalizer += w
            particle += w*transfer
            volume += w*resize
        require(not stream.read().strip() and digest.hexdigest() == fingerprint, path)
    return dict(seed=seed, particle=particle/normalizer, volume=volume/normalizer,
                sum_per_sweep=(particle+volume)/normalizer, retention=normalizer/steps)


def probe_direction(row, step, expected):
    i, parent, trial = row
    require(type(i) is int and i == step and parent == expected, step)
    a, b = densities(parent, None, step)
    c, d = densities(trial, parent, step)
    return int(a < b) if (a-b)*(c-d) < 0 else None


def read_probes(job):
    folder, seed, steps, knots, fingerprint = job
    path = folder / f'probe-{seed}.jsonl.gz'
    digest = hashlib.blake2b(digest_size=32)
    counts, weighted, total = [0, 0], [0., 0.], 0.
    previous = None
    with gzip.open(path, 'rt') as stream, gzip.open(folder/f'bias-{seed}.jsonl.gz', 'rt') as source:
        header = dict(seed=seed, warmup=32768, steps=steps, bias=knots)
        require(json.loads(next(source, ''), object_pairs_hook=unique_fields) == header, path)
        require(json.loads(next(stream, ''), object_pairs_hook=unique_fields) == dict(header, probe_stride=8), path)
        for i in range(steps):
            row = json.loads(next(source, ''))
            a, b = check_step(row, i, previous, knots)
            previous = row[1]
            digest.update(json.dumps(sorted(previous)).encode())
            if i % 8:
                continue
            direction = probe_direction(json.loads(next(stream, '')), i, previous)
            w = weight(a-b, knots)
            total += w
            if direction is not None:
                counts[direction] += 1
                weighted[direction] += w
        require(not source.read().strip() and not stream.read().strip() and digest.hexdigest() == fingerprint, path)
    return dict(seed=seed, trials=steps//8, counts=counts, by_direction=[v/total for v in weighted],
                sum_per_sweep=sum(weighted)/total)


def analyze(root, long_run, probe):
    first, steps = design(long_run)
    folder = root/'long' if long_run else root
    report = root/('long.json' if long_run else 'bias.json')
    verified = json.loads(report.read_text(), object_pairs_hook=unique_fields)['runs']
    require([r['seed'] for r in verified] == list(range(first, first+8)), report)
    require(len({r['trajectory'] for r in verified}) == 8, report)
    knots = pilots(root)
    require(knots == json.loads((root/'frozen.json').read_text()), root)
    jobs = [(folder, r['seed'], steps, knots, r['trajectory']) for r in verified]
    require(set(folder.glob('bias-*.jsonl.gz')) == {folder/f'bias-{r[1]}.jsonl.gz' for r in jobs}, folder)
    if probe:
        require(not long_run and set(folder.glob('probe-*.jsonl.gz')) ==
                {folder/f'probe-{r[1]}.jsonl.gz' for r in jobs}, folder)
    with ProcessPoolExecutor(max_workers=8) as pool:
        chains = list(pool.map(read_probes if probe else read, jobs))
    stats = estimate([r['sum_per_sweep'] for r in chains])
    if probe:
        return dict(scope='One ordinary sweep from reweighted short-chain states, N=152 only',
                    chains=chains, mean=stats['mean'], chain_se=stats['se'],
                    trials=sum(c['trials'] for c in chains),
                    counts=list(map(sum, zip(*(c['counts'] for c in chains)))))
    return dict(scope='Estimated expectation of a proposal-count upper bound at equilibrium, N=152 only',
                chains=chains, mean=stats['mean'], chain_se=stats['se'],
                reference_sweeps=8*196608, expected_opportunities=stats['mean']*8*196608)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--long', action='store_true')
    mode.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.root, args.long, args.probe), indent=2, allow_nan=False))
    except (OSError, EOFError, ValueError, TypeError, LookupError, ArithmeticError, zlib.error) as error:
        parser.error(str(error))
