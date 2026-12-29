import argparse
import gzip
import hashlib
import json
import math
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean, median

from cmc_release import read
from gibbs_audit import (MIN_LJ_VOLUME, estimate, finite_number, ninth_contrasts,
                         require, spectral_ess, unique_record)


K = 31


def design(long_run):
    return (1320000, 2097152) if long_run else (1310000, 131072)


def freeze(biases):
    require(len(biases) == 16 and all(len(b) == K and all(map(finite_number, b))
                                      for b in biases), 'pilot biases')
    knots = list(map(median, zip(*biases, strict=True)))
    low = min(knots)
    knots = [x - low for x in knots]
    offset = math.log(K / sum(math.exp(-x) for x in knots))
    values = [math.log1p(math.exp(x - offset)) for x in knots]
    return [round(x - min(values), 8) for x in values]


def pilots(root):
    values = []
    sources = [root / f'pilot-{seed}.jsonl' for seed in range(1300000, 1300016)]
    require(set(sources) == set(root.glob('pilot-*.jsonl')), root)
    for seed, source in enumerate(sources, 1300000):
        rows = [json.loads(line, object_pairs_hook=unique_record) for line in source.read_text().splitlines()]
        require(len(rows) == 8, source)
        for i, row in enumerate(rows):
            hist = row['hist']
            require(row['seed'] == seed and row['rate'] == 2**(-1-i) and len(hist) == K
                    and all(type(n) is int and n >= 0 for n in hist) and sum(hist) == 8192, source)
        values.append(rows[-1]['bias'])
    require(len(set(map(tuple, values))) == 16, 'duplicate pilot')
    return freeze(values)


def passages(gaps):
    last = None
    result = [0, 0]
    for gap in gaps:
        if abs(gap) < .30:
            continue
        label = int(gap < 0)
        if last is not None and last != label:
            result[last] += 1
        last = label
    return result


def densities(boxes, prev, step):
    (n, v), (m, w) = boxes
    require(type(n) is type(m) is int and n + m == 152 and min(n, m) >= 0
            and finite_number(v) and finite_number(w) and min(v, w) >= MIN_LJ_VOLUME
            and abs(v + w - 760) <= 1e-9, step)
    if prev is not None:
        require(abs(n - prev[0][0]) <= 16 and
                abs(math.log(v/w) - math.log(prev[0][1]/prev[1][1])) <= .08 + 1e-12, step)
    return n/v, m/w


def check_step(row, step, prev, bias):
    index, boxes, u, keep = row
    require(type(index) is int and index == step and finite_number(u) and 0 <= u < 1, step)
    a, b = densities(boxes, prev, step)
    x = min(abs(a-b)*50, K-1)
    i = min(int(x), K-2)
    t = x-i
    require(keep is (u < math.exp(-(bias[i]*(1-t) + bias[i+1]*t))), step)
    return a, b


def check_header(raw, seed, bias, steps, source):
    meta = json.loads(raw, object_pairs_hook=unique_record)
    require(meta == dict(seed=seed, bias=bias, warmup=32768, steps=steps) and
            all(type(meta[key]) is int for key in ('steps', 'warmup', 'seed')) and
            all(map(finite_number, meta['bias'])), source)


def read_extension(pair):
    job, old = pair
    path, seed, bias, steps = job
    with gzip.open(old, 'rb') as history, gzip.open(path, 'rb') as current:
        check_header(history.readline(), seed, bias, steps//2, old)
        check_header(current.readline(), seed, bias, steps, path)
        for i in range(steps//2):
            line = history.readline()
            require(line and line == current.readline(), (path, 'prefix', i))
        require(not history.read(1), old)
    return read_run(job)


def reference(root):
    return read(root, 'cmc-1226-r11/confirm.json')


def extended(root):
    original = root/'cmc-1226-r12'
    first, previous = design(True)
    bias = pilots(original)
    table = (original/'frozen.json').read_bytes()
    require(hashlib.sha256(table).hexdigest() ==
            '71afa65ed5c7428b5d8627e92c8139135e63b11c2ee615511e93dbb274ad4342'
            and json.loads(table) == bias, 'frozen bias')
    folder = root/'cmc-1226-r20/long'
    pairs = []
    for seed in range(first, first+8):
        name = f'bias-{seed}.jsonl.gz'
        pairs.append(((folder/name, seed, bias, 2*previous), original/'long'/name))
    require(set(folder.glob('*.jsonl.gz')) == {job[0] for job, _ in pairs}, 'inventory')
    original_reference = reference(root)
    with ProcessPoolExecutor(max_workers=8) as pool:
        runs = list(pool.map(read_extension, pairs))
    result = assess(runs, original_reference, 'extended fixed bias N=152')
    result.update(prefix_per_chain=previous, steps=2*previous, independent_chains=len(runs))
    return result


def read_run(job):
    source, seed, bias, steps = job
    previous = None
    gaps, selected, measurements = [], [], []
    digest = hashlib.blake2b(digest_size=32)
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        check_header(next(stream, ''), seed, bias, steps, source)
        for step in range(steps):
            row = json.loads(next(stream, ''))
            a, b = check_step(row, step, previous, bias)
            previous = row[1]
            digest.update(json.dumps(sorted(previous)).encode())
            gaps.append(a-b)
            if row[-1]:
                selected.append(a-b)
                measurements.append((min(a, b), max(a, b), float(a > b)))
        require(not stream.read().strip(), source)
    require(len(selected) >= 2, source)
    half = len(selected)//2
    return dict(seed=seed, initial_dense=seed % 2, retained=len(selected),
                raw_passages=passages(gaps), retained_passages=passages(selected),
                means=list(map(fmean, zip(*measurements))),
                halves=[list(map(fmean, zip(*part))) for part in
                        (measurements[:half], measurements[half:])],
                ess=[spectral_ess(list(v)) for v in zip(*measurements)],
                trajectory=digest.hexdigest())


def audit(root, long_run):
    bias = pilots(root)
    require(bias == json.loads((root/'frozen.json').read_text()), 'frozen bias')
    first, steps = design(long_run)
    folder = root/'long' if long_run else root
    jobs = [(folder/f'bias-{s}.jsonl.gz', s, bias, steps) for s in range(first, first+8)]
    require(set(folder.glob('bias-*.jsonl.gz')) == {j[0] for j in jobs}, 'inventory')
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(read_run, jobs))
    return assess(runs, reference(root.parent), 'fixed temperature with auxiliary bias, N=152')


def assess(runs, reference, scope):
    require(len(runs) == len({r['trajectory'] for r in runs}) == 8, 'duplicate trajectory')
    require(reference['batch'] == 'confirm' and reference['seeds'] == 32, 'reference')
    reasons, checks = [], []
    for run in runs:
        if min(run['retained_passages']) == 0:
            reasons.append(['directions', run['seed']])
        for i, ess in enumerate(run['ess']):
            if ess is None or not 32 <= ess <= run['retained']:
                reasons.append(['ess', run['seed'], i])
    for i in range(3):
        value = estimate([r['means'][i] for r in runs])
        stats = ninth_contrasts(runs, i)
        ref = reference['phases'][i]['points']['152'] if i < 2 else dict(mean=.5, se=0.)
        stats['reference'] = dict(mean=value['mean']-ref['mean'], se=math.hypot(value['se'], ref['se']))
        for key in ('initial_1_minus_0', 'late_minus_early', 'reference'):
            if abs(stats[key]['mean']) > 3*stats[key]['se']:
                reasons.append([key, i])
        checks.append(dict(estimate=value, contrasts=stats))
    return dict(scope=scope, passed=not reasons,
                reasons=reasons, checks=checks, runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--freeze', action='store_true')
    mode.add_argument('--long', action='store_true')
    mode.add_argument('--extended', action='store_true', help='R20 exact-prefix comparison, root is target')
    args = parser.parse_args()
    try:
        if args.extended:
            result = extended(args.root)
        else:
            result = pilots(args.root) if args.freeze else audit(args.root, args.long)
        print(json.dumps(result, allow_nan=False, indent=None if args.freeze else 2))
    except (OSError, ValueError, LookupError, EOFError, TypeError, ArithmeticError, zlib.error, RecursionError) as error:
        parser.error(str(error))
    if not args.freeze and not result['passed']:
        raise SystemExit(1)
