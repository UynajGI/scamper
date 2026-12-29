import argparse
import gzip
import json
import math
from array import array
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from gibbs_audit import MIN_LJ_VOLUME, REPLICATIONS, estimate, finite_number, fit, jobs, require
from gibbs_relax_audit import SEEDS, STARTS, STEPS, WARMUP
from gibbs_size_diagnostic import FILES, PHASES, SIZES, unique_keys


def components(samples, n):
    phases = [(array('d'), array('d'), array('d')) for _ in PHASES]
    for (a, v), (b, w) in samples:
        require(type(a) is type(b) is int and a+b == n and min(a, b) >= 0
                and finite_number(v) and finite_number(w) and min(v, w) >= MIN_LJ_VOLUME
                and abs(v+w-5*n) <= 1e-9, 'box constraints')
        pair = [(a/v, v, a), (b/w, w, b)]
        if pair[0][0] > pair[1][0]:
            pair.reverse()
        for (rho, vol, count), (r, u, m) in zip(phases, pair, strict=True):
            rho.append(r)
            vol.append(u)
            count.append(m)
    result = []
    for rho, vol, count in phases:
        mean, volume = fmean(rho), fmean(vol)
        ratio = fmean(count)/volume
        cov = fmean((r-mean)*(v-volume) for r, v in zip(rho, vol, strict=True))
        correction = -cov/volume
        require(abs(mean-ratio-correction) < 1e-13, 'density identity')
        result.append(dict(mean=mean, ratio=ratio, correction=correction))
    return result


def chain(job):
    batch, path, seed, n, steps = job
    with gzip.open(path, 'rb') as stream:
        if batch in STARTS:
            header = json.loads(next(stream))
            require((header['seed'], header['start'], header['steps'], header['warmup'])
                    == (seed, batch, steps, WARMUP), path)
            for i in range(WARMUP):
                require(json.loads(next(stream))[0] == i, path)

        def samples():
            for i in range(steps):
                row = json.loads(next(stream))
                if batch in STARTS:
                    index, pair = row
                    require(index == i+WARMUP, path)
                    yield pair
                else:
                    require(row['step'] == i and 'walker' not in row, path)
                    yield zip(row['n'], row['v'], strict=True)

        phases = components(samples(), n)
        if batch in REPLICATIONS:
            meta = json.loads(next(stream))
            require((meta['seed'], meta['particles'], meta['temperature'], meta['warmup'], meta['steps'])
                    == (seed, n, .91, WARMUP, steps), path)
        require(not stream.read().strip(), path)
    return batch, n, phases


def summarize(rows, reference):
    result = {key: estimate([r[key] for r in rows]) for key in ('mean', 'ratio', 'correction')}
    for key in ('mean', 'se'):
        require(abs(result['mean'][key]-reference[key]) < 1e-12, 'archived density')
    return result


def extrapolate(points, key):
    training = []
    for n in SIZES[1:]:
        values = [p[n] for p in points.values()]
        weights = [p['mean']['se']**-2 for p in values]
        pooled = fmean([p[key]['mean'] for p in values], weights)
        training.append((n, dict(mean=pooled, se=1/math.sqrt(sum(weights)))))
    model = fit(training)
    return model['intercept'] + model['slope']/152


def report(target, workers):
    root = target/'cmc-1226-r13'
    ordinary = json.loads((root/'ordinary.json').read_text(), object_pairs_hook=unique_keys)
    forecast = json.loads((root/'ordinary-predictions.json').read_text(), object_pairs_hook=unique_keys)
    work, archive = [], {}
    for batch in REPLICATIONS:
        folder, _ = REPLICATIONS[batch]
        filename = next(f for f, name in FILES.values() if name == batch)
        raw = json.loads((target/folder/filename).read_text(), object_pairs_hook=unique_keys)
        require(raw['batch'] == batch, batch)
        archive[batch] = raw['phases']
        work.extend((batch, path, seed, n, steps) for path, seed, n, _, steps, *_ in jobs(target, batch))
    work.extend((s, root/'ordinary'/f'{s}-{seed}.jsonl.gz', seed, 152, STEPS)
                for s in STARTS for seed in SEEDS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = list(pool.map(chain, work))
    phases = {}
    for i, name in enumerate(PHASES):
        def group(label, size, ref):
            values = [p[i] for b, n, p in data if (b, n) == (label, size)]
            require(len(values) == (32 if label in STARTS else 8), label)
            return summarize(values, ref)

        points = {b: {n: group(b, n, ref[i]['points'][str(n)]) for n in SIZES}
                  for b, ref in archive.items()}
        held = {s: group(s, 152, ordinary['starts'][s]['phases'][i]['estimate']) for s in STARTS}
        pred = {k: extrapolate(points, k) for k in ('mean', 'ratio', 'correction')}
        require(abs(pred['mean']-forecast['phases'][name]['prediction']) < 1e-12, name)
        residuals = {}
        for s, obs in held.items():
            delta = {k: obs[k]['mean']-pred[k] for k in pred}
            require(abs(delta['mean']-delta['ratio']-delta['correction']) < 1e-12, name)
            residuals[s] = delta
        phases[name] = dict(archive=points, held=held, prediction=pred, residuals=residuals)
    return dict(scope='Post hoc decomposition using the original density weights. Components are correlated.',
                chains=len(data), observations=sum(j[-1] for j in work), phases=phases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('target', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(report(args.target, args.workers), indent=2, allow_nan=False))
