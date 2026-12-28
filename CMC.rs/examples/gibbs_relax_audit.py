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

import gibbs_size_diagnostic as size
from gibbs_audit import MIN_ESS, estimate, finite_number, fit, ninth_contrasts, require, spectral_ess
from gibbs_bias_audit import densities
from gibbs_tempering_audit import unique_fields


STARTS = ('equal', 'separated')
SEEDS = range(1400000, 1400032)
WARMUP = 81920
STEPS = 196608


def events(gaps):
    flips = ties = run = after = 0
    previous = basin = first = commitment = initial = None
    passages = [0, 0]
    for step, gap in enumerate(gaps, 1):
        if gap == 0:
            ties += 1
            run = 0
            continue
        side = int(gap < 0)
        if previous is not None and previous != side:
            flips += 1
            after += commitment is not None
            run = 0
        previous = side
        if abs(gap) < .30:
            run = 0
            continue
        if first is None:
            first = step
        run += 1
        if run != 32:
            continue
        if commitment is None:
            commitment, initial = step, side
        elif basin != side:
            passages[basin] += 1
        basin = side
    return dict(flips=flips, ties=ties, first_strong=first, first_commitment=commitment,
                initial_basin=initial, after_commitment=after, passages=passages)


def failures(values, steps):
    return [i for i, value in enumerate(values)
            if value is None or not MIN_ESS <= value <= steps]


def read(job):
    path, seed, start, warmup, steps = job
    digest = hashlib.blake2b(digest_size=32)
    expected = [(76, 380.), (76, 380.)] if start == 'equal' else [(125, 200.), (27, 560.)]
    if seed % 2:
        expected.reverse()
    transient = []
    gaps = []
    traces = [[], [], []]
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        meta = json.loads(next(stream, ''), object_pairs_hook=unique_fields)
        previous = meta.pop('initial')
        require(meta == dict(seed=seed, start=start, warmup=warmup, steps=steps)
                and all(type(meta[k]) is int for k in ('seed', 'warmup', 'steps')), path)
        densities(previous, None, path)
        for (n, v), (count, volume) in zip(previous, expected, strict=True):
            require(n == count and abs(v-volume) <= 1e-9, path)
        for step in range(warmup + steps):
            index, boxes = json.loads(next(stream, ''))
            require(type(index) is int and index == step, path)
            a, b = densities(boxes, previous, step)
            previous = boxes
            if step < warmup:
                transient.append(a-b)
                continue
            for n, v in sorted(boxes):
                digest.update(struct.pack('<Qd', n, v))
            gaps.append(a-b)
            traces[0].append(min(a, b))
            traces[1].append(max(a, b))
            traces[2].append(float(a > b))
        require(not stream.read().strip(), path)
    return dict(seed=seed, start=start, orientation=seed % 2, trajectory=digest.hexdigest(),
                warmup=events(transient), production=events(gaps), means=list(map(fmean, traces)),
                halves=[[fmean(v[:steps//2]) for v in traces], [fmean(v[steps//2:]) for v in traces]],
                ess=list(map(spectral_ess, traces)))


def summarize(rows, reference):
    reasons = []
    results = {}
    require(len(rows) == 2*len(SEEDS) == len({r['trajectory'] for r in rows}), 'duplicate trajectory')
    groups = [[r for r in rows if r['start'] == start] for start in STARTS]
    for start, runs in zip(STARTS, groups, strict=True):
        require([r['seed'] for r in runs] == list(SEEDS), start)
        counters = {}
        for stage in ('warmup', 'production'):
            records = [r[stage] for r in runs]
            counters[stage] = {k: sum(r[k] for r in records) for k in ('flips', 'ties', 'after_commitment')}
            counters[stage].update(chains_with_flips=sum(r['flips'] > 0 for r in records),
                                   committed=[sum(r['initial_basin'] == i for r in records) for i in range(2)],
                                   passages=list(map(sum, zip(*(r['passages'] for r in records)))))
        if not counters['production']['flips']:
            reasons.append([start, 'no_production_reversal'])
        for r in runs:
            for i in failures(r['ess'], STEPS):
                reasons.append([start, 'ess', r['seed'], i])
        checks = []
        for phase in range(2):
            value = estimate([r['means'][phase] for r in runs])
            contrasts = ninth_contrasts([dict(r, initial_dense=r['orientation']) for r in runs], phase)
            ref = reference[phase]['points']['152']
            require(finite_number(ref['mean']) and finite_number(ref['se']) and ref['se'] > 0, 'reference')
            contrasts['reference'] = dict(mean=value['mean']-ref['mean'], se=math.hypot(value['se'], ref['se']))
            for k in ('initial_1_minus_0', 'late_minus_early', 'reference'):
                if abs(contrasts[k]['mean']) > 3*contrasts[k]['se']:
                    reasons.append([start, k, phase])
            checks.append(dict(estimate=value, contrasts=contrasts))
        results[start] = dict(**counters, phases=checks, label_constant=sum(r['ess'][2] is None for r in runs),
                              min_density_ess=[min(r['ess'][i] or 0 for r in runs) for i in range(2)])
    paired = []
    for i in range(2):
        diff = estimate([a['means'][i]-b['means'][i] for a, b in zip(*groups, strict=True)])
        if abs(diff['mean']) > 3*diff['se']:
            reasons.append(['paired', i])
        paired.append(diff)
    return dict(scope='Ordinary N=152 relaxation at T*=0.91, 32 seed pairs', passed=not reasons,
                reasons=reasons, production_observations=STEPS*len(rows), starts=results,
                paired_equal_minus_separated=paired, runs=rows)


def prediction(points, observed):
    require(set(points) == {280, 407, 637} and set(observed) == set(STARTS), 'holdout design')
    training = list(points.items())
    trained = fit(training)
    weights = [p['se']**-2 for _, p in training]
    x = [1/n for n, _ in training]
    center = fmean(x, weights)
    spread = sum(w*(t-center)**2 for w, t in zip(weights, x))
    mean = trained['intercept'] + trained['slope']/152
    se = math.sqrt(1/sum(weights) + (1/152-center)**2/spread)
    require(math.isfinite(mean) and 0 < se < math.inf, 'prediction')
    starts = {}
    for start, obs in observed.items():
        chi2 = fit(training + [(152, obs)])['chi2']
        z = (obs['mean']-mean)/math.hypot(se, obs['se'])
        require(math.isfinite(chi2) and abs(chi2-trained['chi2']-z*z) < 1e-8, 'holdout residual')
        starts[start] = dict(observed=obs['mean'], se=obs['se'], z=z, chi2=chi2, p=math.exp(-chi2/2))
    return dict(training_sizes=list(points), prediction=mean, prediction_se=se,
                intercept=trained['intercept'], training_chi2=trained['chi2'], starts=starts)


def predictions(target, runs):
    historical = size.report(target)['r9_to_r11']
    phases = {}
    for i, name in enumerate(size.PHASES):
        training = {n: p for n, p in historical[name]['pooled'].items() if n != 152}
        observations = {k: runs['starts'][k]['phases'][i]['estimate'] for k in STARTS}
        phases[name] = prediction(training, observations)
    return dict(scope='Post hoc R9-R11 large-size predictions vs independent R13 observations at N=152. '
                      'Shared training sets and paired starts. Conditional errors. No change to primary fits.',
                phases=phases)


def audit(target, workers):
    folder = target / 'cmc-1226-r13/ordinary'
    jobs = [(folder/f'{start}-{seed}.jsonl.gz', seed, start, WARMUP, STEPS)
            for seed in SEEDS for start in STARTS]
    require(set(folder.glob('*.jsonl.gz')) == {j[0] for j in jobs}, 'ordinary inventory')
    reference = json.loads((target/'cmc-1226-r11/confirm.json').read_text(), object_pairs_hook=unique_fields)
    require(reference['batch'] == 'confirm' and reference['seeds'] == 32, 'reference')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return summarize(list(pool.map(read, jobs)), reference['phases'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('target', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--predictions', action='store_true')
    args = parser.parse_args()
    try:
        result = audit(args.target, args.workers)
        output = predictions(args.target, result) if args.predictions else result
        print(json.dumps(output, indent=2, allow_nan=False))
    except (OSError, ValueError, LookupError, TypeError, ArithmeticError, EOFError, zlib.error) as exc:
        parser.error(str(exc))
    raise SystemExit(int(not result['passed']))
