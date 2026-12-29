"""R18 C05. Audit fixed-label mechanical moments against R17 Widom histories."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from gibbs_confirmation import chain_checks, contrast
from statistics import fmean, stdev

from gibbs_audit import finite_number, require, unique_record
from gibbs_widom import RUN as WIDOM, STEPS, TARGET, verify as verify_widom

RUN = TARGET / 'cmc-1226-r18'
SEEDS = range(1700000, 1700008)
A, V, T = 125., 945., .91


ARCHIVE = TARGET / 'cmc-1226-r16/gibbs.json'
DIGEST = 'b17e1f697d8865a5d4589a221965d3d7c826d9c17422835bc0dc004e667ced67'


def decisions(old):
    checks, predictions = [], []
    for trials in (4, 1):
        arm = old['arms'][str(trials)]
        runs = [s for s in old['runs'] if s['trials'] == trials]
        check = chain_checks(runs)
        require(check.items() <= arm.items(), 'R16 chain statistics')
        checks.append(check['observed_reversal'])
        for phase in ('low_density', 'high_density'):
            recorded = arm['phases'][phase]
            fit = contrast(recorded['observed'], old['predictions'][phase])
            require(fit == recorded['vs_frozen'], 'R16 prediction')
            predictions.append(fit['prediction_passed'])
    return tuple('passed' if all(flags) else 'rejected' for flags in (checks, predictions))


def paths(seed, root=TARGET):
    name = f'gibbs-{seed}.jsonl'
    return root / RUN.name / name, root / WIDOM.name / name


def verify(row, ref, seed, step):
    source = f'{seed} step {step}'
    require(row['seed'] == ref['seed'] == seed and row['step'] == ref['step'] == step, source)
    require(type(row['step']) is int and type(row['seed']) is int, source)
    require(row['n'] == ref['n'] and row['v'] == ref['v'], source)
    require(len(row['n']) == 2 and all(type(n) is int and n >= 0 for n in row['n'])
            and sum(row['n']) == 189, source)
    for key in ('v', 'p', 'rb'):
        require(len(row[key]) == 2 and all(map(finite_number, row[key])), source)
    n = row['n'][seed % 2]
    require(all(n / (V - A) <= x <= n / A for x in row['rb']), source)


def residuals(v, score):
    """Integrate (f q)'/q for the two endpoint-zero functions, scaled by width."""
    width = V - 2 * A
    f = (v - A) * (V - A - v)
    first = (V - 2 * v + f * score) / width
    return first, first * (2 * v - V) / width + 2 * f / width**2


def observe(row, liquid):
    gas = 1 - liquid
    n, v, p = row['n'], row['v'], row['p']
    rho = n[liquid] / v[liquid]
    dp = p[liquid] - p[gas]
    first, second = residuals(v[liquid], dp / T)
    coarse, rb = row['rb']
    return dict(first=first, second=second, dp=dp, rho=rho, rb=rb,
                raw_minus_rb=rho - rb, coarse_minus_fine=coarse - rb)


def summary(values):
    mean = fmean(values)
    se = stdev(values) / math.sqrt(len(values))
    return dict(mean=mean, se=se, outside_3se=abs(mean) > 3 * se)


def chain(seed, root=TARGET):
    pressure, widom = paths(seed, root)
    liquid = seed % 2
    samples = []
    inversions = ties = 0
    with pressure.open() as current, widom.open() as history:
        for step, line, original in zip(STEPS, current, history, strict=True):
            row = json.loads(line, object_pairs_hook=unique_record)
            ref = json.loads(original, object_pairs_hook=unique_record)
            verify(row, ref, seed, step)
            verify_widom(ref, row, seed, step)
            sample = observe(row, liquid)
            other = row['n'][1 - liquid] / row['v'][1 - liquid]
            inversions += sample['rho'] < other
            ties += sample['rho'] == other
            samples.append(sample)
    return dict(seed=seed, checked=len(samples), inversions=inversions, ties=ties,
                max_grid_delta=max(abs(s['coarse_minus_fine']) for s in samples),
                means={key: fmean(s[key] for s in samples) for key in samples[0]})


def report(root=TARGET):
    chains = [chain(seed, root) for seed in SEEDS]
    # Only the two mechanical residuals and paired RB difference test zero.
    estimates = {}
    for key in chains[0]['means']:
        result = summary([c['means'][key] for c in chains])
        if key not in ('first', 'second', 'raw_minus_rb'):
            del result['outside_3se']
        estimates[key] = result
    raw = (root / ARCHIVE.relative_to(TARGET)).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST, 'changed R16 archive')
    mixing, extrapolation = decisions(json.loads(raw, object_pairs_hook=unique_record))
    return dict(chains=chains, checked=sum(c['checked'] for c in chains),
                estimates=estimates, mixing=mixing, extrapolation=extrapolation)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=TARGET)
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.root), indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, OSError, RecursionError) as exc:
        print(f'invalid pressure history: {exc}', file=sys.stderr)
        sys.exit(2)
