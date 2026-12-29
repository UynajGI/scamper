"""Independent N=189 confirmation against the frozen four-size R15 prediction."""
import argparse
import hashlib
import json
import math
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import gibbs_audit as audit
import gibbs_intermediate as intermediate
import gibbs_size_diagnostic as sizes


R15_SHA256 = '234298de945da41fe6d337ff44697817b452891af8ae1182174ee4a483aba96d'


def jobs(root):
    for i in range(32):
        seed = 1700000+i
        yield (root / 'size' / f'lj-{seed}.jsonl.gz', seed, 189, 81920, 196608, i % 2,
               .625 if i % 4 < 2 else .42, 4 if i < 16 else 1)


def read(job):
    return audit.read_chain((*job[:-1], True), strict=True, trials=job[-1])


def contrast(a, b):
    for x in (a, b):
        audit.require(audit.finite_number(x['mean']) and audit.finite_number(x['se'])
                      and x['se'] > 0, 'invalid comparison')
    se = math.hypot(a['se'], b['se'])
    delta = a['mean'] - b['mean']
    z = delta/se
    audit.require(math.isfinite(z) and math.isfinite(se), 'invalid contrast')
    p = math.erfc(abs(z)/math.sqrt(2))
    return dict(delta=delta, se=se, z=z, p=p, compatible=abs(z) <= 3, prediction_passed=p >= .05)


def chain_checks(rows):
    audit.require(len(rows) == len({s['seed'] for s in rows}) == 16, 'incomplete arm')
    failures = [s['seed'] for s in rows if any(v is None or not audit.MIN_ESS <= v <= s['steps']
                                               for v in s['ess'])]
    swaps = sum(s['label_swaps'] for s in rows)
    return dict(ess_failures=failures, observed_reversal=swaps > 0, swaps=swaps,
                min_ess=[min(s['ess'][i] or 0 for s in rows) for i in (0, 1)],
                measurements=sum(s['steps'] for s in rows))


def phase_check(rows, i, reference, prediction):
    def mean(group):
        return audit.estimate([s['means'][i] for s in group])

    estimates = [mean([s for s in rows if s['initial_density'] == d]) for d in (.625, .42)]
    checks = audit.ninth_contrasts(rows, i)
    checks['dense_minus_dilute'] = contrast(*estimates)
    z = [checks[k]['z'] for k in ('initial_1_minus_0', 'late_minus_early', 'dense_minus_dilute')]
    observed = mean(rows)
    prior = contrast(observed, reference)
    fit = contrast(observed, prediction)
    return dict(observed=observed, contrasts=checks, vs_r15=prior, vs_frozen=fit,
                stable=prior['compatible'] and all(v is not None and abs(v) <= 3 for v in z),
                prediction_passed=fit['prediction_passed'])


def report(root, workers):
    archive = (root / 'cmc-1226-r15/gibbs.json').read_bytes()
    audit.require(hashlib.sha256(archive).hexdigest() == R15_SHA256, 'R15 report changed')
    old = json.loads(archive, object_pairs_hook=audit.unique_record)
    training = intermediate.training(root)
    predictions = {}
    for name, points in zip(sizes.PHASES, training, strict=True):
        _, predict, _ = sizes.regression(points, 1, sizes.SIZES)
        p = predict(1/189)
        frozen = old['phases'][name]['four_linear']['predicted']['189']
        audit.require(p.items() <= frozen.items(), 'changed four-size prediction')
        predictions[name] = p
    queue = list(jobs(root / 'cmc-1226-r16'))
    audit.require(set(queue[0][0].parent.glob('lj-*.jsonl.gz')) == {j[0] for j in queue}, 'file set')
    with Pool(workers) as pool:
        runs = pool.map(read, queue)
    seen = {bytes.fromhex(s['trajectory']): s['seed'] for s in old['runs']}
    audit.register_chains(runs, seen)
    arms = {}
    for trials in (4, 1):
        rows = [s for s in runs if s['trials'] == trials]
        checks = chain_checks(rows)
        phases = {}
        for i, name in enumerate(sizes.PHASES):
            ref = old['phases'][name]['six_linear']['points']['189']
            phases[name] = phase_check(rows, i, ref, predictions[name])
        passed = (not checks['ess_failures'] and checks['observed_reversal']
                  and all(p['stable'] and p['prediction_passed'] for p in phases.values()))
        arms[trials] = dict(**checks, phases=phases, passed=passed)
    comparison = {name: contrast(*(arms[t]['phases'][name]['observed'] for t in (4, 1)))
                  for name in sizes.PHASES}
    for row in runs:
        row['trajectory'] = row['trajectory'].hex()
    return dict(scope='N=189 follow-up only. Preserve original release decisions.',
                reference_sha256=R15_SHA256, predictions=predictions, arms=arms,
                four_minus_one=comparison, runs=runs,
                passed=all(a['passed'] for a in arms.values()) and all(v['compatible'] for v in comparison.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=sizes.TARGET)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    try:
        result = report(args.root, args.workers)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, EOFError, zlib.error) as exc:
        print(f'invalid confirmation: {exc}', file=sys.stderr)
        sys.exit(2)
    sys.exit(int(not result['passed']))
