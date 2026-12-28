"""R15 independent predictions at two intermediate particle counts."""
import argparse
import json
import math
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import gibbs_audit as audit
import gibbs_size_diagnostic as history

NEW = (189, 243)
LARGE = (280, 407, 637)


def jobs(root):
    for i in range(32):
        seed = 1600000 + i
        yield root / 'size' / f'lj-{seed}.jsonl.gz', seed, NEW[i//16], 81920, 196608, i % 2, .625


def compare(base, new, degree):
    if (set(new) != set(NEW) or set(base) not in (set(LARGE), set(history.SIZES))
            or degree == 2 and 152 not in base):
        raise ValueError('unexpected prediction design')
    all_points = {**base, **new}
    trained, predict, cov = history.regression(base, degree, sorted(base))
    full = history.regression(all_points, degree, sorted(all_points))[0]
    predicted = {}
    for n in NEW:
        p = predict(1/n)
        error = new[n]['mean'] - p['mean']
        se = math.hypot(p['se'], new[n]['se'])
        predicted[n] = dict(**p, error=error, error_se=se, z=error/se)
    a, b = (predicted[n] for n in NEW)
    covariance = cov(1/NEW[0], 1/NEW[1])
    rho = covariance/(a['error_se']*b['error_se'])
    if not abs(rho) < 1:
        raise ValueError('singular prediction covariance')
    chi2 = a['z']**2 + (b['z'] - rho*a['z'])**2 / (1-rho*rho)
    increment = full['chi2'] - trained['chi2']
    if not math.isfinite(chi2) or not math.isclose(chi2, increment, rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError('joint prediction and fit increment disagree')
    return dict(predicted=predicted, covariance=covariance, rho=rho, chi2=chi2, dof=2,
                increment=increment, p=math.exp(-chi2/2), passed=chi2 <= audit.CHI2_LIMIT)


def six_sizes(base, new):
    history.validate(base)
    if set(new) != set(NEW):
        raise ValueError('expected both intermediate sizes')
    points = {**base, **new}
    full = audit.fit(list(points.items()))
    omitted = {n: audit.fit([(k, p) for k, p in points.items() if k != n]) for n in points}
    shifts = {n: abs(f['intercept'] - full['intercept']) / full['se'] for n, f in omitted.items()}
    t = full['chi2']/2
    p = math.exp(-t)*(1+t)
    return dict(points=points, fit=full, p=p, omitted=omitted, shifts=shifts,
                passed=p >= audit.ALPHA and max(shifts.values()) <= audit.MAX_SHIFT_SE)


def training(root):
    batches = [{}, {}]
    for tag in ('r9', 'r10', 'r11'):
        filename, batch = history.FILES[tag]
        doc = json.loads((root / f'cmc-1226-{tag}' / filename).read_text(), object_pairs_hook=history.unique_keys)
        if doc['batch'] != batch or len(doc['phases']) != 2:
            raise ValueError('incorrect training report')
        for i, phase in enumerate(doc['phases']):
            if (not all(isinstance(phase[key], dict) for key in ('points', 'fit', 'omit'))
                    or not all(isinstance(saved, dict) for saved in phase['omit'].values())):
                raise ValueError('incorrect training phase')
            batches[i][tag] = history.replay(phase)[0]
    return [history.pool(b) for b in batches]


def report(root, workers):
    training_points = training(root)
    queue = list(jobs(root / 'cmc-1226-r15'))
    if set(queue[0][0].parent.glob('lj-*.jsonl.gz')) != {job[0] for job in queue}:
        raise ValueError('unexpected trajectory set')
    with Pool(workers) as pool:
        runs = pool.map(audit.read_ninth, queue)
    audit.register_chains(runs, {})
    for row in runs:
        row['trajectory'] = row['trajectory'].hex()
    checks, phases = {}, {}
    for n in NEW:
        chains = [s for s in runs if s['particles'] == n]
        contrasts = [audit.ninth_contrasts(chains, i) for i in range(2)]
        z = [c[key]['z'] for c in contrasts for key in ('late_minus_early', 'initial_1_minus_0')]
        ess_failures = [s['seed'] for s in chains if any(e is None or not audit.MIN_ESS <= e <= s['steps']
                                                        for e in s['spectral_ess'])]
        checks[n] = dict(contrasts=contrasts, ess_failures=ess_failures,
                         minimum_ess=[min((s['spectral_ess'][i] or 0) for s in chains) for i in range(2)],
                         swaps=sum(s['label_swaps'] for s in chains),
                         density_passed=not ess_failures and all(v is not None and abs(v) <= 3 for v in z))
    for i, name in enumerate(history.PHASES):
        base = training_points[i]
        new = {n: audit.estimate([s['means'][i] for s in runs if s['particles'] == n]) for n in NEW}
        phases[name] = dict(large_linear=compare({n: base[n] for n in LARGE}, new, 1),
                            four_linear=compare(base, new, 1), four_quadratic=compare(base, new, 2),
                            six_linear=six_sizes(base, new))
    return dict(scope='Independent follow-up only. Original four-size and natural mixing gates retained.',
                checks=checks, phases=phases, runs=runs, measurements=sum(s['steps'] for s in runs),
                swaps=sum(s['label_swaps'] for s in runs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=history.TARGET)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    try:
        result = report(args.root, args.workers)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ArithmeticError, EOFError, IndexError, OSError, TypeError, KeyError, ValueError, zlib.error, RecursionError) as exc:
        print(f'invalid intermediate data: {exc}', file=sys.stderr)
        sys.exit(2)
    ok = all(c['density_passed'] for c in result['checks'].values())
    ok &= all(m['passed'] for phase in result['phases'].values() for m in phase.values())
    sys.exit(int(not ok or not result['swaps']))
