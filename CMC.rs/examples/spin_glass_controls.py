"""R13 C07 post hoc diagnostic. Build spin_glass_loops in release mode first."""
import json
from itertools import combinations
from math import fsum
from random import Random
from statistics import quantiles
from subprocess import CalledProcessError, check_output
import sys

import numpy as np

import spin_glass_audit as audit
from spin_glass_precision import BETA, INPUT_ERRORS, ROOT, read_archive


SEED, REPEATS = 20261226, 2000
GRIDS = {'original': 2, 'extended': 0}


def bonds(side):
    lines = check_output([ROOT.parent / 'release/examples/spin_glass_loops', str(side)]).splitlines()
    audit.validate(len(lines) == 512, side)
    rows = []
    for i, line in enumerate(lines):
        seed, signs = line.split()
        audit.validate(int(seed) == 1100000 + 1000 * side + i and len(signs) == 3 * side**3
                       and set(signs) <= {43, 45}, (side, i))
        rows.append(np.frombuffer(signs, dtype='S1') == b'+')
    return (2 * np.asarray(rows, dtype=np.int8) - 1).reshape(512, side, side, side, 3)


def loops(j):
    """Tile plaquettes. Internal bonds square to one, leaving the perimeter.

    Every vertex occurs twice and every perimeter edge once for R11 sizes.
    Thus site gauges cancel and each product has exact disorder mean zero.
    """
    sums = np.zeros((len(j), 3), dtype=np.int64)
    for a, b in combinations(range(3), 2):
        u, v = j[..., a], j[..., b]
        p = u * v * np.roll(u, -1, b + 1) * np.roll(v, -1, a + 1)
        long_a = p * np.roll(p, -1, a + 1)
        long_b = p * np.roll(p, -1, b + 1)
        square = long_a * np.roll(long_a, -1, b + 1)
        for k, values in enumerate((p, long_a + long_b, square)):
            sums[:, k] += values.sum(axis=(1, 2, 3))
    return sums / (np.array([3, 6, 3]) * j.shape[1]**3)


def controls(side):
    j = bonds(side)
    counts = (j > 0).sum(axis=(1, 2, 3, 4))
    for batch in range(128):
        path = ROOT / 'ea' / f'ea-{side}-{batch}.jsonl'
        with path.open(encoding='utf-8') as stream:
            rows = [r for r in map(json.loads, stream) if r['kind'] == 'sample']
        audit.validate([r['positive_bonds'] for r in rows] == counts[4*batch:4*batch+4].tolist(), path)
    return loops(j)


def means(x, y, weights):
    """Bootstrap multiplicities in original index order, with 24 response columns."""
    n = int(weights.sum())
    # Match R11's fmean exactly, including repeated copies in a draw.
    expanded = np.repeat(y, weights, axis=0)
    raw = np.array([fsum(col) / n for col in expanded.T.tolist()])
    correction = np.zeros_like(raw)
    for fold in range(4):
        held = slice(fold, None, 4)
        train = weights.copy()
        train[held] = 0
        # Weighted centering fits an intercept. Only the training slopes
        # multiply held-out controls, whose population center is known.
        xc = x - train @ x / train.sum()
        weighted = xc.T * train
        slopes = np.linalg.solve(weighted @ xc, weighted @ y)
        correction += (weights[held] @ x[held]) @ slopes
    return raw, raw - correction / n


def curves(moment_means, side):
    return list(zip(*(audit.evaluate([row], side) for row in moment_means.reshape(-1, 3).tolist())))


def screen(draws, start):
    grid = BETA[start:]
    stats = {}
    joint = np.ones(REPEATS, dtype=bool)
    for a, b in audit.SIZE_PAIRS:
        for k, name in enumerate(audit.OBSERVABLES):
            roots = [audit.crossings(grid, d[a][k][start:], d[b][k][start:]) for d in draws]
            single = [r[0] for r in roots[1:] if r and len(r) == 1]
            joint &= [r is not None and len(r) == 1 for r in roots[1:]]
            row = dict(roots=roots[0], unique=len(single), none=roots[1:].count([]),
                       invalid=roots[1:].count(None), multiple=sum(bool(r) and len(r) > 1 for r in roots[1:]))
            if len(single) >= 2:
                q = quantiles(single, n=40, method='inclusive')
                row['conditional_percentiles'] = [q[0], q[19], q[-1]]
            stats[f'{a}-{b}/{name}'] = row
    return dict(beta=grid, seed=SEED, repeats=REPEATS, samples={str(l): 512 for l in draws[0]},
                comparisons=stats, crossing_decision=audit.crossing_decision(stats, REPEATS, int(joint.sum())))


def precision(raw, controlled):
    result = {}
    for k, name in enumerate(audit.OBSERVABLES):
        a, b = [np.array([d[8][k] for d in draws]) - np.array([d[10][k] for d in draws])
                for draws in (raw, controlled)]
        sa, sb = (v[1:].std(axis=0, ddof=1) for v in (a, b))
        result[name] = dict(raw=a[0].tolist(), controlled=b[0].tolist(), raw_se=sa.tolist(),
                            controlled_se=sb.tolist(), se_ratio=(sb / sa).tolist(),
                            paired_change_se=(b[1:] - a[1:]).std(axis=0, ddof=1).tolist())
    return result


def main():
    archive = read_archive()
    samples, checks = audit.eleven_samples(ROOT, {})
    eligible = archive['thermal_passed'] and checks['mixing_passed'] and checks['hot_limits_passed']
    data = {l: (controls(l), np.asarray(rows).reshape(512, -1)) for l, rows in samples.items()}
    rng = Random(SEED)
    raw, controlled = [], []
    for draw in range(REPEATS + 1):
        before, after = {}, {}
        for side, (x, y) in data.items():
            weights = (np.bincount(rng.choices(range(512), k=512), minlength=512)
                       if draw else np.ones(512, dtype=int))
            a, b = means(x, y, weights)
            before[side], after[side] = curves(a, side), curves(b, side)
        raw.append(before)
        controlled.append(after)

    report = dict(scope='post hoc only', beta=BETA, fold='original index mod 4',
                  thermal_passed_archived=archive['thermal_passed'], **checks,
                  controls=['1x1', '1x2', '2x2'],
                  loop_stats={l: dict(n=len(x), mean=x.mean(0).tolist(), sd=x.std(0, ddof=1).tolist())
                              for l, (x, _) in data.items()},
                  delta_L8_minus_L10=precision(raw, controlled))
    for label, draws in [('raw', raw), ('controlled', controlled)]:
        grids = {key: screen(draws, start) for key, start in GRIDS.items()}
        passed = eligible and all(g['crossing_decision']['publishable'] for g in grids.values())
        if label == 'raw':
            for key, grid in grids.items():
                audit.validate(grid == archive[key], ('R11 mismatch', key))
            audit.validate(passed == archive['publishable'], 'R11 decision')
        report[label] = dict(**grids, meets_screen=passed, curves=draws[0])
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except INPUT_ERRORS + (CalledProcessError, np.linalg.LinAlgError) as error:
        print(f'error: {error}', file=sys.stderr)
        raise SystemExit(2)
