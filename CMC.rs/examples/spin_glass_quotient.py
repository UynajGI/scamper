"""C07 auxiliary s=2 diagnostic, Ballesteros et al., PRB 62, 14237, Eqs. 17–19.

Run with .venv/bin/python -B CMC.rs/examples/spin_glass_quotient.py.
At equal xi/L, chi = L^3 <q²> scales as L^(2-eta), up to corrections.
The two-size effective exponent has no thermodynamic-limit interpretation here.
"""
import json
from math import log2
from pathlib import Path
from random import Random

try:
    import numpy as np
except ImportError:
    np = None

import spin_glass_audit as audit


TARGET = Path(__file__).resolve().parents[2] / 'target'
R11 = TARGET / 'cmc-1226-r11'
R17 = TARGET / 'cmc-1226-r17'
BETA = [i / 10 for i in range(5, 13)]
SEED, REPEATS = 20261226, 2000
WINDOWS = {'original': 2, 'extended': 0}


def load():
    design = (R11 / 'design.txt').read_text().splitlines()
    audit.validate([s.strip() for s in design if s.strip().startswith('EA ')] == [audit.ELEVEN_DESIGN],
                   'R11 design mismatch')
    samples, mixing, zeros, seen = {}, {}, {}, {}
    for side, root, groups in ((5, R17, 32), (10, R11, 128)):
        directory = root / 'ea'
        files = [directory / f'ea-{side}-{g}.jsonl' for g in range(groups)]
        audit.validate(set(directory.glob(f'ea-{side}-*.jsonl')) == set(files), side)
        curves, hot, trips, zeros[side] = [], [], [], []
        minimum = 1.0
        for path in files:
            batch = audit.read(path)
            audit.validate(len(batch) == 4, path)
            for row in batch:
                slots = row['temperatures']
                if side == 10:
                    audit.validate_eleven(side, len(curves), row)
                else:
                    seed = 1750000 + len(curves)
                    expected = dict(l=5, warmup=8192, blocks=32, block_size=512,
                                    disorder_seed=seed, thermal_seed=seed + 50000)
                    audit.validate(all(row[k] == v for k, v in expected.items()), path)
                    audit.validate([s['beta'] for s in slots] == [i / 20 for i in range(25)], path)
                audit.register_history(row, seen)
                moments = {s['beta']: tuple(s[k]['mean'] for k in
                           ('overlap_squared', 'overlap_fourth', 'sk_min')) for s in slots}
                hot.append(moments[0])
                curves.append([moments[b] for b in BETA])
                for j, ladder in enumerate(row['ladders']):
                    trips.extend(ladder['round_trips'])
                    zeros[side].extend(dict(disorder_seed=row['disorder_seed'], ladder=j, walker=i)
                                       for i, n in enumerate(ladder['round_trips']) if n == 0)
                    minimum = min(minimum, *(e['acceptance_rate'] for e in ladder['exchanges']))
        mixing[side] = audit.mixing_summary(side, trips, minimum, hot, curves)
        samples[side] = np.asarray(curves)
    return samples, dict(zero_walkers=zeros, **audit.mixing_checks(mixing))


def evaluate(rows, side):
    moments = rows.mean(axis=0).tolist()
    binder, xi = zip(*(audit.evaluate([m], side) for m in moments))
    return dict(q2=[m[0] for m in moments], binder=list(binder), xi_over_l=list(xi))


def draws(samples):
    rng = Random(SEED)
    for _ in range(REPEATS):
        draw = {}
        for side in (5, 10):
            rows = samples[side]
            draw[side] = evaluate(rows[rng.choices(range(len(rows)), k=len(rows))], side)
        yield draw


def match(curves, roots):
    if not roots or len(roots) != 1:
        return None
    small, large = (float(np.interp(roots[0], BETA, curves[l]['q2'])) for l in (5, 10))
    audit.validate(min(small, large) > 0, 'nonpositive matched q²')
    ratio = large / small
    power = log2(ratio)
    return dict(q2_5=small, q2_10=large, Q=ratio, p_eff=power, eta_eff=-1 - power)


def roots_for(curves, start):
    return {key: audit.crossings(BETA[start:], curves[5][key][start:], curves[10][key][start:])
            for key in audit.OBSERVABLES}


def percentiles(values):
    if len(values) >= 2:
        return np.percentile(values, [2.5, 50, 97.5]).tolist()
    return None


def summarize(point, bootstrap, start):
    audit.validate(len(bootstrap) == REPEATS, 'incomplete bootstrap')
    roots = roots_for(point, start)
    result = dict(beta=BETA[start:], joint_unique=0)
    singles = {k: [] for k in roots}
    matched = []
    for key in roots:
        result[key] = dict(roots=roots[key], none=0, invalid=0, multiple=0, unique=0)
    for curves in bootstrap:
        draw = roots_for(curves, start)
        result['joint_unique'] += all(v is not None and len(v) == 1 for v in draw.values())
        for key, values in draw.items():
            if values is None:
                result[key]['invalid'] += 1
            elif len(values) == 1:
                singles[key].append(values[0])
            else:
                result[key]['multiple' if values else 'none'] += 1
        q = match(curves, draw['xi_over_l'])
        if q is not None:
            matched.append(q)
    for key, values in singles.items():
        result[key].update(unique=len(values), unique_rate=len(values) / REPEATS,
                           conditional_percentiles=percentiles(values))
    result['joint_unique_rate'] = result['joint_unique'] / REPEATS
    result['conditional_q2'] = dict(point=match(point, roots['xi_over_l']), count=len(matched),
                                    percentiles={k: percentiles([m[k] for m in matched])
                                                 for k in matched[0]} if matched else None)
    return result


def original_decision(archive):
    flags = ('thermal_passed', 'mixing_passed', 'hot_limits_passed', 'publishable')
    strict = {k: archive[k] for k in flags}
    audit.validate(all(type(v) is bool for v in strict.values()), 'invalid R11 decision flags')
    passed = all(strict[k] for k in flags[:-1])
    for name, start in WINDOWS.items():
        data = archive[name]
        audit.validate(data['repeats'] == REPEATS and data['seed'] == SEED
                       and data['beta'] == BETA[start:], 'unexpected R11 protocol')
        saved = data['crossing_decision']
        decision = audit.crossing_decision(data['comparisons'], REPEATS, saved['joint_unique'])
        audit.validate(decision == saved, 'inconsistent R11 crossing decision')
        strict[name] = saved
        passed &= decision['publishable']
    audit.validate(passed == strict['publishable'], 'inconsistent R11 release decision')
    return strict


def report(samples, checks):
    archive = json.loads((R11 / 'glass.json').read_text(), object_pairs_hook=audit.unique_fields)
    audit.validate(archive['cohort'] == 11 and archive['mixing']['10'] == checks['mixing'][10],
                   'R11 L10 archive mismatch')
    strict = original_decision(archive)
    point = {side: evaluate(rows, side) for side, rows in samples.items()}
    bootstrap = list(draws(samples))
    windows = {}
    for name, start in WINDOWS.items():
        windows[name] = summarize(point, bootstrap, start)
    return dict(scope='Auxiliary L5/L10 only. R11 L6/8 and L8/10 gates and all failures retained.',
                publishable=strict['publishable'], r11=strict, seed=SEED, repeats=REPEATS,
                disorders={k: len(v) for k, v in samples.items()}, beta=BETA, curves=point,
                thermal='Trips include warmup. No matched L5 check. R10 prerequisite remains separate.',
                conditioning='2.5/50/97.5 percentiles conditional on one valid root per observable. '
                             'Q=q²(10)/q²(5) only for unique xi/L; eta_eff=-1-log2(Q).',
                **checks, **windows)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--strict', action='store_true', help='return the original R11 release decision')
    args = parser.parse_args()
    try:
        audit.validate(np is not None, 'NumPy required for quotient analysis')
        result = report(*load())
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError, ArithmeticError, IndexError,
            AttributeError, RecursionError) as exc:
        parser.error(str(exc))
    raise SystemExit(int(args.strict and not result['publishable']))
