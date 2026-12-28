"""Replay the archived C04, C05 and C07 research criteria. For library checks run CMC.rs/check-library.sh."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from gibbs_audit import unique_record
import perc_shift_audit as original
from spin_glass_audit import crossing_decision
from spin_glass_quotient import original_decision

SIDES = tuple(32 << i for i in range(8))
DIGEST = 'b2bd3d8bf1f12d35164a1599620dd93adbecb56734169d4946c4b8e017845926'
MODELS = ('R10', 'peak', 'joint')


def history(record):
    if not {'primary_large_R10', 'windows', 'holdout', 'refinement'} <= record.keys():
        raise ValueError('incomplete original gate')
    primary = original.stability(record['windows']['pooled']['large']['R10']['fits'])
    if primary['stable'] is not record['primary_large_R10']['pooled']:
        raise ValueError('inconsistent pooled decision')
    gates = {'pooled': primary['stable']}
    for key in ('holdout', 'refinement'):
        windows = record[key]['windows']
        for name, start in (('fixed', 0), ('shifted', 2)):
            for model in MODELS:
                entry = windows[name][model]
                cuts = tuple(f['lmin'] for f in entry['fits'])
                if (cuts != SIDES[start:start+3] or
                        original.stability(entry['fits'])['stable'] is not entry['stable']):
                    raise ValueError('invalid window')
        gates[key] = original.holdout_passes(windows)
        if gates[key] is not record[key]['stable']:
            raise ValueError('inconsistent holdout decision')
    return gates


ROOT = Path(__file__).resolve().parents[2] / 'target'
FILES = {
    'cmc-1226-r11/strict-final.json': DIGEST,
    'cmc-1226-r11/confirm.json': '9290d7fcaf418b843b792f658fc324a44abdc9dbc0c5fb1c32f6d4f1d5c6e991',
    'cmc-1226-r12/long.json': '76191d2f044b65c05e89852f62652b020f66d401ea2252f2b0301105445f3bb2',
    'cmc-1226-r15/gibbs.json': '234298de945da41fe6d337ff44697817b452891af8ae1182174ee4a483aba96d',
    'cmc-1226-r11/glass.json': 'ccd66a702f540324fd882d45d6032544aae2e81af6e580641e83e2ea9502af9c',
    'cmc-1226-r15/ea.json': 'fe520680634da050f2524fcc0cc2369792f3ca94e62870c6701028a151940539',
}


ROUND20 = {
    'cmc-1226-r20/conditional-exact.json': '55189d7e661dcb9e3a7fb7d97a8defa2c0ced5c37244dacd497f522ef7d03cac',
    'cmc-1226-r20/bias.json': 'dc9a205fb3c3e738c45d7bf8737b9414777306b047f1bb5ddfe67ab4b39d0d1a',
    'cmc-1226-r20/collective.json': 'aa189eb8d897b632d27bc9cd7331b05ba7af1d9cffdba6b52aa08e5fa3f3845c',
    'cmc-1226-r20/independent-report.txt': '1ca5818108f5af472eabcd783e59b2f7cf0f48ed7064b42cbae95c305a2021c6',
}


def read(root, name):
    raw = (root/name).read_bytes()
    expected = FILES[name] if name in FILES else ROUND20[name]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'changed historical input {name}')
    return json.loads(raw, object_pairs_hook=unique_record)


def fluid(original, biased, extended):
    p4 = [math.exp(-r['fit']['chi2']/2) for r in original['phases']]
    fits = [extended['phases'][name]['six_linear'] for name in ('low_density', 'high_density')]
    p6 = [f['p'] for f in fits]
    shifts = [max(abs(x) for x in f['shifts'].values()) for f in fits]
    ess = min(r['ess'][2] for r in biased['runs'])
    passed = (original['publishable'] and original['reversals'] > 0 and biased['passed']
              and ess >= 32 and min(p4+p6) >= .05 and max(shifts) <= 2)
    return dict(reversals=original['reversals'], minimum_order_ess=ess, four_size_p=p4,
                six_size_p=p6, max_deletion_se=shifts, passed=passed)


def glass(original, pooled):
    previous = original_decision(original)
    windows = [pooled['analyses']['mean'][k] for k in ('original', 'extended')]
    for row in windows:
        saved = row['crossing_decision']
        if (row['repeats'] != 2000 or saved != crossing_decision(
                row['comparisons'], row['repeats'], saved['joint_unique'])):
            raise ValueError('inconsistent bootstrap decision')
    decisions = [r['crossing_decision'] for r in windows]
    passed = (previous['publishable'] and pooled['publishable'] and pooled['eligible']
              and all(d['publishable'] for d in decisions))
    return dict(disorders=pooled['disorders_per_size'], required=decisions[0]['minimum_unique'],
                joint_unique=[d['joint_unique'] for d in decisions],
                zero_trips=original['mixing']['10']['zero_trips'], passed=passed)


def report(root):
    perc, confirmation, bias, sizes, ea, combined = (read(root, path) for path in FILES)
    gates = history(perc)
    result = dict(C04=dict(gates=gates, passed=all(gates.values())),
                  C05=fluid(confirmation, bias, sizes), C07=glass(ea, combined))
    result['passed'] = all(row['passed'] for row in result.values())
    return result


def verify(condition, detail):
    if not condition:
        raise ValueError(f'inconsistent R20 {detail}')


def conditional(record):
    result = {}
    for cohort in ('R14', 'R15', 'pooled'):
        batch = record[cohort]
        sizes = SIDES if cohort == 'pooled' else SIDES[:6]
        windows = {'fixed': 0, 'shifted': 2} if cohort == 'pooled' else {'fixed': 0}
        summary = {}
        for spacing in ('coarse', 'fine'):
            grid = batch[spacing]
            rows = grid['rows']
            verify(tuple(row['side'] for row in rows) == sizes, 'field sizes')
            checks = {}
            for name, start in windows.items():
                checks[name] = {}
                for model in MODELS:
                    saved = grid[name][model]
                    replay = original.window(rows[start:], model)
                    for key in ('stable', 'resolved', 'dnu', 'dpc'):
                        verify(replay[key] == saved[key], f'{cohort}/{spacing}/{name}/{model}/{key}')
                    for fit, archived in zip(replay['fits'], saved['fits'], strict=True):
                        verify(all(archived[k] == v for k, v in fit.items()), 'profile')
                    checks[name][model] = dict(stable=replay['stable'],
                                               reduced=[f['reduced'] for f in replay['fits']],
                                               closed=[f['closed'] for f in replay['fits']])
            passed = all(m['stable'] for w in checks.values() for m in w.values())
            verify(passed is grid['passed'], 'grid verdict')
            summary[spacing] = dict(**checks, passed=passed)
        summary['passed'] = all(g['passed'] for g in summary.values())
        verify(summary['passed'] is batch['passed'], 'cohort verdict')
        result[cohort] = summary
    result['passed'] = all(s['passed'] for s in result.values())
    verify(result['passed'] is record['passed'], 'conditional verdict')
    return result


def extended_fluid(root, bias, collective):
    from gibbs_bias_audit import assess, design
    from gibbs_collective_audit import four_decision, four_jobs, references

    refs = references(root)
    first, steps = design(True)
    runs = bias['runs']
    verify([r['seed'] for r in runs] == list(range(first, first+8)) and
           (bias['independent_chains'], bias['steps'], bias['prefix_per_chain']) == (8, 2*steps, steps),
           'fixed-bias schedule')
    extension = assess(runs, refs['confirm'], bias['scope'])
    verify(all(bias[k] == v for k, v in extension.items()), 'fixed-bias calculations')
    chains = collective['runs']
    verify([(r['seed'], r['particles']) for r in chains] == [(j[1], j[-1]) for j in four_jobs(root)]
           and len({r['trajectory'] for r in chains}) == 32, 'four-size schedule')
    replay = four_decision(chains, refs)
    verify(json.loads(json.dumps(replay, allow_nan=False)) == collective, 'four-size calculations')
    return dict(bias_passed=extension['passed'], minimum_order_ess=min(r['ess'][2] for r in runs),
                collective_passed=replay['passed'], collective_passages=sum(sum(r['direct']) for r in chains),
                local_flips=sum(sum(r['local_flips']) for r in chains),
                collective_order_ess=min(r['ess'][2] for r in chains),
                four_size_p=[d['p_value'] for d in replay['diagnostics']],
                max_deletion_se=[max(d['omit_shift_se'].values()) for d in replay['diagnostics']],
                reasons=replay['reasons'], passed=extension['passed'] and replay['passed'])


def independent_glass(root, record):
    from spin_glass_independent import analyze

    replay = analyze(root/'cmc-1226-r20')
    verify(json.loads(json.dumps(replay, allow_nan=False)) == record, 'independent disorder replay')
    decisions = [replay[k]['crossing_decision'] for k in ('original', 'extended')]
    return dict(thermal_passed=replay['thermal_passed'], required=decisions[0]['minimum_unique'],
                joint_unique=[d['joint_unique'] for d in decisions],
                minimum_trips=min(v['min_trips'] for v in replay['mixing'].values()),
                passed=replay['diagnostic_passed'])


def round20(root):
    historical = report(root)
    fields, bias, collective, disorder = (read(root, path) for path in ROUND20)
    glass_check = independent_glass(root, disorder)
    diagnostics = dict(C04=conditional(fields), C05=extended_fluid(root, bias, collective), C07=glass_check)
    passed = all(d['passed'] for d in diagnostics.values())
    return dict(history=historical, **diagnostics, diagnostics_passed=passed,
                passed=historical['passed'] and passed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('root', type=Path, nargs='?', default=ROOT)
    parser.add_argument('--round20', action='store_true', help='replay R20 diagnostics alongside the frozen gates')
    args = parser.parse_args()
    try:
        result = round20(args.root) if args.round20 else report(args.root)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, LookupError, TypeError, ArithmeticError, RecursionError) as error:
        parser.error(str(error))
    raise SystemExit(int(not result['passed']))
