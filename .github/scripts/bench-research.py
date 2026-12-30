#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]


def build(source, env, log):
    command = ['cargo', 'bench', '--locked', '--offline', '-p', 'scamper', '--bench',
               'research', '--no-run', '--message-format=json-render-diagnostics']
    print(source, command, file=log, flush=True)
    result = subprocess.run(command, cwd=source, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=log, check=True)
    reports = [json.loads(line) for line in result.stdout.splitlines()]
    path, = [Path(row['executable']) for row in reports if row.get('executable') and
             'bench' in row['target']['kind'] and row['target']['name'] == 'research']
    print('binary', path, hashlib.sha256(path.read_bytes()).hexdigest(), file=log, flush=True)
    return path


def compare(path):
    raw = {}
    for line in path.read_text().splitlines():
        if not line.startswith('cost raw '):
            continue
        row = dict(item.split('=', 1) for item in line.split()[2:])
        key = '/'.join(row[name] for name in ('update', 'retention', 'workers'))
        runs = raw.setdefault(key, {}).setdefault(row['build'], {})
        assert row['round'] not in runs
        runs[row['round']] = row
    assert len(raw) == 18
    summary = {}
    for key, builds in raw.items():
        assert set(builds) == {'baseline', 'candidate'}
        for runs in builds.values():
            assert set(runs) == set('12345')
        for name in ('mean', 'abs_error', 'between_se', 'bulk_ess', 'chains'):
            assert len({row[name] for runs in builds.values() for row in runs.values()}) == 1, key
        item = {}
        for metric in ('wall_s', 'peak_kib', 'ess_s', 'draws_s'):
            medians = {label: statistics.median(float(row[metric]) for row in runs.values())
                       for label, runs in builds.items()}
            item[metric] = {**medians, 'ratio': medians['candidate'] / medians['baseline']}
        item['target'] = builds['candidate']['1']['target_cost_s'] != 'unmet'
        summary[key] = item
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline', type=Path, help='frozen four-package source with the H03 driver')
    parser.add_argument('--candidate', type=Path, default=ROOT)
    parser.add_argument('--build-only', action='store_true')
    args = parser.parse_args()
    folder = ROOT / 'target/scamper-upgrade/h03'
    folder.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=folder, prefix='bench-')).resolve()
    print(work, flush=True)
    # Cargo can reuse workspace-relative artifacts across distinct source trees.
    # Isolate both sides even when a later run selects different snapshots.
    env = dict(os.environ, TMPDIR=str(work), CARGO_TARGET_DIR=str(work / 'build'),
               CARGO_BUILD_BUILD_DIR=str(work / 'build'), RAYON_NUM_THREADS='4', H03_LABEL='candidate')
    if hasattr(os, 'sched_getaffinity'):
        cpus = sorted(os.sched_getaffinity(0))[-4:]
        if len(cpus) < 4:
            raise RuntimeError('four available logical CPUs required')
        os.sched_setaffinity(0, cpus)
    with (work / 'build.log').open('x') as log:
        print('cpus', os.sched_getaffinity(0), file=log)
        subprocess.run(['rustc', '-vV'], stdout=log, check=True, env=env)
        old = build(args.baseline.resolve(), env, log)
        saved = work / 'baseline'
        os.link(old, saved)
        env['CARGO_TARGET_DIR'] = env['CARGO_BUILD_BUILD_DIR'] = str(work / 'build-candidate')
        candidate = build(args.candidate.resolve(), env, log)
        env['H03_BASELINE'] = str(saved)
        try:
            if args.build_only:
                return
            for index in range(2):
                path = work / f'rounds-{index}.log'
                with path.open('x') as output:
                    subprocess.run([candidate], env=env, cwd=work, stdout=output, stderr=log, check=True)
                summary = compare(path)
                (work / f'summary-{index}.json').write_text(json.dumps(summary, indent=2))
                slow = [k for k, s in summary.items() if max(s[m]['ratio'] for m in ('wall_s', 'peak_kib')) > 1.1]
                print('pairs', len(summary), 'over_10_percent', slow, flush=True)
                if not slow:
                    break
        finally:
            saved.unlink()


if __name__ == '__main__':
    main()
