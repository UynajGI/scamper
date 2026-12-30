#!/usr/bin/env python3
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import time


ROOT = Path(os.environ.get('CARGO_TARGET_DIR', 'target')).resolve() / 'regression'
QUICK = ROOT / 'selection'
PRODUCTION = ['-p', 'carlo-rs', '-p', 'cmc-rs', '-p', 'qmc-rs', '-p', 'scamper']
MODES = {'fast': ['--profile', 'test-fast'], 'all': ['--profile', 'test-fast', '--all-features'],
         'release': ['--release', '--all-features'], 'long': ['--release', '--all-features']}


def command(mode, selection):
    if any(arg.split('=')[0] in ('--target-dir', '--config', '--manifest-path', '--profile',
                                 '--release', '--') for arg in selection):
        sys.exit('Expected Cargo package and target selectors only')
    scope = selection or (PRODUCTION if mode == 'release' else ['--workspace'])
    if mode == 'long':
        return ['cargo', 'test', '--locked', '--no-fail-fast', *MODES[mode], *scope,
                '--', '--ignored', '--nocapture']
    return [sys.executable, '.github/scripts/test-parallel.py', '--locked', *MODES[mode], *scope]


def sources():
    paths = ['Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml', 'README.md', 'LICENSE',
             '.cargo', '.github/scripts', 'Carlo.rs', 'CMC.rs', 'QMC.rs', 'StatMC.rs', 'scamper']
    files = subprocess.check_output(['git', 'ls-files', '-z', '--cached', '--others',
                                     '--exclude-standard', '--', *paths])
    for name in sorted(set(files.split(b'\0')) - {b''}):
        path = Path(os.fsdecode(name))
        if path.is_symlink():
            sys.exit(f'Cannot isolate symlink {path}')
        if path.is_file():
            yield path, path.read_bytes()


def fingerprint(dest=None):
    digest = hashlib.sha256()
    times = dest.parents[2] / 'snapshot-times.json' if dest else None
    previous = json.loads(times.read_text()) if dest and times.is_file() else {}
    current = {}
    for path, data in sources():
        checksum = hashlib.sha256(data).digest()
        digest.update(os.fsencode(path) + b'\0' + checksum)
        if dest:
            out = dest / path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            shutil.copymode(path, out)
            # Preserve Cargo freshness only for byte-identical files at the same path.
            old_hash, mtime = previous.get(str(path), (None, None))
            if old_hash == checksum.hex():
                os.utime(out, ns=(mtime, mtime))
            current[str(path)] = (checksum.hex(), out.stat().st_mtime_ns)
    if dest:
        tmp = times.with_suffix('.tmp')
        tmp.write_text(json.dumps(current))
        tmp.replace(times)
    return digest.hexdigest()


def save(run, data):
    tmp = run / 'status.tmp'
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(run / 'status.json')


def worker(run, lock):
    data = json.loads((run / 'status.json').read_text())
    start = time.monotonic()
    code = 1
    source = run / 'source'
    stable = run.parent.parent / 'workspace'
    try:
        os.nice(10)
        if hasattr(os, 'sched_getaffinity'):
            cpus = sorted(os.sched_getaffinity(0))
            limit = max(1, min(12, len(cpus) // 3))
            pool = cpus[-limit:]
            split = max(1, len(pool) // 2)
            pool = pool[:split] if data['mode'] == 'changed' else pool[split:] or pool
            limit = len(pool)
            os.sched_setaffinity(0, pool)
            os.environ['CARGO_BUILD_JOBS'] = str(min(limit, int(os.environ.get('CARGO_BUILD_JOBS', '6'))))
        if not stable.exists():
            source = source.rename(stable)
        for cmd in data['commands']:
            print(shlex.join(cmd), flush=True)
            code = subprocess.call(cmd, cwd=source, pass_fds=(lock,))
            if code:
                break
        baseline = run / 'baseline.json'
        if not code and baseline.exists():
            code = 1
            advance = runpy.run_path(str(source / '.github/scripts/test-changed.py'))['advance']
            if advance(json.loads(baseline.read_text())):
                code = 0
    finally:
        data.update(state='failed' if code else 'passed', exit_code=code,
                    seconds=round(time.monotonic() - start, 2))
        save(run, data)
        (run / 'baseline.json').unlink(missing_ok=True)
        shutil.rmtree(source)
    return code


def launch(root, mode, selection, lock):
    baseline = None
    if mode == 'changed':
        initial = fingerprint()
        prepare = runpy.run_path('.github/scripts/test-changed.py')['prepare']
        commands, baseline = prepare(selection)
        if not commands:
            return 0
    else:
        commands = [command(mode, selection)]
    run = root / 'runs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    run.mkdir(parents=True)
    env = os.environ.copy()
    env['CARGO_TARGET_DIR'] = str(root / 'build')
    env['CARGO_BUILD_BUILD_DIR'] = str(root / 'build')
    for key, value in [('OPENBLAS_NUM_THREADS', '1'), ('OMP_NUM_THREADS', '1')]:
        env.setdefault(key, value)
    try:
        stamp = fingerprint(run / 'source')
        if (mode == 'changed' and initial != stamp) or fingerprint() != stamp:
            sys.exit('Source changed while taking snapshot. Retry when edits have finished.')
        if baseline:
            (run / 'baseline.json').write_text(json.dumps(baseline))
        data = dict(state='running', command=commands[0], commands=commands,
                    source=stamp, target=env['CARGO_TARGET_DIR'],
                    started=time.time(), mode=mode)
        save(run, data)
        with (run / 'run.log').open('wb') as log:
            script = run / 'source/.github/scripts/test-background.py'
            proc = subprocess.Popen([sys.executable, script, '_worker', str(run), str(lock)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True,
                                    pass_fds=(lock,))
    except BaseException:
        shutil.rmtree(run)
        raise
    print(f'{run.name} pid={proc.pid} source={stamp[:12]}\n{run}/run.log')
    return 0


def progress(run):
    result = re.compile(rb'^test result: \S+ (\d+) passed; (\d+) failed; (\d+) ignored;')
    passed = failed = ignored = completed = 0
    last = b''
    log = run / 'run.log'
    if not log.is_file():
        return
    with log.open('rb') as stream:
        for line in stream:
            if line.strip():
                last = line.strip()
            if match := result.match(line):
                completed += 1
                passed += int(match[1])
                failed += int(match[2])
                ignored += int(match[3])
    print(f'completed={completed} passed={passed} failed={failed} ignored={ignored}')
    if last:
        print(last[:200].decode(errors='replace'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=[*MODES, 'changed', 'status', 'wait'])
    parser.add_argument('args', nargs=argparse.REMAINDER)
    options = parser.parse_args()
    root = QUICK if options.mode == 'changed' else ROOT
    inspect = options.mode in ('status', 'wait')
    if inspect:
        history = [path.parent for directory in (ROOT, QUICK)
                   for path in directory.glob('runs/*/status.json')]
        if not history:
            sys.exit('No regression recorded')
        if options.args:
            history = [run for run in history if [run.name] == options.args]
            if not history:
                sys.exit('Unknown regression ID')
        run = max(history, key=lambda item: item.name)
        root = run.parent.parent
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            busy = False
        except BlockingIOError:
            busy = True
        if not inspect:
            if busy:
                sys.exit('Regression already running. Use just test-status.')
            return launch(root, options.mode, options.args, lock.fileno())
        runs = sorted(path.parent for path in root.glob('runs/*/status.json'))
        data = json.loads((run / 'status.json').read_text())
        if options.mode == 'wait' and busy and run == runs[-1]:
            fcntl.flock(lock, fcntl.LOCK_SH)
            busy = False
            data = json.loads((run / 'status.json').read_text())
        if data['state'] == 'running' and (not busy or run != runs[-1]):
            data['state'] = 'interrupted'
        fcntl.flock(lock, fcntl.LOCK_UN)
        elapsed = data.get('seconds', round(time.time() - data.get('started', time.time())))
        print(f'{run.name} {data["state"]} {elapsed}s exit={data.get("exit_code", "-")}')
        print(shlex.join(data['command']))
        print(f'{run}/run.log')
        progress(run)
        stale = fingerprint() != data['source']
        if stale:
            print('Working tree differs from tested snapshot')
        return int(data['state'] in ('failed', 'interrupted') or (options.mode == 'wait' and stale))


if __name__ == '__main__':
    if sys.argv[1:2] == ['_worker']:
        sys.exit(worker(Path(sys.argv[2]), int(sys.argv[3])))
    sys.exit(main())
