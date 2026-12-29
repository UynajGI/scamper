#!/usr/bin/env python3
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time


ROOT = Path(os.environ.get('CARGO_TARGET_DIR', 'target')).resolve() / 'regression'
RUNS = ROOT / 'runs'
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
    for path, data in sources():
        digest.update(os.fsencode(path) + b'\0' + hashlib.sha256(data).digest())
        if dest:
            out = dest / path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            shutil.copymode(path, out)
    return digest.hexdigest()


def save(run, data):
    tmp = run / 'status.tmp'
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(run / 'status.json')


def worker(run, lock):
    data = json.loads((run / 'status.json').read_text())
    start = time.monotonic()
    code = 1
    try:
        os.nice(10)
        print(shlex.join(data['command']), flush=True)
        code = subprocess.call(data['command'], cwd=run / 'source', pass_fds=(lock,))
    finally:
        data.update(state='failed' if code else 'passed', exit_code=code,
                    seconds=round(time.monotonic() - start, 2))
        save(run, data)
        shutil.rmtree(run / 'source')
    return code


def launch(mode, selection, lock):
    cmd = command(mode, selection)
    run = RUNS / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    run.mkdir(parents=True)
    env = os.environ.copy()
    env['CARGO_TARGET_DIR'] = str(ROOT / 'build')
    env['CARGO_BUILD_BUILD_DIR'] = str(ROOT / 'build')
    for key, value in [('TEST_JOBS', '4'), ('RUST_TEST_THREADS', '4'), ('RAYON_NUM_THREADS', '4'),
                       ('OPENBLAS_NUM_THREADS', '1'), ('OMP_NUM_THREADS', '1')]:
        env.setdefault(key, value)
    try:
        stamp = fingerprint(run / 'source')
        if fingerprint() != stamp:
            sys.exit('Source changed while taking snapshot. Retry when edits have finished.')
        data = dict(state='running', command=cmd, source=stamp, target=env['CARGO_TARGET_DIR'])
        save(run, data)
        with (run / 'run.log').open('wb') as log:
            proc = subprocess.Popen([sys.executable, __file__, '_worker', str(run), str(lock)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True,
                                    pass_fds=(lock,))
    except BaseException:
        shutil.rmtree(run)
        raise
    print(f'{run.name} pid={proc.pid} source={stamp[:12]}\n{run}/run.log')
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=[*MODES, 'status'])
    parser.add_argument('args', nargs=argparse.REMAINDER)
    options = parser.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            busy = False
        except BlockingIOError:
            busy = True
        if options.mode != 'status':
            if busy:
                sys.exit('Regression already running. Use just test-status.')
            return launch(options.mode, options.args, lock.fileno())
        runs = sorted(path.parent for path in RUNS.glob('*/status.json'))
        if not runs:
            sys.exit('No regression recorded')
        run = runs[-1]
        if options.args:
            run = RUNS / options.args[0]
            if len(options.args) != 1 or run not in runs:
                sys.exit('Unknown regression ID')
        data = json.loads((run / 'status.json').read_text())
        if data['state'] == 'running' and (not busy or run != runs[-1]):
            data['state'] = 'interrupted'
        print(f'{run.name} {data["state"]} {data.get("seconds", "-")}s exit={data.get("exit_code", "-")}')
        print(shlex.join(data['command']))
        print(f'{run}/run.log')
        if fingerprint() != data['source']:
            print('Working tree differs from tested snapshot')
        return int(data['state'] in ('failed', 'interrupted'))


if __name__ == '__main__':
    if sys.argv[1:2] == ['_worker']:
        sys.exit(worker(Path(sys.argv[2]), int(sys.argv[3])))
    sys.exit(main())
