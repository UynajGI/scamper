#!/usr/bin/env python3
"""Run native workspace tests from the root. TEST_JOBS sets parallel binaries."""
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
import time


def discover(args):
    cmd = ['cargo', 'test', '--no-run', '--message-format=json-render-diagnostics', *args]
    targets = {}
    linked = {}
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as build:
        for line in build.stdout:
            msg = json.loads(line)
            if msg['reason'] == 'build-script-executed':
                for path in msg['linked_paths']:
                    linked[path.split('=', 1)[-1]] = None
            elif (msg['reason'] == 'compiler-artifact' and msg['profile']['test']
                  and msg['executable']):
                exe = Path(msg['executable'])
                root = Path(msg['manifest_path']).parent
                target = msg['target']
                label = f"{root.name} {target['kind'][0]} {target['name']}"
                targets[exe] = (root, label)
    if build.returncode:
        raise SystemExit(build.returncode)
    if not targets:
        raise SystemExit('cargo produced no test executables')
    return targets, list(linked)


def positive(name, default):
    value = int(os.environ.get(name, default))
    if value < 1:
        raise SystemExit(f'{name} must be positive')
    return value


def budget(count):
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    # Each process shares one global Rayon pool across its libtest threads.
    rayon = int(os.environ.get('RAYON_NUM_THREADS', 1)) or cpus
    if rayon < 0:
        raise SystemExit('RAYON_NUM_THREADS must be nonnegative')
    inner = positive('RUST_TEST_THREADS', 1)
    default = min(8, max(1, cpus // (inner + rayon)))
    jobs = min(count, positive('TEST_JOBS', default))
    per_job = max(1, cpus // jobs)
    env = os.environ.copy()
    if 'RAYON_NUM_THREADS' not in env:
        rayon = max(1, min(4, per_job // 2, per_job - inner))
        env['RAYON_NUM_THREADS'] = str(rayon)
    env.setdefault('RUST_TEST_THREADS', str(min(8, max(1, per_job - rayon))))
    return jobs, env


def run(exe, root, env, test_args):
    start = time.monotonic()
    try:
        result = subprocess.run([exe, *test_args], cwd=root, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        return result.returncode, result.stdout, time.monotonic() - start
    except OSError as error:
        return 1, str(error).encode(), time.monotonic() - start


def main(args):
    split = args.index('--') if '--' in args else len(args)
    args, test_args = args[:split], args[split + 1:]
    started = time.monotonic()
    targets, linked = discover(args)
    built = time.monotonic()
    print(f'build={built - started:.2f}s binaries={len(targets)}', flush=True)
    timings = {}
    jobs, env = budget(len(targets))
    print(f"jobs={jobs} RUST_TEST_THREADS={env['RUST_TEST_THREADS']} "
          f"RAYON_NUM_THREADS={env['RAYON_NUM_THREADS']}", flush=True)

    # Cargo runs native tests with the profile, deps and toolchain libraries.
    libdir = subprocess.check_output(['rustc', '--print', 'target-libdir'], text=True).strip()
    key = 'DYLD_FALLBACK_LIBRARY_PATH' if sys.platform == 'darwin' else 'LD_LIBRARY_PATH'
    paths = [*linked, libdir]
    if env.get(key):
        paths.append(env[key])

    # Small literature benchmarks can take much longer than large test suites.
    slow = {'scale_afqmc_literature', 'scale_fft_dqmc_literature', 'suite',
            'fermion_fft_coupled', 'worm_long_range', 'scale_fermion_fft'}

    def priority(exe):
        try:
            return exe.name.split('-')[0] in slow, exe.stat().st_size
        except OSError:
            return False, 0  # Report launch errors alongside other failures.

    order = sorted(targets, key=priority, reverse=True)
    failures = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {}
        for exe in order:
            root, label = targets[exe]
            deps = exe.parent
            libs = os.pathsep.join([str(deps), str(deps.parent), *paths])
            future = pool.submit(run, exe, root, {**env, key: libs}, test_args)
            pending[future] = label
        for future in as_completed(pending):
            label = pending.pop(future)
            code, output, elapsed = future.result()
            timings[label] = round(elapsed, 3)
            print(f'=== {label} ({elapsed:.2f}s, exit {code}) ===', flush=True)
            sys.stdout.buffer.write(output + b'\n')
            sys.stdout.buffer.flush()
            if code:
                failures.append(label)

    native_done = time.monotonic()
    selectors = {'--lib', '--test', '--tests', '--bin', '--bins', '--example', '--examples',
                 '--bench', '--benches', '--all-targets'}
    if not any(arg.split('=')[0] in selectors for arg in args):
        cmd = ['cargo', 'test', '--doc', *args]
        if '--no-fail-fast' not in args:
            cmd.append('--no-fail-fast')
        if test_args:
            cmd.extend(['--', *test_args])
        if subprocess.run(cmd, env=env).returncode:
            failures.append('doctests')
    finished = time.monotonic()
    print(f'native={native_done - built:.2f}s doctest={finished - native_done:.2f}s '
          f'total={finished - started:.2f}s', flush=True)
    directory = Path(os.environ.get('CARGO_TARGET_DIR', 'target')) / 'timings'
    directory.mkdir(parents=True, exist_ok=True)
    record = dict(args=args, filters=test_args, jobs=jobs, build=round(built - started, 3),
                  native=round(native_done - built, 3), doctest=round(finished - native_done, 3),
                  binaries=timings, failures=failures)
    with (directory / 'tests.jsonl').open('a') as log:
        log.write(json.dumps(dict(timestamp=time.time(), **record)) + '\n')
    if failures:
        print('Failed:', ', '.join(failures), file=sys.stderr)
    return int(bool(failures))


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
