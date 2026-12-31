#!/usr/bin/env python3
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]


def binary(features, log):
    cmd = ['cargo', 'test', '--locked', '--no-run', '-p', 'carlo-rs', '--features', features,
           '--test', 'upgrade_h02', '--message-format=json-render-diagnostics']
    result = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=log, text=True, check=True)
    reports = [json.loads(line) for line in result.stdout.splitlines()]
    executable, = [row['executable'] for row in reports if row.get('executable')
                   and row['target']['name'] == 'upgrade_h02']
    return executable


def launch(launcher, program, features, path, original, count, stage, log):
    test = 'distributed::' + stage
    env = dict(os.environ, H02_ORIGINAL_NP=str(original), H02_NP=str(count), H02_ROOT=str(path))
    command = [*launcher, '-np', str(count), sys.executable, str(Path(__file__).resolve()),
               stage, program, '--ignored', '--exact', test, '--nocapture', '--test-threads=1']
    print(features, original, command, file=log, flush=True)
    result = subprocess.run(command, env=env, cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=120)
    print(result.stdout, file=log, flush=True)
    result.check_returncode()
    for rank in range(count):
        output = (path / f'{stage}-{rank}.log').read_text(encoding='utf-8')
        if test not in output or output.count('test result: ok. 1 passed; 0 failed;') != 1:
            raise RuntimeError(f'{test} did not run once on rank {rank}, see {path}')
    print('PASS', features, original, count, stage, file=log, flush=True)


def main():
    launcher = ['mpirun']
    version = subprocess.check_output(['mpirun', '--version'], text=True)
    if 'Open MPI' in version or 'OpenRTE' in version:
        launcher.append('--oversubscribe')
    parent = ROOT / 'target/scamper-upgrade/h02'
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=parent, prefix='matrix-')).resolve()
    print(root, flush=True)
    with (root / 'run.log').open('x', encoding='utf-8') as log:
        print(version, file=log)
        for features in ('mpi', 'mpi,hdf5'):
            program = binary(features, log)
            for size in (1, 2, 4):
                path = root / features / str(size)
                path.mkdir(parents=True)
                for stage in ('prefix', 'reject_resize', 'resume', 'conflict', 'propagate_failure'):
                    count = (1 if size == 4 else size * 2) if stage == 'reject_resize' else size
                    launch(launcher, program, features, path, size, count, stage, log)
                print(f'{features} ranks={size} passed=5', flush=True)


def rank_process(stage, program, *args):
    rank = int(next(os.environ[key] for key in ('OMPI_COMM_WORLD_RANK', 'PMI_RANK', 'PMIX_RANK')
                    if key in os.environ))
    path = Path(os.environ['H02_ROOT']) / f'{stage}-{rank}.log'
    with path.open('xb') as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        os.execv(program, [program, *args])


if __name__ == '__main__':
    if len(sys.argv) == 1:
        main()
    else:
        rank_process(*sys.argv[1:])
