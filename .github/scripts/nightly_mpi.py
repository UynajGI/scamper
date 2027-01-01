"""Single-node compute MPI matrix for qmc-nightly.py; one libtest per rank."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def binary(cargo, crate, target):
    command = cargo + ['-p', crate, '--test', target, '--no-run',
                       '--message-format=json-render-diagnostics']
    reports = subprocess.check_output(command, text=True)
    executable, = [row['executable'] for row in map(json.loads, reports.splitlines())
                   if row.get('executable') and row['target']['name'] == target]
    return executable


def rank_process(directory, program, *args):
    # mpirun can interleave even fragments of lines. Keep evidence per rank.
    rank = int(next(os.environ[key] for key in ('OMPI_COMM_WORLD_RANK', 'PMI_RANK', 'PMIX_RANK')
                    if key in os.environ))
    with (Path(directory) / f'{rank}.log').open('xb') as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        os.execv(program, [program, *args])


def verify(output, name, rank, size, stage, dual):
    who = f'{rank}/{size}'
    cuda = f'Some({rank})' if dual and rank < 2 else 'None'
    if stage == 'placement':
        marker = f'logical shard rank {who} verified'
    elif name == 'ordered_windows_restart':
        cursor = 'start=3 next=16' if stage == 'prefix' else 'start=16 next=36'
        marker = f'ordered rank {who} cuda={cuda} evaluated='
        marker = re.escape(marker) + r'[1-9][0-9]* ' + cursor
    else:
        end = 4 if stage == 'prefix' else 11
        marker = re.escape(f'checkpoint rank {who} cuda={cuda} end={end}')
    if (f'test {name} ...' not in output
            or output.count('test result: ok. 1 passed; 0 failed;') != 1
            or len(re.findall(marker + '$', output, re.MULTILINE)) != 1):
        raise RuntimeError(f'{name} {stage}: missing or incorrect rank {who} result')


def run_case(launcher, program, target, name, directory, dual):
    env = os.environ.copy()
    for key in ('CARLO_BATCH_CHECKPOINT', 'CARLO_RESUME', 'CARLO_BATCH_DUAL'):
        env.pop(key, None)
    if dual:
        env['CARLO_BATCH_DUAL'] = '1'
    else:
        env.pop('CARLO_CUDA_WORKER', None)
        env['CUDA_VISIBLE_DEVICES'] = ''
    checkpoint = directory / 'checkpoint'
    stages = [('prefix', 2), ('resume', 4)]
    if target == 'compute_placement':
        stages = [('placement', 4)]
    for stage, size in stages:
        if stage == 'prefix':
            env['CARLO_BATCH_CHECKPOINT'] = str(checkpoint)
        elif stage == 'resume':
            if not checkpoint.is_file() or not checkpoint.stat().st_size:
                raise RuntimeError(f'{name}: prefix did not write {checkpoint}')
            # Carlo auto-detects its saved cursor; CMC and QMC require this flag.
            if name == 'mpi_checkpoint_restart':
                env['CARLO_RESUME'] = '1'
        logs = directory / stage
        logs.mkdir()
        command = [*launcher, '-np', str(size), sys.executable, str(Path(__file__).resolve()),
                   str(logs), program, '--ignored', '--exact', name, '--nocapture',
                   '--format', 'pretty', '--color', 'never', '--test-threads=1']
        print(f'{name} {stage} np={size} dual={dual}', flush=True)
        result = subprocess.run(command, env=env, timeout=180)
        outputs = {path.name: path.read_text(encoding='utf-8') for path in logs.glob('*.log')}
        for filename, output in sorted(outputs.items()):
            print(filename, output, flush=True)
        result.check_returncode()
        if set(outputs) != {f'{rank}.log' for rank in range(size)}:
            raise RuntimeError(f'{name} {stage}: expected {size} rank logs, got {list(outputs)}')
        for rank in range(size):
            verify(outputs[f'{rank}.log'], name, rank, size, stage, dual)


def run_matrix(cargo, targets, dual):
    launcher = ['mpirun']
    version = subprocess.check_output(launcher + ['--version'], text=True)
    if 'Open MPI' in version or 'OpenRTE' in version:
        launcher.append('--oversubscribe')
    for (crate, target), names in targets.items():
        program = binary(cargo, crate, target)
        for name in names:
            with tempfile.TemporaryDirectory(prefix=f'{crate}-{target}-') as directory:
                print(crate, target, directory, flush=True)
                run_case(launcher, program, target, name, Path(directory).resolve(), dual)


if __name__ == '__main__':
    rank_process(*sys.argv[1:])
