"""Run from the workspace root. External comparisons require trusted local inputs."""
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess


CARGO = ['cargo', 'test', '--locked', '--release', '--all-features']
QMC = ['-p', 'qmc-rs']
UPSTREAM = {
    'analysis_deac': ['upstream_holstein_bins'],
    'auxiliary_upstream': ['smoqy_optical'],
    'electronic_structure': ['convergence::molecular_files', 'convergence::repeat_molecules',
                             'upstream::ipie_seed7'],
    'fciqmc': ['rimu_integer_columns_on_independent_hubbard_matrix'],
}
REPLAY = {'r0': ['default_resume::legacy_samples']}
CONTROLS = {
    'analysis_deac': ['generated_holstein_bins'],
    'auxiliary_upstream': ['optical_three_slice_action_and_hopping'],
    'electronic_structure': ['convergence::generated_dimer_windows',
                             'upstream::nonorthogonal_cholesky_energy'],
    'fciqmc': ['hubbard_ring_matches_independent_ed_and_controls_population',
               'upstream_population_curves'],
    'r0': ['default_resume::generated_replay_v1'],
}
GROUND = {'scale_afqmc_literature': [
    'four_by_four_afqmc_literature_benchmark', 'paired_staggered_trial_four_site_ed',
    'four_site_small_population_long_window_negative_control', 'four_site_phase_ed',
]}
# Five single-initialization suites run under mpirun in carlo-framework.
# distributed_errors starts mpi_child itself, just as distributed_proposal
# starts its own workers. Both parent tests must run in workspace-ignored.
MPI = [
    'mpi_backend_distributed::mpi_backend_distributed_suite',
    'mpi_test::mpi_tests::mpi_backend_smoke_suite',
    'mpi_distributed::distributed_tests::dynamic_scheduler_completes_and_merges_runs',
    'mpi_pt_dynamics::pt_exchange_dynamics_suite',
    'mpi_pt_exchange::pt_exchange_completes_and_returns_results',
    'mpi_child',
]


def discover(args):
    out = subprocess.check_output(CARGO + args + ['--list'], text=True)
    return Counter(line[:-6] for line in out.splitlines() if line.endswith(': test'))


def run_targets(targets, ignored=False):
    for target, names in targets.items():
        args = QMC + ['--test', target, '--']
        if ignored:
            args += ['--ignored']
        if target not in GROUND:
            args += ['--exact', *names]
        # Cargo succeeds even when a filter matches nothing. Check actual passes,
        # including normal/ignored classification, and keep the whole ground suite.
        # In serial mode, uncaptured diagnostics split the test name from its status.
        result = subprocess.run(CARGO + args + ['--show-output', '--format', 'pretty'],
                                stdout=subprocess.PIPE, text=True)
        print(result.stdout, flush=True)
        result.check_returncode()
        for name in names:
            if f'test {name} ... ok' not in result.stdout.splitlines():
                raise SystemExit(f'{target}::{name} did not pass or was not discovered')


def long_tests(workspace, list_only):
    args = (['--workspace'] if workspace else QMC) + ['--', '--ignored', '--exact']
    external = {**UPSTREAM, **REPLAY}
    excluded = [name for group in external.values() for name in group]
    if workspace:
        excluded += MPI
    all_tests = discover(args)
    for target, names in external.items():
        found = discover(QMC + ['--test', target, '--', '--ignored', '--exact', *names])
        if found != Counter(names):
            raise SystemExit(f'External tests changed in {target}: {found} != {names}')
    for name in excluded:
        print(f'Separate invocation required: {name}', flush=True)
        args += ['--skip', name]
    selected = discover(args)
    if not selected or selected + Counter(excluded) != all_tests:
        raise SystemExit(f'Unexpected partition: {all_tests - selected}, {selected - all_tests}')
    print(f'{selected.total()} of {all_tests.total()} ignored tests selected', flush=True)
    if list_only:
        print('\n'.join(sorted(selected.elements())))
    else:
        subprocess.run(CARGO + ['--no-fail-fast'] + args + ['--nocapture'], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=['controls', 'ground', 'upstream', 'replay',
                                          'qmc', 'workspace', 'list-qmc', 'list-workspace'])
    group = parser.parse_args().group
    if group == 'upstream':
        if not os.getenv('QMC_REFERENCE_ROOT'):
            parser.error('set QMC_REFERENCE_ROOT to the directory of trusted checkouts')
        root = Path(os.environ['QMC_REFERENCE_ROOT']).resolve(strict=True)
        os.environ['QMC_REFERENCE_ROOT'] = str(root)
        ipie = Path(os.environ.get('IPIE_ROOT', root / 'ipie'))
        os.environ['IPIE_ROOT'] = str(ipie.resolve(strict=True))
        run_targets(UPSTREAM, ignored=True)
    elif group == 'replay':
        if not os.getenv('QMC_REPLAY_FIXTURES'):
            parser.error('set QMC_REPLAY_FIXTURES to the original replay-v1 writer prefix')
        # Cargo runs integration tests from the package directory.
        prefix = Path(os.environ['QMC_REPLAY_FIXTURES'])
        os.environ['QMC_REPLAY_FIXTURES'] = str(prefix.absolute())
        run_targets(REPLAY, ignored=True)
    elif group == 'ground':
        run_targets(GROUND)
    elif group == 'controls':
        run_targets(CONTROLS)
    else:
        long_tests(group.endswith('workspace'), group.startswith('list-'))


if __name__ == '__main__':
    main()
