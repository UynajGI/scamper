"""Run from the workspace root. External comparisons require trusted local inputs.

list-devices prints the manifest without probing hardware. GPU groups require an
explicit CUDA_VISIBLE_DEVICES allocation and an absolute CARLO_CUDA_WORKER built
with CARLO_RESIDENT and CARLO_SOLVER. gpu-single also requires NumPy and CUDA
CuPy available to python3 -I. mpi-dual uses both GPUs on one MPI node.
"""
import argparse
from collections import Counter, defaultdict
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile


CARGO = ['cargo', 'test', '--locked', '--release', '--all-features']
CARLO, CMC, QMC = 'carlo-rs', 'cmc-rs', 'qmc-rs'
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
# Each route is keyed by package and integration target, not just libtest name.
# In particular, BOTH checkpoint binaries export mpi_checkpoint_restart.
SINGLE = {
    (CARLO, 'compute_components'): ['components_single_device'],
    (CARLO, 'compute_dense'): ['cuda_cupy_resident_products'],
    (CARLO, 'compute_factor'): ['factor_single_device'],
    (CARLO, 'compute_native'): ['native_single_device'],
    (CARLO, 'compute_programs'): ['programs_single_device'],
    (CARLO, 'compute_resident'): ['resident_single_device'],
    (CARLO, 'compute_solver'): ['solver_single_device'],
    (CARLO, 'compute_transforms'): ['transforms_single_device'],
    (CMC, 'compute_classical'): ['classical_single_device'],
    (CMC, 'compute_cmc'): ['overlap_single_device'],
    (CMC, 'compute_colors'): ['colors_single_device'],
    (QMC, 'compute_measurements'): ['measurements_single_device'],
    (QMC, 'compute_qmc'): ['weighted_sr_single_device'],
    (QMC, 'compute_quantum'): ['quantum_single_device'],
}
DUAL = {
    (CARLO, 'compute_fleet'): ['fleet_dual_device'],
    (CMC, 'compute_ensembles'): ['ensembles_dual_device'],
    (QMC, 'compute_walkers'): ['walkers_dual_device'],
}
LAVAPIPE = {
    (CARLO, 'compute_dense'): ['lavapipe_f64_is_not_a_hardware_adapter'],
    (CARLO, 'compute_hybrid'): ['cpu_and_lavapipe_share_one_ordered_cursor'],
    (CARLO, 'compute_words'): ['lavapipe_runs_wgsl_in_chunks_and_never_claims_hardware'],
    (CMC, 'compute_lattice'): ['lavapipe_packed_bonds_match_all_unpacked_replicas'],
    (QMC, 'compute_qmc'): ['weighted_sr_projects_on_lavapipe_and_checks_the_cpu_residual',
                               'zero_force_does_not_mask_an_unavailable_explicit_backend'],
}
DEVICES = {'gpu-single': SINGLE, 'gpu-dual': DUAL, 'lavapipe': LAVAPIPE}
# carlo-framework retains the existing np=1/2/4 matrix and H02 launcher.
MPI_SUITE = [
    'mpi_backend_distributed::mpi_backend_distributed_suite',
    'mpi_test::mpi_tests::mpi_backend_smoke_suite',
    'mpi_distributed::distributed_tests::dynamic_scheduler_completes_and_merges_runs',
    'mpi_pt_dynamics::pt_exchange_dynamics_suite',
    'mpi_pt_exchange::pt_exchange_completes_and_returns_results',
]
CHECKPOINTS = {
    (CARLO, 'compute_mpi_batch'): ['ordered_windows_restart'],
    (CMC, 'compute_ensembles'): ['mpi_checkpoint_restart'],
    (QMC, 'compute_walkers'): ['mpi_checkpoint_restart'],
}
PLACEMENT = {(CARLO, 'compute_placement'): [
    'logical_shards_collectively_reject_bad_layouts_and_recover',
]}
ROUTES = {
    **DEVICES,
    'upstream': {(QMC, target): names for target, names in UPSTREAM.items()},
    'replay': {(QMC, target): names for target, names in REPLAY.items()},
    'carlo-framework (mpirun)': {(CARLO, 'suite'): MPI_SUITE},
    'test-research-mpi.py': {(CARLO, 'upgrade_h02'): [
        'distributed::prefix', 'distributed::reject_resize', 'distributed::resume',
        'distributed::conflict', 'distributed::propagate_failure',
    ]},
    'mpi-compute': {**PLACEMENT, **CHECKPOINTS},
    'distributed_errors (parent)': {(CARLO, 'mpi_errors'): ['mpi_child']},
}
# These parents start mpiexec themselves. Never exclude them from CPU runs.
PARENTS = {
    (CARLO, 'mpi_errors'): ['distributed_errors'],
    (CMC, 'suite'): ['temporal_schedule::mpi_rejects_overflow_on_every_rank'],
    (QMC, 'adapter_errors'): ['distributed_proposal'],
}


def discover(args):
    out = subprocess.check_output(CARGO + args + ['--list'], text=True)
    return Counter(line[:-6] for line in out.splitlines() if line.endswith(': test'))


def run_targets(targets, ignored=False, package=QMC):
    for target, names in targets.items():
        args = ['-p', package, '--test', target, '--']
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


def inventory(routes, package=None):
    expected = defaultdict(list)
    for route, targets in routes.items():
        for (crate, target), names in targets.items():
            if package is None or crate == package:
                expected[crate, target].extend(names)
                for name in names:
                    print(f'Separate invocation required: {crate}/{target}::{name} -> {route}',
                          flush=True)
    return expected


def long_tests(scope, list_only):
    package = {'cmc': CMC, 'qmc': QMC, 'workspace': None}[scope]
    args = (['-p', package] if package else ['--workspace']) + ['--', '--ignored', '--exact']
    all_tests = discover(args)
    expected = inventory(ROUTES, package)
    excluded = Counter(name for names in expected.values() for name in names)
    parents = Counter()
    for (crate, target), names in PARENTS.items():
        if package is None or crate == package:
            expected[crate, target].extend(names)
            parents.update(names)
    for (crate, target), names in expected.items():
        filters = ['-p', crate, '--test', target, '--', '--ignored', '--exact']
        # Require a route for every ignored case in these dedicated binaries.
        if not target.startswith('compute_') and target != 'upgrade_h02':
            filters.extend(names)
        found = discover(filters)
        if found != Counter(names):
            raise SystemExit(f'Ignored tests changed in {crate}/{target}: {found} != {names}')
    # --exact applies to --skip too. One filter may remove several instances;
    # compare multiplicities, not sets, against the unfiltered discovery.
    for name in excluded:
        args += ['--skip', name]
    selected = discover(args)
    if not selected or selected + excluded != all_tests or parents - selected:
        raise SystemExit(f'Unexpected partition: removed={all_tests - selected}, '
                         f'added={selected - all_tests}, expected={excluded}, '
                         f'missing MPI parents={parents - selected}')
    print(f'{selected.total()} of {all_tests.total()} ignored tests selected', flush=True)
    if list_only:
        print('\n'.join(sorted(selected.elements())))
    else:
        subprocess.run(CARGO + ['--no-fail-fast'] + args + ['--nocapture'], check=True)


def require_cuda(count):
    mask = os.getenv('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(mask) != count or len(set(mask)) != count or not all(v.strip() for v in mask):
        raise SystemExit(f'Select exactly {count} distinct idle GPUs with CUDA_VISIBLE_DEVICES')
    worker = Path(os.getenv('CARLO_CUDA_WORKER', ''))
    if not worker.is_absolute() or not worker.is_file() or not os.access(worker, os.X_OK):
        raise SystemExit('Set CARLO_CUDA_WORKER to an absolute executable (resident + solver)')
    # Validate the actual driver view, not nvidia-smi's unmasked host inventory.
    # Distinct selectors (including MIG instances) can refer to the same card.
    driver = ctypes.CDLL('libcuda.so.1' if os.name != 'nt' else 'nvcuda.dll')
    visible = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(visible)) or visible.value != count:
        raise SystemExit(f'CUDA driver must expose exactly {count} usable GPUs')
    buses = set()
    for index in range(count):
        device = ctypes.c_int()
        bus = ctypes.create_string_buffer(32)
        if (driver.cuDeviceGet(ctypes.byref(device), index)
                or driver.cuDeviceGetPCIBusId(bus, len(bus), device)
                or not bus.value or bus.value in buses):
            raise SystemExit(f'Cannot verify a distinct physical GPU at ordinal {index}')
        buses.add(bus.value)
        print(f'CUDA ordinal {index}: {bus.value.decode()}', flush=True)


def run_devices(targets):
    for (crate, target), names in targets.items():
        run_targets({target: names}, ignored=True, package=crate)


def lavapipe():
    # Mesa packages use both lvp_icd.json and lvp_icd.<arch>.json.
    icds = sorted(Path('/usr/share/vulkan/icd.d').glob('lvp_icd*.json'))
    if len(icds) != 1:
        raise SystemExit(f'Expected one Mesa Lavapipe ICD, found {icds}')
    with tempfile.TemporaryDirectory(prefix='nightly-xdg-') as runtime:
        os.environ.update(VK_DRIVER_FILES=str(icds[0]), VK_ICD_FILENAMES=str(icds[0]),
                          WGPU_BACKEND='vulkan', XDG_RUNTIME_DIR=str(Path(runtime).resolve()))
        print(f'Lavapipe ICD: {icds[0]}', flush=True)
        summary = subprocess.check_output(['vulkaninfo', '--summary'], text=True)
        print(summary, flush=True)
        if 'llvmpipe' not in summary.lower() or 'PHYSICAL_DEVICE_TYPE_CPU' not in summary:
            raise SystemExit('Expected a Mesa software Vulkan CPU adapter')
        run_devices(LAVAPIPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=['controls', 'ground', 'upstream', 'replay',
                                          'cmc', 'qmc', 'workspace', 'list-cmc', 'list-qmc',
                                          'list-workspace', 'list-devices', *DEVICES,
                                          'mpi-compute', 'mpi-dual'])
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
    elif group == 'list-devices':
        inventory({**DEVICES, 'mpi-dual (optional GPU variant)': CHECKPOINTS})
    elif group == 'lavapipe':
        lavapipe()
    elif group in ('gpu-single', 'gpu-dual'):
        require_cuda(1 if group == 'gpu-single' else 2)
        run_devices(DEVICES[group])
    elif group in ('mpi-compute', 'mpi-dual'):
        from nightly_mpi import run_matrix
        dual = group == 'mpi-dual'
        if dual:
            require_cuda(2)
        run_matrix(CARGO, CHECKPOINTS if dual else ROUTES['mpi-compute'], dual)
    else:
        long_tests(group.removeprefix('list-'), group.startswith('list-'))


if __name__ == '__main__':
    main()
