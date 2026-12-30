#!/usr/bin/env python3
"""Check changed workspace targets, then run their native tests from the root."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tomllib


# Paths relative to QMC.rs/src. Include unit tests even for narrow selections.
QMC_TESTS = {
    'fermion/afqmc': 'suite afqmc_windows phase_projection electronic_structure input_validation',
    'fermion/dqmc': 'suite dqmc_thermal dqmc_canonical_fixed_field fermion_fft_coupled r0 input_validation',
    'fermion/dqmc_canonical': 'dqmc_canonical_fixed_field dqmc_thermal',
    'fermion/fft': 'fermion_fft_coupled fermion_fft_reporting fermion_fft_strict',
    'fermion/auxiliary': 'auxiliary_fields auxiliary_projected auxiliary_upstream',
    'fermion/projector': 'fermion_projector',
    'lattice/sse': 'suite sse_bond_matrix adapters_lattice lattice_observables',
    'lattice/sse_heisenberg': 'suite sse_bond_matrix adapters_lattice scale_smoke',
    'lattice/sse_bond_matrix': 'suite sse_bond_matrix',
    'lattice/worm': 'suite worm_long_range adapters_lattice r0 scale_smoke',
    'lattice/pimc': 'suite continuum_worm',
    'impurity/fermionic/inchworm': 'suite r2b_inchworm r2b_matrix adapters_impurity',
    'impurity/inchworm': 'suite r2b_inchworm steady_inchworm_keldysh adapters_impurity',
    'impurity/fermionic/matrix_cthyb': 'suite r2b_matrix r2b_g4 kanamori_cthyb kanamori_matrix_trace',
    'impurity/two_particle': 'suite r2b_two_particle r2b_g4',
    'steady/keldysh': 'suite steady_inchworm_keldysh adapters_steady',
    'analysis/deac': 'analysis_deac',
    'analysis/resummation': 'analysis_resummation',
    'variational/electronic_structure': 'electronic_structure',
    'variational/kernel/fciqmc': 'fciqmc',
    'variational/kernel/fock_extensions': 'fock_extensions fciqmc',
}
SOURCE_FEATURES = {
    'Carlo.rs/src/backend/mpi': 'mpi',
    'Carlo.rs/src/output/hdf5': 'hdf5',
    'CMC.rs/src/percolation/network/io': 'io',
    'CMC.rs/src/percolation/temporal': 'temporal',
}
FEATURE = re.compile(r'feature\s*=\s*"([\w-]+)"')
MODULE = re.compile(r'^(?:#\[cfg\((.*)\)\]\s*)?#\[path\s*=\s*"([^"]+)"\]', re.M)


def changed(base):
    def git(*args):
        return subprocess.check_output(['git', *args])

    tree = git('rev-parse', '--verify', '--end-of-options', base + '^{tree}').strip().decode()
    # Disabling rename detection gives both the old and new paths, even across crates.
    names = git('diff', '--no-renames', '--name-only', '-z', tree, '--')
    names += git('ls-files', '--others', '--exclude-standard', '-z')
    return {Path(os.fsdecode(name)) for name in names.split(b'\0') if name}


def test_index(root):
    """Follow this workspace's explicit #[path] edges from Cargo's test roots."""
    owners = defaultdict(dict)

    def visit(path, target, features, release):
        if not path.is_file() or target in owners[path]:
            return
        text = path.read_text()
        for cfg in re.findall(r'^#!\[cfg\((.*)\)\]', text, re.M):
            features = features.union(FEATURE.findall(cfg))
            release |= 'not(debug_assertions)' in cfg
        owners[path][target] = features, release
        for cfg, child in MODULE.findall(text):
            visit(path.parent / child, target, features.union(FEATURE.findall(cfg)),
                  release or 'not(debug_assertions)' in cfg)

    for path in (root / 'tests').glob('*.rs'):
        # Cargo also discovers this helper as an empty executable.
        if path.name != 'zscore_seeds.rs':
            visit(path, path.stem, set(), False)
    # The external consumer copies these sources into a separate Cargo workspace.
    if root.name == 'scamper' and (root / 'tests/research_e2e.rs').is_file():
        for path in (root / 'tests/research').glob('*.rs'):
            owners[path]['research_e2e'] = set(), False
    return owners


def warn(message):
    print('warning:', message, file=sys.stderr)


def package(root, files):
    manifest = tomllib.loads((root / 'Cargo.toml').read_text())
    name = manifest['package']['name']
    owners = test_index(root) if any(p.parts[1] == 'tests' for p in files) else {}
    targets = set()
    release_targets = set()
    features = set()
    whole = unit = False
    extra = set()
    for path in sorted(files):
        relative = path.relative_to(root)
        if path in owners:
            for target, (required, gated) in owners[path].items():
                (release_targets if gated else targets).add(target)
                features.update(required)
        elif root.name == 'QMC.rs' and relative.parts[0] == 'src' and path.is_file():
            key = relative.relative_to('src').with_suffix('').as_posix()
            matches = next((tests for prefix, tests in QMC_TESTS.items()
                            if key == prefix or key.startswith(prefix + '/')), None)
            if matches:
                unit = True
                targets.update(matches.split())
            else:
                whole = True
        else:
            whole = True
            for prefix, feature in SOURCE_FEATURES.items():
                if path.with_suffix('') == Path(prefix) or Path(prefix) in path.parents:
                    features.add(feature)
            if relative.parts[0] == 'tests' and path.is_file():
                warn(f'{path}: no Cargo test entry found, package tests may not exercise this file')
            for kind, directory in [('example', 'examples'), ('bench', 'benches')]:
                if relative.parts[0] == directory and path.is_file():
                    extra.add('--' + directory)
                    for item in manifest.get(kind, []):
                        if item['name'] == relative.parts[1].removesuffix('.rs'):
                            features.update(item.get('required-features', []))
        if path.is_file() and path.suffix == '.rs':
            text = path.read_text()
            optional = set(FEATURE.findall(text)) - features - set(manifest['features']['default'])
            if optional:
                warn(f'{path}: conditional code may require --features {",".join(sorted(optional))}')
            if re.search(r'^\s*#\[ignore\b', text, re.M):
                warn(f'{path}: ignored tests require a separate run (--ignored)')
            if re.search(r'^\s*#\[cfg(?:_attr)?\(.*debug_assertions', text, re.M):
                warn(f'{path}: some tests may require --release')

    args = ['-p', name]
    if features:
        args.extend(['--features', ','.join(sorted(features))])
    if whole or unit or 'suite' in targets:
        warn(f'{name}: fast tests may omit ignored, feature-gated or release-only cases')
    if whole or any(not (root / 'tests' / f'{t}.rs').is_file() for t in targets):
        yield args, ['--tests', *sorted(extra)], False
    elif targets or unit:
        fast = [*args, '--lib'] if unit else args.copy()
        for target in sorted(targets):
            fast.extend(['--test', target])
        yield fast, [], False
    if release_targets:
        warn(f'{name}: release-only tests selected, using --release for these targets')
        release = args.copy()
        for target in sorted(release_targets):
            release.extend(['--test', target])
        yield release, [], True


def plan(paths):
    members = tomllib.loads(Path('Cargo.toml').read_text())['workspace']['members']
    workspace = any(str(path) in ('Cargo.toml', 'Cargo.lock', '.cargo/config.toml', '.cargo/config',
                                  'rust-toolchain', 'rust-toolchain.toml') for path in paths)
    groups = defaultdict(set)
    for path in paths:
        if len(path.parts) >= 2 and path.parts[0] in members:
            if path.suffix == '.rs' or path.name == 'Cargo.toml':
                groups[Path(path.parts[0])].add(path)
    selections = [selection for root in sorted(groups) for selection in package(root, groups[root])]
    if not workspace:
        return selections
    # The workspace run subsumes only default-feature fast tests.
    warn('workspace fast tests may omit ignored, feature-gated or release-only cases')
    checks = {'--tests'}
    supplemental = []
    for flags, check, release in selections:
        if release or '--features' in flags:
            supplemental.append((flags, check, release))
        else:
            checks.update(check)
    return [(['--workspace'], sorted(checks), False), *supplemental]


def snapshot():
    members = tomllib.loads(Path('Cargo.toml').read_text())['workspace']['members']
    files = subprocess.check_output(['git', 'ls-files', '-z', '--cached', '--others',
                                     '--exclude-standard', '--', *members, 'Cargo.toml', 'Cargo.lock',
                                     '.cargo/config', '.cargo/config.toml', 'rust-toolchain*'])
    state = {}
    for name in files.split(b'\0'):
        if not name:
            continue
        path = Path(os.fsdecode(name))
        if path.is_file() and (len(path.parts) == 1 or path.parts[0] == '.cargo'
                               or path.name == 'Cargo.toml' or path.suffix == '.rs'):
            state[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return state


def prepare(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true', help='print commands without executing them')
    parser.add_argument('--check-only', action='store_true')
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument('--base', default='HEAD', help='compare working tree to REF (default HEAD)')
    baseline.add_argument('--incremental', action='store_true', help='compare to last successful selection')
    parser.add_argument('paths', nargs='*', help='explicit files override Git discovery')
    args = parser.parse_args(argv)
    cache = before = None
    if args.incremental and args.paths:
        parser.error('--incremental requires automatic selection')
    if args.incremental:
        key = hashlib.sha256(os.fsencode(Path.cwd())).hexdigest()[:16]
        cache = Path(os.environ.get('CARGO_TARGET_DIR', 'target')) / f'last-tests-{key}.json'
        before = snapshot()
        if cache.is_file():
            previous = json.loads(cache.read_text())
            paths = {Path(p) for p in previous.keys() | before.keys() if previous.get(p) != before.get(p)}
        else:
            paths = changed('HEAD')
    elif args.paths:
        paths = {Path(os.path.abspath(p)).relative_to(Path.cwd()) for p in args.paths}
    else:
        paths = changed(args.base)
    selections = plan(paths)
    if not selections:
        print('No relevant workspace changes.', file=sys.stderr)
        return [], None
    commands = []
    for flags, check, release in selections:
        commands.append(['cargo', 'check', '--locked', *(['--release'] if release else []), *flags, *check])
    if not args.check_only:
        for flags, _, release in selections:
            profile = ['--release'] if release else ['--profile', 'test-fast']
            commands.append(['python3', '.github/scripts/test-parallel.py', *profile, '--locked', *flags])
    if args.plan:
        for command in commands:
            print(shlex.join(command), flush=True)
        return [], None
    baseline = (str(cache.resolve()), before) if args.incremental and not args.check_only else None
    return commands, baseline


def advance(baseline):
    filename, before = baseline
    if before != snapshot():
        print('Sources changed during verification. Baseline unchanged.', file=sys.stderr)
        return False
    cache = Path(filename)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(before, sort_keys=True))
    tmp.replace(cache)
    return True


def main():
    commands, baseline = prepare(sys.argv[1:])
    for command in commands:
        print(shlex.join(command), flush=True)
        subprocess.run(command, check=True)
    if baseline and not advance(baseline):
        sys.exit(1)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
