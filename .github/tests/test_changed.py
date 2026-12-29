"""Run with python3 -B .github/tests/test_changed.py."""
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / '.github/scripts/test-changed.py'
CHECK = ['cargo', 'check', '--locked']
RUN = ['python3', '.github/scripts/test-parallel.py', '--profile', 'test-fast', '--locked']


class ChangedTests(unittest.TestCase):
    def plan(self, *args, cwd=ROOT):
        result = subprocess.run([sys.executable, '-B', SCRIPT, '--plan', *args], cwd=cwd,
                                capture_output=True, text=True, check=True)
        self.warnings = result.stderr
        return [shlex.split(line) for line in result.stdout.splitlines()]

    def test_nested_shared_and_cross_directory(self):
        flags = ['-p', 'qmc-rs', '--test', 'afqmc_windows', '--test', 'fermion_fft_coupled',
                 '--test', 'phase_projection', '--test', 'suite']
        self.assertEqual(self.plan('QMC.rs/tests/afqmc_windows/parity.rs',
                                   'QMC.rs/tests/afqmc_windows/unguided_growth.rs',
                                   'QMC.rs/tests/fermion_fft_coupled/exterior.rs',
                                   'QMC.rs/tests/zscore_seeds.rs', 'QMC.rs/tests/lattice/sse.rs'),
                         [CHECK + flags, RUN + flags])

    def test_all_checks_first_and_features_scoped(self):
        flags = [['-p', 'cmc-rs', '--features', 'temporal', '--test', 'suite'],
                 ['-p', 'carlo-rs', '--features', 'hdf5,mpi', '--test', 'mpi_errors', '--test', 'suite'],
                 ['-p', 'qmc-rs', '--features', 'hdf5', '--test', 'r0'],
                 ['-p', 'statmc-rs', '--test', 'suite']]
        commands = self.plan('Carlo.rs/tests/io/resume_hdf5.rs', 'Carlo.rs/tests/mpi_errors.rs',
                             'CMC.rs/tests/physics/percolation_temporal.rs', 'QMC.rs/tests/r0/vmc.rs',
                             'StatMC.rs/tests/adaptation/adaptation_freeze.rs')
        self.assertEqual(commands, [prefix + args for prefix in (CHECK, RUN) for args in flags])
        self.assertIn('--ignored', self.warnings)

    def test_release_and_fast_are_separate(self):
        fast = ['-p', 'qmc-rs', '--test', 'scale_smoke']
        slow = ['-p', 'qmc-rs', '--test', 'scale_afqmc_literature']
        self.assertEqual(self.plan('QMC.rs/tests/scale_smoke.rs', 'QMC.rs/tests/scale_afqmc_literature.rs'),
                         [CHECK + fast, CHECK + ['--release'] + slow, RUN + fast,
                          RUN[:2] + ['--release', '--locked'] + slow])
        self.assertIn('release-only', self.warnings)

    def test_algorithm_and_fallback(self):
        check, = self.plan('--check-only', 'QMC.rs/src/fermion/afqmc/paired/parity.rs')
        self.assertEqual(check[:6], CHECK + ['-p', 'qmc-rs', '--lib'])
        self.assertIn('afqmc_windows', check)
        self.assertNotIn('dqmc_thermal', check)
        self.assertEqual(self.plan('QMC.rs/src/unknown.rs', 'QMC.rs/tests/dqmc_thermal.rs')[-1],
                         RUN + ['-p', 'qmc-rs'])
        self.assertEqual(self.plan('Cargo.lock', 'scamper/src/lib.rs')[-1], RUN + ['--workspace'])
        self.assertEqual(self.plan('README.md', 'QMC.rs/README.md', 'justfile'), [])

    def test_workspace_preserves_conditional_tests(self):
        commands = self.plan('Cargo.toml', 'Carlo.rs/tests/merge_jackknife.rs',
                             'QMC.rs/tests/steady/keldysh_literature.rs')
        self.assertEqual(commands[3:], [
            RUN + ['--workspace'],
            RUN + ['-p', 'carlo-rs', '--features', 'hdf5', '--test', 'merge_jackknife'],
            RUN[:2] + ['--release', '--locked', '-p', 'qmc-rs', '--test', 'suite'],
        ])

    def test_incremental_success_failure_and_revert(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = dict(os.environ, CARGO_TARGET_DIR=str(root / 'target'), CARGO_NET_OFFLINE='true')
            (root / 'Cargo.toml').write_text('[workspace]\nmembers=["demo"]\nresolver="2"\n'
                                             '[profile.test-fast]\ninherits="test"\n')
            (root / 'demo/tests').mkdir(parents=True)
            (root / 'demo/Cargo.toml').write_text('[package]\nname="demo"\nversion="0.1.0"\n'
                                                  'edition="2021"\n[features]\ndefault=[]\n')
            first = root / 'demo/tests/first.rs'
            good = '#[test] fn works() {}\n'
            first.write_text(good)
            (root / 'demo/tests/second.rs').write_text(good)
            (root / '.github/scripts').mkdir(parents=True)
            shutil.copy(SCRIPT.with_name('test-parallel.py'), root / '.github/scripts')
            for cmd in (['git', 'init', '-q'], ['cargo', 'generate-lockfile'], ['git', 'add', '.'],
                        ['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                         'commit', '-qm', 'fixture']):
                subprocess.run(cmd, cwd=root, env=env, check=True)

            def run(*args):
                return subprocess.run([sys.executable, '-B', SCRIPT, '--incremental', *args], cwd=root,
                                      capture_output=True, text=True, env=env)

            first.write_text(good + '\n')
            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('1 passed', result.stdout)
            self.assertNotIn('second', result.stdout)
            self.assertEqual(run('--plan').stdout, '')
            first.write_text('#[test] fn fails() { panic!() }')
            self.assertNotEqual(run().returncode, 0)
            self.assertIn('--test first', run('--plan').stdout)
            first.write_text(good)
            self.assertIn('--test first', run('--plan').stdout)
            self.assertEqual(run().returncode, 0)
            self.assertEqual(run('--plan').stdout, '')

    def test_git_baseline_rename_deletion_and_untracked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                return subprocess.check_output(['git', *args], cwd=root, text=True).strip()

            git('init', '-q')
            for name in ('Cargo.toml', 'Carlo.rs/Cargo.toml', 'QMC.rs/Cargo.toml', 'CMC.rs/Cargo.toml'):
                (root / name).parent.mkdir(exist_ok=True)
                (root / name).write_bytes((ROOT / name).read_bytes())
            old = root / 'Carlo.rs/tests/old.rs'
            deleted = root / 'CMC.rs/tests/nested/gone.rs'
            new = root / 'QMC.rs/tests/new.rs'
            for file in (old, deleted, new):
                file.parent.mkdir(parents=True)
            (root / 'CMC.rs/tests/suite.rs').write_text('#[path = "nested/gone.rs"]\nmod gone;')
            old.write_text('#[test] fn example() {}')
            deleted.touch()
            git('add', '.')
            base = git('write-tree')
            git('mv', str(old), str(new))
            deleted.unlink()
            new.with_name('fresh.rs').touch()
            commands = self.plan('--base', base, cwd=root)
            self.assertEqual(commands[3:], [RUN + ['-p', 'cmc-rs'], RUN + ['-p', 'carlo-rs'],
                                            RUN + ['-p', 'qmc-rs', '--test', 'fresh', '--test', 'new']])
            self.assertEqual(self.plan('--base', base, new, cwd=root),
                             [prefix + ['-p', 'qmc-rs', '--test', 'new'] for prefix in (CHECK, RUN)])


if __name__ == '__main__':
    unittest.main()
