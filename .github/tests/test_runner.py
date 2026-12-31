"""Run with just --command python3 -B .github/tests/test_runner.py."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest


SCRIPTS = Path('.github/scripts')
PARALLEL = SCRIPTS / 'test-parallel.py'
BACKGROUND = SCRIPTS / 'test-background.py'
LIB = '''/// ```
/// assert_eq!(runner_fixture::answer(), 42);
/// ```
pub fn answer() -> i32 { 42 }
'''
CONTROLLED = '''#[test]
fn controlled() {
    let gate = std::path::PathBuf::from(std::env::var_os("RUNNER_GATE").unwrap());
    let start = std::time::Instant::now();
    while gate.exists() {
        assert!(start.elapsed().as_secs() < 60, "gate not released");
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    assert_eq!(runner_fixture::answer(), 42);
}
'''


class RunnerTests(unittest.TestCase):
    def command(self, *args, code=0):
        result = subprocess.run(args, cwd=self.repo, env=self.env, text=True, timeout=90,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode, code, result.stdout)
        return result.stdout

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.repo = root / 'repo'
        self.target = root / 'target'
        self.gate = root / 'hold'
        self.env = dict(os.environ, CARGO_TARGET_DIR=str(self.target), CARGO_NET_OFFLINE='true',
                        CARGO_TERM_COLOR='never', RUNNER_GATE=str(self.gate), TEST_JOBS='2')
        (self.repo / SCRIPTS).mkdir(parents=True)
        for script in (PARALLEL, BACKGROUND, SCRIPTS / 'test-changed.py'):
            shutil.copy(Path(__file__).resolve().parents[2] / script, self.repo / script)
        (self.repo / 'Cargo.toml').write_text(
            '[workspace]\nmembers = ["Carlo.rs"]\nresolver = "2"\n'
            '[profile.test-fast]\ninherits = "test"\n')
        crate = self.repo / 'Carlo.rs'
        (crate / 'src').mkdir(parents=True)
        (crate / 'tests').mkdir()
        (crate / 'Cargo.toml').write_text(
            '[package]\nname = "runner-fixture"\nversion = "0.1.0"\nedition = "2021"\n'
            '[features]\ndefault=[]\n')
        (crate / 'src/lib.rs').write_text(LIB)
        self.controlled = crate / 'tests/suite.rs'
        self.controlled.write_text(CONTROLLED)
        (crate / 'tests/other.rs').write_text('#[test]\nfn independent() {}\n')
        self.command('git', 'init', '-q')
        self.command('cargo', 'generate-lockfile', '--offline')
        self.command('git', 'add', '.')

    def enable_failure(self):
        self.controlled.write_text(CONTROLLED.replace('answer(), 42', 'answer(), 0'))

    def test_parallel_failure_and_selection(self):
        self.enable_failure()
        cmd = [sys.executable, PARALLEL, '--profile', 'test-fast', '--locked', '--workspace']
        output = self.command(*cmd, code=1)
        self.assertIn('test controlled ... FAILED', output)
        self.assertIn('Failed: Carlo.rs test suite', output)
        self.assertIn('test independent ... ok', output)
        self.assertRegex(output, r'test (?:Carlo\.rs/)?src/lib\.rs - answer .* \.\.\. ok')

        selected = self.command(*cmd, '--test', 'other')
        self.assertIn('test independent ... ok', selected)
        self.assertNotIn('controlled', selected)
        self.assertNotIn('src/lib.rs - answer', selected)
        self.assertRegex(selected, r'\bbinaries=1\b')

    def background(self, *args, code=0):
        return self.command(sys.executable, BACKGROUND, *args, code=code)

    def submit(self, *args):
        output = self.background(*args)
        return next(line.split()[0] for line in output.splitlines() if ' pid=' in line)

    def wait_for_worker(self, run):
        # The worker holds the lock through cleanup, even after publishing status.json.
        deadline = time.monotonic() + 90
        with (run.parent.parent / 'lock').open() as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    return
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        self.fail((run / 'run.log').read_text())
                    time.sleep(0.05)

    def test_incremental_alongside_full_regression(self):
        self.command('git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                     'commit', '-qm', 'fixture')
        other = self.controlled.with_name('other.rs')
        other.write_text('#[test] fn selected() {}\n')
        self.gate.touch()
        full = self.background('fast').split()[0]
        try:
            args = ('changed', '--incremental')
            selected = self.submit(*args)
            self.assertIn('passed=1 failed=0', self.background('wait', selected))
            self.assertIn('running', self.background('status', full))
            self.assertIn('No relevant', self.background(*args))
            self.controlled.write_text(CONTROLLED + '\n')
            stale = self.submit(*args)
            self.assertIn('running', self.background('status', stale))
            self.enable_failure()
        finally:
            self.gate.unlink(missing_ok=True)
            self.wait_for_worker(self.target / 'regression/runs' / full)
            for run in (self.target / 'regression/selection/runs').glob('*'):
                self.wait_for_worker(run)
        self.assertIn('Working tree differs', self.background('wait', stale, code=1))
        failed = self.submit(*args)
        self.assertIn('failed=1', self.background('wait', failed, code=1))
        self.assertIn('--test suite', self.background(*args, '--plan'))

    def test_background_history_and_exclusion(self):
        runs = self.target / 'regression/runs'
        start = ('fast', '-p', 'runner-fixture')
        self.gate.touch()
        first = runs / self.background(*start).split()[0]
        status = first / 'status.json'
        try:
            before = status.read_bytes()
            self.assertEqual(json.loads(before)['state'], 'running')
            self.assertIn('already running', self.background(*start, code=1))
            self.assertEqual(list(runs.iterdir()), [first])
            self.assertEqual(status.read_bytes(), before)
        finally:
            self.gate.unlink()
            self.wait_for_worker(first)

        saved = status.read_bytes()
        data = json.loads(saved)
        log = (first / 'run.log').read_text()
        self.assertEqual((data['state'], data['exit_code']), ('passed', 0), log)
        self.assertIn('test controlled ... ok', log)
        latest = self.background('status')
        self.assertIn(f'{first.name} passed ', latest)
        self.assertNotIn('Working tree differs', latest)
        self.assertIn('passed=3 failed=0 ignored=0', latest)
        same = runs / self.background(*start).split()[0]
        self.assertIn(f'{same.name} passed ', self.background('wait', same.name))
        self.wait_for_worker(same)
        self.assertNotIn('Compiling runner-fixture', (same / 'run.log').read_text())

        self.enable_failure()
        self.assertIn('Working tree differs', self.background('wait', first.name, code=1))
        second = runs / self.background(*start).split()[0]
        self.wait_for_worker(second)
        self.assertNotEqual(first, second)
        self.assertEqual(status.read_bytes(), saved)
        old = self.background('status', first.name)
        self.assertIn(f'{first.name} passed ', old)
        self.assertIn('Working tree differs', old)
        data = json.loads((second / 'status.json').read_text())
        log = (second / 'run.log').read_text()
        self.assertEqual((data['state'], data['exit_code']), ('failed', 1), log)
        self.assertIn('test controlled ... FAILED', log)
        for args in ((), (second.name,)):
            latest = self.background('status', *args, code=1)
            self.assertIn(f'{second.name} failed ', latest)
            self.assertIn('exit=1', latest)
            self.assertNotIn('Working tree differs', latest)


if __name__ == '__main__':
    unittest.main()
