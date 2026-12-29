"""Process tests against the integration build and a caller-owned scratch root."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

from scamper_io.jobs import Job
from scamper_io.reader import read_archive


class JobsTest(unittest.TestCase):
    def setUp(self):
        parent = Path(os.environ['SCAMPER_JOB_DIR'])
        parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=parent, prefix='jobs ; ')
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.binary = os.environ['SCAMPER_RESEARCH_BIN']
        self.input = self.base / 'task 1.json'
        self.config = dict(model='cmc', task_id=1, seed=42, thermalization=8,
                           target=32, interval=8)
        self.write_config()
        self.job = Job(self.binary, self.input, self.base / 'output')

    def write_config(self, **changes):
        self.input.write_text(json.dumps({**self.config, **changes}), encoding='utf-8')

    def check_failure(self, call, message):
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            call()
        error = caught.exception
        self.assertEqual(error.returncode, 2, error.stderr)
        self.assertIn(str(self.input), error.stderr)
        self.assertIn(message, error.stderr)
        self.assertEqual(error.cmd[2], str(self.input))

    def samples(self, job, name):
        values = []
        for path in job.results():
            segment, = read_archive(path)
            self.assertEqual(segment['stream']['base_seed'], 42)
            values.extend(segment['samples'][name])
        self.assertEqual(len(values), 32)
        return values

    def test_interrupt_and_replay(self):
        for model, name in [('cmc', 'Energy'), ('sse', 'SseEnergy')]:
            with self.subTest(model=model):
                self.write_config(model=model)
                original = self.input.read_bytes()
                job = Job(self.binary, self.input, self.base / model)
                self.assertEqual(job.validate()['model'], model)
                self.assertFalse(job.root.exists())
                with job.start(pause_after_commit=True) as child:
                    try:
                        deadline = time.monotonic() + 20
                        while child.poll() is None:
                            if time.monotonic() > deadline:
                                self.fail('no published checkpoint')
                            if (job.root / '1-0-0' / f'{1:020d}').exists():
                                break
                            time.sleep(0.02)
                        if child.poll() is not None:
                            self.fail(child.communicate()[1])
                        state = job.status()
                        self.assertEqual(state['measurements'], 8)
                        self.assertFalse(state['complete'])
                        self.assertIsNone(child.poll())
                    finally:
                        if child.poll() is None:
                            child.terminate()
                        child.communicate(timeout=10)
                    self.assertNotEqual(child.returncode, 0)
                self.assertEqual(job.status(), state)
                self.assertTrue(job.resume()['complete'])
                control = Job(self.binary, self.input, self.base / (model + '-full'))
                self.assertTrue(control.run()['complete'])
                self.assertEqual(self.samples(job, name), self.samples(control, name))
                self.assertEqual(self.input.read_bytes(), original)

    def test_errors_and_no_overwrite(self):
        for changes, message in [({'interval': 0}, 'interval'), ({'target': 0}, 'target'),
                                 ({'model': 'unknown'}, 'unknown'), ({'typo': 1}, 'typo')]:
            self.write_config(**changes)
            self.check_failure(self.job.validate, message)
        self.input.write_text('{', encoding='utf-8')
        self.check_failure(self.job.run, 'line')
        self.assertFalse(self.job.root.exists())
        self.write_config()
        self.check_failure(self.job.resume, 'action conflicts')
        self.job.run()

        def snapshot():
            return {p: p.read_bytes() for p in self.job.root.rglob('*') if p.is_file()}

        before = snapshot()
        self.assertTrue(before)
        self.check_failure(self.job.run, 'action conflicts')
        self.check_failure(self.job.resume, 'action conflicts')
        self.write_config(seed=43)
        self.check_failure(self.job.results, 'resume')
        self.assertEqual(before, snapshot())
