import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from scamper_io.jobs import Job


class SelectionFallbackTest(unittest.TestCase):
    def test_mixed_candidate_order(self):
        binary = os.environ['SCAMPER_RESEARCH_BIN']
        root = Path(os.environ['SCAMPER_JOB_DIR'])
        root.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        job = Job(binary, base / 'input.json', base / 'out')
        path = base / 'profile.json'
        left = [[i, -2] for i in range(13)]
        right = [[3, 1] for _ in left]
        shape = dict(rows=1, inner=2, cols=1, profile=str(path))
        a, b = [[dict(backend='cpu', capacity=n, memory_limit_bytes=4096)] for n in (2, 3)]
        report = job.calibrate_batch_dense(left, right, candidates=[a, b], **shape)
        self.assertEqual(report['recorded'], 2)
        table = json.loads(path.read_bytes())
        for entry in table['entries']:
            record = entry['measurement']
            self.assertTrue(record['validated'])
            self.assertIn(record['devices'], (a, b))
            fast = record['devices'] == b
            for pair in [record['cold'], *record['pairs']]:
                pair['cpu']['elapsed_ns'] = 2000
                pair['candidate']['elapsed_ns'] = 1000 if fast else 4000
            if fast:
                entry['environment']['cpu_model'] += '-different'
                if 'measured_environment' in record:
                    record['measured_environment'] = entry['environment'].copy()
        path.write_text(json.dumps(table), encoding='utf-8')
        original = path.read_bytes()
        baseline = job.auto_batch_dense(left, right, candidates=[], **shape)['selection']
        self.assertEqual(baseline['reason'], 'no_matching_measurement')
        slow = 'no_validated_speedup'
        for order, reason in [([a], slow), ([b], 'environment_mismatch_or_unavailable'),
                              ([a, b], slow), ([b, a], slow)]:
            with self.subTest(order=order):
                params = dict(**shape, candidates=order)
                payload = dict(left=left, right=right, **params)
                output = subprocess.run([binary, 'auto-batch-dense', '-'], check=True,
                                        capture_output=True, text=True, input=json.dumps(payload))
                cli = json.loads(output.stdout)
                py = job.auto_batch_dense(left, right, **params)
                self.assertEqual(cli['selection'], py['selection'])
                for run in (cli, py):
                    self.assertEqual(run['selection']['devices'], baseline['devices'])
                    self.assertIsNone(run['selection']['median_ns'])
                    self.assertEqual(run['values'], [[3*i-2] for i in range(13)])
                    self.assertEqual(run['selection']['reason'], reason)
                self.assertEqual(path.read_bytes(), original)
