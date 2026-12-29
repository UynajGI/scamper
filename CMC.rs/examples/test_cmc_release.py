import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cmc_release as gate


class ReleaseTests(unittest.TestCase):
    @unittest.skipUnless((gate.ROOT/'cmc-1226-r20/collective.json').is_file(), 'requires R20')
    def test_round20_cli(self):
        run = subprocess.run([sys.executable, '-B', gate.__file__, '--round20'], capture_output=True)
        self.assertEqual(run.returncode, 1, run.stderr)
        summary = json.loads(run.stdout)
        self.assertEqual(summary['history'], gate.report(gate.ROOT))
        self.assertFalse(summary['passed'])
        self.assertAlmostEqual(summary['C04']['pooled']['fine']['fixed']['joint']['reduced'][0], 11.315982795)
        self.assertFalse(summary['C04']['passed'])
        self.assertTrue(summary['C05']['bias_passed'])
        self.assertAlmostEqual(summary['C05']['minimum_order_ess'], 53.907086955)
        self.assertEqual(summary['C05']['collective_passages'], 3042)
        self.assertEqual(summary['C05']['local_flips'], 0)
        self.assertFalse(summary['C05']['passed'])
        self.assertTrue(summary['C07']['thermal_passed'])
        self.assertEqual(summary['C07']['joint_unique'], [116, 347])
        self.assertFalse(summary['C07']['passed'])

    @unittest.skipUnless((gate.ROOT/'cmc-1226-r20/collective.json').is_file(), 'requires R20')
    def test_round20_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in (*gate.FILES, 'cmc-1226-r10/gibbs.json'):
                (root/name).parent.mkdir(exist_ok=True)
                (root/name).symlink_to(gate.ROOT/name)
            for name in gate.ROUND20:
                target = root/name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(b'{"passed":true}')
                run = subprocess.run([sys.executable, '-B', gate.__file__, '--round20', root], capture_output=True)
                self.assertEqual(run.returncode, 2)
                self.assertIn(name.encode(), run.stderr)
                self.assertEqual(run.stdout, b'')
                target.unlink()
                target.symlink_to(gate.ROOT/name)

    @unittest.skipUnless((gate.ROOT/'cmc-1226-r20/ea').is_dir(), 'requires R20 disorder exports')
    def test_missing_disorder_group(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in (*gate.FILES, *gate.ROUND20, 'cmc-1226-r10/gibbs.json',
                         'cmc-1226-r20/independent-design.txt'):
                (root/name).parent.mkdir(exist_ok=True)
                (root/name).symlink_to(gate.ROOT/name)
            ea = root/'cmc-1226-r20/ea'
            ea.mkdir()
            for src in (gate.ROOT/'cmc-1226-r20/ea').glob('*.jsonl'):
                if src.name != 'ea-10-200000-7.jsonl':
                    (ea/src.name).symlink_to(src)
            run = subprocess.run([sys.executable, '-B', gate.__file__, '--round20', root], capture_output=True)
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn(b'file set', run.stderr)
            self.assertFalse(run.stdout)
            missing = ea/'ea-10-200000-7.jsonl'
            for value in (b'['*10000 + b']'*10000, b'null'):
                missing.write_bytes((value+b'\n')*4)
                run = subprocess.run([sys.executable, '-B', gate.__file__, '--round20', root], capture_output=True)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertNotIn(b'Traceback', run.stderr)
                self.assertFalse(run.stdout)

    def test_missing_or_corrupt_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/next(iter(gate.FILES))
            path.parent.mkdir(parents=True)
            for payload in (None, b'{"passed": true}'):
                if payload:
                    path.write_bytes(payload)
                result = subprocess.run([sys.executable, '-B', gate.__file__, directory], capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, b'')

    @unittest.skipUnless(all((gate.ROOT/key).is_file() for key in gate.FILES), 'requires frozen reports')
    def test_frozen_data(self):
        result = gate.report(gate.ROOT)
        self.assertFalse(result['passed'])
        self.assertEqual(result['C07']['joint_unique'], [297, 305])
        self.assertEqual(result['C05']['reversals'], 0)
        self.assertFalse(any(result['C04']['gates'].values()))


if __name__ == '__main__':
    unittest.main()
