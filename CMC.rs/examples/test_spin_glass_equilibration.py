import json
import subprocess
import sys
import unittest
from pathlib import Path

import spin_glass_equilibration as ea
from spin_glass_audit import read


SCRIPT = Path(ea.__file__)
ORIGINAL = ea.R11 / 'ea/ea-10-106.jsonl'


@unittest.skipUnless(ORIGINAL.exists(), 'R11 archive unavailable')
class EquilibrationTests(unittest.TestCase):
    def test_nested_tail(self):
        path = ea.R11 / 'extended-50000-1110424.jsonl'
        if not path.exists():
            self.skipTest('extension unavailable')
        short, long = read(ORIGINAL)[0], read(path)[0]
        ea.check_prefix(short, long)
        a, b = [s['temperatures'][-1]['overlap_squared'] for s in (short, long)]
        result = ea.drift(256, 640, a, b)
        self.assertAlmostEqual(result['segment_mean'] * 384 + 256 * a['mean'], 640 * b['mean'])
        self.assertAlmostEqual(result['nested_se'] ** 2, 1.5 * b['thermal_stderr'] ** 2)
        self.assertAlmostEqual(result['se_bound'], a['thermal_stderr'] + b['thermal_stderr'])

        # Recombine within- and between-segment sums of squares.
        total = 256 * 255 * a['thermal_stderr'] ** 2 + 384 * 383 * result['added_block_se'] ** 2
        total += 256 * 384 / 640 * result['segment_drift'] ** 2
        self.assertAlmostEqual(total, 640 * 639 * b['thermal_stderr'] ** 2)

    def test_reject_other_history(self):
        path = ea.R11 / 'extended-200000-1110424.jsonl'
        if not path.exists():
            self.skipTest('second history unavailable')
        with self.assertRaises(ValueError):
            ea.check_prefix(read(ORIGINAL)[0], read(path)[0])

    def test_reject_archive_mismatch(self):
        path = ea.R11 / 'glass.json'
        if not path.exists():
            self.skipTest('missing R11 decision')
        archive = json.loads(path.read_bytes())
        self.assertEqual(ea.release(archive, 1), (False, [437, 447], 1900))
        with self.assertRaises(ValueError):
            ea.release(archive, 2)
        archive['extended']['crossing_decision']['publishable'] = True
        with self.assertRaises(ValueError):
            ea.release(archive, 1)

    def test_complete_replay(self):
        if not (ea.R11 / 'glass.json').exists():
            self.skipTest('missing R11 decision')
        available = {d: 0 for d in ea.DISORDERS}
        for path, offset, n, seeds in ea.sources():
            if not path.exists():
                if offset in ea.OFFSETS[2:]:
                    continue
                self.skipTest(f'replay unavailable: {path.name}')
            if n == 640:
                for d in seeds:
                    available[d] += 1
        pairs = sum(k * (k - 1) // 2 for k in available.values())
        for flags, code in [([], 0), (['--strict'], 1)]:
            run = subprocess.run([sys.executable, '-B', SCRIPT, *flags], capture_output=True, text=True)
            self.assertEqual(run.returncode, code, run.stderr)
            report = json.loads(run.stdout)
            self.assertEqual(report['original_zero'], [[1110424, 0, 3]])
            self.assertFalse(report['release_pass'])
            self.assertEqual(len(report['checkpoints']), 24 + sum(available.values()))
            self.assertEqual(len(report['comparisons']), 8 * 49 * 4 * 4)
            self.assertEqual(len(report['independent_640']), pairs * 49 * 4)
            strict = [c for c in report['comparisons'] if c['n'] <= 512]
            self.assertEqual(report['disjoint'], sum(abs(c['delta']) > c['se_bound'] for c in strict))
            self.assertEqual(len({(c['d'], c['thermal'], c['beta'], c['field'], c['m'], c['n'])
                                  for c in strict}), len(strict))
            self.assertEqual(report['strict_pairs'], 8 * 49 * 4 * 3)
            self.assertTrue(report['disjoint'] > 0)


if __name__ == '__main__':
    unittest.main()
