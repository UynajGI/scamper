import json
from math import pi, sin
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import spin_glass_audit as audit
import spin_glass_independent as independent


ROOT = independent.ROOT
SCRIPT = Path(independent.__file__)


def run_cli(root):
    return subprocess.run([sys.executable, '-B', SCRIPT, '--root', root, '--strict'],
                          capture_output=True, text=True)


class IndependentTests(unittest.TestCase):
    def test_missing_files(self):
        with TemporaryDirectory() as directory:
            result = run_cli(directory)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, '')
            self.assertIn('file set', result.stderr)
            self.assertNotIn('Traceback', result.stderr)

    @unittest.skipUnless((ROOT / 'independent-design.txt').is_file(), 'R20 design unavailable')
    def test_truncated_group_cli(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            design = 'independent-design.txt'
            (root / design).write_bytes((ROOT / design).read_bytes())
            (root / 'ea').mkdir()
            for side in audit.BUDGETS:
                for offset in independent.OFFSETS:
                    for group in range(8):
                        (root / 'ea' / f'ea-{side}-{offset}-{group}.jsonl').write_text('{')
            result = run_cli(root)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, '')
            self.assertNotIn('Traceback', result.stderr)
            self.assertIn('line 1', result.stderr)

    def test_known_crossings(self):
        # Invert both ratios with centered disorder variation in the moments.
        samples = {}
        for side in (6, 8, 10):
            samples[side] = []
            for i in range(32):
                scale = 1 + (i - 15.5) * 0.0001
                curve = []
                for step in range(5, 13):
                    ratio = 0.5 + (step / 10 - 0.95) * side / 12
                    q2 = 0.25
                    q4 = (3 - 2 * ratio) * q2**2
                    sk = side**3 * q2 / (1 + (2 * side * sin(pi / side) * ratio)**2)
                    curve.append((q2, q4 * scale, sk * scale))
                samples[side].append(curve)
        report = audit.both_grids(samples, True)
        for name in ('original', 'extended'):
            grid = report[name]
            self.assertEqual(grid['crossing_decision']['joint_unique'], 2000)
            for row in grid['comparisons'].values():
                self.assertEqual(len(row['roots']), 1)
                self.assertAlmostEqual(row['roots'][0], 0.95)
                low, median, high = row['conditional_percentiles']
                self.assertLess(low, 0.95)
                self.assertGreater(high, 0.95)
                self.assertAlmostEqual(median, 0.95, places=3)

    def test_real_group(self):
        path = ROOT / 'ea' / 'ea-6-50000-0.jsonl'
        if not path.is_file():
            self.skipTest('R20 group unavailable')
        seen = {}
        batch = independent.read_group(path, 6, 50000, 0, seen)
        with self.assertRaisesRegex(ValueError, 'duplicate thermal'):
            independent.read_group(path, 6, 50000, 0, seen)
        for offset, group in [(200000, 0), (50000, 1)]:
            with self.assertRaises(ValueError):
                independent.read_group(path, 6, offset, group, {})
        rows = list(map(json.loads, path.read_text().splitlines()))
        sample = rows[0]
        slot = sample['temperatures'][1]
        with TemporaryDirectory() as directory:
            bad = Path(directory) / path.name
            for record, key, value in [
                    (sample, 'warmup', 8192), (sample, 'blocks', 32),
                    (sample, 'thermal_seed', float(sample['thermal_seed'])),
                    (slot, 'beta', 0.06), (slot['energy'], 'mean', float('nan')),
                    (slot['s0'], 'thermal_stderr', 7), (slot['overlap_fourth'], 'mean', 1),
                    (sample['ladders'][1]['exchanges'][0], 'accepted', -1),
                    (rows[-1]['binder'], 'mean', 2), (rows[-1]['sk_min'], 'mean', 5)]:
                original = record[key]
                record[key] = value
                bad.write_text('\n'.join(map(json.dumps, rows)))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    independent.read_group(bad, 6, 50000, 0, {})
                record[key] = original
        sample['positive_bonds'] += 1
        sample['negative_bonds'] -= 1
        with self.assertRaisesRegex(ValueError, 'bonds'):
            independent.paired_curves(6, batch, rows[:4])

    def test_real_pair(self):
        paths = [ROOT / 'ea' / f'ea-6-{offset}-0.jsonl' for offset in independent.OFFSETS]
        if not all(p.is_file() for p in paths):
            self.skipTest('R20 pair unavailable')
        first, second = map(audit.read, paths)
        curves, full, paired = independent.paired_curves(6, first, second)
        self.assertEqual((len(full), len(paired)), (25, 16))
        for i, curve in enumerate(curves):
            self.assertEqual(len(curve), 8)
            for j, moments in enumerate(curve, 5):
                a, b = (audit.moment_rows(rows, 2 * j)[i] for rows in (first, second))
                self.assertEqual(moments, tuple((x + y) / 2 for x, y in zip(a, b)))
        first[0]['ladders'][1]['round_trips'][0] = 0
        first[1]['ladders'][0]['exchanges'][0]['acceptance_rate'] = 0.09
        summary = independent.summarize_history(6, first)
        self.assertEqual((summary['min_trips'], summary['min_acceptance']), (0, 0.09))
        self.assertFalse(audit.mixing_passes(summary))

    def test_complete_audit(self):
        for side, (resolution, _) in audit.BUDGETS.items():
            for offset in independent.OFFSETS:
                for g in range(8):
                    path = ROOT / 'ea' / f'ea-{side}-{offset}-{g}.jsonl'
                    if not path.is_file() or path.read_bytes().count(b'\n') < 5 + 12 * resolution // 10:
                        self.skipTest('R20 sampling incomplete')
        self.check_report(run_cli(ROOT))

    def test_history_integrity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root/'cmc-1226-r11'
            archive.mkdir()
            (archive/'glass.json').write_text('{"publishable":true}')
            with self.assertRaisesRegex(ValueError, 'changed historical input'):
                independent.previous(root)

    def check_report(self, result):
        self.assertIn(result.returncode, (0, 1), result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(result.returncode, int(not report['diagnostic_passed']))
        self.assertEqual(report['diagnostic_passed'], not report['reasons'])
        self.assertFalse(report['publishable'])
        self.assertFalse(report['independent_R11']['publishable'])
        self.assertEqual(report['distinct_histories'], 192)
        self.assertEqual(len(report['paired']), 48)
        for side, slots in [(6, 25), (8, 37), (10, 49)]:
            self.assertEqual(len(report['all_slots'][str(side)]), slots)
            for offset in independent.OFFSETS:
                summary = report['mixing'][f'{side}/{offset}']
                self.assertEqual(summary['walkers'], 64 * slots)
                self.assertEqual(len(summary['ladders']), 64)
                self.assertEqual(summary['beta_zero_q2']['exact'], side**-3)
                self.assertEqual(summary['beta_zero_sk']['exact'], 1)
        for name, start in [('original', 7), ('extended', 5)]:
            grid = report[name]
            self.assertEqual(grid['beta'], [i / 10 for i in range(start, 13)])
            self.assertEqual(grid['samples'], {'6': 32, '8': 32, '10': 32})
            self.assertEqual((grid['seed'], grid['repeats']), (20261226, 2000))
            self.assertEqual(grid['crossing_decision']['minimum_unique'], 1900)
            self.assertEqual(len(grid['comparisons']), 4)
            for row in grid['comparisons'].values():
                self.assertEqual(sum(row[k] for k in ('unique', 'invalid', 'none', 'multiple')), 2000)
                self.assertIn('roots', row)


if __name__ == '__main__':
    unittest.main()
