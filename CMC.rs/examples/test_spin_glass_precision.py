from importlib.util import find_spec
import json
from math import fsum, sqrt
from pathlib import Path
from shutil import copyfile
from statistics import fmean
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import spin_glass_audit as audit
import spin_glass_precision as precision


class BadInputCliTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.examples = Path(tmp.name) / 'CMC.rs/examples'
        self.examples.mkdir(parents=True)
        for name in ('audit', 'precision', 'controls', 'noise', 'trace', 'equilibration', 'quotient'):
            script = f'spin_glass_{name}.py'
            copyfile(Path(__file__).with_name(script), self.examples / script)
        self.root = Path(tmp.name) / 'target/cmc-1226-r11'
        (self.root / 'ea').mkdir(parents=True)

    def reject(self, name, *args):
        if name in ('trace', 'quotient', 'controls', 'noise') and find_spec('numpy') is None:
            self.skipTest('requires NumPy')
        script = self.examples / f'spin_glass_{name}.py'
        run = subprocess.run([sys.executable, '-B', script, *args], capture_output=True, text=True)
        self.assertEqual(run.returncode, 2, run.stderr[-300:])
        self.assertEqual(run.stdout, '')
        self.assertTrue(run.stderr.strip())
        self.assertNotIn('Traceback', run.stderr)
        return run.stderr

    def test_truncated_archive(self):
        (self.root / 'glass.json').write_text('{"thermal_passed":')
        for name in ('precision', 'controls', 'noise'):
            with self.subTest(name=name):
                self.reject(name)

    def test_duplicate_decision(self):
        (self.root / 'glass.json').write_text('{"thermal_passed":false,"thermal_passed":true}')
        for name in ('precision', 'controls', 'noise'):
            with self.subTest(name=name):
                self.assertIn('duplicate JSON field', self.reject(name))

    @unittest.skipUnless((precision.ROOT / 'glass.json').is_file(), 'R11 archive unavailable')
    def test_invalid_decision_flag(self):
        archive = json.loads((precision.ROOT / 'glass.json').read_text())
        archive['thermal_passed'] = 'false'
        (self.root / 'glass.json').write_text(json.dumps(archive))
        for name in ('precision', 'controls', 'noise'):
            with self.subTest(name=name):
                self.assertIn('invalid R11 decision flags', self.reject(name))

    def test_nested_jsonl(self):
        summary = self.root / 'ea/ea-10-106.jsonl'
        summary.write_text('[' * 10000 + ']' * 10000)
        (self.root / 'design.txt').write_text(audit.ELEVEN_DESIGN)
        directory = self.root.parent / 'cmc-1226-r17/ea'
        directory.mkdir(parents=True)
        for i in range(32):
            copyfile(summary, directory / f'ea-5-{i}.jsonl')
        for name, args in [('trace', (summary, directory)), ('equilibration', ('--strict',)),
                           ('quotient', ('--strict',))]:
            with self.subTest(name=name):
                self.assertIn('recursion', self.reject(name, *args))


@unittest.skipUnless((precision.ROOT / 'glass.json').is_file(), 'R11 archive unavailable')
class PrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples, _ = audit.eleven_samples(precision.ROOT, {})
        cls.result = precision.diagnose(cls.samples)

    def test_independent_deletions_across_temperatures(self):
        # Brute-force reference on real curves, with unequal sample counts.
        samples = {l: self.samples[l][:l] for l in (8, 10)}
        result = precision.difference(samples)
        for index, name in enumerate(audit.OBSERVABLES):
            values = []
            variances = [0., 0.]
            covariance = 0.
            for side, rows in samples.items():
                n = len(rows)
                residuals = []
                for j, slot in enumerate((0, -1)):
                    column = [r[slot] for r in rows]
                    values.append(audit.evaluate(column, side)[index])
                    leave = [audit.evaluate(column[:i] + column[i+1:], side)[index]
                             for i in range(n)]
                    center = fmean(leave)
                    residuals.append([v - center for v in leave])
                    variances[j] += (n-1)/n * fsum(x*x for x in residuals[-1])
                covariance += (n-1)/n * fsum(x*y for x, y in zip(*residuals))
            row = result[name]
            for j, slot in enumerate((0, -1)):
                self.assertAlmostEqual(row['delta'][slot], values[j] - values[j+2])
                self.assertAlmostEqual(row['se'][slot], sqrt(variances[j]))
            self.assertAlmostEqual(row['correlation'][0][-1], covariance / sqrt(variances[0]*variances[1]))

    def test_full_grid_and_prespecified_halves(self):
        self.assertEqual(self.result['beta'], [i/10 for i in range(5, 13)])
        for name in audit.OBSERVABLES:
            row = self.result['full'][name]
            self.assertTrue(all(x > 0 for x in row['delta']))
            for i, line in enumerate(row['correlation']):
                self.assertEqual(len(line), 8)
                self.assertAlmostEqual(line[i], 1)
                for j, x in enumerate(line):
                    self.assertAlmostEqual(x, row['correlation'][j][i])
        for key, indices in [('first', range(256)), ('last', range(256, 512)),
                             ('even', range(0, 512, 2)), ('odd', range(1, 512, 2))]:
            for slot in (0, 2, 7):
                a, b = [audit.evaluate([self.samples[l][i][slot] for i in indices], l)
                        for l in (8, 10)]
                for k, name in enumerate(audit.OBSERVABLES):
                    self.assertAlmostEqual(self.result[key][name]['delta'][slot], a[k] - b[k])

    def test_original_decisions(self):
        archive = json.loads((precision.ROOT / 'glass.json').read_text())
        for key, count in [('original', 437), ('extended', 447)]:
            grid = archive[key]
            decision = grid['crossing_decision']
            self.assertEqual(decision['joint_unique'], count)
            self.assertEqual(decision['minimum_unique'], 1900)
            self.assertFalse(decision['publishable'])
            for name in audit.OBSERVABLES:
                row = self.result['full'][name]
                delta = row['delta'][-len(grid['beta']):]
                self.assertEqual(audit.crossings(grid['beta'], delta, [0.] * len(delta)),
                                 grid['comparisons']['8-10/' + name]['roots'])


if __name__ == '__main__':
    unittest.main()
