import json
from random import Random
import unittest

import spin_glass_audit as audit

try:
    import numpy as np
except ImportError:
    np = None
else:
    import spin_glass_combined as combined


@unittest.skipUnless(np is not None, 'NumPy unavailable')
class Combined(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not combined.available():
            raise unittest.SkipTest('R6/R10/R11 archives unavailable')
        cls.samples, cls.checks = combined.load()
        cls.report = combined.analyze(cls.samples, cls.checks)

    def test_histories(self):
        self.assertEqual(self.report['distinct_histories'], 3 * 768)
        self.assertEqual(self.report['disorders_per_size'], 640)
        for cohort, n in [('R6', 128), ('R10', 128), ('R11', 512)]:
            for side, (resolution, _) in audit.BUDGETS.items():
                row = self.checks[cohort]['mixing'][side]
                self.assertEqual(row['walkers'], n * 2 * (1 + resolution * 12 // 10))
        self.assertEqual(self.checks['R11']['mixing'][10]['zero_trips'], 1)
        self.assertTrue(self.report['thermal_passed'])
        self.assertFalse(self.report['publishable'])
        archive = json.loads((combined.ROOT / 'glass.json').read_text())
        self.assertEqual(self.report['independent_R11']['publishable'], archive['publishable'])
        for grid in ('original', 'extended'):
            self.assertEqual(self.report['independent_R11'][grid], archive[grid]['crossing_decision'])

    def test_shared_draws(self):
        # Directly index real curves, independently of the multiplicity implementation.
        rng = Random(20261226)
        draws = combined.bootstrap(self.samples)
        for i in range(4):
            for side in (6, 8, 10):
                old = rng.choices(range(128), k=128)
                new = rng.choices(range(512), k=512)
                a, b, c = [self.samples[k][side] for k in ('R6', 'R10', 'R11')]
                for mode, paired in [('mean', (a + b) / 2), ('R6', a), ('R10', b)]:
                    for index, rows in [(0, np.vstack((paired, c))),
                                        (i + 1, np.vstack((paired[old], c[new])))]:
                        expected = [audit.evaluate(col, side) for col in rows.transpose(1, 0, 2)]
                        np.testing.assert_allclose(draws[mode][side][index], expected, atol=1e-13, rtol=0)

    def test_joint_and_cold(self):
        for mode, curves in combined.bootstrap(self.samples).items():
            for grid, start in [('original', 2), ('extended', 0)]:
                result = self.report['analyses'][mode][grid]
                joint = np.ones(2000, dtype=bool)
                for a, b in audit.SIZE_PAIRS:
                    for k, name in enumerate(audit.OBSERVABLES):
                        row = result['comparisons'][f'{a}-{b}/{name}']
                        diff = (curves[a] - curves[b])[:, start:, k]
                        x = diff[1:]
                        joint &= ((x[:, 1:] * x[:, :-1] < 0).sum(1) + (x == 0).sum(1)) == 1
                        self.assertEqual(sum(row[t] for t in ('unique', 'none', 'multiple', 'invalid')), 2000)
                        self.assertAlmostEqual(row['cold_delta'], diff[0, -1])
                        self.assertAlmostEqual(row['cold_se'], np.std(x[:, -1], ddof=1))
                decision = result['crossing_decision']
                self.assertEqual(decision['minimum_unique'], 1900)
                self.assertEqual(decision['joint_unique'], joint.sum())
                self.assertFalse(decision['publishable'])


if __name__ == '__main__':
    unittest.main()
