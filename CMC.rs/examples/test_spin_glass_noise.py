import json
from pathlib import Path
import subprocess
import unittest

import spin_glass_audit as audit

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    import spin_glass_noise as noise


TARGET = Path(__file__).resolve().parents[2] / 'target'
RUST = TARGET / 'release/examples/spin_glass_3d'


@unittest.skipUnless(RUST.is_file(), 'release spin_glass_3d unavailable')
class Sampling(unittest.TestCase):
    def test_real_ladders(self):
        raw = subprocess.check_output([RUST, '--cubic', '4', '64', '16', '128',
                                       '317:11', '319:23'])
        for row in audit.parse_rows([json.loads(s) for s in raw.splitlines()], RUST):
            self.assertNotEqual(*row['ladders'])
            slots = row['temperatures']
            self.assertEqual([s['beta'] for s in slots], [i / 10 for i in range(13)])
            self.assertAlmostEqual(slots[0]['sk_min']['mean'], 1, delta=.08)
            self.assertAlmostEqual(slots[0]['overlap_squared']['mean'], 1 / 64, delta=.003)
            self.assertLess(slots[-1]['energy']['mean'], slots[0]['energy']['mean'])


@unittest.skipUnless(np is not None, 'NumPy unavailable')
class Noise(unittest.TestCase):
    def test_derivative(self):
        x = np.array([[.25, .125, 8.]])
        np.testing.assert_allclose(noise.ratios(x, 8)[0], audit.evaluate(x, 8))
        for step in np.eye(3) * 1e-6:
            actual = (noise.ratios(x + step, 8) - noise.ratios(x - step, 8)) / 2
            np.testing.assert_allclose(noise.project(x, step, 8), actual, atol=1e-14)

    def test_paired_variance(self):
        # Independent calibration count must never enter the target denominator.
        x = np.array([[-2., 2.], [0., 0.], [2., -2.]])
        total, thermal = noise.components(x, x[:2] + 3)
        np.testing.assert_allclose(total, np.array([[4, -4], [-4, 4]]) / 3)
        np.testing.assert_allclose(thermal, total / 4)

    def test_roots(self):
        self.assertEqual(noise.roots([1, 2, 3], [-1, 0, 1]), [2])
        self.assertEqual(noise.roots([1, 2, 3], [-1, 1, -1]), [1.5, 2.5])
        self.assertIsNone(noise.roots([1, 2], [1, np.nan]))

    def test_history(self):
        if not noise.available():
            self.skipTest('R6/R10/R11 archives unavailable')
        report = noise.analyze()
        for grid, joint in [('original', 437), ('extended', 447)]:
            self.assertEqual(report[grid]['joint_unique'], joint)
        self.assertFalse(report['mixing_passed'])
        limits = report['fixed_center_gaussian_floor_unique_upper_bound']['original']
        self.assertAlmostEqual(limits['binder'], .23251229)
        self.assertAlmostEqual(limits['xi_over_l'], .42760765)
        for name, delta in [('binder', .005925631456473068), ('xi_over_l', .00418840121827091)]:
            cold = report['difference'][name][-1]
            self.assertAlmostEqual(cold['delta'], delta)
            self.assertAlmostEqual(cold['total_se']**2, cold['floor_se']**2 + cold['thermal_se']**2)
            self.assertGreater(cold['floor_se'], cold['thermal_se'])


if __name__ == '__main__':
    unittest.main()
