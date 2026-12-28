"""Analytic and archived checks for C04. Run with unittest discovery."""
import json
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    import perc_influence as audit


@unittest.skipIf(np is None, 'optional NumPy missing')
class InfluenceTests(unittest.TestCase):
    def test_parabola(self):
        x = np.arange(7)
        for step in (.004, .0005):
            result = audit.peaks(np.array([10 - (x - 2.3)**2]), step)
            self.assertAlmostEqual(result[0], .30 + step * 2.3)
        for curve in ([0, 1, 1, 0], [3, 2, 1]):
            with self.assertRaises(ValueError):
                audit.peaks(np.array([curve]), .004)

    def test_known_shift_and_correlated_noise(self):
        sides = np.array([128, 256, 512, 1024, 2048, 4096])
        points = .54 + sides[:, None]**(-.5) * np.array([-1., -.5])
        cov = np.array([[4., -1.], [-1., 1.]]) * 1e-8
        rows = [dict(side=int(s), point=p, sd=[.0002, .0001], cov=-1e-8)
                for s, p in zip(sides, points)]
        fit = audit.fit(rows)
        self.assertEqual(fit['nu'], 2.)
        self.assertAlmostEqual(fit['pc'], .54)
        self.assertAlmostEqual(fit['chi2'], 0.)
        points[2, 1] += .0004
        fit = audit.fit(rows)
        residual = points - fit['pc'] - sides[:, None]**(-1/fit['nu']) * fit['amplitudes']
        costs = np.sum((residual @ np.linalg.inv(cov)) * residual, axis=1)
        np.testing.assert_allclose(fit['by_size'], costs, atol=1e-9)
        self.assertAlmostEqual(sum(fit['by_observable']), fit['chi2'])

    def test_all_sizes_require_exact_grid_pairing(self):
        f = np.zeros((2, 882))
        f[:, 0] = [.3, .6]
        c = np.column_stack((f[:, 0], f[:, 1::8]))
        audit.check_pair(f, c)
        for idx in (0, 1, 881):
            wrong = f.copy()
            wrong[0, idx] += 1
            with self.assertRaises(ValueError):
                audit.check_pair(wrong, c)

    def test_archived_profiles(self):
        if not audit.SOURCE.is_file():
            self.skipTest('R11 strict-final missing')
        archive = json.loads(audit.SOURCE.read_text())
        for branch in ('holdout', 'refinement'):
            rows = archive['samples']['pooled'][4:] + archive[branch]['samples']
            fit = audit.fit(rows)
            expected = archive[branch]['windows']['shifted']['joint']['fits'][0]
            for key in ('pc', 'nu', 'amplitudes', 'pc95', 'nu95', 'chi2', 'dof',
                        'reduced', 'closed', 'boundary', 'whitened_residuals'):
                np.testing.assert_allclose(fit[key], expected[key], rtol=0, atol=1e-8)

    def test_paired_replay(self):
        try:
            archive = json.loads(audit.SOURCE.read_text())
            samples = audit.replay(4096, 200)
        except FileNotFoundError as error:
            self.skipTest(f'historical fields missing: {error}')
        for branch in ('holdout', 'refinement'):
            actual = audit.summary(4096, samples[branch])
            expected = archive[branch]['samples'][-1]
            for key in ('point', 'sd', 'cov', 'rho'):
                np.testing.assert_allclose(actual[key], expected[key], rtol=1e-8, atol=1e-15)
