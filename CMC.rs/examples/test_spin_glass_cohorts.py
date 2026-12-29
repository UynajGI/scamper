import json
import unittest

import spin_glass_combined as combined
import spin_glass_cohorts as cohorts

np = combined.np


@unittest.skipUnless(np is not None, 'NumPy unavailable')
class Cohorts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not combined.available():
            raise unittest.SkipTest('R6/R10/R11 archives unavailable')
        cls.samples, checks = combined.load()
        cls.result = cohorts.analyze(cls.samples, checks)

    def test_histories_and_decisions(self):
        r = self.result
        self.assertEqual(r['distinct_histories'], 2304)
        self.assertEqual(r['R11']['mixing'][10]['zero_trips'], 1)
        archive = json.loads((combined.ROOT / 'glass.json').read_text())
        for grid in ('original', 'extended'):
            self.assertEqual(r['independent_R11'][grid], archive[grid]['crossing_decision'])
        self.assertFalse(r['publishable'])

    def test_curves_and_covariance(self):
        for key, n in [('paired', 128), ('independent', 512)]:
            point = np.zeros((8, 2))
            cov = np.zeros((16, 16))
            for side, sign in [(8, 1), (10, -1)]:
                a, b, c = (self.samples[k][side] for k in ('R6', 'R10', 'R11'))
                x = c if n == 512 else (a + b) / 2
                point += sign * np.array([combined.audit.evaluate(col, side)
                                          for col in x.transpose(1, 0, 2)])
                mean = x.mean(0)
                step = (x - mean) * 1e-5
                plus, minus = [combined.noise.ratios(mean + d, side) for d in (step, -step)]
                cov += np.cov(((plus - minus) / 2e-5).reshape(n, 16).T) / n
            row = self.result[key]
            np.testing.assert_allclose(row['delta'], point, atol=1e-13)
            np.testing.assert_allclose(row['covariance'], cov, atol=1e-12)
            np.testing.assert_allclose(row['se'], np.sqrt(cov.diagonal()).reshape(8, 2))
            for k, cold in enumerate(row['cold']):
                self.assertEqual(cold['need'], -int(np.sign(point[-2, k])))
                self.assertEqual(cold['observed'], int(np.sign(point[-1, k])))

    def test_joint(self):
        r = self.result
        test = r['test']
        diff = np.subtract(r['paired']['delta'], r['independent']['delta']).ravel()
        cov = np.add(r['paired']['covariance'], r['independent']['covariance'])
        self.assertEqual(test['rank'], 16)
        self.assertAlmostEqual(test['condition'], np.linalg.cond(cov), places=5)
        self.assertAlmostEqual(test['chi_square'], diff @ np.linalg.solve(cov, diff))
        self.assertGreaterEqual(test['repeats'], 2000)
        self.assertEqual(test['p'], (1 + test['exceed']) / (1 + test['repeats']))
        with self.assertRaises(ValueError):
            cohorts.metric(np.repeat(cov[:1, :1], 256).reshape(16, 16))


if __name__ == '__main__':
    unittest.main()
