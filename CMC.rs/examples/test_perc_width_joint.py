import math
import unittest

import perc_width_joint as joint


class WidthJointTests(unittest.TestCase):
    def test_three_correlated_observations(self):
        cov = [[4., 2., -2.], [2., 5., 1.], [-2., 1., 6.]]
        matrix = joint.inverse_cholesky(cov)
        for i, a in enumerate(matrix):
            for j, b in enumerate(matrix):
                value = math.sumprod(a, [math.sumprod(row, b) for row in cov])
                self.assertAlmostEqual(value, float(i == j))
        for invalid in ([[1., 1., 0.], [1., 1., 0.], [0., 0., 1.]],
                        [[1., 0., 0.], [0., 1., 0.], [0., 0., math.nan]]):
            with self.assertRaises(ValueError):
                joint.inverse_cholesky(invalid)

    def test_width_has_zero_intercept(self):
        rows = [dict(side=l, point=[.54 - .7/l**.5, .54 - .2/l**.5, 1.5/l**.5],
                     covariance=[[1e-6, 0., -4e-7], [0., 1e-6, 0.], [-4e-7, 0., 1e-6]])
                for l in (32, 64, 128, 256, 512, 1024)]
        fit = joint.leading(rows)
        self.assertEqual(fit['nu'], 2.)
        self.assertAlmostEqual(fit['pc'], .54)
        self.assertEqual(fit['dof'], 13)
        self.assertLess(fit['chi2'], 1e-16)
        for row in rows:
            row['point'][2] += .05
        self.assertGreater(joint.leading(rows)['reduced'], 3)


if __name__ == '__main__':
    unittest.main()
