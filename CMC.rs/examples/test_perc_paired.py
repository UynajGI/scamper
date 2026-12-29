import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    import perc_paired as paired


@unittest.skipIf(np is None, 'requires NumPy')
class Paired(unittest.TestCase):
    def test_empty_pair(self):
        with self.assertRaises(ValueError):
            paired.check(np.empty((0, 2)), np.empty(0))

    def test_resampling_entire_fields(self):
        p = np.linspace(.3, .6, 257)
        obs = paired.statistics(32, np.column_stack((p, p+.02)), 205, 15)
        np.testing.assert_allclose(obs[:, 2:] - obs[:, :2], .02, atol=1e-14)
        np.testing.assert_allclose(obs[0], [.33, .45, .35, .47])
        np.testing.assert_array_equal(obs[:201], paired.statistics(32, np.column_stack((p, p+.02)), 200, 15))

    def test_distinct_streams(self):
        x = np.linspace(.35, .55, 200).reshape(-1, 2)
        left, right = (paired.statistics(32, x, 205, cohort) for cohort in (14, 15))
        np.testing.assert_array_equal(left[0], right[0])
        self.assertFalse(np.array_equal(left[1:201], right[1:201]))
        self.assertFalse(np.array_equal(left[201:], right[201:]))

    def test_replay_guard(self):
        p = np.array([.1, .19, .2])
        a = np.column_stack((p, p+.01))
        paired.check(a, p)
        for bad in (a[::-1], a[:-1], a[:, :1], a*0, np.column_stack((p, p*np.nan)),
                    np.column_stack((p, np.ones(3)*.4))):
            with self.assertRaises(ValueError):
                paired.check(bad, p)

    def test_fixed_profile(self):
        rows = [dict(side=s, point=[.55-.3*s**(-.75), .54], sd=[.001,.001], cov=0.,rho=0.)
                for s in paired.SIDES]
        out = paired.fixed(rows)
        self.assertEqual(out['dof'], 4)
        self.assertLess(out['chi2'], 1e-18)
        self.assertAlmostEqual(out['pc'], .55)


if __name__ == '__main__':
    unittest.main()
