import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    import perc_branches as b


@unittest.skipIf(np is None, 'requires NumPy')
class Branches(unittest.TestCase):
    def test_missing_controls(self):
        with self.assertRaises(ValueError):
            b.evaluate({}, 'joint')

    def test_profile_recovers_exact_exponent_and_cross_control(self):
        def rows(nu):
            return [dict(side=s, point=[.56-.8*s**(-1/nu), .56-.4*s**(-1/nu)],
                         sd=[.0001, .00015], cov=3e-9, rho=.2) for s in b.SIDES]
        a = rows(4/3)
        line = b.costs(a, 'joint', np.array([4/3, 1.333, 1.334]))
        self.assertLess(line[0], 1e-16)
        self.assertGreater(min(line[1:]), 1e-5)
        curves = [b.costs(rows(t), 'joint', b.NU) for t in (4/3, 1.6)]
        self.assertEqual(b.compare(curves[0], curves[0])['delta_chi2'], 0)
        self.assertTrue(b.compare(*curves)['separated'])
        self.assertAlmostEqual(b.compare(*curves)['delta_chi2'], b.compare(*curves[::-1])['delta_chi2'])
        for model in ('R10', 'peak', 'joint'):
            self.assertLess(b.costs(a, model, np.array([4/3]))[0], 1e-16)

    def test_invalid_covariance_and_dimensions(self):
        r = [dict(side=s, point=[.3, .4], sd=[.01, .01], cov=.0001, rho=1.) for s in b.SIDES]
        with self.assertRaises(ValueError):
            b.costs(r, 'joint', b.NU)
        for x in [np.zeros(4), np.full_like(b.NU, np.nan)]:
            with self.assertRaises(ValueError):
                b.compare(x, np.zeros_like(b.NU))

    def test_unresolved_boundary(self):
        x = (b.NU-.4)**2 * 1000
        y = (b.NU-2)**2 * 1000
        self.assertFalse(b.compare(x, y)['separated'])
        self.assertFalse(b.compare(np.minimum(x,y), y)['closed'])
