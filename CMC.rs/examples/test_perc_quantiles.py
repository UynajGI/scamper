import math
import unittest

import perc_quantiles as q


COV = [[(1 + (i == j)) * 1e-7 for j in range(9)] for i in range(9)]


def ladder(corrected):
    rows = []
    for i in range(8):
        x = 2**(-i/2)
        points = [.54 + (j-5)*.02*x + corrected*(j+1)*.001*x**3 for j in range(9)]
        rows.append(dict(side=32 << i, point=points, covariance=COV))
    return rows


class QuantileTests(unittest.TestCase):
    def test_whitening(self):
        w = q.inverse_cholesky(COV)
        for i, a in enumerate(w):
            for j, b in enumerate(w):
                self.assertAlmostEqual(math.sumprod(a, [math.sumprod(r, b) for r in COV]), i == j)
        for bad in ([COV[0]]*9, [[1.]*9]*9, COV[:-1], [[math.nan]*9]*9):
            with self.assertRaises(ValueError):
                q.inverse_cholesky(bad)

    def test_exact_profiles(self):
        for corrected in (False, True):
            fit = q.profile(ladder(corrected), (1.9, 2., 2.1), (.5, 1., 2.) if corrected else (None,))
            self.assertEqual(fit['nu'], 2.)
            self.assertEqual(fit['omega'], 1. if corrected else None)
            self.assertAlmostEqual(fit['pc'], .54)
            self.assertAlmostEqual(fit['amplitudes'][0], -.1)
            if corrected:
                self.assertAlmostEqual(fit['amplitudes'][-1], .009)
            self.assertEqual(fit['dof'], 51 if corrected else 61)
            self.assertLess(fit['chi2'], 1e-16)
        with self.assertRaises(ValueError):
            q.profile(ladder(True), (2.,), (1e-18,))

    def test_conditional_variance_and_cost(self):
        rows = ladder(False)
        rows[1]['point'][5] += .003
        chi, pc, var, _ = q.solver(rows, False)(2., None)
        x = [2**(-i/2) for i in range(8)]
        residual = [1 - v*sum(x)/math.sumprod(x, x) for v in x]
        self.assertAlmostEqual(var / (1e-6 / (9*sum(residual))), 1.)
        self.assertAlmostEqual(pc, .54 + .003*residual[1]/(9*sum(residual)))
        self.assertAlmostEqual(chi, .003**2 * 9e6 * (1-x[1]**2/math.sumprod(x, x)) - (pc-.54)**2/var)

    def test_support(self):
        grid = tuple(range(7))
        for ids in ([0, 1], [2], [2, 3, 5], [5, 6]):
            self.assertFalse(q.support(grid, ids)['closed'])
        self.assertTrue(q.support(grid, [2, 3])['closed'])
        self.assertEqual(q.merge([(1, 2), (3, 4), (1.5, 2.5)]), [[1, 2.5], [3, 4]])
        self.assertEqual(q.components({(1, 1), (1, 2), (2, 3)}), 2)
        self.assertTrue(set(q.audit.OMEGAS) <= set(q.OMEGAS))

    def test_all_nuisance_nodes_contribute_to_pc(self):
        rows = ladder(True)
        nus, omegas = (1.999, 2., 2.001), (.99, 1., 1.01)
        fit = q.profile(rows, nus, omegas)
        solve = q.solver(rows, True)
        bounds = []
        for nu in nus:
            for omega in omegas:
                chi, pc, var, _ = solve(nu, omega)
                radius = math.sqrt((q.audit.DELTA-(chi-fit['chi2']))*var)
                bounds.append((pc-radius, pc+radius))
        self.assertEqual(fit['pc95']['ranges'], [[min(a for a, _ in bounds), max(b for _, b in bounds)]])
        self.assertFalse(any(fit['best_edge'].values()))
        self.assertEqual(fit['omega95']['edge'], [True, True])
        self.assertFalse(fit['closed'])

    @unittest.skipUnless((q.audit.ROOT.parent/'cmc-1226-r10/perc-4096.csv').is_file(),
                         'R10 holdout fields required')
    def test_raw_holdout(self):
        row = q.sample(q.audit.ROOT.parent, 4096)
        self.assertEqual(row['fields'], 1536)
        self.assertEqual(len(row['point']), 9)
        self.assertGreater(row['covariance'][0][-1], 0)


if __name__ == '__main__':
    unittest.main()
