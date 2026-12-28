"""Run with python3 -B CMC.rs/examples/test_perc_shift_audit.py."""
import unittest
from statistics import covariance, stdev

import perc_shift_audit as audit


class ScalingTests(unittest.TestCase):
    def test_exact_joint_powers_with_correlated_errors(self):
        rows = [dict(side=l, point=[0.54-a*l**(-0.625) for a in (0.65, 0.31)],
                     sd=[0.0002, 0.0003], rho=-0.4) for l in audit.SIDES[2:]]
        fits = audit.window(rows, 'joint')
        self.assertTrue(fits['stable'])
        for fit in fits['fits']:
            self.assertEqual(fit['nu'], 1.6)
            self.assertAlmostEqual(fit['pc'], 0.54, places=12)
            self.assertLess(fit['chi2'], 1e-18)
        with self.assertRaises(ValueError):
            audit.window(rows[:-1], 'R10')
        with self.assertRaises(ValueError):
            audit.window(rows[:-1] + rows[-2:-1], 'peak')

    def test_missing_cut_or_degenerate_covariance_is_rejected(self):
        fit = dict(lmin=32, closed=True, boundary=False, reduced=1., pc=0.54, nu=1.6)
        for fits in ([fit], [fit]*3):
            with self.assertRaises(ValueError):
                audit.stability(fits)
        with self.assertRaises(ValueError):
            audit.summarize((0.5, 0.5), [(0.3, 0.3), (0.5, 0.5), (0.7, 0.7)])

    def test_repeated_shard_and_disjoint_pc_support(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shard = ''.join(str(0.51 + i / 10000) + ',1'*111 + '\n' for i in range(64))
            (root / 'perc-4096.csv').write_text(shard * 24)
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                audit.load(root, 'holdout', 4096)
        lines = [(10, 0.5, 1e-8, []), (0, 0.45, 1e-8, []),
                 (0, 0.55, 1e-8, []), (10, 0.5, 1e-8, [])]
        self.assertFalse(audit.profile(lines, 2)['closed'])

    def test_peak_grid_uses_physical_coordinates(self):
        chi = [max(0, 16 - (i - 60.25)**2) for i in range(111)]
        for start, stride in ((0, 1), (0, 2), (1, 2)):
            self.assertAlmostEqual(audit.peak_location(chi[start::stride], start, stride),
                                   0.541, places=14)
        with self.assertRaisesRegex(ValueError, 'boundary'):
            audit.peak_location([2, 1, 0], 0, 1)
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            audit.peak_location([1, 3, 2, 3, 1], 0, 1)

    def test_refinement_requires_paired_fields_and_unchanged_counts(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'perc-4096.csv'
            coarse = list(range(1, 112))
            reference = [(0.55, audit.pack_counts(coarse, audit.GRID))]
            values = [i // 8 + 1 for i in range(881)]
            for p, counts in [(0.54, values), (0.55, values[:-1]),
                              (0.55, [0] + values[1:]), (0.55, [1, 2] + values[2:])]:
                path.write_text(','.join(map(str, [p, *counts])) + '\n')
                with self.assertRaises(ValueError):
                    audit.load_refinement(path, reference)
            path.write_text(','.join(map(str, [0.55, *values])) + '\n')
            self.assertEqual(audit.load_refinement(path, reference),
                             [(0.55, audit.pack_counts(values, audit.FINE_GRID))])
            with self.assertRaises(ValueError):
                audit.load_refinement(path, reference * 2)

    def test_crossing_width_cancels_location_and_recovers_power(self):
        for offset in (.30, .50):
            self.assertAlmostEqual(audit.crossing_width([offset + .001*i for i in range(101)]), .08)
        rows = [dict(side=s, width=.8*s**(-.625), sd=.0002) for s in audit.SIDES[2:]]
        fit = audit.width_fit(rows)
        self.assertEqual(fit['nu'], 1.6)
        self.assertAlmostEqual(fit['amplitude'], .8)
        self.assertEqual(fit['dof'], 4)
        self.assertTrue(fit['closed'])
        self.assertLess(fit['chi2'], 1e-20)
        with self.assertRaises(ValueError):
            audit.width_fit(rows[:-1]+[dict(rows[-1], sd=0.)])

    def test_strict_preserves_pooled_and_coarse_rejections(self):
        for pooled in (False, True):
            baseline = dict(primary_large_R10=dict(pooled=pooled))
            with self.assertRaises(ValueError):
                audit.strict_passes(baseline)
            for coarse in (False, True):
                holdout = dict(baseline, holdout=dict(stable=coarse))
                with self.assertRaises(ValueError):
                    audit.strict_passes(holdout)
                for fine in (False, True):
                    refined = dict(holdout, refinement=dict(stable=fine))
                    self.assertEqual(audit.strict_passes(refined), pooled and coarse and fine)

    def test_holdout_requires_every_cut_and_both_windows(self):
        windows = {w: {k: dict(stable=True) for k in ('R10', 'peak', 'joint')}
                   for w in ('fixed', 'shifted')}
        self.assertTrue(audit.holdout_passes(windows))
        for row in windows.values():
            for fit in row.values():
                fit['stable'] = False
                self.assertFalse(audit.holdout_passes(windows))
                fit['stable'] = True
        del windows['fixed']
        with self.assertRaises(ValueError):
            audit.holdout_passes(windows)


@unittest.skipUnless(audit.ROOT.is_dir(), 'local round nine fields required')
class RoundNine(unittest.TestCase):
    def test_initial_1024(self):
        point, draws = audit.sample(audit.ROOT, 'initial', 1024)
        self.assertEqual(point[0], 0.5262282202498886)
        self.assertAlmostEqual(point[1], 0.5339635169597633, places=13)
        self.assertEqual(len(draws), 200)
        x, y = zip(*draws)
        self.assertAlmostEqual(stdev(x), 0.0006201177413530818, places=14)
        self.assertAlmostEqual(stdev(y), 0.0005296625782909718, places=13)
        self.assertEqual(audit.summarize(point, draws)['cov'], covariance(x, y))

    def test_pooled_primary(self):
        with audit.Pool(5) as pool:
            rows = pool.starmap(audit.rung, [(audit.ROOT, 'pooled', s)
                                             for s in audit.SIDES[2:]])
        result = audit.window(rows, 'R10')
        self.assertFalse(result['stable'])
        for fit, expected in zip(result['fits'], (3.66926159, 3.04448391, 5.74823826)):
            self.assertAlmostEqual(fit['reduced'], expected, places=7)
        self.assertEqual(result['fits'][0]['nu95'], [1.704, 1.827])
        self.assertEqual(len(result['fits']), 3)
        self.assertAlmostEqual(rows[-1]['rho'], 0.27249155604811304, places=12)

        joint = audit.window(rows, 'joint')
        self.assertFalse(joint['stable'])
        for i, fit in enumerate(joint['fits']):
            self.assertEqual(fit['dof'], 8-2*i)
            self.check_cost(rows[i:], fit)
        correction = audit.corrected(rows[2:])
        for fit in correction['fixed']:
            self.check_cost(rows[2:], fit, fit['omega'])
        self.assertEqual(correction['grid_profile']['dof'], 1)
        self.assertEqual(correction['grid_profile']['chi2'],
                         min(f['chi2'] for f in correction['fixed']))

    def check_cost(self, rows, fit, omega=None):
        # Independently evaluate the quadratic form with explicit 2x2 inverses.
        total = 0
        a = fit['amplitudes']
        for row in rows:
            side = row['side']
            shift = side**(-1/fit['nu'])
            u, v = [(p-fit['pc']-shift*(a[j] + (a[j+2]*side**(-omega) if omega else 0))) / sd
                    for j, (p, sd) in enumerate(zip(row['point'], row['sd']))]
            rho = row['rho']
            total += (u*u - 2*rho*u*v + v*v)/(1-rho*rho)
        self.assertAlmostEqual(fit['chi2'], total, places=7)


if __name__ == '__main__':
    unittest.main()
