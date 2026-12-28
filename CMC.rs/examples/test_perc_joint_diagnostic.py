"""Run with python3 -B CMC.rs/examples/test_perc_joint_diagnostic.py."""
import json
import math
import unittest
from statistics import NormalDist

import perc_joint_diagnostic as diagnostic


class JointTests(unittest.TestCase):
    def test_delta_correlated_pair(self):
        row = dict(side=32, point=[.5, NormalDist().cdf(1)], sd=[.01, .02],
                   cov=-.00008, rho=-.4)
        result = diagnostic.gaussian(row)
        factor = math.sqrt(2*math.pi)
        self.assertAlmostEqual(result['point'][1], 1)
        self.assertAlmostEqual(result['sd'][0], .01*factor)
        self.assertAlmostEqual(result['sd'][1], .02*factor*math.exp(.5))
        self.assertAlmostEqual(result['cov'], -.00008*factor**2*math.exp(.5))
        self.assertAlmostEqual(result['rho'], -.4)
        with self.assertRaises(ValueError):
            diagnostic.gaussian(dict(row, point=[1, .5]))

    def test_negative_gaussian_intercept_and_misspecified_p(self):
        rows = [dict(side=l, point=[NormalDist().cdf(-.3-a*l**(-.625)) for a in (4, 1)],
                     sd=[.0001, .0002], cov=1e-8, rho=.5) for l in diagnostic.SIDES]
        fit = diagnostic.fit(rows, 'z')
        self.assertTrue(fit['closed'])
        self.assertAlmostEqual(fit['zc'], -.3)
        self.assertAlmostEqual(fit['pc'], NormalDist().cdf(-.3))
        self.assertEqual(fit['nu'], 1.6)
        self.assertLess(fit['chi2'], 1e-18)
        self.assertGreater(diagnostic.fit(rows, 'p')['reduced'], 3)

    @unittest.skipUnless(diagnostic.SOURCE.is_file(), 'R11 archive unavailable')
    def test_strict_report_replay(self):
        source = json.loads(diagnostic.SOURCE.read_text())
        result = diagnostic.compare(source)
        self.assertFalse(result['original']['strict'])
        self.assertFalse(result['original']['primary_large_R10']['pooled'])
        for grid in ('holdout', 'refinement'):
            data = result[grid]
            for scale in ('p', 'z'):
                fits = data[scale]['fits']
                self.assertEqual([f['lmin'] for f in fits], [32, 64, 128, 256, 512])
                self.assertEqual([f['reduced'] > 3 for f in fits], [True]*3 + [False]*2)
                for name in ('fixed', 'shifted'):
                    self.assertFalse(data[scale][name]['stable'])
                self.assertEqual(len(data[scale]['predictions']), 12)
            for name, start in [('fixed', 0), ('shifted', 2)]:
                expected = source[grid]['windows'][name]['joint']['fits']
                for actual, ref in zip(data['p']['fits'][start:start+3], expected, strict=True):
                    for key in ref:
                        self.assertEqual(actual[key], ref[key])
            original = [r for r in source[grid]['predictions'] if r['model'] == 'joint']
            for pred, ref in zip(data['p']['predictions'], original, strict=True):
                for key in ref:
                    self.assertEqual(pred[key], ref[key])


if __name__ == '__main__':
    unittest.main()
