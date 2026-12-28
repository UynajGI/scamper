"""Independent C05 checks against the local archives."""
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    import gibbs_collective_influence as audit


@unittest.skipIf(np is None, 'optional NumPy missing')
class InfluenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = Path('target')
        if not all((cls.target/name).is_file() for name in (audit.R20, audit.R15)):
            raise unittest.SkipTest('local R20 and R15 summaries required')
        cls.result = audit.diagnose(cls.target)

    def test_archive_and_decision(self):
        archive = json.loads((self.target/audit.R20).read_bytes())
        self.assertTrue(self.result['archive_verified'])
        self.assertFalse(self.result['original']['passed'])
        self.assertFalse(self.result['original']['publishable'])
        for key, value in self.result['original'].items():
            self.assertEqual(value, archive[key])
        for i, name in enumerate(('low_density', 'high_density')):
            phase = self.result['phases'][name]
            original = archive['phases'][i]
            for key, value in original['fit'].items():
                self.assertAlmostEqual(phase['fit'][key], value, places=10)
            for n, row in phase['sizes'].items():
                loo = row['loo']
                expected = archive['diagnostics'][i]['omit_shift_se'][str(n)]
                self.assertAlmostEqual(loo['omit_shift_se'], expected, places=10)
                self.assertAlmostEqual(loo['intercept_delta'],
                                       original['omit'][str(n)]['intercept'] - original['fit']['intercept'])

    def test_deletion_identities(self):
        for phase in self.result['phases'].values():
            rows = phase['sizes']
            self.assertEqual(set(rows), {637, 407, 280, 152})
            self.assertAlmostEqual(sum(r['leverage'] for r in rows.values()), 2)
            for row in rows.values():
                h, loo = row['leverage'], row['loo']
                self.assertTrue(0 < h < 1)
                self.assertAlmostEqual(loo['error']/row['se'], row['residual_over_se']/(1-h))
                self.assertAlmostEqual(loo['prediction_variance']/row['se']**2, h/(1-h))
                self.assertAlmostEqual(loo['error_se']/row['se'], 1/math.sqrt(1-h))
                self.assertAlmostEqual(loo['z'], row['standardized_residual'])
                self.assertAlmostEqual(loo['z']**2, phase['fit']['chi2'] - loo['fit']['chi2'])

    def test_correlated_prediction(self):
        for name, expected in [('low_density', 1.20097177083), ('high_density', 29.83458498368)]:
            result = self.result['r15_prediction'][name]
            self.assertEqual(result['order'], (189, 243))
            a, b = (result['sizes'][n] for n in result['order'])
            shared = result['prediction_covariance']
            u, v = shared[0][0] + a['se']**2, shared[1][1] + b['se']**2
            c = shared[0][1]
            self.assertGreater(c, 0)
            x, y = (r['mean'] - r['predicted'] for r in (a, b))
            self.assertAlmostEqual(result['chi2'], (v*x*x - 2*c*x*y + u*y*y)/(u*v - c*c))
            self.assertAlmostEqual(result['chi2'], expected)
            self.assertNotAlmostEqual(result['chi2'], a['z']**2 + b['z']**2)
            self.assertEqual(result['dof'], 2)
            self.assertAlmostEqual(result['p_value'], math.exp(-expected/2), places=12)

    def test_wrong_fingerprint_exits_two(self):
        for option, wrong in [('--r20', audit.R15), ('--r15', audit.R20)]:
            with self.subTest(option=option):
                proc = subprocess.run([sys.executable, '-B', audit.__file__, option, self.target/wrong],
                                      capture_output=True, text=True)
                self.assertEqual(proc.returncode, 2)
                self.assertIn('SHA-256 mismatch', proc.stderr)
                self.assertEqual(proc.stdout, '')
