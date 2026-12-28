import math
import unittest
from pathlib import Path

import gibbs_confirmation as check


class Confirmation(unittest.TestCase):
    def test_factorial_design(self):
        jobs = list(check.jobs(Path('.')))
        self.assertEqual([j[1] for j in jobs], list(range(1700000, 1700032)))
        for i, job in enumerate(jobs):
            self.assertEqual(job[2:], (189, 81920, 196608, i % 2, (.625, .42)[i//2 % 2],
                                       (4, 1)[i//16]))

    def test_combined_uncertainty(self):
        a = dict(mean=.655, se=.0004)
        b = dict(mean=.656, se=.0003)
        result = check.contrast(a, b)
        self.assertAlmostEqual(result['z'], -2.)
        self.assertAlmostEqual(result['p'], math.erfc(math.sqrt(2)))
        self.assertTrue(result['compatible'])
        self.assertFalse(result['prediction_passed'])
        for bad in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                check.contrast(a, dict(b, se=bad))

    def test_fail_closed(self):
        rows = [dict(ess=[32, 32], steps=196608, label_swaps=0, seed=i) for i in range(16)]
        self.assertFalse(check.chain_checks(rows)['observed_reversal'])
        rows[0]['label_swaps'] = 1
        self.assertTrue(check.chain_checks(rows)['observed_reversal'])
        for v in (31.99, None, 196609):
            rows[-1]['ess'][0] = v
            self.assertEqual(check.chain_checks(rows)['ess_failures'], [15])
        with self.assertRaises(ValueError):
            check.chain_checks(rows[:-1])
        with self.assertRaises(ValueError):
            check.chain_checks(rows[:15]+[rows[0]])


if __name__ == '__main__':
    unittest.main()
