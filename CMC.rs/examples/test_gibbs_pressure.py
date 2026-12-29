import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gibbs_pressure as gp


class PressureTests(unittest.TestCase):
    def test_invalid_history_cli(self):
        with TemporaryDirectory() as tmp:
            current = Path(tmp)/'cmc-1226-r18/gibbs-1700000.jsonl'
            history = Path(tmp)/'cmc-1226-r17/gibbs-1700000.jsonl'
            current.parent.mkdir()
            history.parent.mkdir()
            ref = dict(seed=1700000, step=0, n=[125, 64], v=[200., 745.])
            history.write_text(json.dumps(ref))
            bad = dict(ref, p=['bad', .1], rb=[.62, .621])
            for raw, reason in [('{', b'Expecting'), ('['*10000, b'recursion'),
                                ('{}', b'seed'), (json.dumps(bad), b'1700000 step 0')]:
                with self.subTest(reason=reason):
                    current.write_text(raw)
                    result = subprocess.run([sys.executable, '-B', gp.__file__, '--root', tmp],
                                            capture_output=True)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(b'invalid pressure history', result.stderr)
                    self.assertIn(reason, result.stderr)
                    self.assertEqual(result.stdout, b'')

    def test_ideal_boundary(self):
        # q=v on [125,820]. Mean score is 2/V, strictly positive.
        for k in range(2):
            def integrand(v):
                return v * gp.residuals(v, 1 / v)[k]
            # Simpson is exact up through cubic.
            self.assertAlmostEqual(integrand(125) + 4 * integrand(472.5) + integrand(820), 0)
        self.assertAlmostEqual((820 - 125) / ((820**2 - 125**2) / 2), 2 / 945)

    def test_weighted_derivatives(self):
        # q proportional to v^3 (945-v)^2, normalized to one at the test point.
        for x in (150., 400., 790.):
            def products(v):
                q = (v / x)**3 * ((945 - v) / (945 - x))**2
                value = q * (v - 125) * (820 - v) / 695
                return value, value * (2 * v - 945) / 695

            h = .001
            result = gp.residuals(x, 3 / x - 2 / (945 - x))
            for lo, hi, analytic in zip(products(x - h), products(x + h), result):
                self.assertAlmostEqual((hi - lo) / (2 * h), analytic, places=8)

    def test_orientation(self):
        row = dict(n=[125, 64], v=[200., 745.], p=[.4, .1], rb=[.62, .621])
        first = gp.observe(row, 0)
        for key in ('n', 'v', 'p'):
            row[key].reverse()
        self.assertEqual(first, gp.observe(row, 1))
        self.assertAlmostEqual(first['raw_minus_rb'], .004)

    def test_seed_se(self):
        self.assertEqual(gp.summary([2., 4.]), dict(mean=3., se=1., outside_3se=False))
        self.assertTrue(gp.summary([3., 5.])['outside_3se'])

    def test_mismatch(self):
        row = dict(seed=1700000, step=0, n=[125, 64], v=[200., 745.], p=[.4, .1], rb=[.62, .621])
        gp.verify(row, row, 1700000, 0)
        for change in (dict(v=[200.00000000001, 745.]), dict(n=[124, 65]), dict(step=16), dict(seed=1700001)):
            with self.assertRaises(ValueError):
                gp.verify(row, row | change, 1700000, 0)

    def test_reject_unphysical_conditional_density(self):
        row = dict(seed=1700000, step=0, n=[125, 64], v=[200., 745.], p=[.4, .1], rb=[.62, .621])
        for change in (dict(rb=[0., .62]), dict(n=[125., 64]), dict(step=False)):
            with self.assertRaises(ValueError):
                gp.verify(row | change, row, 1700000, 0)

    def test_archive(self):
        if not gp.ARCHIVE.exists():
            self.skipTest('missing R16 report')
        old = json.loads(gp.ARCHIVE.read_bytes())
        self.assertEqual(gp.decisions(old), ('rejected', 'rejected'))
        old['arms']['4']['swaps'] += 1
        with self.assertRaises(ValueError):
            gp.decisions(old)

    def test_history(self):
        if not gp.ARCHIVE.exists():
            self.skipTest('missing R16 report')
        for seed in gp.SEEDS:
            for path in gp.paths(seed):
                if not path.exists():
                    self.skipTest(f'missing history {path}')
        report = gp.report()
        self.assertEqual(report['checked'], 16384)
        self.assertEqual(len(report['chains']), 8)
        saved = gp.RUN / 'gibbs-pressure.json'
        if saved.exists():
            self.assertEqual(json.loads(saved.read_text()), report)


if __name__ == '__main__':
    unittest.main()
