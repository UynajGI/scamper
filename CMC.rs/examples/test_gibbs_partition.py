import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gibbs_partition as gp


def ideal(v, z, n=8):
    weights = [(v*z)**k / math.factorial(k) for k in range(n+1)]
    p = [w / sum(weights) for w in weights]
    return gp.stitch([(a*(i+2), b*(i+2)) for i, (a, b) in enumerate(zip(p, p[1:]))], z)


class PartitionTests(unittest.TestCase):
    def test_invalid_window_cli(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'partition-0.jsonl').write_text('{')
            for options in ([], ['--confirm']):
                with self.subTest(options=options):
                    result = subprocess.run([sys.executable, '-B', gp.__file__, tmp, *options],
                                            capture_output=True)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(b'Expecting', result.stderr)
                    self.assertEqual(result.stdout, b'')
                    self.assertFalse((root/'partition-joint.json').exists())
            path = root/'partition-coverage-0.jsonl'
            row = dict(seed=2200000, k=0, v=146.71875, z=.025, hist=[1, 499999],
                       crossings=[1, 1], seconds='bad')
            rest = ''.join(json.dumps(dict(seed=i))+'\n' for i in range(15))
            for first, reason in [('{', b'Expecting'), ('['*10000, b'recursion'),
                                  ('{}', b'seed'), (json.dumps(row), b'invalid metadata')]:
                with self.subTest(reason=reason):
                    path.write_text(first+'\n'+rest)
                    result = subprocess.run([sys.executable, '-B', gp.__file__, tmp, '--coverage'],
                                            capture_output=True)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(reason, result.stderr)
                    self.assertEqual(result.stdout, b'')
                    self.assertFalse((root/'partition-joint.json').exists())

    def test_factorial_empty_and_activity(self):
        for v in (125, 150, 175):
            for z in (.003, .025, 1.7):
                for n, q in enumerate(ideal(v, z)):
                    self.assertAlmostEqual(q, n*math.log(v)-math.lgamma(n+1), places=12)

    def test_missing(self):
        for pair in [(0, 1), (2, 0), (1, math.nan)]:
            with self.assertRaises(ValueError):
                gp.stitch([pair], .025)
        with self.assertRaises(ValueError):
            gp.stitch([(1, 2)], 0)

    def test_window_counts(self):
        row = dict(seed=2100000, k=0, v=gp.grid(32)[0], z=.025, hist=[70000, 430000],
                   crossings=[21001, 21000], seconds=.01)
        gp.validate_window(row, 2100000, row['v'], 0)
        for update in (dict(hist=[70000., 430000]), dict(crossings=[100, 200]),
                       dict(crossings=[70001, 70001]), dict(k=False), dict(seconds=-1)):
            with self.assertRaises(ValueError):
                gp.validate_window(row | update, 2100000, row['v'], 0)

    def test_empty_window_preserved_only_for_screen(self):
        row = dict(seed=2200188, k=188, v=146.71875, z=.025, hist=[500000, 0],
                   crossings=[0, 0], seconds=1.)
        args = (row, row['seed'], row['v'], row['k'])
        with self.assertRaises(ValueError):
            gp.validate_window(*args)
        self.assertIsNone(gp.screen_link(*args))
        with self.assertRaises(ValueError):
            gp.screen_link(row | dict(crossings=[1, 0]), *args[1:])

    def test_coverage(self):
        root = gp.Path(gp.__file__).resolve().parents[2] / 'target/cmc-1226-r18'
        if not (root / 'partition-coverage-0.jsonl').exists():
            self.skipTest('R18 coverage absent')
        result = gp.coverage(root)
        self.assertEqual(len(result['links']), 128)
        self.assertEqual(result['windows'], 256)
        self.assertEqual(len(result['broken']), sum(v is None for r in result['links'] for v in r['log_ratios']))

    def test_real_windows(self):
        root = gp.Path(gp.__file__).resolve().parents[2] / 'target/cmc-1226-r18'
        if not (root / 'partition-32-0.jsonl').exists():
            self.skipTest('R18 windows absent')
        report = gp.confirm(root)
        self.assertEqual(report['windows'], 7168)
        self.assertTrue(report['contrasts']['16-8']['side']['flag'])
        self.assertEqual(len(report['groups']), 8)
        for group in report['groups']:
            self.assertAlmostEqual(sum(map(sum, group['joint'])), 1)

    def test_swap(self):
        a = [ideal(v, .01) for v in gp.grid(4)]
        b = [ideal(v*1.1, .04) for v in gp.grid(4)]
        ab, ba = gp.joint(a, b), gp.joint(b, a)
        for row, other in zip(ab, reversed(ba)):
            for x, y in zip(row, reversed(other)):
                self.assertAlmostEqual(x, y, places=14)

    def test_dv_and_binomial(self):
        for m in (8, 16, 128):
            vs = gp.grid(m)
            a = [ideal(v, .025) for v in vs]
            p = gp.joint(a, a)
            self.assertAlmostEqual(sum(map(sum, p)), 1)
            for v, row in zip(vs, p):
                self.assertAlmostEqual(sum(row), 1/m, places=13)
                for k, w in enumerate(row):
                    expected = math.comb(8, k)*(v/300)**k*(1-v/300)**(8-k)
                    self.assertAlmostEqual(w*m, expected, places=12)
            # Var(n) = N/4 + N(N-1) Var(v/V), exact midpoint error.
            var = sum(w*(k-4)**2 for row in p for k, w in enumerate(row))
            self.assertAlmostEqual(var, 2 + 56*(50/300)**2/12*(1-1/m**2), places=12)


if __name__ == '__main__':
    unittest.main()
