import json
import math
import subprocess
import sys
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    import perc_prediction as p


@unittest.skipIf(np is None, 'requires NumPy')
class Prediction(unittest.TestCase):
    def test_cli_corrupt_reports(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'report.json'
            for raw in ('['*20000 + ']'*20000, '{"200":{}}', '{"x":1e999}', '{"x":1,"x":2}'):
                with self.subTest(raw=raw[:20]):
                    path.write_text(raw)
                    proc = subprocess.run([sys.executable, '-B', p.__file__, path, path],
                                          capture_output=True, timeout=10)
                    self.assertEqual(proc.stdout, b'')
                    self.assertNotIn(b'Traceback', proc.stderr)
                    self.assertEqual(proc.returncode, 2, proc.stderr)

    def test_recovery_and_boundary(self):
        for nu in (1.75, 6.):
            rows = [dict(side=s, point=(.54 + s**(-1/nu) * (
                np.array([-.42, -.21]) + np.array([.15, -.1])/math.sqrt(s))).tolist(),
                sd=[.0001, .0002], cov=1e-8, rho=.5) for s in p.SIDES[:6]]
            fit = p.fit(rows, .5)
            self.assertEqual(fit['nu'], nu)
            self.assertAlmostEqual(fit['pc'], .54)
            np.testing.assert_allclose(fit['amplitudes'], [-.42, -.21, .15, -.1])
            self.assertEqual(fit['boundary'], nu == 6.)
            if nu == 6.:
                self.assertFalse(fit['closed'])

    def test_prediction_uses_training_correction(self):
        for correction in (.75, 'inverse-log'):
            with self.subTest(correction=correction):
                rows = []
                for s in p.SIDES:
                    f = 1/math.log(s) if correction == 'inverse-log' else s**(-correction)
                    values = [.54 + s**(-1/1.75)*(a+b*f) for a, b in ((-.42, .15), (-.21, -.1))]
                    rows.append(dict(side=s, point=values, sd=[.0001, .0002], cov=1e-8, rho=.5))
                base = p.fit(rows[:6], correction)
                self.assertEqual(base['nu'], 1.75)
                held = p.predict(rows[:6], rows[6:], base, correction)
                self.assertLess(held['conditional_chi2'], 1e-14)
                for item, row in zip(held['by_size'], rows[6:], strict=True):
                    np.testing.assert_allclose(item['prediction'], row['point'], rtol=0, atol=1e-12)

    def test_invalid_report_json(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path

        for raw in ('{"x":1,"x":2}', '{"x":[{"a":0,"a":1}]}',
                    '{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}', '{"x":1e999}'):
            with TemporaryDirectory() as tmp:
                bad, good = Path(tmp)/'invalid.json', Path(tmp)/'empty.json'
                bad.write_text(raw)
                good.write_text('{}')
                for paths in ((bad, good), (good, bad)):
                    with self.subTest(raw=raw, paths=paths), self.assertRaises(ValueError):
                        p.report(*paths, False)

    def test_branches_extra_argument(self):
        script = p.R14.parents[2] / 'CMC.rs/examples/perc_branches.py'
        proc = subprocess.run([sys.executable, '-B', script, 'extra'],
                              capture_output=True, timeout=3)
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn(b'usage:', proc.stderr)

    def test_invalid(self):
        row = dict(side=32, point=[.4, .5], sd=[.01, .01], cov=0., rho=0.)
        for change in (dict(side=64), dict(cov=.0001, rho=1.), dict(sd=[0., .01]),
                       dict(point=[.4, math.nan]), dict(rho=.2), dict(point=[True, .5])):
            with self.assertRaises(ValueError):
                p.validate([dict(row, **change)], (32,))
        self.assertEqual(subprocess.run([sys.executable, '-B', p.__file__, __file__, __file__],
                                        capture_output=True).returncode, 2)

    @unittest.skipUnless(np is not None and p.R14.exists() and p.R15.exists(), 'requires R14/R15')
    def test_frozen_cohorts(self):
        proc = subprocess.run([sys.executable, '-B', p.__file__], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertFalse(report['passed'])
        for count in ('200', '2000'):
            a = json.loads(p.R14.read_text())[count]['samples']
            b = json.loads(p.R15.read_text())[count]['refinement']
            for model, k in [('leading', 4), ('corrected', 6)]:
                runs = report[count][model]
                for name, other in [('R14', b['rows']), ('R15', a[:6]), ('pooled', None)]:
                    run = runs[name]
                    fit = run['training']['fits'][0]
                    self.assertEqual(fit['dof'], (24 if other is None else 12)-k)
                    if name == 'R15' and k == 4:
                        for got, ref in zip(run['training']['fits'], b['joint']['fits'], strict=True):
                            for key in ('nu', 'pc', 'chi2', 'pc95', 'nu95', 'closed'):
                                np.testing.assert_allclose(got[key], ref[key], atol=1e-8, rtol=0)
                    checks = [('large', a[6:])]
                    if other is not None:
                        checks.append(('cross', other))
                    for key, rows in checks:
                        result = run[key]
                        loss = 0.
                        for r, item in zip(rows, result['by_size'], strict=True):
                            s = r['side']
                            amp = np.array(fit['amplitudes'])
                            y = fit['pc'] + s**(-1/fit['nu'])*(amp[:2] + (
                                amp[2:]/math.sqrt(s) if k == 6 else 0))
                            np.testing.assert_allclose(item['prediction'], y)
                            d = r['point'] - y
                            cov = np.diag(np.square(r['sd']))
                            cov[0, 1] = cov[1, 0] = r['cov']
                            loss += d @ np.linalg.solve(cov, d)
                        self.assertAlmostEqual(loss, result['conditional_chi2'])
                        self.assertEqual(result['nominal_df'], 2*len(rows))
                        self.assertAlmostEqual(result['delta_chi2'], result['refit']['chi2']-fit['chi2'])
                        self.assertTrue(0 <= result['delta_chi2'] <= loss + 1e-8)
                        if key == 'large':
                            x = result['delta_chi2']/2
                            self.assertAlmostEqual(result['nominal_p'], math.exp(-x)*(1+x))


if __name__ == '__main__':
    unittest.main()
