import math
import unittest
from statistics import NormalDist

try:
    import numpy as np
except ImportError:
    np = None
else:
    import perc_conditional as pc


@unittest.skipIf(np is None, 'requires NumPy')
class Conditional(unittest.TestCase):
    def test_invalid_archive_clis(self):
        import os
        import shutil
        import subprocess
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory

        # Keep fixed archive paths inside a disposable tree. Only the report
        # digests need real historical inputs to reach the CSV readers.
        source = Path(pc.__file__).parent
        with TemporaryDirectory() as tmp:
            scripts = Path(tmp)/'CMC.rs/examples'
            scripts.mkdir(parents=True)
            target = Path(tmp)/'target'
            for name in ('influence', 'prediction', 'branches', 'paired', 'calibration', 'conditional'):
                shutil.copyfile(source/f'perc_{name}.py', scripts/f'perc_{name}.py')
            for name, history, folder, filename, raw in (
                    ('branches', 'r15/perc.json', 'r15/fine', 'perc', 'nan,0\n'),
                    ('paired', 'r15/perc.json', 'r18', 'paired', '.2,.3#broken\n'),
                    ('calibration', 'r11/strict-final.json', 'r9', 'perc', 'broken\n'),
                    ('conditional', None, 'r20', 'means', '0,.2,1#broken\n')):
                with self.subTest(name=name):
                    if history:
                        path = Path(f'cmc-1226-{history}')
                        if not (pc.grid.TARGET/path).exists():
                            self.skipTest(f'requires {history}')
                        (target/path).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(pc.grid.TARGET/path, target/path)
                    directory = target/f'cmc-1226-{folder}'
                    directory.mkdir(parents=True)
                    for side in pc.grid.SIDES:
                        text = raw
                        if name == 'branches':
                            n = {512: 16384, 1024: 6144}.get(side, 32768)
                            text += ''.join(f'{i/n},0\n' for i in range(1, n))
                        (directory/f'{filename}-{side}.csv').write_text(text)
                    proc = subprocess.run([sys.executable, '-B', scripts/f'perc_{name}.py'],
                                          env=dict(os.environ, PYTHONPATH=str(source)),
                                          capture_output=True, timeout=15)
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertEqual(proc.stdout, b'')
                    self.assertNotIn(b'Traceback', proc.stderr)
                    expected = b'invalid reference thresholds' if name == 'branches' else raw.strip().split(',')[-1].encode()
                    self.assertIn(expected, proc.stderr)

    def test_invalid_field_thresholds(self):
        modes = np.array([[0., .2, 1.], [0., .2, -1.]])
        for threshold in (np.nan, np.inf, 0., 1., .2):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                pc.validate(np.array([[.2], [threshold]]), modes, 0)

    def test_identical_residuals(self):
        residuals = np.full(20, .17)
        weights = np.array([[1]*20, [2]*10+[0]*10])
        cuts = pc.crossings(residuals, .1, weights)
        np.testing.assert_allclose(cuts, .17 + .1*NormalDist().inv_cdf(.9), atol=1e-13, rtol=0)

    def test_weighted_residuals_and_tail(self):
        x = np.linspace(-.2, .2, 50)
        w = np.random.default_rng(2).multinomial(len(x), [1/len(x)]*len(x), 40)
        w[0] = 0
        w[0, 0] = len(x)
        for row, cut in zip(w, pc.crossings(x, .123, w), strict=True):
            self.assertAlmostEqual(sum(n*NormalDist(t, .123).cdf(-cut+2*t) for n, t in zip(row, x))/len(x), .1, places=11)
        with self.assertRaises(ValueError):
            pc.crossings(x, 0., w)
        with self.assertRaises(ValueError):
            pc.crossings(x, .1, w[:, 1:])

    def test_exporter_coordinates(self):
        if not (pc.grid.TARGET/'release/examples/perc_shift').is_file():
            self.skipTest('requires Release exporter')
        p = np.linspace(.001, .999, 401)
        values = pc.transform(p, '--threshold')
        upper = pc.transform(values, '--probability')
        lower = upper-2.**-52
        self.assertTrue(np.all(pc.transform(upper, '--threshold') < values))
        self.assertTrue(np.all(pc.transform(lower, '--threshold') >= values))
        expected = [NormalDist().cdf(-v) for v in values]
        np.testing.assert_allclose(upper, expected, atol=2e-9, rtol=0)
        with self.assertRaises(ValueError):
            pc.transform(np.array([2.]), '--threshold')

    def test_dc_scale(self):
        self.assertAlmostEqual(pc.sigma(2), math.sqrt((1+2*2**(-.75)+3**(-.75))/4))

    def test_pairing(self):
        data = np.array([[.2], [.3]])
        modes = np.array([[0., .2, 1.], [0., .2, -1.]])
        pc.validate(data, modes, 0)
        for bad in (modes[:1], modes+1, modes[::-1]*np.nan):
            with self.assertRaises(ValueError):
                pc.validate(data, bad, 0)


if __name__ == '__main__':
    unittest.main()
