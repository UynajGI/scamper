import gzip
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gibbs_intermediate as audit


class Intermediate(unittest.TestCase):
    def test_invalid_training_cli(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'cmc-1226-r9/gibbs-final.json'
            path.parent.mkdir()
            sizes = list(map(str, audit.history.SIZES))
            phase = dict(points=sizes, omit=sizes)
            invalid = dict(points=dict.fromkeys(sizes, dict(mean='bad', se=1)), omit=dict.fromkeys(sizes, {}), fit={})
            for raw in ['{', '['*10000, '{}', *(json.dumps(dict(batch='ninth', phases=[p, p]))
                                              for p in (phase, invalid))]:
                with self.subTest(raw=raw[:60]):
                    path.write_text(raw)
                    self.check_invalid(tmp)

    def check_invalid(self, tmp):
        result = subprocess.run([sys.executable, '-B', audit.__file__, '--root', tmp, '--workers', '1'],
                                capture_output=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(b'invalid intermediate data', result.stderr)
        self.assertEqual(result.stdout, b'')
        return result.stderr

    def test_invalid_gzip_cli(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tag in ('r9', 'r10', 'r11'):
                name = Path(f'cmc-1226-{tag}')/audit.history.FILES[tag][0]
                source = audit.history.TARGET/name
                if not source.exists():
                    self.skipTest(f'missing {name}')
                (root/name).parent.mkdir()
                (root/name).write_bytes(source.read_bytes())
            paths = [job[0] for job in audit.jobs(root/'cmc-1226-r15')]
            paths[0].parent.mkdir(parents=True)
            for data, reason in [(gzip.compress(b'')[:-4], b'end-of-stream'),
                                 (gzip.compress(b'')[:10]+b'\x07', b'Error -3')]:
                with self.subTest(reason=reason):
                    for path in paths:
                        path.write_bytes(data)
                    self.assertIn(reason, self.check_invalid(tmp))

    def test_prediction_and_shared_covariance(self):
        def point(n):
            return dict(mean=.5 + 3/n, se=.002)
        base = {n: point(n) for n in (152, 280, 407, 637)}
        new = {n: point(n) for n in (189, 243)}
        new[189]['mean'] += .005
        new[243]['mean'] -= .003
        result = audit.compare(base, new, 1)
        self.assertAlmostEqual(result['predicted'][189]['mean'], .5 + 3/189)
        self.assertGreater(result['covariance'], 0)
        naive = sum(p['z']**2 for p in result['predicted'].values())
        self.assertGreater(result['chi2'], naive)
        self.assertAlmostEqual(result['p'], math.exp(-result['chi2']/2))
        self.assertAlmostEqual(result['chi2'], audit.six_sizes(base, new)['fit']['chi2'])
        with self.assertRaises(ValueError):
            audit.compare({**base, 189: new[189]}, new, 1)
        with self.assertRaises(ValueError):
            audit.compare(base, {189: new[189]}, 1)
        with self.assertRaises(ValueError):
            audit.compare(base, {**new, 189: dict(mean=.5, se=0.)}, 1)

    def test_known_curvature(self):
        data = {n: dict(mean=.6 + 2/n - 2000/n**2, se=.0001)
                for n in (152, 189, 243, 280, 407, 637)}
        new = {n: data.pop(n) for n in (189, 243)}
        self.assertAlmostEqual(audit.compare(data, new, 2)['p'], 1)
        self.assertLess(audit.compare(data, new, 1)['p'], .05)
        with self.assertRaises(ValueError):
            audit.compare({n: v for n, v in data.items() if n != 152}, new, 2)

    def test_registered_design(self):
        rows = list(audit.jobs(audit.Path('.')))
        self.assertEqual(len(rows), 32)
        self.assertEqual([row[1] for row in rows], list(range(1600000,1600032)))
        for i, row in enumerate(rows):
            self.assertEqual(row[2:], ((189, 243)[i//16], 81920, 196608, i%2, .625))


if __name__ == '__main__':
    unittest.main()
