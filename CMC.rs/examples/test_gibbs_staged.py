import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import gibbs_staged as staged


class Staged(unittest.TestCase):
    def test_factorial_and_bias(self):
        self.assertAlmostEqual(staged.ratio(3, 160., .025, math.log(3), 5, 15), 0.)
        self.assertAlmostEqual(staged.ratio(0, 125., .025, 0., 10, 10), math.log(3.125))
        self.assertIsNone(staged.ratio(0, 125., .025, 0., 0, 2))

    def test_impossible_histories(self):
        base = dict(k=0, v=146.71875, bank=0, seed=2300000, bias=[0.]*25,
                    hist=[[200000]+[0]*24 for _ in range(20)], edges=[[0, 0]]*24,
                    passages=[0, 0], start=0, end=0)
        for block in ([199999, 0, 1]+[0]*22, [0, 200000]+[0]*23,
                      [199999, 1]+[0]*23):
            with self.subTest(block=block), self.assertRaises(ValueError):
                staged.audit(dict(base, hist=[block]+base['hist'][1:]), 0)
        walk = dict(base, edges=[[1, 1]]*24,
                    hist=[[199953]+[2]*23+[1]]+base['hist'][1:])
        self.assertFalse(staged.audit(dict(walk, passages=[0, 1]), 0)['passed'])
        self.assertFalse(staged.audit(dict(walk, passages=[1, 1]), 0)['passed'])
        with self.assertRaises(ValueError):
            staged.audit(walk, 0)
        with self.assertRaises(ValueError):
            staged.audit(dict(walk, passages=[1, 0]), 0)

    @unittest.skipUnless((staged.ROOT/'mobile-23.json').exists(), 'requires R19')
    def test_invalid_cli(self):
        for prefix in ('staged', 'mobile'):
            with self.subTest(prefix=prefix), TemporaryDirectory() as directory:
                for i in range(24):
                    name = f'{prefix}-{i}.json'
                    source = staged.ROOT/name
                    dest = Path(directory)/name
                    if i:
                        dest.symlink_to(source)
                        continue
                    row = json.loads(source.read_bytes())
                    row['passages'] = [0, 0]
                    dest.write_text(json.dumps(row))
                cmd = [sys.executable, '-B', staged.__file__, '--root', directory]
                if prefix == 'mobile':
                    cmd.append('--mobile')
                run = subprocess.run(cmd, capture_output=True)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertIn(str(row['seed']).encode(), run.stderr)
                self.assertEqual(run.stdout, b'')
                (Path(directory)/f'{prefix}-0.json').write_bytes(b'['*10000 + b']'*10000)
                run = subprocess.run(cmd, capture_output=True)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertNotIn(b'Traceback', run.stderr)
                self.assertEqual(run.stdout, b'')

    def test_window_identity(self):
        row = dict(k=0, v=146.71875, bank=0, seed=3100000, bias=[0.]*25,
                   hist=[[1000000]+[0]*24 for _ in range(20)], edges=[[0, 0]]*24,
                   passages=[0, 0], start=0, end=0)
        self.assertFalse(staged.audit_window(row, 0, 3100000, 1000000)['passed'])
        with self.assertRaises(ValueError):
            staged.audit(row, 0, True)
        for index, seed, block in ((0, 3100001, 1000000), (0, 3100000, 200000),
                                   (12, 3100000, 1000000), (False, 3100000, 1000000)):
            with self.subTest(index=index, seed=seed, block=block), self.assertRaises(ValueError):
                staged.audit_window(row, index, seed, block)

    def test_disconnected(self):
        r = dict(k=0, v=146.71875, bank=0, seed=2300000, bias=[0.]*25,
                 hist=[[200000]+[0]*24 for _ in range(20)], edges=[[0, 0]]*24,
                 passages=[0, 0], start=0, end=0)
        self.assertFalse(staged.audit(r, 0)['passed'])
        for change in [dict(end=1), dict(k=False), dict(hist=r['hist'][:-1]),
                       dict(passages=[1, 1]), dict(bias=[math.inf]*25)]:
            with self.assertRaises(ValueError):
                staged.audit(dict(r, **change), 0)

    @unittest.skipUnless((staged.ROOT/'staged-23.json').exists(), 'requires R19')
    def test_real_ideal(self):
        for i in (0, 12):
            r = staged.audit(json.loads((staged.ROOT/f'staged-{i}.json').read_bytes()), i)
            self.assertLess(abs(r['estimate'] - math.log(.025*146.71875)), 3*r['se'])


if __name__ == '__main__':
    unittest.main()
