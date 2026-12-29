import gzip
import io
import json
import math
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import gibbs_collective_audit as audit


class Collective(unittest.TestCase):
    def test_invalid_four_size_cli(self):
        target = Path(audit.__file__).resolve().parents[2]/'target'
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ['cmc-1226-r11/confirm.json', 'cmc-1226-r10/gibbs.json']
            for name in names:
                if not (target/name).exists():
                    self.skipTest(f'missing {name}')
                (root/name).parent.mkdir(parents=True, exist_ok=True)
                (root/name).write_bytes((target/name).read_bytes())
            paths = [job[0] for job in audit.four_jobs(root)]
            paths[0].parent.mkdir(parents=True)
            bad = dict(seed=2500000, particles=637, initial_density=.625, initial_dense=0,
                       anchored=True, bias=[0.]*31, radius='bad', warmup=81920, steps=393216)
            for raw, reason in [(b'{', b'Expecting'), (b'['*10000, b'recursion'),
                                (b'{}', b'metadata'), (json.dumps(bad).encode(), b'metadata'),
                                (None, b'end-of-stream')]:
                with self.subTest(raw=raw and raw[:20]):
                    data = gzip.compress(raw) if raw is not None else gzip.compress(b'')[:-4]
                    for path in paths:
                        path.write_bytes(data)
                    result = subprocess.run([sys.executable, '-B', audit.__file__, tmp, '--four-size', '--workers', '1'],
                                            capture_output=True)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(reason, result.stderr)
                    self.assertEqual(result.stdout, b'')

    def test_four_size_schedule(self):
        jobs = list(audit.four_jobs(audit.Path('target')))
        self.assertEqual([(job[1], job[-1]) for job in jobs],
                         [(2500000+i, (637, 407, 280, 152)[i//8]) for i in range(32)])

    def test_short_physical_stream(self):
        a, b = [[125, 200.], [27, 560.]], [[28, 560.], [124, 200.]]
        h = math.log(125*27/(28*124))
        rows = [[0, a, [1, 1], None, a, .2, True],
                [1, a, [2, 1], [0., h, .5, True], b, .4, True],
                [2, b, [2, 1], [0., -h, .5, True], a, .3, True],
                [3, a, [1, 1], None, a, .2, True]]

        def replay(items):
            raw = b''.join(json.dumps(row).encode()+b'\n' for row in items)
            with gzip.open(io.BytesIO(gzip.compress(raw))) as stream:
                return audit.read_rows(stream, 2500024, [0.]*31, True, 152, 4)

        result = replay(rows)
        self.assertEqual(result['direct'], [1, 1])
        self.assertEqual(result['retained_passages'], [1, 1])
        self.assertEqual(result['local_flips'], [0, 0])
        for invalid in (rows[:-1], rows+[rows[0]], rows[::-1], [rows[0][:-1]+[False]]+rows[1:]):
            with self.assertRaises(ValueError):
                replay(invalid)

    def test_production_header(self):
        header = dict(seed=2500000, particles=637, initial_density=.625, initial_dense=0,
                      anchored=True, bias=[0.]*31, radius=.9, warmup=81920, steps=393216)
        for key, invalid in [('seed', 2500001), ('particles', 152), ('initial_dense', False),
                             ('steps', 196608), ('bias', [False]*31), ('warmup', 32768)]:
            raw = json.dumps(dict(header, **{key: invalid})).encode()+b'\n'
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'metadata'):
                audit.read((io.BytesIO(gzip.compress(raw)), 2500000, [0.]*31, True, 637))

    def test_four_size_decisions(self):
        target = Path(__file__).resolve().parents[2]/'target'
        if not (target/'cmc-1226-r10/gibbs.json').exists() or not (target/'cmc-1226-r11/confirm.json').exists():
            self.skipTest('requires archived R10/R11 reports')
        refs = audit.references(target)
        runs = []
        for _, seed, _, _, n in audit.four_jobs(audit.Path('target')):
            shift = ((seed % 8)//2 - 1.5)*.001
            means = [.0492-.12/n+shift, .6574-.275/n+shift, .5+shift]
            runs.append(dict(seed=seed, particles=n, initial_dense=seed%2,
                             steps=audit.measurement_steps('confirm', n), means=means,
                             halves=[means, means], ess=[32]*3, direct=[1, 1],
                             retained_passages=[1, 1], local_flips=[0, 0]))
        result = audit.four_decision(runs, refs)
        self.assertTrue(result['passed'], result['reasons'])
        self.assertFalse(result['publishable'])
        self.assertEqual(len(result['tenth_reasons']), 1)
        self.assertEqual(len(result['confirm_reasons']), 6)
        json.dumps(result, allow_nan=False)
        runs[0].update(ess=[None, 31, 31], direct=[0, 1], retained_passages=[1, 0])
        for run in runs[:8]:
            run['means'][0] += .03
            run['means'][2] += .2*run['initial_dense']
            run['halves'] = [run['means'], [0., 0., 0.]]
        result = audit.four_decision(runs, refs)
        self.assertFalse(result['passed'])
        failures = result['reasons']
        self.assertEqual(sum(f['code'] == 'ess' for f in failures), 3)
        self.assertEqual({f['reference'] for f in failures if f['code'] == 'replication'},
                         {'tenth', 'confirm'})
        self.assertTrue({'chi2', 'leave_one_out', 'reference', 'directions',
                         'collective_directions', 'initial_1_minus_0', 'late_minus_early'}
                        <= {f['code'] for f in failures})

    def test_large_anchor(self):
        a, b = [[512, 819.2], [125, 2365.8]], [[126, 2365.8], [511, 819.2]]
        h = math.log(512*125/(126*511))
        row = [0, a, [2, 1], [0., h, .5, True], b, .4, True]
        self.assertEqual(audit.check(row, 0, None, [0.]*31, True, 637)[2], 0)
        for n, prev in [(407, None), (637, b), (637, [[495, 819.2], [142, 2365.8]])]:
            with self.assertRaises(ValueError):
                audit.check(row, 0, prev, [0.]*31, True, n)

    def test_nontrivial_bidirectional_exchange(self):
        a, b = [[125, 200.], [27, 560.]], [[28, 560.], [124, 200.]]
        zero = [0.]*31
        forward = [0, a, [2, 1], [0., 0., .3, True], b, .4, True]
        backward = [1, b, [2, 1], [0., 0., .3, True], a, .4, True]
        self.assertEqual(audit.check(forward, 0, None, zero)[2], 0)
        self.assertEqual(audit.check(backward, 1, b, zero)[2], 1)
        for i, value in [(0, True), (2, [1, 1]), (2, [0, 0]), (2, [1, 2]), (3, None),
                         (3, [0., 1., .3, True]), (3, [.91, -1., .7, True]),
                         (4, a[::-1]), (4, a), (5, 1.), (6, False)]:
            with self.subTest(i=i, value=value), self.assertRaises(ValueError):
                audit.check(forward[:i]+[value]+forward[i+1:], 0, None, zero)
        reject = [0, a, [2, 1], [.91, -1., .7, False], a, .4, True]
        self.assertIsNone(audit.check(reject, 0, None, zero)[2])
        with self.assertRaises(ValueError):
            audit.check(reject, 0, b, zero)

    def test_anchor_hastings_ratio(self):
        a, b = [[125, 200.], [27, 560.]], [[28, 560.], [124, 200.]]
        zero = [0.]*31
        h = math.log((125*27)/(28*124))
        row = [0, a, [2, 1], [0., h, .5, True], b, .4, True]
        self.assertEqual(audit.check(row, 0, None, zero, anchored=True)[2], 0)
        row[3][1] = 0.
        with self.assertRaises(ValueError):
            audit.check(row, 0, None, zero, anchored=True)

    def test_bias_in_acceptance_and_retention(self):
        a, b = [[112, 200.], [40, 560.]], [[42, 560.], [110, 200.]]
        bias = [i/50 for i in range(31)]
        delta = (110/200-42/560)-(112/200-40/560)
        row = [0, a, [3, 1], [0., delta, .1, True], b, .95, False]
        self.assertEqual(audit.check(row, 0, None, bias)[2], 0)
        with self.assertRaises(ValueError):
            audit.check(row, 0, None, [0.]*31)
        self.assertTrue(math.isfinite(delta))


if __name__ == '__main__':
    unittest.main()
