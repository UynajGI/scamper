import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path
import subprocess
import sys

import gibbs_widom as w

from gibbs_widom import compare, verify, roles


class WidomTests(unittest.TestCase):
    def test_replay(self):
        ref = dict(step=16, n=[151, 38], v=[225., 720.])
        row = dict(ref, seed=1700000, a=[0., 1.], peak=[0., .25])
        verify(row, ref, 1700000, 16)
        for change in [dict(step=15), dict(seed=1700001), dict(n=[150, 39]),
                       dict(v=[225., math.nextafter(720., 721.)])]:
            with self.assertRaises(ValueError):
                verify(dict(row, **change), ref, 1700000, 16)

    def test_integer_fields(self):
        ref = dict(step=0, n=[1, 188], v=[225., 720.])
        row = dict(ref, seed=1, a=[1., 1.], peak=[0., .25])
        for record, key, value in [(row, 'seed', 1.), (row, 'seed', True),
                                   (row, 'step', 0.), (row, 'step', False),
                                   (ref, 'step', 0.), (ref, 'step', False),
                                   (ref, 'n', [True, 188]), (ref, 'n', [1., 188])]:
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError):
                    verify(dict(row, **{key: value}) if record is row else row,
                           dict(ref, **{key: value}) if record is ref else ref, 1, 0)

    def test_input_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            replay = Path(tmp)/'cmc-1226-r17/gibbs-1700000.jsonl'
            archive = Path(tmp)/'cmc-1226-r16/size/lj-1700000.jsonl.gz'
            replay.parent.mkdir()
            archive.parent.mkdir(parents=True)
            ref = dict(step=0, n=[1, 188], v=[225., 720.])
            row = dict(ref, seed=1700000, a=[1., 1.], peak=[0., .25])
            data = gzip.compress((json.dumps(ref)+'\n').encode())
            archive.write_bytes(data)
            tail = ''.join(json.dumps(dict(row, step=i))+'\n' for i in w.STEPS[1:])
            for case, first in [('missing', None), ('duplicate', '{"step":0,' + json.dumps(row)[1:]),
                                ('malformed', '{'), ('nested', '['*10000), ('field', '{}'),
                                ('numeric', json.dumps(dict(row, a=['bad', 1.]))),
                                ('truncated', json.dumps(row))]:
                if first is not None:
                    replay.write_text(first+'\n'+tail)
                if case == 'truncated':
                    archive.write_bytes(data[:-4])
                result = subprocess.run([sys.executable, '-B', w.__file__, '--root', tmp], capture_output=True)
                with self.subTest(case=case):
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(b'invalid Widom input', result.stderr)
                    if case == 'truncated':
                        self.assertIn(b'end-of-stream', result.stderr)
                    if case == 'numeric':
                        self.assertIn(b'1700000 step 0', result.stderr)
                    self.assertEqual(result.stdout, b'')

    def test_extra_argument(self):
        with self.assertRaises(SystemExit) as exc:
            w.main(['extra'])
        self.assertEqual(exc.exception.code, 2)

    def test_paired(self):
        result = compare([[2., 1.], [8., 5.]])
        self.assertEqual(result['difference'], 2.)
        self.assertEqual(result['se'], 1.)
        self.assertAlmostEqual(result['mu'][0], -.91 * math.log(5.))

    def test_roles(self):
        self.assertEqual(roles([0, 189], [130., 815.]), [0, 1])
        self.assertEqual(roles([151, 38], [225., 720.]), [1, 0])
        self.assertEqual(roles([1, 2], [1., 2.]), [1, 0])


if __name__ == '__main__':
    unittest.main()
