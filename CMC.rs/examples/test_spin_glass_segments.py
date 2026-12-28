import json
from pathlib import Path
from statistics import fmean, stdev
import subprocess
import sys
import tempfile
import unittest

import spin_glass_equilibration as ea

SCRIPT = Path(__file__).with_name('spin_glass_segments.py')


def run(*args):
    return subprocess.run([sys.executable, '-B', SCRIPT, *args], capture_output=True, text=True)


class Segments(unittest.TestCase):
    def test_invalid_archive(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/'cmc-1226-r18/ea-report.json'
            path.parent.mkdir()
            for content in (None, '{}'):
                if content:
                    path.write_text(content)
                proc = run(name, '--strict')
                self.assertEqual(proc.returncode, 2)
                self.assertEqual(proc.stdout, '')
                self.assertNotIn('Traceback', proc.stderr)
                self.assertIn('ea-report.json', proc.stderr)

    def test_segment_moments(self):
        from spin_glass_segments import segment
        def stats(values):
            return dict(mean=fmean(values), thermal_stderr=stdev(values)/len(values)**0.5)
        a, b = [1., 4., 9.], [5., 11., 3., 0.]
        mean, se = segment(3, 7, stats(a), stats(a+b))
        self.assertAlmostEqual(mean, fmean(b))
        self.assertAlmostEqual(se, stats(b)['thermal_stderr'])
        with self.assertRaises(ValueError):
            segment(3, 7, stats(a), stats([9.]*7))

    @unittest.skipUnless((ea.R18/'ea-report.json').is_file() and
                         all(p.is_file() for p, *_ in ea.sources()) and
                         (ea.R11/'glass.json').is_file(), 'requires R11 and R18')
    def test_disjoint_replay(self):
        proc = run('--strict')
        self.assertEqual(proc.returncode, 1, proc.stderr)
        r = json.loads(proc.stdout)
        self.assertFalse(r['publishable'])
        self.assertEqual(r['cumulative_trips'], [0, 0, 3, 5])
        self.assertEqual(r['added_trips'], [0, 3, 2])
        self.assertEqual(r['histogram_checks'], 8*3*49*2)
        for scope, n in [('all', 49), ('cold', 9)]:
            self.assertEqual(r[scope]['within']['total'], 8*3*n*4)
            self.assertEqual(r[scope]['between']['total'], 4*3*n*4)
            self.assertEqual(r[scope]['paired']['total'], 2*n*4)


if __name__ == '__main__':
    unittest.main()
