"""Run directly with -B, optionally add --legacy to replay the R6 archive."""
import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import gibbs_tempering_audit as audit


LEGACY = '--legacy' in sys.argv
if LEGACY:
    sys.argv.remove('--legacy')


class TemperingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Path('target/cmc-1226-r11').mkdir(parents=True, exist_ok=True)

    def test_design(self):
        jobs = list(audit.jobs(Path('target'), False))
        self.assertEqual(len(jobs), 24)
        for j, cold in enumerate((.85, .91, .97)):
            job = jobs[j * 8 + 7]
            self.assertEqual(job.seed, 1200007 + j * 100)
            self.assertEqual((job.warmup, job.steps), (32768, 131072))
            self.assertEqual(job.temperatures[0], cold)
            self.assertEqual(job.temperatures[-5:], [1.06, 1.1, 1.15, 1.21, 1.3])

    def test_returns(self):
        events = audit.ColdEvents(3)
        for i, gap in enumerate([.4, -.3, .5, .4, .3, .3, .6, .6, -.5, -.5]):
            events.observe(i, (i // 2) % 2, gap)
        self.assertEqual(events.consecutive, 1)
        self.assertEqual(events.swaps, 3)
        self.assertEqual(events.returns, [[1, 1], [0, 0], [0, 0]])
        with self.assertRaises(ValueError):
            events.observe(11, 1, .4)

    def test_weak_endpoints_are_consumed(self):
        for start, end in ((.29, -.5), (.5, -.29)):
            events = audit.ColdEvents(3)
            for i, gap in enumerate([start, start, .5, .5, end, -.5]):
                events.observe(i, (i // 2) % 2, gap)
            self.assertEqual(events.returns[0], [0, 0])

    def test_raw_validation(self):
        with tempfile.TemporaryDirectory(dir='target/cmc-1226-r11') as root:
            path = Path(root) / 'pt-2.jsonl.gz'
            job = audit.Job(path, 2, 16, 8, [.91, .94, .97])
            rows = [dict(step=i, walker=(i // 2) % 2, n=[120+i, 32-i], v=[200, 560],
                         rho=[(120+i)/200, (32-i)/560]) for i in range(8)]
            phases = list(zip(*(sorted(r['rho']) for r in rows)))
            summary = dict(seed=2, particles=152, trials=4, initial_dense=0, initial_density=.625,
                           steps=8, warmup=16, temperatures=job.temperatures, cold_dense_steps=[8, 0],
                           cold_label_swaps=0, walker_label_swaps=[0]*3, round_trips=[0]*3,
                           exchanges=[[12, 3], [12, 0]], total_seconds=1,
                           means=[sum(p)/8 for p in phases], ess=[audit.spectral_ess(p) for p in phases])

            def read(records):
                with gzip.open(path, 'wt') as stream:
                    for record in records:
                        print(json.dumps(record), file=stream)
                return audit.read_ladder(job)

            chain = read(rows + [summary])
            self.assertEqual(chain['walker_changes'], 3)
            mirrored = [dict(r, **{k: r[k][::-1] for k in ('n', 'v', 'rho')}) for r in rows]
            other = read(mirrored + [dict(summary, cold_dense_steps=[0, 8])])
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                audit.register_chains([chain, other], {})
            for bad in (dict(ess=[1, 1]), dict(exchanges=[[12, 2], [12, 0]]),
                        dict(temperatures=[.91, .94, .98]), dict(initial_dense=False)):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    read(rows + [dict(summary, **bad)])
            for bad in (dict(walker=True), dict(step=1), dict(rho=[.6, .1]), dict(n=[119, 32])):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    read([dict(rows[0], **bad)] + rows[1:] + [summary])
            with self.assertRaises(ValueError):
                read(rows + [summary, {}])

    def test_rejection_exit(self):
        # Complete, distinct constant series have undefined ESS and no returns.
        with tempfile.TemporaryDirectory(dir='target/cmc-1226-r11') as root:
            for job in audit.jobs(Path(root), True):
                job.path.parent.mkdir(exist_ok=True)
                n = 120 + job.seed % 8
                low, high = (152-n)/560, n/200
                row = dict(n=[n, 152-n], v=[200, 560], rho=[high, low], walker=0)
                prefix = json.dumps(row)[:-1] + ',"step":'
                summary = dict(seed=job.seed, particles=152, trials=4, initial_dense=job.seed % 2,
                               initial_density=.625, steps=job.steps, warmup=job.warmup,
                               temperatures=job.temperatures, cold_dense_steps=[job.steps, 0],
                               cold_label_swaps=0, walker_label_swaps=[0]*7, round_trips=[0]*7,
                               exchanges=[[40960, 0]]*6, total_seconds=1,
                               means=[low, high], ess=[None, None])
                with gzip.open(job.path, 'wt', compresslevel=1) as stream:
                    stream.writelines(prefix + str(i) + '}\n' for i in range(job.steps))
                    print(json.dumps(summary), file=stream)
            result = subprocess.run([sys.executable, '-B', audit.__file__, '--legacy', '--root', root],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            group = json.loads(result.stdout)['groups'][0]
            self.assertEqual({r['code'] for r in group['reasons']},
                             {'ess', 'round_trips', 'exchange', 'both_directions', 'occupation_minus_half'})
            for row in group['ladders']:
                row.update(ess=[32, 32], round_trips=[1]*7, min_acceptance=.1,
                           directions=[1, 1], cold_box0=.5)
            self.assertTrue(audit.summarize(group['ladders'])['passed'])
            for row in group['ladders']:
                row['means'][0] = .05 + row['initial_dense'] * .01
                row['halves'][1][1] += .01
            reasons = audit.summarize(group['ladders'])['reasons']
            self.assertEqual([r['code'] for r in reasons], ['initial_1_minus_0', 'late_minus_early'])

    def test_reference_uses_raw_points(self):
        with tempfile.TemporaryDirectory(dir='target/cmc-1226-r11') as root:
            path = Path(root) / 'cmc-1226-r10/gibbs.json'
            path.parent.mkdir()
            phases = [dict(points={'152': dict(mean=m, se=.004)}, fit=dict(intercept=1))
                      for m in (.05, .65)]
            path.write_text(json.dumps(dict(batch='tenth', phases=phases)))
            group = dict(phases=[dict(mean=m, se=.003) for m in (.06, .63)])
            low, high = audit.compare(Path(root), group)
            self.assertAlmostEqual(low['z'], 2)
            self.assertAlmostEqual(high['z'], -4)
            self.assertFalse(high['within_3se'])

    def test_missing(self):
        result = subprocess.run([sys.executable, '-B', audit.__file__, '--root', __file__],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(json.loads(result.stdout)['passed'])

    @unittest.skipUnless(LEGACY, 'optional R6 replay')
    def test_archive(self):
        result = subprocess.run([sys.executable, '-B', audit.__file__, '--legacy', '--workers', '5'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        group = json.loads(result.stdout)['groups'][0]
        counts = [pair for row in group['ladders'] for pair in row['returns']]
        self.assertEqual((len(counts), counts.count([0, 0])), (56, 7))
        self.assertEqual(group['cold_label_swaps'], 45798)
        self.assertEqual(group['consecutive'], 0)
        self.assertEqual([s['directions'] for s in group['ladders']],
                         [[6, 5], [8, 4], [7, 5], [5, 7], [5, 4], [7, 9], [7, 3], [8, 8]])


if __name__ == '__main__':
    unittest.main()
