import gzip
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import gibbs_audit as audit


TARGET = Path(__file__).resolve().parents[2] / 'target'


def analytic_groups():
    # Symmetric errors give exactly 0.001 between-chain SE at each size.
    return {n: [dict(particles=n, seed=j, steps=196608, ess=[32, 32],
                     means=[a + b / n + (-1)**j * math.sqrt(7) * 0.001
                            for a, b in [(0.05, 1.5), (0.65, -2)]])
                for j in range(8)] for n in (152, 280, 407, 637)}


class NinthTests(unittest.TestCase):
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'cmc-1226-r9'
            folder.mkdir()
            jobs = list(audit.jobs(root, 'ninth'))
            self.assertEqual(len(jobs), 32)
            for i, job in enumerate(jobs):
                seed = 910000 + i
                self.assertEqual(job, (folder / f'lj-{seed}.jsonl.gz', seed,
                                       [637, 407, 280, 152][i // 8], 81920, 196608, i % 2, 0.625))
                job[0].touch()
            args = SimpleNamespace(root=root, batch='ninth', workers=1, check_ess=False)
            jobs[-1][0].unlink()
            with self.assertRaisesRegex(ValueError, 'missing=.*910031'):
                audit.audit(args)
            jobs[-1][0].touch()
            (folder / 'lj-910032.jsonl.gz').touch()
            with self.assertRaisesRegex(ValueError, 'extra=.*910032'):
                audit.audit(args)

    def test_tenth_requires_all_eight_long_chains(self):
        jobs = list(audit.jobs(TARGET, 'tenth'))
        self.assertEqual(len(jobs), 32)
        groups = analytic_groups()
        for i, job in enumerate(jobs):
            n = (637, 407, 280, 152)[i // 8]
            steps = 393216 if i < 8 else 196608
            seed = 1010000 + i
            self.assertEqual(job, (TARGET / 'cmc-1226-r10' / f'lj-{seed}.jsonl.gz',
                                   seed, n, 81920, steps, i % 2, 0.625))
            groups[n][i % 8].update(seed=seed, steps=steps)
        _, decision = audit.size_audit(groups, batch='tenth')
        self.assertTrue(decision['publishable'])
        with self.assertRaises(ValueError):
            audit.size_audit(groups, batch='ninth')
        groups[637][-1]['steps'] = 196608
        with self.assertRaises(ValueError):
            audit.size_audit(groups, batch='tenth')

    def test_contrast_keeps_the_original_eight(self):
        jobs = list(audit.jobs(TARGET, 'contrast'))
        self.assertEqual([job[1] for job in jobs], list(range(1021000, 1021024)))
        for i, (path, seed, *settings) in enumerate(jobs):
            self.assertEqual(path, TARGET / 'cmc-1226-r10' / 'contrast' / f'lj-{seed}.jsonl.gz')
            self.assertEqual(settings, [280, 81920, 196608, i % 2, 0.625])
        groups = analytic_groups()
        for row in groups[637]:
            row['steps'] *= 2
        with self.assertRaises(ValueError):
            audit.size_audit(groups, batch='augmented')
        groups[280].extend(dict(groups[280][i % 8], seed=seed)
                           for i, (_, seed, *_) in enumerate(jobs))
        _, decision = audit.size_audit(groups, batch='augmented')
        self.assertTrue(decision['publishable'])
        groups[280][0]['ess'] = [31, 32]
        _, decision = audit.size_audit(groups, batch='augmented')
        self.assertEqual([r['seed'] for r in decision['reasons']], [0])
        with self.assertRaises(ValueError):
            audit.size_audit(groups, batch='tenth')

    def test_replication_requires_both_phases(self):
        reference = [dict(fit=dict(intercept=x, se=0.003)) for x in (0.05, 0.65)]
        phases = [dict(fit=dict(intercept=x, se=0.004)) for x in (0.05, 0.666)]
        decision = dict(reasons=[], publishable=True)
        audit.check_replication(decision, phases, reference, 'ninth')
        self.assertFalse(decision['publishable'])
        reason, = decision['reasons']
        self.assertEqual((reason['code'], reason['phase']), ('replication', 1))
        self.assertAlmostEqual(reason['z'], 3.2)
        with self.assertRaises(ValueError):
            audit.check_replication(decision, phases, reference[:1], 'ninth')

    def test_confirmation_keeps_both_original_references(self):
        jobs = list(audit.jobs(TARGET, 'confirm'))
        self.assertEqual(len(jobs), 32)
        for i, (path, seed, n, warmup, steps, box, density) in enumerate(jobs):
            self.assertEqual(path, TARGET / 'cmc-1226-r11' / f'lj-{1240000+i}.jsonl.gz')
            self.assertEqual((seed, n, warmup, steps, box, density),
                             (1240000+i, (637, 407, 280, 152)[i//8], 81920,
                              393216 if i < 8 else 196608, i%2, .625))
        phases = [dict(fit=dict(intercept=x, se=.001)) for x in (.05, .65)]
        old = [dict(fit=dict(intercept=x, se=.001)) for x in (.06, .65)]
        result = dict(reasons=[])
        audit.check_replication(result, phases, old, 'ninth')
        audit.check_replication(result, phases, phases, 'tenth')
        self.assertFalse(result['publishable'])
        self.assertEqual(result['reasons'][0]['reference'], 'ninth')
        self.assertLess(result['versus_ninth'][0]['z'], -3.)
        self.assertEqual(result['versus_tenth'][0]['z'], 0.)

    def test_ninth_report(self):
        groups = analytic_groups()
        rows = []
        for _, seed, n, _, _, initial, density in audit.jobs(TARGET, 'ninth'):
            j = seed % 8
            row = groups[n][(j % 2) * 4 + j // 2]
            row.update(seed=seed, initial_dense=initial, initial_density=density,
                       label_swaps=0, total_seconds=1., spectral_ess=row['ess'],
                       halves=[row['means'], row['means']])
            rows.append(row)
        report = audit.summarize(rows, 'ninth', TARGET, True)
        self.assertTrue(report['publishable'])
        self.assertEqual(len(report['spectral_ess']), 32)
        self.assertEqual(report['samples'], 32 * 196608)
        for phase in report['phases']:
            self.assertEqual(set(phase['contrasts']), set(groups))
        rows[-1]['ess'][1] = 31
        rejected = audit.summarize(rows, 'ninth', TARGET, True)
        self.assertFalse(rejected['publishable'])
        self.assertEqual(rejected['reasons'][0]['seed'], 910031)
        rows[-1]['ess'][1] = 32
        for row in rows:
            row['halves'] = [[row['means'][0] + delta, row['means'][1]] for delta in (-0.01, 0.01)]
        drift = audit.summarize(rows, 'ninth', TARGET, True)
        self.assertFalse(drift['publishable'])
        self.assertEqual({r['code'] for r in drift['reasons']}, {'late_minus_early'})

    def test_raw_chain_and_fft(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'lj-910000.jsonl.gz'
            job = (path, 910000, 150, 81920, 8, 0, 0.625)
            rows = [dict(step=i, n=[k, 150-k], v=[150., 600.], rho=[k/150, (150-k)/600])
                    for i, k in enumerate([90]*4 + [102]*4)]
            # Centered blocks have autocovariances proportional to 8, 5, 2, -1, -4, ...
            summary = dict(seed=910000, particles=150, trials=4, warmup=81920, steps=8,
                           initial_dense=0, initial_density=0.625, volume=750., temperature=0.91,
                           dense_steps=[8, 0], label_swaps=0, tied_steps=0, longest_residence=8,
                           means=[0.09, 0.64], ess=[3.2, 3.2], total_seconds=1.,
                           acceptance=[0.5, 0.25, 0.125])

            def read(samples, **overrides):
                with gzip.open(path, 'wt', encoding='utf-8') as stream:
                    for record in [*samples, summary | overrides]:
                        print(json.dumps(record), file=stream)
                return audit.read_ninth(job)

            result = read(rows)
            with self.subTest('conflicting measurement or summary keys'):
                for index in (0, len(rows)):
                    records = [json.dumps(r) for r in [*rows, summary]]
                    key = 'step' if index == 0 else 'trials'
                    records[index] = '{"' + key + '": 999,' + records[index][1:]
                    with gzip.open(path, 'wt', encoding='utf-8') as stream:
                        print(*records, sep='\n', file=stream)
                    with self.assertRaisesRegex(ValueError, 'duplicate'):
                        audit.read_ninth(job)
            with self.subTest('single trial must be declared'):
                with self.assertRaises(ValueError):
                    read(rows, trials=1)
                one = audit.read_chain((*job, True), strict=True, trials=1)
                self.assertEqual(one['trials'], 1)
                self.assertEqual(one['trajectory'], result['trajectory'])
            swapped = rows[:4] + [dict(row, **{k: row[k][::-1] for k in ('n', 'v', 'rho')})
                                  for row in rows[4:]]
            with self.assertRaisesRegex(ValueError, 'invalid Gibbs'):
                read(swapped, dense_steps=[4, 4], label_swaps=1, longest_residence=4)
            with self.assertRaisesRegex(ValueError, 'invalid Gibbs'):
                read(rows, acceptance=[.5, 0., .125])
            with self.assertRaisesRegex(ValueError, 'invalid Gibbs'):
                read(rows, acceptance=[.5, .25, .75])
            copied = read(rows, seed=910000)
            copied['seed'] = 910002
            seen = {}
            audit.register_chains([result], seen)
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                audit.register_chains([copied], seen)
            for bad in ([-5, 99, 99], [True, 0, 0], [0.5], [0.5, 0.25, 0.12]):
                with self.assertRaises(ValueError):
                    read(rows, acceptance=bad)
            for ess in result['spectral_ess']:
                self.assertAlmostEqual(ess, 3.2)
            self.assertEqual(result['halves'], [[0.1, 0.6], [0.08, 0.68]])
            for key, value in dict(seed=910001, particles=11, trials=5, steps=7, warmup=16384,
                                   temperature=0.92, initial_dense=False, initial_density=0.42,
                                   means=[0.075, 0.71], ess=[3.2, 4.0]).items():
                with self.subTest(key=key), self.assertRaises(ValueError):
                    read(rows, **{key: value})
            for samples in [rows[:-1], rows + rows[:1], [rows[0] | dict(rho=[0.7, 0.1]), *rows[1:]]]:
                with self.assertRaises(ValueError):
                    read(samples)

    def test_independent_starts_and_paired_halves(self):
        chains = [dict(initial_dense=i % 2, means=[i], halves=[[0], [2*i]]) for i in range(8)]
        stats = audit.ninth_contrasts(chains, 0)
        self.assertEqual(stats['late_minus_early']['mean'], 7)
        self.assertAlmostEqual(stats['late_minus_early']['se'], math.sqrt(3))
        self.assertEqual(stats['initial_1_minus_0']['mean'], 1)
        self.assertAlmostEqual(stats['initial_1_minus_0']['se'], math.sqrt(10/3))


class SizeAuditTests(unittest.TestCase):
    def test_exact_lines_and_ess_boundary(self):
        phases, decision = audit.size_audit(analytic_groups())
        self.assertTrue(decision['publishable'])
        self.assertEqual(decision['reasons'], [])
        self.assertAlmostEqual(decision['chi2_limit'], 5.991464547107982)
        for phase, (a, b) in zip(phases, [(0.05, 1.5), (0.65, -2)], strict=True):
            self.assertEqual(phase['fit']['dof'], 2)
            self.assertEqual(len(phase['omit']), 4)
            for fit in [phase['fit'], *phase['omit'].values()]:
                self.assertAlmostEqual(fit['intercept'], a)
                self.assertAlmostEqual(fit['slope'], b)
                self.assertAlmostEqual(fit['chi2'], 0)

    def test_historical_chain_alone_blocks_release(self):
        for ess in (31.999, None, 196609):
            groups = analytic_groups()
            groups[280][3]['ess'][1] = ess
            _, decision = audit.size_audit(groups)
            self.assertFalse(decision['publishable'])
            reason, = decision['reasons']
            self.assertEqual((reason['code'], reason['size'], reason['phase'], reason['seed']),
                             ('ess', 280, 1, 3))

    def test_independent_fit_gates(self):
        for n, delta, code in [(407, 0.0031, 'chi2'), (637, 0.003, 'leave_one_out')]:
            groups = analytic_groups()
            for row in groups[n]:
                row['means'][0] += delta
            _, decision = audit.size_audit(groups)
            self.assertFalse(decision['publishable'])
            self.assertEqual({r['code'] for r in decision['reasons']}, {code})

    def test_invalid_inputs(self):
        for key, value in [('means', [math.nan, 0.6]), ('ess', [True, 32]), ('ess', [32])]:
            groups = analytic_groups()
            groups[152][0][key] = value
            with self.assertRaises(ValueError):
                audit.size_audit(groups)
        for n, se in [(0, 1), (152, 1), (280, 0), (280, math.inf)]:
            with self.assertRaises(ValueError):
                audit.fit([(152, dict(mean=1, se=1)), (n, dict(mean=2, se=se))])

    def run_size(self, *args):
        result = subprocess.run([sys.executable, '-B', audit.__file__, 'size', *args],
                                cwd=TARGET.parent, capture_output=True, text=True)
        self.assertEqual(result.stderr, '')
        return result.returncode, json.loads(result.stdout)

    def test_invalid_root(self):
        status, report = self.run_size('--root', __file__, '--workers', '1')
        self.assertEqual(status, 2)
        self.assertFalse(report['publishable'])
        self.assertEqual(report['reasons'][0]['code'], 'invalid_input')

    @unittest.skipUnless((TARGET / 'cmc-1226-r6/size.json').exists(), 'local round 6 data required')
    def test_round_six_rejection(self):
        status, report = self.run_size()
        self.assertEqual(status, 1)
        self.assertFalse(report['publishable'])
        old = json.loads((TARGET / 'cmc-1226-r6/size.json').read_text(encoding='utf-8'))
        self.assertEqual({k: report[k] for k in old}, old)
        self.assertIn(('ess', 0, 64003), [(r['code'], r['phase'], r.get('seed'))
                                        for r in report['reasons']])
        self.assertIn(('chi2', 1), [(r['code'], r['phase']) for r in report['reasons']])
        self.assertTrue(any(r['code'] == 'leave_one_out' for r in report['reasons']))


if __name__ == '__main__':
    unittest.main()
