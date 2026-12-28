import json
from pathlib import Path
import subprocess
import sys
import unittest

from spin_glass_audit import crossing_decision, crossings


SCRIPT = Path(__file__).with_name('spin_glass_audit.py')
ROUND_SIX = SCRIPT.resolve().parents[2] / 'target' / 'cmc-1226-r6'
ROUND_TEN = ROUND_SIX.with_name('cmc-1226-r10')
ROUND_ELEVEN = ROUND_SIX.with_name('cmc-1226-r11')


def run_cli(*args):
    return subprocess.run([sys.executable, '-B', SCRIPT, *args], capture_output=True, text=True)


class InputTests(unittest.TestCase):
    def assert_invalid(self, text):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'input.jsonl'
            path.write_text(text)
            result = run_cli(path)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, '')
        self.assertNotIn('Traceback', result.stderr)

    def test_deep_json(self):
        self.assert_invalid('[' * 50000 + '0' + ']' * 50000)

    @unittest.skipUnless((ROUND_TEN / 'paired-6-0.jsonl').is_file(), 'round ten unavailable')
    def test_consistent_aggregates_cannot_hide_invalid_sample(self):
        from math import fsum, sqrt
        from statistics import fmean, stdev
        from spin_glass_audit import moment_rows, ratios
        path = ROUND_TEN / 'paired-6-0.jsonl'
        valid = run_cli(path)
        self.assertEqual(valid.returncode, 0, valid.stderr)
        lines = path.read_text().splitlines()
        sites = 6**3
        for key, field, value in [('s0', 'thermal_stderr', 1.),
                                  ('energy', 'mean', -3 * sites - 1),
                                  ('energy', 'mean', 3 * sites + 1),
                                  ('sk_min', 'mean', -0.01),
                                  ('sk_min', 'mean', sites / 6)]:
            with self.subTest(key=key, value=value):
                rows = list(map(json.loads, lines))
                samples, summary = rows[:4], rows[4]
                slots = [s['temperatures'][0][key] for s in samples]
                slots[0][field] = value
                means = [s['mean'] for s in slots]
                thermal = sqrt(fsum(s['thermal_stderr']**2 for s in slots)) / len(slots)
                summary[key].update(mean=fmean(means), thermal_stderr=thermal,
                                    disorder_stderr=sqrt(max(0, stdev(means)**2 / len(slots) - thermal**2)))
                if key == 'sk_min':
                    summary.update(ratios(moment_rows(samples, 0), 6))
                self.assert_invalid('\n'.join(map(json.dumps, rows)))


class ElevenTests(unittest.TestCase):
    @unittest.skipUnless((ROUND_ELEVEN / 'design.txt').is_file(), 'round eleven unavailable')
    def test_registered_design_and_inventory(self):
        from spin_glass_audit import ELEVEN_DESIGN
        self.assertIn(ELEVEN_DESIGN, (ROUND_ELEVEN / 'design.txt').read_text().splitlines())
        files = [ROUND_ELEVEN / 'ea' / f'ea-{side}-{i}.jsonl'
                 for side in (6, 8, 10) for i in range(128)]
        if not all(p.is_file() and p.stat().st_size for p in files):
            self.skipTest('round eleven sampling incomplete')
        result = run_cli('--round-eleven', ROUND_ELEVEN, '--balanced', '--strict')
        self.assertIn(result.returncode, (0, 1), result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(result.returncode, int(not report['publishable']))
        self.assertEqual(report['thermal_reference']['disorders_per_size'], 128)
        for key, first in [('original', 7), ('extended', 5)]:
            grid = report[key]
            self.assertEqual(grid['beta'], [i / 10 for i in range(first, 13)])
            self.assertEqual(grid['samples'], {'6': 512, '8': 512, '10': 512})
            self.assertEqual((grid['seed'], grid['repeats']), (20261226, 2000))
            self.assertEqual(grid['crossing_decision']['minimum_unique'], 1900)

    def test_missing_groups_and_cli(self):
        args = ('--round-eleven', SCRIPT.parent, '--balanced', '--strict')
        bad = run_cli(*args)
        self.assertEqual(bad.returncode, 2)
        self.assertIn('file set', bad.stderr)
        self.assertNotIn('Traceback', bad.stderr)
        for extra in [('--round-nine', '.'), ('--paired-nine', '.'), (SCRIPT,)]:
            self.assertEqual(run_cli(*args, *extra).returncode, 2)
        self.assertEqual(run_cli(*args[:2], '--strict').returncode, 2)

    @unittest.skipUnless((ROUND_TEN / 'paired-6-0.jsonl').is_file(), 'round ten unavailable')
    def test_long_chain_input(self):
        from spin_glass_audit import parse_rows, validate_eleven
        for side in (6, 8, 10):
            path = ROUND_TEN / f'paired-{side}-0.jsonl'
            rows = list(map(json.loads, path.read_text().splitlines()))
            samples = parse_rows(rows, path)
            seed = 1100000 + side * 1000 + 511
            last = samples[0] | dict(disorder_seed=seed, thermal_seed=seed + 50000)
            validate_eleven(side, 511, last)
            for key, value in dict(thermal_seed=seed + 50001, disorder_seed=float(seed),
                                   blocks=16, warmup=8192, negative_bonds=-1,
                                   temperatures=last['temperatures'][1:]).items():
                with self.subTest(side=side, key=key), self.assertRaises(ValueError):
                    validate_eleven(side, 511, last | {key: value})
            with self.assertRaises(ValueError):
                validate_eleven(side, 510, last)
            for record, key, value in [(rows[4], 'samples', 3), (rows[4]['energy'], 'mean', 1),
                                       (rows[0]['temperatures'][0], 'beta', False),
                                       (rows[0]['ladders'][0]['exchanges'][0], 'attempts', 0)]:
                original = record[key]
                record[key] = value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    parse_rows(rows, path)
                record[key] = original

    @unittest.skipUnless((ROUND_TEN / 'glass.json').is_file() and ROUND_SIX.is_dir(),
                         'matched histories unavailable')
    def test_thermal_prerequisite(self):
        from spin_glass_audit import thermal_passes
        previous = json.loads((ROUND_TEN / 'glass.json').read_text())
        replay = run_cli('--round-six', ROUND_SIX, '--round-ten', ROUND_TEN, '--balanced', '--strict')
        self.assertEqual(replay.returncode, 1, replay.stderr)
        checks = json.loads(replay.stdout)
        self.assertEqual(checks, previous)
        self.assertTrue(thermal_passes(checks))
        for patch in [dict(cohort=9), dict(mixing_passed=False), dict(hot_limits_passed=False),
                      dict(failed_pairs=['6/0.5/binder'])]:
            self.assertFalse(thermal_passes(checks | patch))
        self.assertFalse(previous['publishable'])
        self.assertTrue(checks['mixing_passed'] and checks['hot_limits_passed'])
        self.assertEqual(checks['failed_pairs'], [])


class CrossingTests(unittest.TestCase):
    def setUp(self):
        # y = beta - 1 and y = 0 intersect at exactly 1.
        self.stats = {
            f'{pair}/{observable}': dict(
                roots=crossings([0.75, 1.25], [-0.25, 0.25], [0, 0]),
                none=0, unique=95, multiple=0, invalid=5,
                conditional_percentiles=[0.9, 1.0, 1.1])
            for pair in ('6-8', '8-10') for observable in ('binder', 'xi_over_l')
        }

    def test_linear_roots(self):
        for curve, expected in [([1, 2, 3], []), ([-1, 0, 1], [1]),
                                ([1, -1, 1], [0.5, 1.5]), ([0, 0, 1], [0, 1]),
                                ([1, None, -1], None), ([1, float('nan'), -1], None)]:
            self.assertEqual(crossings([0, 1, 2], curve, [0]*3), expected)

    def test_boundary_and_joint_failures(self):
        self.assertTrue(crossing_decision(self.stats, 100, 95)['publishable'])
        self.assertFalse(crossing_decision(self.stats, 100, 94)['publishable'])
        for key, row in self.stats.items():
            with self.subTest(key=key):
                row.update(unique=94, invalid=6)
                decision = crossing_decision(self.stats, 100, 94)
                self.assertTrue(any(key in reason for reason in decision['reasons']))
                row.update(unique=95, invalid=5)

    def test_point_and_compatibility(self):
        for key, row in self.stats.items():
            with self.subTest(key=key):
                for roots in (None, [], [0.9, 1.1], [1.15]):
                    row['roots'] = roots
                    self.assertFalse(crossing_decision(self.stats, 100, 95)['publishable'])
                row.update(roots=[0.8], conditional_percentiles=[0.75, 0.8, 0.85])
                decision = crossing_decision(self.stats, 100, 95)
                self.assertFalse(decision['conditional_overlap'])
                self.assertFalse(decision['publishable'])
                row.update(roots=[1.0], conditional_percentiles=[0.9, 1.0, 1.1])
                del row['conditional_percentiles']
                self.assertFalse(crossing_decision(self.stats, 100, 95)['publishable'])
                row['conditional_percentiles'] = [0.9, 1.0, 1.1]

    def test_invalid_input(self):
        for grid in ([0], [1, 0], [1, 1], [0, float('inf')]):
            with self.assertRaises(ValueError):
                crossings(grid, [1, 2], [0, 0])
        for repeats, joint in [(0, 0), (100, 96), (100, -1), (100, True)]:
            with self.assertRaises(ValueError):
                crossing_decision(self.stats, repeats, joint)
        key = '8-10/binder'
        for patch in [dict(none=1), dict(unique=101, invalid=-1), dict(roots=[float('inf')]),
                      dict(conditional_percentiles=[1, 0, 2]), dict(invalid=5.0)]:
            with self.assertRaises(ValueError):
                crossing_decision({**self.stats, key: {**self.stats[key], **patch}}, 100, 95)
        del self.stats[key]
        with self.assertRaises(ValueError):
            crossing_decision(self.stats, 100, 95)
        self.assertEqual(run_cli('--round-six', '.', '--strict').returncode, 2)

    def test_round_trips_require_accepted_swaps_on_every_edge(self):
        from spin_glass_audit import validate_ladder
        edge = dict(accepted=2, attempts=4, acceptance_rate=0.5)
        ladder = dict(round_trips=[1, 0, 0], exchanges=[edge.copy(), edge.copy()])
        validate_ladder(ladder, 3, 8, 'valid ladder')
        for accepted in (-1, 0, 5, True, 1.5):
            with self.subTest(accepted=accepted), self.assertRaises(ValueError):
                ladder['exchanges'][0].update(accepted=accepted, acceptance_rate=accepted / 4)
                validate_ladder(ladder, 3, 8, 'bad count')
        ladder['exchanges'][0] = edge
        for trips in ([1, -1, 0], [True, 0, 0], [1, 2, 0], [0, 0, 0.5]):
            with self.subTest(trips=trips), self.assertRaises(ValueError):
                ladder['round_trips'] = trips
                validate_ladder(ladder, 3, 8, 'bad trips')

    def test_temperature_checks(self):
        from spin_glass_audit import beta_zero_check, mixing_passes
        check = beta_zero_check([0.5, 1, 1.5], 1)
        self.assertEqual(check['z'], 0)
        self.assertAlmostEqual(check['se'], 0.5 / 3**0.5)
        self.assertTrue(check['consistent'])
        self.assertFalse(beta_zero_check([0.25, 0.25], 1)['consistent'])
        record = dict(zero_trips=0, min_acceptance=0.10)
        self.assertTrue(mixing_passes(record))
        self.assertFalse(mixing_passes(record | dict(zero_trips=1)))
        self.assertFalse(mixing_passes(record | dict(min_acceptance=0.09999)))

    def test_paired_ratios(self):
        from spin_glass_audit import paired_difference
        rows = [(0.125, 0.04, k) for k in (2, 2.5, 3, 3.5)]
        shifted = [(x, y + 0.001, k) for x, y, k in rows]
        binder, xi = paired_difference(6, shifted, rows)
        self.assertAlmostEqual(binder['difference'], -0.032)
        self.assertFalse(binder['consistent'])
        self.assertEqual(xi['difference'], 0.0)
        self.assertTrue(xi['consistent'])
        with self.assertRaises(ValueError):
            paired_difference(6, shifted, rows[:-1])

    def test_all_slot_contrasts_preserve_undefined_length(self):
        from spin_glass_audit import slot_contrasts
        base = [(0.125, 0.04, 32., -100.) for _ in range(4)]
        changed = [(a, b, c, d + 1.) for a, b, c, d in base]
        result = slot_contrasts(6, changed, base)
        self.assertIsNone(result['xi_over_l'])
        self.assertTrue(result['binder']['consistent'])
        self.assertFalse(result['energy']['consistent'])
        self.assertEqual(result['energy']['difference'], 1.)
        self.assertEqual(result['energy']['se'], 0.)
        with self.assertRaises(ValueError):
            slot_contrasts(6, changed, base[:-1])

    def test_thermal_replication_does_not_count_new_disorders(self):
        from spin_glass_audit import validate_pair
        old = dict(l=8, disorder_seed=138000, thermal_seed=168000, positive_bonds=767,
                   negative_bonds=769, warmup=8192, blocks=160, block_size=512)
        new = old | dict(thermal_seed=288000, warmup=40960)
        validate_pair(8, 0, new, old, 10)
        for key, value in dict(l=6, disorder_seed=138001, thermal_seed=168000,
                               warmup=8192, positive_bonds=768, blocks=16, block_size=256).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_pair(8, 0, new | {key: value}, old, 10)
        self.assertEqual(run_cli('--round-six', '.', '--round-ten', '.', '--round-nine', '.',
                                 '--balanced').returncode, 2)

    def test_thermal_replay_and_invalid_input(self):
        from spin_glass_audit import register_history
        temperature = {k: dict(mean=x) for k, x in zip(
            ('overlap_squared', 'overlap_fourth', 'sk_min', 'energy'), (0.5, 0.25, 1., -5.))}
        row = dict(thermal_seed=1, temperatures=[temperature | dict(overlap_histogram=[1, 2, 1])])
        seen = {}
        register_history(row, seen)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            register_history(row | dict(thermal_seed=2), seen)
        bad = run_cli('--round-six', SCRIPT, '--round-ten', SCRIPT, '--balanced', '--strict')
        self.assertEqual(bad.returncode, 2)
        self.assertNotIn('Traceback', bad.stderr)

    def test_new_grid_uses_all_disorder_samples(self):
        from spin_glass_audit import compare_grids
        samples = {}
        for l in (6, 8, 10):
            row = []
            for beta in (0.6, 0.8, 1.0, 1.2):
                y = 0.5 + (l - 8) * (beta - 0.9) / 10
                from math import pi, sin
                row.append((0.25, (3 - 2*y) / 16, 0.25*l**3 / (1 + (2*l*sin(pi/l)*y)**2)))
            samples[l] = [row] * 5
        report = compare_grids([0.6, 0.8, 1.0, 1.2], samples, True, False)
        self.assertEqual(report['samples'], {6: 5, 8: 5, 10: 5})
        self.assertEqual(report['crossing_decision']['joint_unique'], 2000)
        for item in report['comparisons'].values():
            self.assertAlmostEqual(item['roots'][0], 0.9)

    @unittest.skipUnless((ROUND_SIX / 'crossings-balanced.json').is_file(), 'round six unavailable')
    def test_balanced_replay(self):
        args = ('--round-six', ROUND_SIX, '--balanced')
        strict = run_cli(*args, '--strict')
        self.assertEqual(strict.returncode, 1, strict.stderr)
        result = json.loads(strict.stdout)
        decision = result.pop('crossing_decision')
        self.assertFalse(decision['publishable'])
        self.assertEqual(decision['joint_unique'], 51)
        self.assertEqual(result, json.loads((ROUND_SIX / 'crossings-balanced.json').read_text()))
        diagnostic = run_cli(*args)
        self.assertEqual(diagnostic.returncode, 0, diagnostic.stderr)
        self.assertEqual(diagnostic.stdout, strict.stdout)


if __name__ == '__main__':
    unittest.main()
