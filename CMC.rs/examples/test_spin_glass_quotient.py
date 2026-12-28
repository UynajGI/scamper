import json
from math import log2
from pathlib import Path
from random import Random
import unittest

import spin_glass_audit as audit
import spin_glass_quotient as quotient


TARGET = Path(__file__).resolve().parents[2] / 'target'
R11 = TARGET / 'cmc-1226-r11'
R17 = TARGET / 'cmc-1226-r17'


@unittest.skipIf(quotient.np is None, 'NumPy unavailable')
@unittest.skipUnless((R11 / 'glass.json').is_file() and all(
    (root / 'ea' / f'ea-{side}-{i}.jsonl').is_file()
    for root, side, count in ((R11, 10, 128), (R17, 5, 32)) for i in range(count)),
    'R11 or R17 disorder archive unavailable')
class QuotientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.checks = quotient.load()
        cls.result = quotient.report(cls.rows, cls.checks)

    def test_real_ensemble_and_original_failure(self):
        self.assertEqual(self.rows[5].shape, (128, 8, 3))
        self.assertEqual(self.rows[10].shape, (512, 8, 3))
        archive = json.loads((R11 / 'glass.json').read_text())
        self.assertEqual(self.checks['mixing'][10], archive['mixing']['10'])
        self.assertEqual(len(self.result['zero_walkers'][10]), 1)
        self.assertFalse(self.result['publishable'])
        for name in ('original', 'extended'):
            self.assertEqual(self.result['r11'][name], archive[name]['crossing_decision'])

    def test_reject_incomplete_draws_and_inconsistent_archive(self):
        curves = next(quotient.draws(self.rows))
        with self.assertRaises(ValueError):
            quotient.summarize(curves, [curves], 0)
        archive = json.loads((R11 / 'glass.json').read_text())
        self.assertEqual(quotient.original_decision(archive), self.result['r11'])
        archive['original']['comparisons']['8-10/binder']['unique'] += 1
        with self.assertRaises(ValueError):
            quotient.original_decision(archive)

    def test_first_whole_curve_draw(self):
        rng = Random(20261226)
        draw = next(quotient.draws(self.rows))
        for side in (5, 10):
            rows = self.rows[side].tolist()
            sampled = rng.choices(rows, k=len(rows))
            for i, column in enumerate(zip(*sampled)):
                for name, value in zip(audit.OBSERVABLES, audit.evaluate(column, side)):
                    self.assertAlmostEqual(draw[side][name][i], value)

    def test_roots_and_conditioning(self):
        for name, start in [('original', 2), ('extended', 0)]:
            grid = [i / 10 for i in range(5 + start, 13)]
            result = self.result[name]
            for j, key in enumerate(audit.OBSERVABLES):
                curves = [[audit.evaluate(col, side)[j] for col in zip(*rows.tolist())][start:]
                          for side, rows in self.rows.items()]
                roots = audit.crossings(grid, *curves)
                stat = result[key]
                self.assertEqual(len(stat['roots']), len(roots))
                for actual, expected in zip(stat['roots'], roots):
                    self.assertAlmostEqual(actual, expected)
                self.assertEqual(sum(stat[k] for k in ('none', 'unique', 'multiple', 'invalid')), 2000)
                self.assertEqual(stat['unique_rate'], stat['unique'] / 2000)
                self.assertLessEqual(result['joint_unique'], stat['unique'])
            self.assertEqual(result['conditional_q2']['count'], result['xi_over_l']['unique'])
            self.assertEqual(result['conditional_q2']['point'] is None, len(roots) != 1)

    def test_interpolation_on_real_moments(self):
        curves = next(quotient.draws(self.rows))
        for roots in (None, [], [0.7, 0.8]):
            self.assertIsNone(quotient.match(curves, roots))
        result = quotient.match(curves, [0.75])
        ratio = sum(curves[10]['q2'][2:4]) / sum(curves[5]['q2'][2:4])
        self.assertAlmostEqual(result['Q'], ratio)
        self.assertAlmostEqual(result['eta_eff'], -1 - log2(ratio))


if __name__ == '__main__':
    unittest.main()
