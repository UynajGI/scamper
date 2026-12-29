import json
import math
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import gibbs_size_diagnostic as diag


def curve(offset=0, se=1, curvature=0):
    return {n: dict(mean=2 + offset + 5 / n + curvature / n ** 2, se=se)
            for n in (152, 280, 407, 637)}


class AnalyticTests(unittest.TestCase):
    def test_known_coefficients_and_covariance(self):
        # Exact entries of (X'X)^-1 and the hat matrix from rational elimination.
        for degree, c, variance, leverage in (
                (1, 0, 1252814838017 / 1109611422146, 992456579857 / 1109611422146),
                (2, 8000, 113947959589209350291 / 13289714431261128450,
                 407645145753315 / 408757075932676)):
            fit = diag.model(curve(curvature=c), degree)
            self.assertAlmostEqual(fit['intercept'], 2)
            self.assertAlmostEqual(fit['slope'], 5)
            self.assertAlmostEqual(fit.get('curvature', 0), c)
            self.assertAlmostEqual(fit['se'] ** 2, variance)
            self.assertAlmostEqual(fit['predictions'][152]['se'] ** 2, leverage)
            self.assertAlmostEqual(fit['chi2'], 0)
            self.assertEqual(fit['dof'], 3 - degree)

    def test_whole_batch_prediction_and_heterogeneity(self):
        data = {'a': curve(), 'b': curve(5, 2), 'c': curve()}
        result = diag.diagnose(data)
        for p in result['pooled'].values():
            self.assertAlmostEqual(p['se'], 2 / 3)
            self.assertAlmostEqual(p['chi2'], 50 / 9)
        self.assertEqual(result['between_dof'], 8)
        for key in ('linear', 'quadratic'):
            m = result[key]
            self.assertAlmostEqual(m['fit']['chi2'], 0)
            self.assertAlmostEqual(m['total_chi2'], 200 / 9)
            self.assertAlmostEqual(m['fit']['intercept'], 2 + 5 / 9)
            self.assertAlmostEqual(m['intercept_jackknife_se'], 2 / 3)
            self.assertAlmostEqual(m['cv']['rmse'], 3)
            self.assertEqual(m['cv']['count'], 12)
            held = m['folds']['b']
            self.assertEqual(held['training'], ['a', 'c'])
            for pred in held['fit']['predictions'].values():
                self.assertAlmostEqual(pred['error'], 5)
                self.assertAlmostEqual(pred['z'], 5 / math.sqrt(4 + pred['se'] ** 2))

    def test_in_sample_gain_can_hurt_prediction(self):
        data = {'a': curve(curvature=8000), 'b': curve(), 'c': curve()}
        r = diag.diagnose(data)
        line, quad = r['linear'], r['quadratic']
        self.assertGreater(line['fit']['chi2'], quad['fit']['chi2'])
        self.assertLess(line['cv']['rmse'], quad['cv']['rmse'])
        for m in (line, quad):
            direct = sum(((p['mean'] - m['fit']['predictions'][n]['mean']) / p['se']) ** 2
                         for batch in data.values() for n, p in batch.items())
            self.assertAlmostEqual(m['total_chi2'], direct, places=13)

    def test_invalid_inputs(self):
        for field, values in [('se', [0, -1, math.inf, math.nan, True, 1e-200, 1e200]),
                              ('mean', [None, False, math.nan, -math.inf])]:
            for value in values:
                points = curve()
                points[280][field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    diag.diagnose({'a': points, 'b': curve()})
        incomplete = curve()
        del incomplete[407]
        for data in [{}, {'a': curve()}, {'a': curve(), 'b': incomplete},
                     {'a': curve(), 'b': {**curve(), 1000: dict(mean=1, se=1)}}]:
            with self.assertRaises(ValueError):
                diag.diagnose(data)
        with self.assertRaises(ValueError):
            json.loads('{"152":1,"152":2}', object_pairs_hook=diag.unique_keys)

    def test_replay_detects_changed_fit(self):
        phase = dict(points={str(n): p for n, p in curve().items()},
                     fit=dict(intercept=20), omit={str(n): {} for n in diag.SIZES})
        with self.assertRaisesRegex(ValueError, 'intercept'):
            diag.replay(phase)

    def test_missing_archive_does_not_silently_reduce_cohort(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                diag.report(Path(directory))


class ArchiveTests(unittest.TestCase):
    def test_real_replay(self):
        paths = {k: diag.TARGET / f'cmc-1226-{k}' / filename
                 for k, (filename, _) in diag.FILES.items()}
        if not all(p.is_file() for p in paths.values()):
            self.skipTest('original Gibbs reports unavailable')
        report = diag.report()
        json.dumps(report, allow_nan=False)
        for k, path in paths.items():
            raw = json.loads(path.read_text())
            entry = report['originals'][k]
            self.assertEqual(entry['original']['failed'], raw['failed'])
            if k == 'r6':
                self.assertNotIn('publishable', entry['original'])
            else:
                self.assertFalse(entry['original']['publishable'])
                self.assertEqual(entry['original']['reasons'], raw['reasons'])
            for i, phase in enumerate(diag.PHASES):
                replay = entry['linear_replay'][phase]
                self.assertEqual(len(replay['omit']), 4)
                for field, value in raw['phases'][i]['fit'].items():
                    self.assertAlmostEqual(replay['fit'][field], value, places=11)
        for scope, count in [('all_batches', 4), ('r9_to_r11', 3)]:
            for phase in diag.PHASES:
                r = report[scope][phase]
                self.assertEqual(r['batches'], ['r6', 'r9', 'r10', 'r11'][-count:])
                for model in ('linear', 'quadratic'):
                    self.assertEqual(r[model]['cv']['count'], 4 * count)
                    for held, fold in r[model]['folds'].items():
                        self.assertEqual(set(fold['training']), set(r['batches']) - {held})
                self.assertEqual(r['quadratic']['cv']['rmse'] < r['linear']['cv']['rmse'],
                                 phase == 'high_density')


if __name__ == '__main__':
    unittest.main()
