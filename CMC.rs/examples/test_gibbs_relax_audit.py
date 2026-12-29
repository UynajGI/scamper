import gzip
import json
import tempfile
import unittest
from pathlib import Path

import gibbs_relax_audit as audit


class RelaxTests(unittest.TestCase):
    def test_ties_and_excursions_are_not_commitments(self):
        trace = [-.1, 0., .1] + [-.30]*31 + [0.] + [.30]*32 + [-.31]*31 + [.1] + [-.4]*32
        events = audit.events(trace)
        self.assertEqual(events['ties'], 2)
        self.assertEqual(events['flips'], 6)
        self.assertEqual(events['first_strong'], 4)
        self.assertEqual(events['first_commitment'], 67)
        self.assertEqual(events['after_commitment'], 3)
        self.assertEqual(events['passages'], [1, 0])
        self.assertEqual(audit.events([-x for x in trace])['passages'], [0, 1])

    def test_warmup_is_excluded_and_null_ess_fails(self):
        self.assertEqual(audit.events([.5]*32 + [-.5]*32)['passages'], [1, 0])
        for part in [[.5]*32, [-.5]*32]:
            self.assertEqual(audit.events(part)['flips'], 0)
            self.assertEqual(audit.events(part)['passages'], [0, 0])
        self.assertIsNone(audit.events([.3]*31)['first_commitment'])
        self.assertEqual(audit.failures([None, 32, 31.9], 64), [0, 2])
        self.assertEqual(audit.failures([32, 64, 32], 64), [])

    def test_three_size_prediction_excludes_all_152_measurements(self):
        points = {n: dict(mean=.5+4/n, se=.002) for n in (637, 280, 407)}
        observed = {start: dict(mean=.5+4/152+.01, se=.003) for start in audit.STARTS}
        pred = audit.prediction(points, observed)
        self.assertAlmostEqual(pred['prediction'], .5+4/152)
        self.assertAlmostEqual(pred['intercept'], .5)
        self.assertGreater(pred['prediction_se'], .002)
        for result in pred['starts'].values():
            self.assertGreater(result['z'], 0.)
            self.assertAlmostEqual(result['chi2'], result['z']**2)
        for bad in [dict(points, contamination=observed['equal']), points | {152: observed['equal']},
                    points | {637: dict(mean=.50, se=0.)}]:
            with self.assertRaises(ValueError):
                audit.prediction(bad, observed)

    def test_volume_covariance_and_phase_ranking(self):
        import gibbs_volume_diagnostic as volume
        boxes = [[[40, 400.], [112, 360.]], [[102, 260.], [50, 500.]]]
        gas, liquid = volume.components(boxes, 152)
        self.assertAlmostEqual(gas['mean'], .1)
        self.assertAlmostEqual(gas['correction'], 0.)
        self.assertAlmostEqual(liquid['ratio'], 214/620)
        self.assertAlmostEqual(liquid['correction'], (112/360+102/260)/2-214/620)
        with self.assertRaises(ValueError):
            volume.components([[[20, 120.], [132, 640.]]], 152)
        with self.assertRaises(ValueError):
            volume.components([[[20, 210.], [131, 550.]]], 152)

    def test_chain_integrity(self):
        seed = 1400000
        init = [[76, 380.], [76, 380.]]
        header = dict(seed=seed, start='equal', warmup=2, steps=4, initial=init)
        rows = [[i, [[n, 380.], [152-n, 380.]]] for i, n in enumerate([75, 77, 74, 73, 74, 73])]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.gz'

            def read(meta, samples):
                with gzip.open(path, 'wt') as stream:
                    for entry in [meta, *samples]:
                        print(json.dumps(entry), file=stream)
                return audit.read((path, seed, 'equal', 2, 4))

            result = read(header, rows)
            self.assertEqual(result['warmup']['flips'], 1)
            self.assertEqual(result['production']['flips'], 0)
            self.assertIsNone(result['ess'][2])
            for bad in [rows[:-1], rows+[rows[0]], rows[1:]+rows[:1],
                        [[0, [[125, 200.], [27, 560.]]]] + rows[1:]]:
                with self.assertRaises(ValueError):
                    read(header, bad)
            for change in [dict(seed=seed+1), dict(start='separated'), dict(initial=rows[0][1]),
                           dict(steps=5), dict(walker=0)]:
                with self.assertRaises(ValueError):
                    read(header | change, rows)


if __name__ == '__main__':
    unittest.main()
