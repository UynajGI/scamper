import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    import perc_calibration as cal


@unittest.skipIf(np is None, 'requires NumPy')
class Calibration(unittest.TestCase):
    def test_missing_sizes(self):
        with self.assertRaises(ValueError):
            cal.analyze([])

    def test_profile_with_correlated_noise(self):
        rng = np.random.default_rng(19)
        sides = cal.grid.SIDES[:6]
        samples = []
        for side in sides:
            point = .54 - np.array([.6, .3])*side**(-.625)
            noise = rng.normal(size=(2000, 2)) @ np.array([[.0003, .0002], [0, .0002]])
            samples.append(np.vstack((point, point+noise)))
        rows = [cal.grid.summary(s, x) for s, x in zip(sides, samples)]
        fit = cal.original.window(rows, 'joint')['fits'][0]
        result = cal.calibrate(rows, samples, fit)
        self.assertEqual(result['exceedances'], 2000)
        self.assertTrue(.92 < result['coverage'] < .98)
        for bad in (samples[:-1], [x[:-1] for x in samples], samples[::-1]):
            with self.assertRaises(ValueError):
                cal.calibrate(rows, bad, fit)

    def test_requires_complete_history(self):
        with self.assertRaises(ValueError):
            cal.history({'primary_large_R10': {'pooled': True}})

    def test_pooled_stream_keeps_rows_paired(self):
        a = list(cal.batches(32, 42, 53))
        b = list(cal.batches(32, 42, 53))
        np.testing.assert_array_equal(np.vstack(a), np.vstack(b))
        np.testing.assert_array_equal(a[0][0], np.arange(42))
        self.assertEqual(np.vstack(a).shape, (54, 42))
        self.assertFalse(np.array_equal(a[0][1], next(cal.batches(64, 42, 53))[1]))


if __name__ == '__main__':
    unittest.main()
