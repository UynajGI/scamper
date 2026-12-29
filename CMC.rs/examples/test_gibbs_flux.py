import math
import unittest

import gibbs_flux as flux


class FluxTests(unittest.TestCase):
    def test_inaccessible_and_tie(self):
        self.assertEqual(flux.opportunities(125, 200.), (0., 0.))
        self.assertEqual(flux.opportunities(0, 125.), (0., 0.))
        self.assertEqual(flux.opportunities(152, 635.), (0., 0.))
        self.assertEqual(flux.opportunities(76, 380.), (16., 1.))

    def test_direction_and_volume_intervals(self):
        v = 760. / (1. + math.exp(.04))
        attempts, volume = flux.opportunities(76, v)
        self.assertEqual(attempts, 0.)
        self.assertAlmostEqual(volume, .25)
        self.assertAlmostEqual(flux.opportunities(76, 760.-v)[1], .25)
        self.assertEqual(flux.opportunities(76, 379.)[0], 8.)
        self.assertEqual(flux.opportunities(76, 381.)[0], 8.)
        self.assertEqual(flux.opportunities(20, 125.)[1], 0.)

    def test_ordinary_probe_checks_parent_and_step(self):
        parent = [[77, 380.], [75, 380.]]
        trial = [[75, 380.], [77, 380.]]
        self.assertEqual(flux.probe_direction([8, parent, trial], 8, parent), 0)
        self.assertEqual(flux.probe_direction([8, trial, parent], 8, trial), 1)
        self.assertIsNone(flux.probe_direction([8, parent, parent], 8, parent))
        self.assertIsNone(flux.probe_direction([8, parent, [[76, 380.]]*2], 8, parent))
        for invalid in ([9, parent, trial], [8, trial, parent], [8, parent, [[50, 380.], [102, 380.]]],
                        [8, parent, [[77, 430.], [75, 330.]]]):
            with self.assertRaises(ValueError):
                flux.probe_direction(invalid, 8, parent)

    def test_log_bias_interpolation(self):
        knots = [float(i) for i in range(31)]
        self.assertAlmostEqual(flux.weight(.03, knots), math.exp(-1.5))
        self.assertAlmostEqual(flux.weight(-.03, knots), math.exp(-1.5))
        self.assertEqual(flux.weight(-.8, knots), math.exp(-30.))


if __name__ == '__main__':
    unittest.main()
