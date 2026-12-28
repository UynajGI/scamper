import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    import perc_replication as replica


@unittest.skipIf(np is None, 'requires NumPy')
class Replication(unittest.TestCase):
    def test_independence_and_sanity(self):
        x = np.zeros((2, 882))
        x[:, 0] = [.4, .5]
        x[1, 2:] = 4
        old = np.array([.2, .3])
        replica.validate(x, old, 32, 2)
        with self.assertRaises(ValueError):
            replica.validate(x, x[:, 0], 32, 2)
        with self.assertRaises(ValueError):
            replica.validate(x, old, 32, 3)
        with self.assertRaises(ValueError):
            replica.validate(x[:, :-1], old, 32, 2)
        x[1, 3] = 1
        with self.assertRaises(ValueError):
            replica.validate(x, old, 32, 2)

    def test_shared_fields(self):
        rng = np.random.default_rng(943)
        a = np.sort(rng.uniform(.45, .62, 1024))
        counts = 1/(1+np.exp((a[:, None] - np.linspace(.3, .74, 881))/.04))
        draws = replica.bootstrap(32, np.column_stack((a, counts)), 20)
        self.assertTrue(np.array_equal(draws['holdout'][:, 0], draws['refinement'][:, 0]))
        self.assertAlmostEqual(draws['refinement'][0, 0], np.quantile(a, .1))
        self.assertGreater(draws['refinement'][1:, 1].std(), 0)
