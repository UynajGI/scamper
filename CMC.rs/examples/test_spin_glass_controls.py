"""Analytic checks and an independent perimeter walk on R11 bonds."""
import unittest
from importlib.util import find_spec

HAS_NUMPY = find_spec('numpy') is not None
if HAS_NUMPY:
    import numpy as np
    import spin_glass_controls as cv


@unittest.skipUnless(HAS_NUMPY, 'NumPy required for loop controls')
class Controls(unittest.TestCase):
    def test_seam_and_gauge(self):
        side = 6
        bonds = np.ones((1, side, side, side, 3), dtype=int)
        bonds[0, -1, -1, -1, 0] = -1
        # A single seam bond occurs in 4, 12 and 8 distinct perimeters.
        expected = 1 - 2 * np.array([4, 12, 8]) / (side**3 * np.array([3, 6, 3]))
        np.testing.assert_allclose(cv.loops(bonds)[0], expected)
        gauge = np.ones(bonds.shape[:-1], dtype=int)
        gauge[:, 0, -1, -1] = -1
        for axis in range(3):
            bonds[..., axis] *= gauge * np.roll(gauge, -1, axis + 1)
        np.testing.assert_allclose(cv.loops(bonds)[0], expected)

    def test_real_perimeters(self):
        if not (cv.ROOT.parent/'release/examples/spin_glass_loops').is_file():
            self.skipTest('build the spin_glass_loops Release example first')
        bonds = cv.bonds(6)
        self.assertEqual(bonds.shape, (512, 6, 6, 6, 3))
        expected = []
        for w, h in [(1, 1), (1, 2), (2, 2)]:
            signs = []
            for start in np.ndindex(6, 6, 6):
                for a in range(3):
                    for b in range(3):
                        if a == b or (w == h and a > b):
                            continue
                        pos, sign = list(start), 1
                        for axis, length in [(a, w), (b, h), (a, -w), (b, -h)]:
                            for _ in range(abs(length)):
                                if length < 0:
                                    pos[axis] = (pos[axis] - 1) % 6
                                sign *= int(bonds[(0, *pos, axis)])
                                if length > 0:
                                    pos[axis] = (pos[axis] + 1) % 6
                        signs.append(sign)
            expected.append(np.mean(signs))
        np.testing.assert_allclose(cv.loops(bonds[:1])[0], expected)

    def test_population_center_and_ratio_order(self):
        # Empirical centering would leave a nonzero shift. Averaging
        # ratios of individual moments would also give a different Binder.
        x = np.repeat(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0.]]), 4, axis=0)
        y = np.array([.25, .1, 2]) + x * [.05, .01, .3]
        raw, corrected = cv.means(x, y, np.arange(1, 17))
        np.testing.assert_allclose(corrected, [.25, .1, 2])
        self.assertFalse(np.allclose(raw, corrected))
        self.assertAlmostEqual(cv.curves(corrected, 6)[0][0], .7)

    def test_bootstrap_copies_stay_out(self):
        x = np.repeat(np.eye(4)[:, :3], 4, axis=0)
        y = np.zeros((16, 3))
        y[0] = 1
        weights = np.ones(16, dtype=int)
        weights[0], weights[1] = 5, 0
        # Independent direct fits on expanded rows with the original labels.
        ids = np.repeat(np.arange(16), weights)
        residuals = []
        for i in ids:
            train = ids[ids % 4 != i % 4]
            design = np.column_stack([np.ones(len(train)), x[train]])
            slopes = np.linalg.lstsq(design, y[train], rcond=None)[0][1:]
            residuals.append(y[i] - x[i] @ slopes)
        np.testing.assert_allclose(cv.means(x, y, weights)[1], np.mean(residuals, axis=0), atol=1e-14)


if __name__ == '__main__':
    unittest.main()
