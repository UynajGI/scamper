import io
import json
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from spin_glass_trace import correlation, load_trace, replay, verify_blocks


@unittest.skipIf(np is None, 'requires NumPy')
class TraceTests(unittest.TestCase):
    def test_boundaries_and_truncation(self):
        config = dict(l=3, disorder_seed=1, thermal_seed=2, warmup=1, blocks=2, block_size=1)
        sample = dict(config, temperatures=[dict(beta=0), dict(beta=1)])
        rows = [dict(config, betas=[0, 1], production_start=1)]
        for step in range(3):
            rows.append(['round', step, [[0, 1], [1, 0]]])
            if step:
                rows.extend(['block', step - 1, i, [0, 0, 0, 0]] for i in range(2))

        def load(records):
            return load_trace(io.StringIO('\n'.join(map(json.dumps, records))), sample)

        self.assertEqual(load(rows)[2].shape, (2, 2, 4))
        for bad in (rows[:-1], rows[:1] + rows[2:], rows[:-2] + rows[-2:][::-1], rows + rows):
            with self.assertRaises(ValueError):
                load(bad)

    def test_trip_across_boundary(self):
        path = np.array([[1, 0, 2], [2, 0, 1], [2, 1, 0], [1, 2, 0], [0, 2, 1]])
        trips, counts = replay(path)
        self.assertEqual(trips, [1, 0, 0])
        self.assertEqual(counts, [3, 2])
        for invalid in ([[1, 1, 2]], [[0, 2, 1]], [[2, 1, 0]]):
            with self.assertRaises(ValueError):
                replay(np.array(invalid))

    def test_block_summary(self):
        expected = dict(mean=2., thermal_stderr=1.)
        verify_blocks([1., 3.], expected)
        with self.assertRaises(ValueError):
            verify_blocks([2., 2.], expected)
        self.assertIsNone(correlation(np.ones(8))['tau_int'])


if __name__ == '__main__':
    unittest.main()
