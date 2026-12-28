import unittest
from pathlib import Path

from gibbs_paths_audit import audit, validate_trace


class FirstPassageTests(unittest.TestCase):
    def test_relabel_and_truncated_paths_are_rejected(self):
        source = [[125, 200.], [27, 560.]]
        target = source[::-1]
        passage = dict(block=1, streams=[17], weight=1e-9, warm_seed=11)
        for trace in ([source]*16+[target], [source]*16, [source]*17):
            with self.assertRaises(ValueError):
                validate_trace(dict(passage, trace=trace), 0, 16)

    @unittest.skipUnless(Path('target/cmc-1226-r11/gap-1230007.jsonl').exists(), 'R11 paths required')
    def test_first_passages_are_counted_by_seed(self):
        data = audit(Path('target/cmc-1226-r11'))
        self.assertEqual([item['first_passages'] for item in data], [[0, 0], [0, 0], [4, 4]])
        self.assertEqual([item['sweeps'] for item in data[:2]], [2413568, 3127296])
        self.assertTrue(all(x['weight'] > 0. for x in data[-1]['paths']))


if __name__ == '__main__':
    unittest.main()
