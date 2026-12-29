import gzip
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import gibbs_bias_audit as audit


class BiasTests(unittest.TestCase):
    def test_invalid_extended_cli(self):
        target = Path(audit.__file__).resolve().parents[2]/'target'
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ['cmc-1226-r11/confirm.json', 'cmc-1226-r12/frozen.json']
            names.extend(f'cmc-1226-r12/pilot-{seed}.jsonl' for seed in range(1300000, 1300016))
            for name in names:
                if not (target/name).exists():
                    self.skipTest(f'missing {name}')
                (root/name).parent.mkdir(parents=True, exist_ok=True)
                (root/name).write_bytes((target/name).read_bytes())
            bias = audit.pilots(root/'cmc-1226-r12')
            paths = []
            for seed in range(1320000, 1320008):
                name = f'long/bias-{seed}.jsonl.gz'
                old = root/'cmc-1226-r12'/name
                old.parent.mkdir(exist_ok=True)
                header = dict(seed=seed, steps=2097152, warmup=32768, bias=bias)
                old.write_bytes(gzip.compress(json.dumps(header).encode()+b'\n'))
                paths.append(root/'cmc-1226-r20'/name)
            paths[0].parent.mkdir(parents=True)
            bad = dict(seed='bad', steps=4194304, warmup=32768, bias=bias)
            for raw, reason in [(b'{', b'Expecting'), (b'['*10000, b'recursion'),
                                (b'{}', b'metadata'), (json.dumps(bad).encode(), b'metadata'),
                                (None, b'end-of-stream')]:
                with self.subTest(raw=raw and raw[:20]):
                    data = gzip.compress(raw) if raw is not None else gzip.compress(b'')[:-4]
                    for path in paths:
                        path.write_bytes(data)
                    result = subprocess.run([sys.executable, '-B', audit.__file__, tmp, '--extended'],
                                            capture_output=True)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(reason, result.stderr)
                    self.assertEqual(result.stdout, b'')

    def test_strong_crossings_require_both_physical_basins(self):
        self.assertEqual(audit.passages([.1, -.4, -.31, 0., .3, .2, -.3]), [1, 1])
        self.assertEqual(audit.passages([.5, -.2, .15, .6]), [0, 0])

    def test_confirmation_has_distinct_budget_and_seeds(self):
        self.assertEqual(audit.design(False), (1310000, 131072))
        self.assertEqual(audit.design(True), (1320000, 2097152))

    def test_extension_requires_exact_prefix(self):
        bias = [0.] * 31
        meta = dict(seed=42, bias=bias, warmup=32768, steps=2)
        rows = [[i, [[125, 200.+i], [27, 560.-i]], .2, True] for i in range(4)]
        with TemporaryDirectory() as root:
            old, new = (Path(root)/name for name in ('before.gz', 'after.gz'))

            def save(path, header, samples):
                lines = [header, *map(json.dumps, samples)]
                path.write_bytes(gzip.compress(('\n'.join(lines)+'\n').encode()))

            save(old, json.dumps(meta), rows[:2])
            header = json.dumps(dict(meta, steps=4))
            save(new, header, rows)
            job = (new, 42, bias, 4)
            self.assertEqual(audit.read_extension((job, old))['retained'], 4)
            for bad in (rows[:1], rows[:3], [rows[0], [1, rows[1][1], .25, True]]):
                save(old, json.dumps(meta), bad)
                with self.assertRaises(ValueError):
                    audit.read_extension((job, old))
            save(old, json.dumps(meta), rows[:2])
            for invalid in (header.replace('42,', '42.0,'), '{"seed":42,'+header[1:]):
                save(new, invalid, rows)
                with self.assertRaises(ValueError):
                    audit.read_extension((job, old))
            empty = subprocess.run([sys.executable, '-B', audit.__file__, root, '--extended'],
                                   capture_output=True)
            self.assertEqual(empty.returncode, 2)
            self.assertIn(b'invalid Gibbs', empty.stderr)
            self.assertFalse(empty.stdout)

    def test_reference_cannot_be_replaced(self):
        with TemporaryDirectory() as root:
            path = Path(root)/'cmc-1226-r11/confirm.json'
            path.parent.mkdir()
            path.write_text('{"batch":"confirm","seeds":32}')
            with self.assertRaisesRegex(ValueError, 'changed historical input'):
                audit.reference(Path(root))

    def test_freeze_is_shift_invariant(self):
        biases = [[i + offset for i in range(31)] for offset in range(16)]
        self.assertEqual(audit.freeze(biases), audit.freeze([list(range(31))] * 16))
        self.assertEqual(min(audit.freeze(biases)), 0.)
        with self.assertRaises(ValueError):
            audit.freeze(biases[:-1])

    def test_minimum_image_volume_with_fixed_total(self):
        for v in (125., 635.):
            boxes = [[80, v], [72, 760.-v]]
            audit.check_step([0, boxes, .25, True], 0, None, [0.]*31)
        for v in (124.999, 635.001):
            boxes = [[80, v], [72, 760.-v]]
            with self.assertRaises(ValueError):
                audit.check_step([0, boxes, .25, True], 0, None, [0.]*31)

    def test_rejects_relabelling_and_false_retention(self):
        state = [[125, 200.], [27, 560.]]
        row = [1, state, .75, True]
        self.assertAlmostEqual(audit.check_step(row, 1, state, [0.]*31)[0], .625)
        for invalid in ([1, state[::-1], .75, True], [1, state, .75, False],
                        [1, state, -1., True], [1, [[125, 200.], [27, 570.]], .75, True]):
            with self.assertRaises(ValueError):
                audit.check_step(invalid, 1, state, [0.]*31)


if __name__ == '__main__':
    unittest.main()
