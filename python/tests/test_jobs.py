"""Process tests against the integration build and a caller-owned scratch root."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

from scamper_io.jobs import Job
from scamper_io.reader import read_archive


class JobsTest(unittest.TestCase):
    def setUp(self):
        parent = Path(os.environ['SCAMPER_JOB_DIR'])
        parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=parent, prefix='jobs ; ')
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.binary = os.environ['SCAMPER_RESEARCH_BIN']
        self.input = self.base / 'task 1.json'
        self.config = dict(model='cmc', task_id=1, seed=42, thermalization=8,
                           target=32, interval=8)
        self.write_config()
        self.job = Job(self.binary, self.input, self.base / 'output')

    def test_batch_dense_profile_selection_and_read_only_fallback(self):
        profile = self.base / 'selection table.json'
        left = [[i, -2] for i in range(13)]
        right = [[3, 1] for _ in left]
        shape = dict(rows=1, inner=2, cols=1)
        layouts = [[dict(backend='cpu', capacity=3, memory_limit_bytes=4096)]]
        params = dict(**shape, candidates=layouts, profile=profile)

        def auto(**overrides):
            run = self.job.auto_batch_dense(left, right, **{**params, **overrides})
            self.assertEqual(run['values'], [[3*i-2] for i in range(13)])
            self.assertEqual(run['report']['committed'], len(left))
            return run['selection']

        self.assertEqual(auto()['reason'], 'profile_missing')
        self.assertFalse(profile.exists())
        for pairs in (11, 129):
            with self.assertRaises(subprocess.CalledProcessError):
                self.job.calibrate_batch_dense(left, right, pairs=pairs, **params)
            self.assertFalse(profile.exists())
        report = self.job.calibrate_batch_dense(iter(left), iter(right), **params)
        self.assertEqual(report['recorded'], 1)
        measurement, = report['measurements']
        self.assertTrue(measurement['validated'])
        self.assertEqual(len(measurement['pairs']), 12)
        self.assertEqual(auto(), report['selection'])
        self.assertEqual(auto(candidates=[])['reason'], 'no_matching_measurement')
        saved = json.loads(profile.read_bytes())
        self.assertEqual(saved['entries'][0]['measurement'], measurement)
        for data in (b'{', json.dumps(dict(saved, schema=0)).encode(), b' '*(1 << 20)+b'{}'):
            profile.write_bytes(data)
            choice = auto()
            self.assertEqual(choice['reason'], 'profile_unreadable')
            self.assertIsNone(choice['median_ns'])
            self.assertEqual(profile.read_bytes(), data)
        self.assertFalse(self.job.root.exists())

    def test_batch_dense_device_order_limits_and_invalid_suffix(self):
        shape = dict(rows=2, inner=3, cols=2)
        lanes = [dict(backend='cpu', capacity=n, memory_limit_bytes=4096) for n in (2, 3)]
        left = [[i, 2, -1, 0, i, 1] for i in range(19)]
        right = [[1, -1, i, 2, 3, i] for i in range(19)]
        expected = [[3*i-3, 4-2*i, i*i+3, 3*i] for i in range(19)]
        job = Job(self.binary, self.input, self.job.root,
                  compute=dict(device='cpu', threads=2, memory_limit_bytes=16384))
        result = job.batch_dense(iter(left), iter(right), devices=lanes, policy='reassign', **shape)
        self.assertEqual(result['values'], expected)
        self.assertEqual(result['devices'], lanes)
        report = result['report']
        self.assertEqual((report['committed'], report['retries']), (19, 0))
        self.assertEqual(sum(s['committed'] for s in report['slots']), 19)
        self.assertTrue(all(s['committed'] > 0 for s in report['slots']))
        self.assertTrue(all(0 < peak <= 4096 for peak in result['peak_reserved_bytes']))
        for devices, arrays in [([], right), (lanes, right[:-1]), (lanes, right[:-1]+[[1]]),
                                ([dict(lanes[0], memory_limit_bytes=1)], right),
                                ([dict(lanes[0], capacity=0)], right)]:
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                job.batch_dense(left, arrays, devices=devices, **shape)
            self.assertFalse(caught.exception.stdout)
        self.assertFalse(self.job.root.exists())

    def write_config(self, **changes):
        self.input.write_text(json.dumps({**self.config, **changes}), encoding='utf-8')

    def check_failure(self, call, message):
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            call()
        error = caught.exception
        self.assertEqual(error.returncode, 2, error.stderr)
        self.assertIn(str(self.input), error.stderr)
        self.assertIn(message, error.stderr)
        self.assertEqual(error.cmd[2], str(self.input))

    def samples(self, job, name):
        values = []
        for path in job.results():
            segment, = read_archive(path)
            self.assertEqual(segment['stream']['base_seed'], 42)
            values.extend(segment['samples'][name])
        self.assertEqual(len(values), 32)
        return values

    def test_interrupt_and_replay(self):
        for model, name in [('cmc', 'Energy'), ('sse', 'SseEnergy')]:
            with self.subTest(model=model):
                self.write_config(model=model)
                original = self.input.read_bytes()
                job = Job(self.binary, self.input, self.base / model)
                self.assertEqual(job.validate()['model'], model)
                self.assertFalse(job.root.exists())
                with job.start(pause_after_commit=True) as child:
                    try:
                        deadline = time.monotonic() + 20
                        while child.poll() is None:
                            if time.monotonic() > deadline:
                                self.fail('no published checkpoint')
                            if (job.root / '1-0-0' / f'{1:020d}').exists():
                                break
                            time.sleep(0.02)
                        if child.poll() is not None:
                            self.fail(child.communicate()[1])
                        state = job.status()
                        self.assertEqual(state['measurements'], 8)
                        self.assertFalse(state['complete'])
                        self.assertIsNone(child.poll())
                    finally:
                        if child.poll() is None:
                            child.terminate()
                        child.communicate(timeout=10)
                    self.assertNotEqual(child.returncode, 0)
                self.assertEqual(job.status(), state)
                self.assertTrue(job.resume()['complete'])
                control = Job(self.binary, self.input, self.base / (model + '-full'))
                self.assertTrue(control.run()['complete'])
                self.assertEqual(self.samples(job, name), self.samples(control, name))
                self.assertEqual(self.input.read_bytes(), original)

    def test_devices_does_not_open_input_or_create_output(self):
        job = Job(self.binary, self.base / 'absent.json', self.job.root)
        cpu, = job.devices()
        self.assertEqual(cpu['device'], 'cpu')
        self.assertTrue(cpu['f64'] and cpu['complex64'])
        self.assertGreater(cpu['available_parallelism'], 0)
        self.assertGreaterEqual(cpu['max_threads'], 1)
        self.assertFalse(self.job.root.exists())

    def test_compute_devices_and_cuda_binding_are_distinct_from_model_devices(self):
        job = Job(self.binary, self.base / 'absent.json', self.job.root)
        cpu = job.compute_devices()[0]
        self.assertEqual((cpu['device'], cpu['name']), ('cpu', 'carlo-cpu'))
        self.assertIsNone(cpu['ordinal'])
        self.assertIsNone(cpu['cuda'])
        self.assertNotIn('ordinal', job.devices()[0])
        binding = dict(ordinal=0, memory_limit_bytes=4096)
        shape = dict(rows=1, inner=1, cols=1)
        with self.assertRaises(TypeError):
            job.dense([1], [2], **shape, cuda=0)
        for request in [binding, dict(binding, typo=True), dict(ordinal=0),
                        dict(binding, ordinal=-1)]:
            with self.subTest(request=request), self.assertRaises(subprocess.CalledProcessError) as caught:
                job.dense([1], [2], **shape, cuda=request)
            self.assertFalse(caught.exception.stdout)
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            job.resident([dict(len=1)], [], [0], backend='cuda_native',
                         cuda=dict(binding, memory_limit_bytes=0))
        self.assertIn('zero CUDA memory limit', caught.exception.stderr)
        self.assertEqual(job.dense([1], [2], **shape)['values'], [2])
        self.assertFalse(job.root.exists())

    def test_dense_accepts_generators_and_files_without_starting_a_job(self):
        job = Job(self.binary, self.base / 'absent.json', self.job.root,
                  compute={'threads': 3, 'memory_limit_bytes': 8192})
        shape = dict(rows=2, inner=3, cols=2)
        left = [1, 2, 3, 4, 5, 6]
        right = [1, -1, 0, 1, 3, 2]
        expected = [10, 7, 22, 13]
        run = job.dense(iter(left), iter(right), **shape)
        self.assertEqual(run['values'], expected)
        self.assertEqual(run['plan']['shape'], shape)
        self.assertEqual(run['plan']['backend'], 'cpu')
        self.assertEqual(run['plan']['upload_bytes'], 0)
        path = self.base / 'dense input.json'
        path.write_text(json.dumps(dict(shape, left=left, right=right, backend='cpu')),
                        encoding='utf-8')
        result = subprocess.run([self.binary, 'dense', str(path)], check=True,
                                capture_output=True, encoding='utf-8')
        self.assertEqual(json.loads(result.stdout)['values'], expected)
        if os.environ.get('SCAMPER_TEST_LAVAPIPE') == '1':
            run = job.dense(left, right, backend='vulkan_software', **shape)
            self.assertEqual(run['values'], expected)
            self.assertEqual(run['plan']['backend'], 'vulkan_software')
            self.assertEqual(run['plan']['upload_bytes'], 48)
        self.assertFalse(job.root.exists())

    def test_factor_mixed_batch_preserves_row_order_and_recovers_per_item(self):
        a = [0, 2, 4, 1]
        items = [dict(op='lu', matrix=a), dict(op='solve', matrix=[0] * 4, rhs=a),
                 dict(op='qr', matrix=a), dict(op='cholesky', matrix=[4, 2, 2, 10]),
                 dict(op='cholesky', matrix=[4, 2, 1, 10]), dict(op='qr', matrix=[1]),
                 dict(op='solve', matrix=a, rhs=[1]), dict(op='other', matrix=a),
                 dict(op='solve', matrix=a, rhs=[6, 8, 7, -4])]
        run = self.job.factor(iter(items), order=2, rhs_cols=2)
        self.assertEqual(run['device'], 'carlo-cpu')
        self.assertGreater(run['workspace_bytes'], 0)
        results = run['results']
        self.assertEqual([r['op'] for r in results], [i['op'] for i in items])
        for index in (1, 4, 5, 6, 7):
            self.assertTrue(results[index]['error'])
            self.assertEqual(set(results[index]), {'op', 'error'})
        self.assertEqual(results[0]['permutation'], [1, 0])
        self.assertEqual(results[0]['l'], [1, 0, 0, 1])
        self.assertEqual(results[0]['u'], [4, 1, 0, 2])
        q, r = results[2]['q'], results[2]['r']
        for i, expected in enumerate(a):
            self.assertAlmostEqual(sum(q[i // 2 * 2 + k] * r[k * 2 + i % 2]
                                       for k in range(2)), expected, places=12)
        self.assertEqual(results[3]['l'], [2, 0, 1, 3])
        self.assertEqual(results[-1]['solution'], [1, -2, 3, 4])
        self.assertLess(results[-1]['relative_residual'], 1e-12)
        self.assertFalse(self.job.root.exists())

    def test_factor_plan_rejects_bad_dimensions_and_insufficient_budget(self):
        tiny = Job(self.binary, self.input, self.job.root, compute={'memory_limit_bytes': 1})
        item = dict(op='solve', matrix=[2], rhs=[3])
        for job, order, cols in [(tiny, 1, 1), (self.job, 0, 1), (self.job, 2, 0),
                                 (self.job, 2**63, 1)]:
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                job.factor([item], order=order, rhs_cols=cols)
            self.assertEqual(caught.exception.returncode, 2)
            self.assertFalse(caught.exception.stdout)
            self.assertTrue(caught.exception.stderr)
        result = self.job.factor([item], order=1)
        self.assertEqual(result['results'][0]['solution'], [1.5])
        self.assertFalse(self.job.root.exists())

    def test_complex_factor_recovers_after_invalid_pairs_and_singular_systems(self):
        a = [[0, 0], [0, 2], [4, 0], [1, 1]]
        items = [dict(op='lu', matrix=a), dict(op='qr', matrix=[[1]] * 4),
                 dict(op='solve', matrix=[[0, 0]] * 4, rhs=a),
                 dict(op='cholesky', matrix=[[4, 0], [0, -2], [0, 2], [10, 0]]),
                 dict(op='cholesky', matrix=[[4, 1], [0, -2], [0, 2], [10, 0]]),
                 dict(op='solve', matrix=a, rhs=[[0, 6], [-2, 0], [7, 7], [-1, -7]])]
        run = self.job.complex_factor(iter(items), order=2, rhs_cols=2)
        self.assertEqual(run['device'], 'carlo-cpu')
        self.assertGreater(run['workspace_bytes'], 0)
        self.assertEqual([v['op'] for v in run['results']], [v['op'] for v in items])
        lu, malformed, singular, chol, invalid, solve = run['results']
        self.assertEqual(lu['permutation'], [1, 0])
        self.assertEqual(lu['u'], [[4, 0], [1, 1], [0, 0], [0, 2]])
        self.assertTrue(malformed['error'] and singular['error'] and invalid['error'])
        self.assertEqual(chol['l'], [[2, 0], [0, 0], [0, 1], [3, 0]])
        self.assertEqual(solve['solution'], [[1, 1], [0, -2], [3, 0], [0, 1]])
        self.assertLess(solve['relative_residual'], 1e-12)
        self.assertFalse(self.job.root.exists())

    def test_qr_reconstructs_tall_and_wide_matrices_in_row_major_order(self):
        for rows, cols in [(3, 2), (2, 3)]:
            for pairs in [False, True]:
                matrix = [[i, 2 - i] if pairs else i for i in range(6)]
                run = self.job.qr(iter([matrix[:-1], matrix]), rows=rows, cols=cols,
                                  complex_values=pairs)
                bad, qr = run['results']
                self.assertTrue(bad['error'])
                rank = min(rows, cols)
                self.assertEqual(len(qr['q']), rows * rank)
                self.assertEqual(len(qr['r']), rank * cols)

                def decode(values):
                    return [complex(*v) if pairs else v for v in values]

                q, r = decode(qr['q']), decode(qr['r'])
                for i, expected in enumerate(decode(matrix)):
                    value = sum(q[i // cols * rank + k] * r[k * cols + i % cols]
                                for k in range(rank))
                    self.assertLess(abs(value - expected), 1e-12)
        self.assertFalse(self.job.root.exists())

    def test_qr_and_complex_factor_respect_compute_budget(self):
        tiny = Job(self.binary, self.input, self.job.root, compute={'memory_limit_bytes': 1})
        for operation in [lambda: tiny.qr([[1, 2]], rows=2, cols=1),
                          lambda: tiny.complex_factor([dict(op='lu', matrix=[[1, 0]])], order=1),
                          lambda: self.job.qr([], rows=0, cols=2)]:
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                operation()
            self.assertEqual(caught.exception.returncode, 2)
            self.assertFalse(caught.exception.stdout)
        self.assertFalse(self.job.root.exists())

    def test_resident_chain_reads_only_requested_outputs(self):
        buffers = [dict(len=4, values=[1, 2, 3, 4]), dict(len=4), dict(len=4),
                   dict(len=4), dict(len=1)]
        ops = [dict(op='gemm', dst=1, a=0, b=0, rows=2, inner=2, cols=2, transpose_b=True),
               dict(op='multiply', dst=2, a=0, b=0),
               dict(op='axpy', dst=3, a=2, b=1, alpha=-1),
               dict(op='dot', dst=4, a=3, b=0)]
        result = self.job.resident(iter(buffers), iter(ops), iter([4, 3]))
        self.assertEqual(result['values'], [[60], [4, 7, 2, 9]])
        self.assertEqual(result['stats'], dict(capacity=17, used=17, peak=17, operations=4,
                                               upload_bytes=32, readback_bytes=40))
        self.assertFalse(self.job.root.exists())

    def test_resident_random_windows_replay_and_failures_are_atomic(self):
        def draws(start, count):
            op = dict(op='uniform', dst=0, seed=11, step=1, sample=start, purpose=9, draw=2)
            return self.job.resident([dict(len=count)], [op], [0])['values'][0]

        self.assertEqual(draws(9, 7), draws(9, 3) + draws(12, 4))
        tiny = Job(self.binary, self.input, self.job.root, compute={'memory_limit_bytes': 15})
        src = dict(len=2, values=[1, 2])
        empty = dict(len=1)
        for call in [lambda: draws(2**64 - 1, 2),
                     lambda: tiny.resident([src], [], [0]),
                     lambda: self.job.resident([src, empty], [], [0, 1]),
                     lambda: self.job.resident([src], [], [1]),
                     lambda: self.job.resident([dict(len=3, values=[1])], [], [0]),
                     lambda: self.job.resident([src, empty], [dict(op='dot', dst=1, a=0, b=2)], [1]),
                     lambda: self.job.resident([src], [dict(op='multiply', dst=0, a=0, b=0)], [0])]:
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                call()
            self.assertEqual(caught.exception.returncode, 2)
            self.assertTrue(caught.exception.stderr)
            self.assertFalse(caught.exception.stdout)
        self.assertFalse(self.job.root.exists())

    def test_complex_products_and_batched_fft_use_real_imaginary_pairs(self):
        def pairs(xs):
            return [[x.real, x.imag] for x in xs]

        a = [1 + 2j, -3j, 4, 2 - 1j]
        b = [2 - 3j, 1j]
        run = self.job.complex_dense(iter(pairs(a)), pairs(b), rows=2, inner=2, cols=1)
        self.assertEqual(run['values'], pairs([a[0] * b[0] + a[1] * b[1],
                                               a[2] * b[0] + a[3] * b[1]]))
        signals = pairs([1, 0, 0, 2j, 2j, 2j])
        result = self.job.fft(iter(signals), shape=[3], batch=2)
        self.assertEqual(result['backend'], 'cpu')
        self.assertEqual(result['batch'], 2)
        inverse = self.job.fft(result['values'], shape=[3], batch=2, direction='inverse')
        for run, expected in [(result, pairs([1, 1, 1, 6j, 0, 0])), (inverse, signals)]:
            self.assertEqual(len(run['values']), len(expected))
            for x, y in zip(run['values'], expected):
                self.assertLess(abs(complex(*x) - complex(*y)), 1e-12)
        self.assertFalse(self.job.root.exists())

    def test_calibration_budget_falls_back_without_timing_a_candidate(self):
        job = Job(self.binary, self.input, self.job.root, compute={'memory_limit_bytes': 16})
        result = job.calibrate_dense([2], [3], rows=1, inner=1, cols=1,
                                     backend='cuda_native', pairs=12)
        self.assertEqual(result['values'], [6])
        report = result['calibration']
        self.assertEqual(report['selected'], 'cpu')
        self.assertEqual(report['candidate'], 'cuda_native')
        self.assertTrue(report['reason'])
        self.assertFalse(report['validated'])
        self.assertEqual(report['pairs'], [])
        self.assertIsNone(report['speedup_ci95'])
        self.assertFalse(job.root.exists())

    def test_missing_native_worker_is_explicit_except_during_calibration(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
        env.pop('CARLO_CUDA_WORKER', None)
        dense = dict(backend='cuda_native', rows=1, inner=1, cols=1, left=[2], right=[3])
        requests = {
            'dense': dense,
            'factor': dict(backend='cuda_native', order=1, rhs_cols=1,
                           items=[dict(op='lu', matrix=[1])]),
            'resident': dict(backend='cuda_native', buffers=[dict(len=1, values=[1])],
                             ops=[], outputs=[0]),
            'complex-dense': dict(dense, left=[[2, 0]], right=[[3, 0]]),
            'fft': dict(backend='cuda_native', shape=[1], batch=1, values=[[2, 0]],
                        direction='forward', normalization='inverse'),
            'calibrate-dense': dict(dense, pairs=128),
        }
        for command, request in requests.items():
            with self.subTest(command=command):
                run = subprocess.run([self.binary, command, '-'], input=json.dumps(request),
                                     capture_output=True, text=True, env=env, timeout=10)
                if command == 'calibrate-dense':
                    self.assertEqual(run.returncode, 0, run.stderr)
                    result = json.loads(run.stdout)
                    self.assertEqual(result['values'], [6])
                    self.assertEqual(result['calibration']['selected'], 'cpu')
                    message = result['calibration']['reason']
                else:
                    self.assertEqual(run.returncode, 2, run.stderr)
                    self.assertFalse(run.stdout)
                    message = run.stderr
                self.assertRegex(message, 'requires cuda|CARLO_CUDA_WORKER')

    def test_bad_complex_requests_fail_without_partial_output(self):
        for call in [lambda: self.job.fft([[1, 0]], shape=[1], batch=2),
                     lambda: self.job.fft([[1, 0]], shape=[1], direction='unknown'),
                     lambda: self.job.complex_dense([[1]], [[0, 1]], rows=1, inner=1, cols=1),
                     lambda: self.job.calibrate_dense([2], [3], rows=1, inner=1, cols=1,
                                                      backend='vulkan_software')]:
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                call()
            self.assertEqual(caught.exception.returncode, 2)
            self.assertTrue(caught.exception.stderr)
            self.assertFalse(caught.exception.stdout)
        self.assertFalse(self.job.root.exists())

    def test_dense_rejects_bad_matrices_and_insufficient_budget(self):
        tiny = Job(self.binary, self.input, self.job.root, compute={'memory_limit_bytes': 15})
        for job, left, right, backend in [(tiny, [1], [2], 'cpu'),
                                          (self.job, [1], [], 'cpu'),
                                          (self.job, [], [1], 'cpu'),
                                          (self.job, [1e300], [1e300], 'cpu'),
                                          (self.job, [1], [1], 'unknown')]:
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                job.dense(left, right, rows=1, inner=1, cols=1, backend=backend)
            self.assertEqual(caught.exception.returncode, 2)
            self.assertTrue(caught.exception.stderr)
            self.assertFalse(caught.exception.stdout)
        with self.assertRaises(ValueError):
            self.job.dense([float('nan')], [1], rows=1, inner=1, cols=1)
        self.assertFalse(self.job.root.exists())

    def test_words_use_stdin_or_file_without_creating_a_job(self):
        job = Job(self.binary, self.base / 'absent.json', self.job.root,
                  compute={'threads': 2, 'memory_limit_bytes': 8192})
        request = dict(left=[0, 2**32 - 1, 2**31], right=[1, 2, 2**31],
                       ops=['wrapping_sub', 'xor'])
        expected = [((x - y) & 0xffffffff) ^ y
                    for x, y in zip(request['left'], request['right'])]
        result = job.words(**request)
        self.assertEqual(result['values'], expected)
        self.assertEqual(result['plan']['backend'], 'cpu')
        self.assertEqual(result['plan']['operations'], 2)
        path = self.base / 'word input.json'
        path.write_text(json.dumps(dict(request, backend='cpu')), encoding='utf-8')
        result = subprocess.run([self.binary, 'words', str(path)], check=True,
                                capture_output=True, encoding='utf-8')
        self.assertEqual(json.loads(result.stdout)['values'], expected)
        devices = {d['backend'] for d in job.word_devices()}
        self.assertIn('cpu', devices)
        if 'vulkan_software' in devices:
            run = job.words(**request, backend='vulkan_software')
            self.assertEqual(run['device']['backend'], 'vulkan_software')
            self.assertEqual(run['values'], expected)
        for backend in {'vulkan_software', 'vulkan_gpu'} - devices:
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                job.words(**request, backend=backend)
            self.assertEqual(caught.exception.returncode, 2)
        self.assertFalse(job.root.exists())

    def test_words_enforce_host_budget_and_reject_invalid_programs(self):
        tiny = Job(self.binary, self.input, self.job.root, compute={'memory_limit_bytes': 3})
        for job, x, y, ops in [(tiny, [1], [1], ['and']),
                               (self.job, [0], [], ['or']),
                               (self.job, [1], [2], []),
                               (self.job, [1], [2], ['xor'] * 65),
                               (self.job, [-1], [1], ['and']),
                               (self.job, [2**32], [1], ['or'])]:
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                job.words(x, y, ops)
            self.assertEqual(caught.exception.returncode, 2)
            self.assertTrue(caught.exception.stderr)
            self.assertFalse(caught.exception.stdout)
        self.assertFalse(self.job.root.exists())

    def test_compute_preview_and_committed_policy(self):
        policy = dict(device='auto', threads=3, memory_limit_bytes=2**20)
        for model, name in [('cmc', 'Energy'), ('sse', 'SseEnergy')]:
            with self.subTest(model=model):
                self.write_config(model=model)
                original = self.input.read_bytes()
                root = self.base / model
                job = Job(self.binary, self.input, root, compute=policy)
                self.assertEqual(job.validate()['compute'], policy)
                plan = job.preview()['compute']
                self.assertEqual(plan['requested'], 'auto')
                self.assertEqual(plan['device'], 'cpu')
                self.assertEqual(plan['threads'], 3)
                self.assertEqual(plan['memory_limit_bytes'], 2**20)
                self.assertEqual(plan['sweep_order'], 'sequential')
                self.assertFalse(root.exists())
                with job.start() as child:
                    out, err = child.communicate(timeout=20)
                    self.assertEqual(child.returncode, 0, err)
                    self.assertEqual(json.loads(out)['compute'], plan)
                self.assertEqual(self.input.read_bytes(), original)
                control = Job(self.binary, self.input, self.base / (model + '-legacy'))
                self.assertNotIn('compute', control.validate())
                default_plan = control.preview()['compute']
                self.assertEqual(control.run()['compute'], default_plan)
                for row in control.result_report()['generations']:
                    self.assertEqual(row['compute_execution_plan'], default_plan)
                self.assertEqual(self.samples(job, name), self.samples(control, name))
                self.write_config(model=model, compute={'threads': 1})
                changed = Job(self.binary, self.input, root)
                self.assertEqual(changed.preview()['compute']['threads'], 1)
                self.assertEqual(changed.status()['compute'], plan)

    def test_chain_recovery_keeps_completed_history_and_archive_order(self):
        self.write_config(compute={'threads': 1})
        self.job.run()
        before = {p: p.read_bytes() for p in self.job.root.rglob('*') if p.is_file()}
        self.write_config(chains=3, compute={'threads': 2})
        preview = self.job.preview()
        self.assertEqual(preview['chains'], 3)
        self.assertEqual(preview['thread_scope'], 'chains_and_operators')
        self.assertEqual(preview['max_concurrent_chains'], 2)
        self.assertEqual(preview['compute']['thread_scope'], 'operator_budget')
        pending = self.job.status()
        self.assertFalse(pending['complete'])
        self.assertEqual([c['measurements'] for c in pending['chains']], [32, 0, 0])
        self.assertEqual([c['generation'] for c in pending['chains']], [4, 0, 0])
        self.check_failure(self.job.run, 'resume')
        resumed = self.job.resume()
        self.assertTrue(resumed['complete'])
        self.assertEqual([c['chain'] for c in resumed['chains']], [0, 1, 2])
        self.assertEqual([c['compute']['threads'] for c in resumed['chains']], [1, 2, 2])
        self.assertEqual(self.job.status(), resumed)
        self.assertTrue(all(p.read_bytes() == data for p, data in before.items()))

        def samples(job):
            records = [read_archive(path)[0] for path in job.results()]
            self.assertEqual([r['stream']['chain'] for r in records],
                             [i for i in range(3) for _ in range(4)])
            return [r['samples']['Energy'] for r in records]

        actual = samples(self.job)
        self.write_config(chains=3, compute={'threads': 1})
        control = Job(self.binary, self.input, self.base / 'serial')
        self.assertTrue(control.run()['complete'])
        self.assertEqual(actual, samples(control))

    def test_invalid_compute_never_starts_a_job(self):
        with self.assertRaises(TypeError):
            Job(self.binary, self.input, self.job.root, compute=[])
        with self.assertRaises(ValueError):
            Job(self.binary, self.input, self.job.root, compute={'threads': float('nan')})
        for policy, message in [({'threads': 0}, 'thread'), ({'memory_limit_bytes': 0}, 'memory'),
                                ({'device': 'gpu'}, 'GPU'), ({'typo': 1}, 'typo')]:
            job = Job(self.binary, self.input, self.job.root, compute=policy)
            for call in (job.preview, job.validate, job.run):
                self.check_failure(call, message)
        self.write_config(compute=None)
        self.check_failure(self.job.preview, 'null')
        self.write_config(compute={'threads': 2})
        duplicate = Job(self.binary, self.input, self.job.root, compute={'threads': 3})
        self.check_failure(duplicate.run, 'only once')
        self.assertFalse(self.job.root.exists())

    def test_errors_and_no_overwrite(self):
        for changes, message in [({'interval': 0}, 'interval'), ({'target': 0}, 'target'),
                                 ({'model': 'unknown'}, 'unknown'), ({'typo': 1}, 'typo')]:
            self.write_config(**changes)
            self.check_failure(self.job.validate, message)
        self.input.write_text('{', encoding='utf-8')
        self.check_failure(self.job.run, 'line')
        self.assertFalse(self.job.root.exists())
        self.write_config()
        self.assertTrue(self.job.preview(strict=True)['blocked'])
        self.check_failure(lambda: self.job.resume(strict=True), 'no committed checkpoint')
        self.assertFalse(self.job.root.exists())
        self.assertTrue(self.job.resume()['complete'])

        def snapshot():
            return {p: p.read_bytes() for p in self.job.root.rglob('*') if p.is_file()}

        before = snapshot()
        self.assertTrue(before)
        self.check_failure(self.job.run, 'already exists')
        self.assertEqual(self.job.resume(), self.job.status())
        self.assertEqual(before, snapshot())
        self.write_config(seed=43)
        self.check_failure(self.job.results, 'incompatible')
        self.assertEqual(before, snapshot())
