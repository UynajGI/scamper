"""Argument-list interface to the research binary. Paths stay local to the caller."""

import json
from pathlib import Path
import subprocess


class Job:
    """One JSON input and Carlo output root. Failed calls preserve stderr and argv.

    Supply the optional compute object in the input or here, never both. For
    example, compute={'device': 'auto', 'threads': 4, 'memory_limit_bytes': 2**28}.
    Threads are a budget for operators; single-chain sweeps stay sequential.
    """

    def __init__(self, binary, input_file, root, *, compute=None):
        self.binary = str(binary)
        self.input_file = Path(input_file)
        self.root = Path(root)
        if compute is not None and not isinstance(compute, dict):
            raise TypeError('compute must be a JSON object')
        self._compute = None if compute is None else json.dumps(compute, allow_nan=False)

    def _command(self, action):
        args = [self.binary, action, str(self.input_file), str(self.root)]
        if self._compute is not None:
            args.extend(['--compute', self._compute])
        return args

    def _call(self, action):
        result = subprocess.run(self._command(action), check=True, capture_output=True,
                                encoding='utf-8', stdin=subprocess.DEVNULL)
        return json.loads(result.stdout)

    def validate(self):
        return self._call('validate')

    def _devices(self, command):
        result = subprocess.run([self.binary, command], check=True, capture_output=True,
                                encoding='utf-8', stdin=subprocess.DEVNULL)
        return json.loads(result.stdout)

    def devices(self):
        """Query model compute devices without opening the job input or output."""
        return self._devices('devices')

    def compute_devices(self):
        """List CPU and visible native CUDA devices for numerical operators."""
        return self._devices('compute-devices')

    def word_devices(self):
        """List adapters that support the u32 instruction set."""
        return self._devices('word-devices')

    def words(self, left, right, ops, *, backend='cpu'):
        """Execute an independent u32 operation using this job's host budget."""
        request = {'backend': backend, 'left': list(left), 'right': list(right), 'ops': list(ops)}
        return self._kernel('words', request)

    def dense(self, left, right, *, rows, inner, cols, backend='cpu', cuda=None):
        """Multiply flat row-major f64 arrays of shapes (rows, inner) and (inner, cols)."""
        return self._kernel('dense', {'backend': backend, 'left': list(left), 'right': list(right),
                                      'rows': rows, 'inner': inner, 'cols': cols}, cuda)

    def batch_dense(self, left, right, *, rows, inner, cols, devices, policy='fail_fast'):
        """Multiply paired flat row-major matrices, preserving input order across devices."""
        return self._kernel('batch-dense', {'devices': list(devices), 'policy': policy,
                                            'left': [list(a) for a in left],
                                            'right': [list(b) for b in right],
                                            'rows': rows, 'inner': inner, 'cols': cols})

    def calibrate_batch_dense(self, left, right, *, rows, inner, cols, candidates, profile, pairs=12):
        """Measure allowed layouts against CPU and update a local selection table."""
        return self._kernel('calibrate-batch-dense', {
            'left': [list(a) for a in left], 'right': [list(b) for b in right],
            'rows': rows, 'inner': inner, 'cols': cols, 'pairs': pairs,
            'candidates': [list(layout) for layout in candidates], 'profile': str(profile),
        })

    def auto_batch_dense(self, left, right, *, rows, inner, cols, candidates, profile):
        """Each subprocess uses cold_start evidence; see selection.timing_basis and reason."""
        return self._kernel('auto-batch-dense', {
            'left': [list(a) for a in left], 'right': [list(b) for b in right],
            'rows': rows, 'inner': inner, 'cols': cols,
            'candidates': [list(layout) for layout in candidates], 'profile': str(profile),
        })

    def factor(self, items, *, order, rhs_cols=1, backend='cpu', cuda=None):
        """Share one solver plan across solve, lu, qr and cholesky items (flat row-major)."""
        return self._kernel('factor', {'backend': backend, 'order': order,
                                       'rhs_cols': rhs_cols, 'items': list(items)}, cuda)

    def complex_factor(self, items, *, order, rhs_cols=1, backend='cpu', cuda=None):
        """Like factor, with flat row-major [real, imaginary] pairs for matrices and RHS."""
        return self._kernel('complex-factor', {'backend': backend, 'order': order,
                                               'rhs_cols': rhs_cols, 'items': list(items)}, cuda)

    def qr(self, matrices, *, rows, cols, complex_values=False, backend='cpu', cuda=None):
        """Batch reduced QR on flat row-major matrices; complex entries are [real, imaginary]."""
        return self._kernel('qr', {'backend': backend, 'rows': rows, 'cols': cols,
                                   'complex_values': complex_values, 'matrices': list(matrices)}, cuda)

    def resident(self, buffers, ops, outputs, *, backend='cpu', cuda=None):
        """Run an f64 operation chain in one session and read back only the requested slots."""
        return self._kernel('resident', {'backend': backend, 'buffers': list(buffers),
                                         'ops': list(ops), 'outputs': list(outputs)}, cuda)

    def complex_dense(self, left, right, *, rows, inner, cols, backend='cpu', cuda=None):
        """Use [real, imaginary] pairs in row-major order."""
        return self._kernel('complex-dense', {'backend': backend, 'left': list(left),
                                              'right': list(right), 'rows': rows,
                                              'inner': inner, 'cols': cols}, cuda)

    def fft(self, values, *, shape, batch=1, backend='cpu', direction='forward',
            normalization='inverse', cuda=None):
        """Transform batches of flat, row-major [real, imaginary] pairs."""
        return self._kernel('fft', {'backend': backend, 'shape': list(shape), 'batch': batch,
                                    'values': list(values), 'direction': direction,
                                    'normalization': normalization}, cuda)

    def calibrate_dense(self, left, right, *, rows, inner, cols, backend, pairs=20, cuda=None):
        """Compare a physical backend with CPU for repeated real products."""
        return self._kernel('calibrate-dense', {'backend': backend, 'left': list(left),
                                                'right': list(right), 'rows': rows,
                                                'inner': inner, 'cols': cols, 'pairs': pairs}, cuda)

    def _kernel(self, command, request, cuda=None):
        if cuda is not None:
            if not isinstance(cuda, dict):
                raise TypeError('cuda must be a JSON object')
            request['cuda'] = cuda
        if self._compute is not None:
            request['compute'] = json.loads(self._compute)
        result = subprocess.run([self.binary, command, '-'], check=True, capture_output=True,
                                encoding='utf-8', input=json.dumps(request, allow_nan=False))
        return json.loads(result.stdout)

    def preview(self):
        """Resolve the model and compute plan without starting workers or writing output."""
        return self._call('preview')

    def start(self, *, resume=False, pause_after_commit=False):
        """Return a Popen. With pause enabled, send a newline after the first
        non-final commit to continue, or terminate at that durable boundary.
        """
        args = self._command('resume' if resume else 'run')
        if pause_after_commit:
            args.append('--pause-after-commit')
        return subprocess.Popen(args, encoding='utf-8', stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                stdin=subprocess.PIPE if pause_after_commit else subprocess.DEVNULL)

    def run(self):
        return self._call('run')

    def status(self):
        """Return the last verified boundary, independent of process liveness."""
        return self._call('status')

    def resume(self):
        return self._call('resume')

    def results(self):
        """Return committed archive directories in order for reader.read_archive."""
        return [Path(path) for path in self._call('results')['archives']]
