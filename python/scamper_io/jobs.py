"""Argument-list interface to the research binary. Paths stay local to the caller."""

import json
from pathlib import Path
import subprocess


class Job:
    """One JSON input and Carlo output root. Failed calls preserve stderr and argv.

    Supply the optional compute object in the input or here, never both. For
    example, compute={'device': 'auto', 'threads': 4, 'memory_limit_bytes': 2**28}.
    Threads are a budget for operators; single-chain sweeps stay sequential.

    Set json_errors=True to request a trailing diagnostic on every command.
    Pass a CalledProcessError or the stderr from Popen.communicate() to
    Job.parse_error() to read it without changing the original output.
    """

    def __init__(self, binary, input_file, root, *, compute=None, json_errors=False):
        self.binary = str(binary)
        self.input_file = Path(input_file)
        self.root = Path(root)
        if compute is not None and not isinstance(compute, dict):
            raise TypeError('compute must be a JSON object')
        self._compute = None if compute is None else json.dumps(compute, allow_nan=False)

        self.json_errors = json_errors

    @classmethod
    def from_scan(cls, binary, input_file, root, scan, **options):
        """Persist a new scan JSON object for preview, run, resume and results.

        Reopen existing inputs with Job(binary, input_file, root). The CLI owns
        validation of point overrides, axes, constraints and model parameters.
        """
        if not isinstance(scan, dict):
            raise TypeError('scan must be a JSON object')
        job = cls(binary, input_file, root, **options)
        payload = json.dumps(scan, allow_nan=False, indent=2)
        with job.input_file.open('x', encoding='utf-8') as out:
            out.write(payload)
        return job

    @staticmethod
    def parse_error(stderr):
        """Return the complete CLI diagnostic, or None for plain or incomplete stderr."""
        if isinstance(stderr, subprocess.CalledProcessError):
            stderr = stderr.stderr
        if not stderr:
            return None
        try:
            newline = '\n' if isinstance(stderr, str) else b'\n'
            error = json.loads(stderr.rstrip().rsplit(newline, 1)[-1])
        except ValueError:
            return None
        fields = {'code', 'stage', 'stream', 'message', 'action'}
        if isinstance(error, dict) and fields.issubset(error):
            return error
        return None

    def _command(self, action, *, strict=False, append_from=None, slurm=None):
        args = [self.binary, action, str(self.input_file), str(self.root)]
        if self._compute is not None:
            args.extend(['--compute', self._compute])
        if strict:
            args.append('--strict')
        if append_from is not None:
            args.extend(['--append-from', str(append_from)])
        if slurm is not None:
            if not isinstance(slurm, dict):
                raise TypeError('slurm must be a JSON object')
            args.extend(['--slurm', json.dumps(slurm, allow_nan=False)])
        return args

    def _with_errors(self, args):
        return args + ['--json-errors'] if self.json_errors else args

    def _call(self, action, **options):
        return self._execute(self._command(action, **options))

    def _execute(self, args, **kwargs):
        if 'input' not in kwargs:
            kwargs['stdin'] = subprocess.DEVNULL
        result = subprocess.run(self._with_errors(args), check=True, capture_output=True,
                                encoding='utf-8', **kwargs)
        return json.loads(result.stdout)

    def _allocation(self, action, payload):
        return self._execute([self.binary, action, '-', str(self.root)],
                             input=json.dumps(payload, allow_nan=False))

    def allocation_preview(self, policy, *, scan=None, requests=None, refinement=(), exploration=None):
        if scan is None:
            scan = json.loads(self.input_file.read_text(encoding='utf-8'))
            if self._compute is not None:
                if 'compute' in scan:
                    raise ValueError('specify compute only once')
                scan['compute'] = json.loads(self._compute)
        return self._allocation('allocate-preview', {
            'scan': scan, 'policy': policy, 'requests': {} if requests is None else requests,
            'refinement': list(refinement), 'exploration': exploration,
        })

    def allocation_apply(self, preview):
        return self._allocation('allocate-apply', preview)

    def adaptive(self, policy, *, max_stages, exploration=None, strategy=None, scan=None):
        if not isinstance(max_stages, int) or max_stages < 1:
            raise ValueError('max_stages must be a positive integer')
        history = []
        for _ in range(max_stages):
            options = {} if strategy is None else strategy(tuple(history))
            preview = self.allocation_preview(policy, scan=scan, exploration=exploration, **options)
            decision = preview['decision']
            if decision['allocation']['planned'] == 0 and decision['refinement_cost'] == 0:
                history.append(preview)
                break
            applied = self.allocation_apply(preview)
            history.append(applied)
            if not applied['result']['complete']:
                break
            scan = decision['next']
        return history

    def calibrate(self):
        return self._call('calibrate')

    def validate(self):
        return self._call('validate')

    def _devices(self, command):
        return self._execute([self.binary, command])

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
        return self._execute([self.binary, command, '-'], input=json.dumps(request, allow_nan=False))

    def preview(self, *, strict=False, append_from=None):
        """Resolve the model and compute plan without starting workers or writing output."""
        return self._call('preview', strict=strict, append_from=append_from)

    def start(self, *, resume=False, pause_after_commit=False, strict=False, append_from=None):
        """Return a Popen. With pause enabled, send a newline after the first
        non-final commit to continue, or terminate at that durable boundary.
        """
        args = self._command('resume' if resume else 'run', strict=strict, append_from=append_from)
        if pause_after_commit:
            args.append('--pause-after-commit')
        return subprocess.Popen(self._with_errors(args), encoding='utf-8', stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                stdin=subprocess.PIPE if pause_after_commit else subprocess.DEVNULL)

    def run(self):
        return self._call('run')

    def status(self):
        """Return the last verified boundary, independent of process liveness."""
        return self._call('status')

    def resume(self, *, strict=False, append_from=None):
        return self._call('resume', strict=strict, append_from=append_from)

    def slurm_preview(self, slurm=None, *, strict=False, append_from=None):
        """Preview resources and script without submitting a scheduler job."""
        return self._call('slurm-preview', strict=strict, append_from=append_from, slurm=slurm)

    def slurm_submit(self, slurm=None, *, strict=False, append_from=None):
        """Submit with the caller's optional Slurm configuration and return the CLI report."""
        return self._call('slurm-submit', strict=strict, append_from=append_from, slurm=slurm)

    def slurm_status(self, job_id):
        """Query scheduler state independently of the local job and its archives."""
        return self._execute([self.binary, 'slurm-status', str(job_id)])

    def result_report(self):
        """Return the full results JSON including generations and any per-chain reports."""
        return self._call('results')

    def select(self, **filters):
        """Select measurements from one results snapshot, including scan points."""
        from .query import Selection
        return Selection.from_report(self.result_report(), **filters)

    def analyze(self, request, *, sources=None, code_version=None, parameters=None):
        """Forward the complete JSON request to research analyze INPUT ROOT."""
        from tempfile import TemporaryDirectory
        from .analysis import analyze

        def invoke(payload):
            with TemporaryDirectory() as directory:
                path = Path(directory) / 'analysis.json'
                path.write_text(json.dumps(payload, allow_nan=False), encoding='utf-8')
                return self._execute([self.binary, 'analyze', str(path), str(self.root)])

        return analyze(request, invoke, sources=sources, code_version=code_version,
                       parameters=parameters)

    def records(self):
        """Return generation records or fixed-batch configuration intervals.

        For standalone archives or legacy results use scamper_io.read_records.
        """
        report = self.result_report()
        if 'records' in report:
            records = report['records']
            if any(row.get('format') != 'scamper.record/1' for row in records):
                raise ValueError('unsupported record format')
            return records
        records = []
        for point in report.get('points', [report]):
            state = point.get('report', point)
            for chain in state.get('chains', [state]):
                for row in chain.get('generations', []):
                    record = row.get('record')
                    if record is None:
                        reason = 'unknown_coordinates' if row.get('samples') else 'raw_samples_missing'
                        record = dict(format=None, id=None, start=None, end=None,
                                      missing_reason=reason, source={'archive': row.get('archive')},
                                      unavailable=['merge', 'rhat', 'ess'] if row.get('samples') else
                                      ['autocorrelation', 'rhat', 'ess', 'jackknife', 'bootstrap', 'covariance'])
                    elif record.get('format') != 'scamper.record/1':
                        raise ValueError('unsupported record format')
                    records.append(record)
        return records

    def results(self):
        """Return committed archive directories in order for reader.read_archive."""
        return [Path(path) for path in self.result_report()['archives']]
