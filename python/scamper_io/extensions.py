"""JSON interface for independently registered Scamper applications.

    from scamper_io import ExtensionJob, bond, lattice, point, scan

    job = ExtensionJob(executable, output_directory)
    models = job.describe()['models']
    graph = lattice([8], bonds=[bond(0, 0, [1], 'nearest')])
    base = point(model, update, observables, lattice=graph, definition=terms,
                 target=100, seed=7)
    job.points = scan(base, {'coupling': [1., 2.]}, labels={'batch': ['a', 'b']})
    report = job.preview()
    job.run(select=[0, 2])
    job.resume(target=200)
    job.append(chains=2)
    job.export('experiment.json')
    results = ExtensionJob.load('experiment.json').statistics()

    offline = ExtensionJob.load(output_directory)  # native extension-v1.json
    paired = offline.statistics(block=8)
    distributed = ExtensionJob(executable, output_directory,
                               mpi_prefix=['mpiexec', '-n', '4'], ranks_per_chain=1)

Point IDs are stable archive keys. Use new IDs for changed physics. The CLI
owns model validation and effective plans. Save/export is an explicit snapshot,
including the latest complete chain records returned for each submitted ID.
"""

from copy import deepcopy
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import statistics as stats
import subprocess


class ExtensionError(ValueError):
    """CLI or selection failure. Preflight failures include the full report."""

    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report


def bond(source, destination, offset, kind, *, directed=False):
    """Connect basis sites across a cell offset, in Rust Bond notation."""
    return {'from': source, 'to': destination, 'offset': list(offset),
            'kind': kind, 'directed': directed}


def lattice(shape, *, vectors=None, basis=None, periodic=True, bonds=()):
    """Build a Lattice with optional unit vectors and one site per cell."""
    shape = list(shape)
    n = len(shape)
    if vectors is None:
        vectors = [[float(i == j) for j in range(n)] for i in range(n)]
    if basis is None:
        basis = [[0.] * n]
    if isinstance(periodic, bool):
        periodic = [periodic] * n
    return deepcopy(dict(shape=shape, vectors=list(vectors), basis=list(basis),
                         periodic=list(periodic), bonds=list(bonds)))


def point(model, update, observables, *, definition=None, lattice=None, parameters=None,
          labels=None, id=0, seed=0, thermalization=0, target=1, interval=1,
          chains=1, device='auto', devices=None):
    """Compose a Rust Point. Target counts observations per logical chain."""
    definition = dict(definition or {})
    if lattice is not None:
        if 'lattice' in definition:
            raise ValueError('definition.lattice supplied twice')
        definition['lattice'] = lattice
    if isinstance(observables, str):
        observables = [observables]
    return deepcopy(dict(id=id, model=model, update=update, observables=list(observables),
                         definition=definition, parameters=dict(parameters or {}),
                         labels=dict(labels or {}), seed=seed, thermalization=thermalization,
                         target=target, interval=interval, chains=chains, device=device,
                         devices=dict(devices or {})))


def _specs(request, models):
    model = models.get(request['model'], {})
    catalog = model.get('parameters', {})
    specs = dict(catalog)
    for group, names in [('updates', [request['update']]),
                         ('observables', request['observables'])]:
        entries = model.get(group, {})
        if not isinstance(entries, dict):
            continue
        for name in names:
            component = entries.get(name, {})
            params = component.get('parameters', {}) if isinstance(component, dict) else {}
            if isinstance(params, list):
                # Some updates select a subset of the model's parameter catalog.
                if group == 'updates':
                    specs.clear()
                specs.update((k, catalog[k]) for k in params if k in catalog)
            elif isinstance(params, dict):
                specs.update(params)

    coupling = model.get('couplings')
    definition = request.get('definition')
    if isinstance(coupling, dict) and isinstance(definition, dict):
        source = coupling.get('source')
        refs = []
        if source == 'string references in hamiltonian':
            definition = definition.get('hamiltonian', {})
            if isinstance(definition, dict):
                refs.extend(definition.get(k) for k in ('hopping', 'interaction', 'chemical_potential'))
        if source in ('string references in hamiltonian',
                      'string references in definition.terms[].coefficient'):
            terms = definition.get('terms') if isinstance(definition, dict) else None
            if isinstance(terms, list):
                refs.extend(t.get('coefficient') for t in terms if isinstance(t, dict))
        for ref in refs:
            if isinstance(ref, str):
                specs.setdefault(ref, coupling)
    return specs


def _normalize(request, models):
    """Only lossless conversions. Leave invalid values for the CLI diagnostic."""
    specs = _specs(request, models)
    for name, value in request['parameters'].items():
        spec = specs.get(name)
        if not isinstance(spec, dict):
            continue
        if spec.get('kind') == 'integer' and type(value) is float and value.is_integer():
            request['parameters'][name] = int(value)
        elif spec.get('kind') in ('float', 'number') and type(value) is int and abs(value) <= 2**53:
            request['parameters'][name] = float(value)
    return specs


def scan(base, axes, *, labels=None, derived=None, start=None, models=None):
    """Cartesian product in insertion order. Bare axes always set parameters.

    Label axes only set labels. Derived parameter callables receive a copy of
    the expanded Point in declaration order. Snapshots store their results.
    """
    derived = derived or {}
    if axes.keys() & derived.keys():
        raise ValueError('derived parameter would overwrite a scan axis')
    fields = [(field, name, list(values))
              for field, mapping in [('parameters', axes), ('labels', labels or {})]
              for name, values in mapping.items()]
    for field, name, values in fields:
        if not values:
            raise ValueError(f'{field}.{name}: empty axis')
    points = []
    for i, row in enumerate(product(*(values for _, _, values in fields)),
                            base['id'] if start is None else start):
        item = deepcopy(base)
        item['id'] = i
        for (field, name, _), value in zip(fields, row):
            item.setdefault(field, {})[name] = deepcopy(value)
        _normalize(item, models or {})
        for name, function in derived.items():
            try:
                item['parameters'][name] = deepcopy(function(deepcopy(item)))
            except Exception as exc:
                raise ValueError(f'point {i} parameters.{name}: {exc}') from exc
            _normalize(item, models or {})
        points.append(item)
    return points


def _index(points):
    result = {}
    for item in points:
        key = item['id']
        if type(key) is not int or not 0 <= key < 2**64 or key in result:
            raise ExtensionError(f'invalid or duplicate point id: {key!r}')
        result[key] = item
    return result


def _json(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False)


def _restore_request(row):
    plan = row['plan']
    request = deepcopy(plan['point'])
    if row.get('request') is not None:
        request['definition'] = deepcopy(row['request']['definition'])
        return request
    # The effective definition excludes measurement-only operators.
    if request['model'] == 'quantum':
        metadata = plan['metadata']
        definition = request['definition']
        if 'correlations' in metadata:
            definition['correlations'] = deepcopy(metadata['correlations'])
        if 'measurement_operators' in metadata:
            operators = definition['hamiltonian'].setdefault('operators', {})
            operators.update(deepcopy(metadata['measurement_operators']))
    return request


def _native_records(raw, snapshot):
    # Rust hashes the compact serde_json bytes of Archive, including checkpoints.
    # Re-encoding Python floats can change exponent spelling and break the digest.
    digest = snapshot.get('sha256')
    prefix = b'{"sha256":' + json.dumps(digest).encode('ascii') + b',"archive":'
    raw = raw.strip()
    if (not raw.startswith(prefix) or not raw.endswith(b'}')
            or hashlib.sha256(memoryview(raw)[len(prefix):-1]).hexdigest() != digest):
        raise ExtensionError('extension-v1.json: checksum mismatch or invalid archive envelope')
    archive = snapshot['archive']
    records = []
    for key, row in archive['points'].items():
        point = row['plan']['point']
        if str(row['id']) != key or row['id'] != point['id'] or len(row['chains']) != point['chains']:
            raise ExtensionError(f'extension-v1.json: point {key} identity or chain count conflict')
        row['archive'] = dict(generation=archive['generation'], sha256=digest)
        for index, chain in enumerate(row['chains']):
            if chain['chain'] != index or len(chain['samples']) != point['target']:
                raise ExtensionError(f'point {key} chain {index}: inconsistent archive coverage')
            chain.pop('checkpoint', None)
            chain['rng'] = 'RngStreamKey/v1'
        records.append(row)
    return _index(records)


class ExtensionJob:
    """Editable requests, execution history and portable data for one output root."""

    def __init__(self, binary, root, points=(), *, mpi_prefix=(), chain_mode=None,
                 ranks_per_chain=None):
        if isinstance(mpi_prefix, (str, bytes)):
            raise TypeError('mpi_prefix must be an argument sequence, e.g. ["mpiexec", "-n", "4"]')
        self.mpi_prefix = tuple(map(str, mpi_prefix))
        if chain_mode is None and self.mpi_prefix:
            chain_mode = 'mpi'
        if chain_mode not in (None, 'serial', 'rayon', 'mpi'):
            raise ValueError('chain_mode must be serial, rayon or mpi')
        if ranks_per_chain is not None and (type(ranks_per_chain) is not int or ranks_per_chain < 1):
            raise ValueError('ranks_per_chain must be a positive integer')
        self.chain_mode = chain_mode
        self.ranks_per_chain = ranks_per_chain
        self.binary = None if binary is None else str(binary)
        self.root = Path(root)
        self.points = deepcopy(list(points))
        self.models = {}
        self.history = []
        self.data = {}
        self.selection = None
        self.analysis = {}

    def _launch(self):
        return dict(mpi_prefix=list(self.mpi_prefix), chain_mode=self.chain_mode,
                    ranks_per_chain=self.ranks_per_chain)

    def _call(self, command, points):
        if self.binary is None:
            raise ExtensionError(f'{command}: offline job requires an application executable')
        env = os.environ.copy()
        if self.chain_mode is not None:
            env['SCAMPER_CHAIN_MODE'] = self.chain_mode
        if self.ranks_per_chain is not None:
            env['SCAMPER_RANKS_PER_CHAIN'] = str(self.ranks_per_chain)
        # The CLI forwards rank 0's request and emits one response for the world.
        args = [*self.mpi_prefix, self.binary, 'extensions', command, str(self.root)]
        proc = subprocess.run(args, input=_json({'points': points}), env=env, shell=False,
                              capture_output=True, encoding='utf-8')
        try:
            result = json.loads(proc.stdout)
        except ValueError as exc:
            raise ExtensionError(proc.stderr.strip() or proc.stdout.strip() or
                                 f'{command}: invalid JSON response') from exc
        if proc.returncode or 'error' in result:
            raise ExtensionError(result.get('error') or proc.stderr or f'{command} failed')
        if command == 'describe' or (command == 'records' and not points):
            return result
        if _index(result['points']).keys() != _index(points).keys():
            raise ExtensionError(f'{command}: returned point IDs differ from request')
        return result

    def describe(self):
        """Refresh the declarations from this executable, including external models."""
        result = self._call('describe', [])
        self.models = deepcopy(result['models'])
        return result

    def preview(self, *, remote=False):
        """Return all diagnostics without submitting jobs or dropping invalid rows."""
        if remote and (self.mpi_prefix or self.chain_mode == 'mpi'):
            local = ExtensionJob(self.binary, self.root, self.points, chain_mode='serial', ranks_per_chain=1)
            result = local.preview(remote=True)
            self.models = local.models
            for row in result['points']:
                row['schedule'] = dict(self._launch(), world_size=None, chains=row['request']['chains'])
            return result
        command = 'preview_remote' if remote else 'preview'
        _index(self.points)
        self.describe()
        points = deepcopy(self.points)
        specs = {p['id']: _normalize(p, self.models) for p in points}
        try:
            replies = _index(self._call(command, points)['points'])
        except (ValueError, TypeError, OverflowError):
            # A malformed Rust Point can fail deserialization of the entire batch.
            replies = {}
            for request in points:
                key = request['id']
                try:
                    replies[key] = self._call(command, [request])['points'][0]
                except (ValueError, TypeError, OverflowError) as exc:
                    replies[key] = dict(id=key, plan=None, error=str(exc))
        rows = []
        for request in points:
            key = request['id']
            row = replies[key]
            unknown = request['parameters'].keys() - specs[key].keys()
            if unknown and request['model'] in self.models:
                fields = ', '.join(f'parameters.{k}' for k in sorted(unknown))
                reason = f'point {key}: undeclared or inactive {fields}'
                row['error'] = reason + (f"; {row['error']}" if row.get('error') else '')
                row['plan'] = None
            if not row.get('error') and row.get('plan') is None:
                row['error'] = 'missing preview plan'
            rows.append(dict(row, request=request, parameters=specs[key],
                             actual=None, status='not_executed'))
        return {'points': rows}

    def scan(self, base, axes, **options):
        """Return an expanded scan using this application's active parameter types."""
        return scan(base, axes, models=self.describe()['models'], **options)

    def _execute(self, command, select, **changes):
        requests = _index(self.points)
        if select is None:
            select = requests if command == 'run' or self.selection is None else self.selection
        ids = list(select)
        if not ids or any(type(i) is not int or i not in requests for i in ids) or len(set(ids)) != len(ids):
            raise ExtensionError(f'expected nonempty distinct known point IDs, got {ids!r}')
        chosen = set(ids)
        candidate = ExtensionJob(self.binary, self.root, self.points, **self._launch())
        for item in candidate.points:
            if item['id'] in chosen:
                item.update({k: v for k, v in changes.items() if v is not None})
        report = candidate.preview()
        selected, excluded, errors = [], [], []
        for row in report['points']:
            key = row['id']
            if key not in chosen:
                excluded.append(dict(id=key, reason=row.get('error') or 'not selected'))
            elif row.get('error'):
                errors.append(f"point {key}: {row['error']}")
            else:
                selected.append(row['request'])
        if errors:
            raise ExtensionError('\n'.join(errors), report)
        result = self._call(command, selected)
        self.models = candidate.models
        self.points = [deepcopy(row['request']) for row in report['points']]
        self.selection = ids
        self.data.update(deepcopy(_index(result['points'])))
        self.history.append(dict(command=command, binary=self.binary, root=str(self.root),
                                 selected=ids, excluded=excluded, preview=report,
                                 models=self.models, launch=self._launch()))
        result['excluded'] = deepcopy(excluded)
        return result

    def run(self, *, select=None):
        """Submit all points initially. Later commands reuse the last explicit selection."""
        return self._execute('run', select)

    def resume(self, *, target=None, select=None):
        """Extend existing chains to an absolute observation count."""
        return self._execute('resume', select, target=target)

    def append(self, *, chains=None, select=None):
        """Increase the total number of chains without changing target."""
        return self._execute('append', select, chains=chains)

    def records(self, *, select=None):
        """Read by ID without planning. With binary=None use the native archive offline."""
        requests = _index(self.points)
        ids = self.selection if select is None else list(select)
        if ids is None:
            ids = list(requests)
        elif (not ids or any(type(i) is not int or (requests and i not in requests) for i in ids)
              or len(set(ids)) != len(ids)):
            raise ExtensionError(f'invalid record selection: {ids!r}')
        if self.binary is None:
            records = self.data
            if not records or any(i not in records for i in ids):
                records = self.load(self.root).data
            if any(i not in records for i in ids):
                raise ExtensionError(f'invalid record selection: {ids!r}')
            result = dict(points=[records[i] for i in ids or records])
        else:
            if ids and not requests:
                raise ExtensionError('online record selection requires point requests')
            result = self._call('records', [requests[i] for i in ids])
        self.data.update(deepcopy(_index(result['points'])))
        if not requests:
            self.points = [_restore_request(row) for row in self.data.values()]
        return result

    def statistics(self, names=None, *, joint=False, block=1, derived=None):
        """Offline means and standard errors of non-overlapping block means.

        Blocks never cross chain boundaries. Block 1 assumes independent draws.
        With joint=True align all requested observables that have archived values.
        Missing quantities receive individual diagnostics and do not mask other results.
        Signed numerators use the paired ratio of sums and delete-block jackknife.
        Optional derived={name: 'package.estimator'} identifies custom dependencies
        for unarchived quantities. No extension code is imported during analysis.
        Arrays and objects are summarized component by component. Rerun the saved
        configuration with job.statistics(**job.analysis) after loading.
        """
        if type(block) is not int or block < 1:
            raise ValueError('block must be a positive integer')
        if names is not None:
            names = [names] if isinstance(names, str) else list(names)
            if not names or len(set(names)) != len(names):
                raise ValueError('expected distinct observable names')
        config = dict(names=names, joint=joint, block=block)
        if derived:
            config['derived'] = dict(derived)
        rows = [_summarize(row, **config) for row in self.data.values()]
        self.analysis = config
        return dict(config=deepcopy(config), points=rows)

    def recompute(self):
        """Reapply the last saved statistics settings to the current snapshot."""
        return self.statistics(**self.analysis)

    def save(self, path):
        """Save definitions and any acquired data, with no executable code."""
        snapshot = dict(format='scamper-extensions/1', binary=self.binary, root=str(self.root),
                        launch=self._launch(), models=self.models, points=self.points,
                        selection=self.selection,
                        history=self.history, records=list(self.data.values()), analysis=self.analysis)
        Path(path).write_text(_json(snapshot), encoding='utf-8')

    export = save

    @classmethod
    def load(cls, path, *, binary=None, root=None):
        """Read a Python snapshot, native extension-v1.json or its directory offline.

        Only invoke execution methods with trusted binaries and launch prefixes.
        """
        path = Path(path)
        if path.is_dir():
            path = path / 'extension-v1.json'
        raw = path.read_bytes()
        snapshot = json.loads(raw)
        if 'archive' in snapshot:
            records = _native_records(raw, snapshot)
            job = cls(binary, path.parent if root is None else root,
                      (_restore_request(row) for row in records.values()))
            job.data = records
            job.models = {row['plan']['point']['model']: deepcopy(row['declaration'])
                          for row in records.values() if row.get('declaration') is not None}
            return job
        if snapshot.get('format') != 'scamper-extensions/1':
            raise ValueError('unsupported extension snapshot')
        job = cls(binary if binary is not None else snapshot['binary'],
                  root if root is not None else snapshot['root'], snapshot['points'],
                  **snapshot.get('launch', {}))
        job.models = snapshot['models']
        job.selection = snapshot['selection']
        job.history = snapshot['history']
        job.data = _index(snapshot['records'])
        job.analysis = snapshot['analysis']
        return job


def _sign_blocks(groups, path, result):
    if any(type(v) not in (float, int) or not math.isfinite(v) for g in groups for v in g):
        raise ExtensionError(f'{path}: expected finite scalar sign at each paired sweep')
    sums = [math.fsum(group) for group in groups]
    total = math.fsum(sums)
    result.update(sign_sum=total, mean_sign=total / result['count'])
    if not total:
        raise ExtensionError(f'{path}: zero sign denominator')
    omitted = [total - value for value in sums]
    if len(sums) < 2:
        result['error'] = f'{path}: jackknife requires at least two complete blocks'
    elif 0 in omitted:
        result['error'] = f'{path}: zero sign denominator omitting jackknife block {omitted.index(0)}'
    return total, None if 'error' in result else omitted


def _estimate(groups, path, signs=None):
    """Reduce equally sized blocks, preserving observable component structure."""
    first = groups[0][0]
    if isinstance(first, (dict, list)):
        mapping = isinstance(first, dict)
        for group in groups:
            for value in group:
                if (type(first) is not type(value) or len(first) != len(value)
                        or (mapping and value.keys() != first.keys())):
                    raise ExtensionError(f'{path}: component shape changed')
        keys = first if mapping else range(len(first))
        estimates = [_estimate([[value[k] for value in group] for group in groups],
                               f'{path}[{k!r}]', signs) for k in keys]
        result = {field: [e[field] for e in estimates] for field in ('mean', 'stderr')}
        if mapping:
            return {field: dict(zip(first, values)) for field, values in result.items()}
        return result
    if any(type(v) not in (float, int) or not math.isfinite(v) for g in groups for v in g):
        raise ExtensionError(f'{path}: nonnumeric data require a custom estimator')
    if signs is not None:
        denominator, omitted = signs
        sums = [math.fsum(group) for group in groups]
        total = math.fsum(sums)
        error = None
        if omitted is not None:
            ratios = [(total - value) / weight for value, weight in zip(sums, omitted)]
            error = stats.pstdev(ratios) * math.sqrt(len(ratios) - 1)
        return dict(mean=total / denominator, stderr=error)
    means = [stats.fmean(group) for group in groups]
    error = stats.stdev(means) / math.sqrt(len(means)) if len(means) > 1 else None
    return dict(mean=stats.fmean(means), stderr=error)


def _summarize(row, names, joint, block, derived=None):
    chains = {}
    derived = derived or {}
    specs = row['plan'].get('observables', {})
    signed = {name for name, spec in specs.items() if name != 'sign'
              and isinstance(spec, dict) and spec.get('signed_numerator') is True}
    available = dict.fromkeys(specs)
    measured = set()
    for chain in row['chains']:
        key = chain['chain']
        if key in chains:
            raise ExtensionError(f"point {row['id']}: duplicate logical chain {key}")
        samples = chains[key] = {}
        for sample in chain['samples']:
            sweep = sample['sweep']
            values = samples.setdefault(sweep, {})
            for name, value in sample['values'].items():
                if name in values:
                    raise ExtensionError(f"point {row['id']} chain {key} sweep {sweep}: duplicate {name}")
                values[name] = value
                available[name] = None
                if value is not None:
                    measured.add(name)
    if names is None:
        names = list(dict.fromkeys([*available, *derived]))
    shared = measured.intersection(names) if joint else set()
    if shared & signed:
        shared.add('sign')
    results = {}
    for name in names:
        path = f"point {row['id']} {name}"
        required = shared | ({'sign'} if name in signed else set())
        groups, sign_groups, coverage = [], [], []
        for key, samples in chains.items():
            present = [s for s in sorted(samples) if samples[s].get(name) is not None]
            aligned = [s for s in present if all(samples[s].get(n) is not None for n in required)]
            count = len(aligned) // block * block
            used = aligned[:count]
            coverage.append(dict(chain=key, sweeps=used, missing=len(samples) - len(present),
                                 unpaired=len(present) - len(aligned), tail=len(aligned) - count,
                                 excluded=len(samples) - count))
            for i in range(0, count, block):
                sweeps = used[i:i + block]
                groups.append([samples[s][name] for s in sweeps])
                if name in signed:
                    sign_groups.append([samples[s]['sign'] for s in sweeps])
        result = dict(count=len(groups) * block, blocks=len(groups), coverage=coverage,
                      mean=None, stderr=None)
        if name in signed:
            result.update(estimator='signed_ratio', denominator='sign', error_method='block_jackknife')
        if groups:
            try:
                signs = _sign_blocks(sign_groups, path, result) if sign_groups else None
                result.update(_estimate(groups, path, signs))
            except (ExtensionError, ArithmeticError) as exc:
                result['error'] = str(exc)
        elif name not in measured:
            spec = specs.get(name, {})
            dependency = derived.get(name)
            if isinstance(spec, dict):
                dependency = dependency or spec.get('requires') or spec.get('estimator')
            model = row['plan']['point']['model']
            result['error'] = (f'{path}: not archived, missing custom estimator {dependency}'
                               if dependency else f'{path}: no archived values for model {model}, '
                               'requires new measurements or the model’s custom estimator')
        elif 'sign' in required and not any(c['tail'] for c in coverage):
            result['error'] = f'{path}: no matching sign at the required chain and sweep coordinates'
        else:
            result['error'] = f'{path}: no complete aligned block of size {block}'
        results[name] = result
    sources = []
    for chain in row['chains']:
        source = {k: deepcopy(v) for k, v in chain.items() if k != 'samples'}
        source.setdefault('intervals', None)  # Unrecorded on older archives.
        sources.append(source)
    summary = dict(id=row['id'], plan=deepcopy(row['plan']), chains=sources, observables=results)
    for key in ('archive', 'request', 'declaration'):
        if key in row:
            summary[key] = deepcopy(row[key])
    return summary
