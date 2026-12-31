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

Point IDs are stable archive keys. Use new IDs for changed physics. The CLI
owns model validation and effective plans. Save/export is an explicit snapshot,
including the latest complete chain records returned for each submitted ID.
"""

from copy import deepcopy
from itertools import product
import json
import math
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
    components = [model]
    for group, names in [('updates', [request['update']]),
                         ('observables', request['observables'])]:
        entries = model.get(group, {})
        if isinstance(entries, dict):
            components.extend(entries.get(name) for name in names)
    specs = {}
    for component in components:
        if isinstance(component, dict) and isinstance(component.get('parameters'), dict):
            specs.update(component['parameters'])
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
        elif spec.get('kind') == 'number' and type(value) is int and abs(value) <= 2**53:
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


class ExtensionJob:
    """Editable requests, execution history and portable data for one output root."""

    def __init__(self, binary, root, points=()):
        self.binary = str(binary)
        self.root = Path(root)
        self.points = deepcopy(list(points))
        self.models = {}
        self.history = []
        self.data = {}
        self.selection = None
        self.analysis = {}

    def _call(self, command, points):
        args = [self.binary, 'extensions', command, str(self.root)]
        proc = subprocess.run(args, input=_json({'points': points}),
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

    def preview(self):
        """Return all diagnostics without submitting jobs or dropping invalid rows."""
        _index(self.points)
        self.describe()
        points = deepcopy(self.points)
        specs = {p['id']: _normalize(p, self.models) for p in points}
        try:
            replies = _index(self._call('preview', points)['points'])
        except (ValueError, TypeError, OverflowError):
            # A malformed Rust Point can fail deserialization of the entire batch.
            replies = {}
            for request in points:
                key = request['id']
                try:
                    replies[key] = self._call('preview', [request])['points'][0]
                except (ValueError, TypeError, OverflowError) as exc:
                    replies[key] = dict(id=key, plan=None, error=str(exc))
        rows = []
        for request in points:
            key = request['id']
            row = replies[key]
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
        candidate = ExtensionJob(self.binary, self.root, self.points)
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
                                 models=self.models))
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
        """Read by ID without planning. A job with no points reads the whole root."""
        requests = _index(self.points)
        ids = self.selection if select is None else list(select)
        if ids is None:
            ids = list(requests)
        elif not ids or any(i not in requests for i in ids) or len(set(ids)) != len(ids):
            raise ExtensionError(f'invalid record selection: {ids!r}')
        result = self._call('records', [requests[i] for i in ids])
        self.data.update(deepcopy(_index(result['points'])))
        if not requests:
            self.points = [deepcopy(row['plan']['point']) for row in self.data.values()]
        return result

    def statistics(self, names=None, *, joint=False, block=1):
        """Offline means and standard errors of non-overlapping block means.

        Blocks never cross chain boundaries. Block 1 assumes independent draws.
        With joint=True use only coordinates containing all requested observables.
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
        rows = [_summarize(row, **config) for row in self.data.values()]
        self.analysis = config
        return dict(config=deepcopy(config), points=rows)

    def recompute(self):
        """Reapply the last saved statistics settings to the current snapshot."""
        return self.statistics(**self.analysis)

    def save(self, path):
        """Save definitions and any acquired data, with no executable code."""
        snapshot = dict(format='scamper-extensions/1', binary=self.binary, root=str(self.root),
                        models=self.models, points=self.points, selection=self.selection,
                        history=self.history, records=list(self.data.values()), analysis=self.analysis)
        Path(path).write_text(_json(snapshot), encoding='utf-8')

    export = save

    @classmethod
    def load(cls, path, *, binary=None, root=None):
        """Load offline. Only invoke execution methods on trusted applications."""
        snapshot = json.loads(Path(path).read_text(encoding='utf-8'))
        if snapshot['format'] != 'scamper-extensions/1':
            raise ValueError('unsupported extension snapshot')
        job = cls(binary if binary is not None else snapshot['binary'],
                  root if root is not None else snapshot['root'], snapshot['points'])
        job.models = snapshot['models']
        job.selection = snapshot['selection']
        job.history = snapshot['history']
        job.data = _index(snapshot['records'])
        job.analysis = snapshot['analysis']
        return job


def _estimate(groups, path):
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
                               f'{path}[{k!r}]') for k in keys]
        result = {field: [e[field] for e in estimates] for field in ('mean', 'stderr')}
        if mapping:
            return {field: dict(zip(first, values)) for field, values in result.items()}
        return result
    if any(type(v) not in (float, int) or not math.isfinite(v) for g in groups for v in g):
        raise ExtensionError(f'{path}: nonnumeric data require a custom estimator')
    means = [stats.fmean(group) for group in groups]
    error = stats.stdev(means) / math.sqrt(len(means)) if len(means) > 1 else None
    return dict(mean=stats.fmean(means), stderr=error)


def _summarize(row, names, joint, block):
    chains = {}
    available = dict.fromkeys(row['plan'].get('observables', {}))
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
    if names is None:
        names = list(available)
    results = {}
    for name in names:
        groups, coverage = [], []
        for key, samples in chains.items():
            present = [s for s in sorted(samples) if samples[s].get(name) is not None]
            aligned = [s for s in present if not joint or
                       all(samples[s].get(n) is not None for n in names)]
            count = len(aligned) // block * block
            used = aligned[:count]
            coverage.append(dict(chain=key, sweeps=used, missing=len(samples) - len(present),
                                 unpaired=len(present) - len(aligned), tail=len(aligned) - count,
                                 excluded=len(samples) - count))
            for i in range(0, count, block):
                groups.append([samples[s][name] for s in used[i:i + block]])
        result = dict(count=len(groups) * block, blocks=len(groups), coverage=coverage,
                      mean=None, stderr=None)
        if groups:
            try:
                result.update(_estimate(groups, f"point {row['id']} {name}"))
            except ExtensionError as exc:
                result['error'] = str(exc)
        elif name not in available:
            result['error'] = f'{name}: not archived, requires an external estimator or new measurements'
        results[name] = result
    sources = []
    for chain in row['chains']:
        source = {k: deepcopy(v) for k, v in chain.items() if k != 'samples'}
        source.setdefault('intervals', None)  # Unrecorded on older archives.
        sources.append(source)
    return dict(id=row['id'], plan=deepcopy(row['plan']), chains=sources, observables=results)
