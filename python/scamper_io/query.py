"""Sparse measurement queries. Intervals are half open, before any blocking."""
from copy import deepcopy
from itertools import product
import json
import math
from pathlib import Path

from .reader import ReaderError, iter_archive, read_legacy, _same, _uint, _number


def _matches(meta, *, points=None, chains=None, names=None, parameters=None,
             replicas=None, experiments=None):
    for field, choices in [('point_id', points), ('chain', chains), ('observable', names),
                           ('replica', replicas), ('experiment', experiments)]:
        if choices is not None and meta[field] not in choices:
            return False
    return all(k in meta['parameters'] and _same(meta['parameters'][k], v)
               for k, v in (parameters or {}).items())


def _report_fragments(report):
    for point in report.get('points', [report]):
        state = point.get('report', point)
        for chain in state.get('chains', [state]):
            for row in chain.get('generations', []):
                record = row.get('record') or {}
                if record and record.get('format') != 'scamper.record/1':
                    raise ReaderError('unsupported record format')
                identity = record.get('id') or {}
                stream = record.get('stream') or row.get('stream') or {}
                values = row.get('samples') or []
                if not values and not row.get('statistics') and not row.get('archive'):
                    continue  # warm-up checkpoint
                meta = dict(experiment=report.get('experiment', identity.get('experiment')),
                            point_id=point.get('point_id', identity.get('point', stream.get('task_id'))),
                            chain=identity.get('chain', stream.get('chain')),
                            replica=identity.get('replica', stream.get('replica')),
                            observable=identity.get('observable', row.get('name')),
                            parameters=point.get('parameters', record.get('parameters') or row.get('parameters') or {}),
                            units=point.get('units', record.get('units', {})),
                            unit=record.get('unit', row.get('unit')), normalization=row.get('normalization'),
                            sampling=record.get('sampling'), stride=record.get('stride'),
                            shape=(), complex=False, retention='Series' if values else 'Summary')
                source = {k: v for k, v in row.items() if k != 'samples'}
                source['stride'] = meta['stride']
                source['missing_reason'] = record.get('missing_reason') or (
                    'raw_samples_missing' if not values else 'unknown_coordinates' if not identity else None)
                yield meta, source, record.get('start'), record.get('end'), values, None


def _archive_fragments(directory, experiment, sampling, filters):
    keys = ('points', 'chains', 'names', 'start', 'end')
    for manifest, segment in iter_archive(directory, **{k: filters.get(k) for k in keys}):
        stream = segment['stream']
        results = segment['results']
        attrs = results['metadata'].get('attributes', {})
        retention = segment['retention']
        counts = retention['Bins']['counts'] if isinstance(retention, dict) else None
        for name, obs in segment['observables'].items():
            array = results.get('array_estimates', {}).get(name, {})
            is_complex = name in results.get('complex_estimates', {})
            meta = dict(experiment=experiment, point_id=stream['task_id'], chain=stream['chain'],
                        replica=stream['replica'], observable=name, parameters=segment['parameters'],
                        units=attrs.get('units', {}), unit=obs['unit'], normalization=obs['normalization'],
                        shape=tuple(array.get('shape', ())), complex=is_complex,
                        retention='Bins' if counts is not None else retention,
                        stride=attrs.get('stride'), sampling='summary' if retention == 'Summary'
                        else attrs.get('sampling', sampling))
            if not _matches(meta, **{k: v for k, v in filters.items() if k not in ('start', 'end')}):
                continue
            source = dict(archive=str(Path(directory).resolve()), manifest=manifest, stride=meta['stride'],
                          stream=stream, versions=segment['versions'], thermalization=segment['thermalization_end'],
                          results=results, covariance=segment['covariance'])
            if retention == 'Summary':
                source['missing_reason'] = 'raw_samples_missing'
                source['unavailable'] = ['autocorrelation', 'rhat', 'ess', 'jackknife', 'bootstrap', 'covariance']
                source['statistics'] = next(results[k][name] for k in
                                            ('estimates', 'array_estimates', 'complex_estimates')
                                            if name in results.get(k, {}))
            yield (meta, source, segment['range']['start'], segment['range']['end'],
                   segment['samples'].get(name, []), counts)


def _key(meta):
    return tuple(meta[k] for k in ('experiment', 'point_id', 'chain', 'replica', 'observable'))


class Selection:
    """A series contains metadata and measurement -> (flat value, count, source index).

    Point IDs in scan reports are the outer point_id. Direct archive queries use
    integer stream.task_id. Bins are indivisible and never treated as raw samples.
    """
    def __init__(self):
        self.series = {}
        self.sources = []
        self.summaries = []
        self.schema = {}

    @classmethod
    def from_report(cls, report, **filters):
        return cls._collect(_report_fragments(report), **filters)

    @classmethod
    def from_archive(cls, directory, *, experiment=None, sampling=None, **filters):
        """Read matching manifests only. Supply sampling if absent before analysis."""
        return cls._collect(_archive_fragments(directory, experiment, sampling, filters), **filters)

    @classmethod
    def from_legacy(cls, path):
        result = cls()
        data = read_legacy(path)
        source = dict(archive=str(Path(path).resolve()), results=data, missing_reason='raw_samples_missing',
                      unavailable=['autocorrelation', 'rhat', 'ess', 'jackknife', 'bootstrap', 'covariance'])
        result.sources.append(source)
        for kind in ('observables', 'array_observables', 'complex_observables'):
            for name, estimate in data.get(kind, {}).items():
                meta = dict(experiment=None, point_id=None, chain=None, replica=None, observable=name,
                            parameters={}, units={}, unit=None, normalization=None, sampling='summary',
                            shape=tuple(estimate.get('shape', ())), complex=kind == 'complex_observables',
                            retention='Summary', stride=None)
                result.schema[name] = meta
                result.summaries.append(dict(**meta, source=0, estimate=estimate))
        return result

    @classmethod
    def _collect(cls, fragments, *, start=0, end=None, **filters):
        start = _uint(start, 'start')
        if end is not None:
            _uint(end, 'end', start)
        result = cls()
        signatures = {}
        for meta, source, lo, hi, values, counts in fragments:
            name = meta['observable']
            result.schema.setdefault(name, meta)
            if not _matches(meta, **filters) or start == end:
                continue
            if lo is not None and hi is not None and (hi <= start or (end is not None and lo >= end)):
                continue
            record = source.get('record') or {}
            if (not values or meta['sampling'] == 'summary' or lo is None or hi is None
                    or source.get('missing_reason') == 'unknown_coordinates'):
                # Unmapped historical rows may be inspected separately but never merged.
                if values:
                    source = dict(source, samples=values)
                result.summaries.append(dict(**meta, source=len(result.sources), estimate=source.get('statistics')))
                result.sources.append(deepcopy(source))
                continue
            _uint(lo, 'start')
            _uint(hi, 'end', lo + 1)
            width = 2 if meta['complex'] else math.prod(meta['shape'])
            if (len(values) != width * (len(counts) if counts is not None else hi-lo)
                    or (record.get('cumulative') and lo) or meta['stride'] == 0):
                raise ReaderError(f'invalid interval {_key(meta)} [{lo},{hi})')
            key = _key(meta)
            signature = [dict(meta, stride=None)] + [record.get(k, source.get(k)) for k in
                                  ('stream', 'derived_seed', 'versions', 'thermalization', 'parameters', 'units', 'id')]
            if not _same(signatures.setdefault(key, signature), signature):
                raise ReaderError(f'incompatible metadata for {key}')
            index = len(result.sources)
            result.sources.append(deepcopy(source))
            _, rows = result.series.setdefault(key, (deepcopy(meta), {}))
            if counts is None:
                first, stop = max(0, start-lo), min(hi, end if end is not None else hi)-lo
                pos = lo + first
            else:
                first, stop, pos = 0, len(counts), lo
            for i in range(first, stop):
                count = counts[i] if counts is not None else 1
                if pos >= start and (end is None or pos+count <= end):
                    flat = tuple(_number(v, name) for v in values[i*width:(i+1)*width])
                    old = rows.setdefault(pos, (flat, count, index))
                    if old[:2] != (flat, count) or result.sources[old[2]]['stride'] != meta['stride']:
                        raise ReaderError(f'conflict {key} [{pos},{pos+count})')
                elif pos+count > start and (end is None or pos < end):
                    raise ReaderError('selection cuts a retained bin')
                pos += count
        for _, rows in result.series.values():
            ordered = sorted(rows.items())
            rows.clear()
            rows.update(ordered)
        return result

    def select(self, *, start=0, end=None, **filters):
        _uint(start, 'start')
        if end is not None:
            _uint(end, 'end', start)
        result = Selection()
        result.schema = self.schema.copy()
        indices = {}

        def source(i):
            if i not in indices:
                indices[i] = len(result.sources)
                result.sources.append(self.sources[i])
            return indices[i]

        if start == end:
            return result
        for key, (meta, rows) in self.series.items():
            if not _matches(meta, **filters):
                continue
            selected = {}
            for pos, (value, count, i) in rows.items():
                if pos+count <= start or (end is not None and pos >= end):
                    continue
                if pos < start or (end is not None and pos+count > end):
                    raise ReaderError('selection cuts a retained bin')
                selected[pos] = value, count, source(i)
            if selected:
                result.series[key] = meta, selected
        for row in self.summaries:
            if _matches(row, **filters):
                result.summaries.append(dict(row, source=source(row['source'])))
        return result

    def groupby(self, *fields):
        """Map tuples of metadata or parameter values to selections."""
        groups = {}
        for key, (meta, rows) in self.series.items():
            group = tuple(meta[k] if k in meta else meta['parameters'][k] for k in fields)
            part = groups.setdefault(group, Selection())
            part.sources = self.sources
            part.schema[meta['observable']] = meta
            part.series[key] = meta, rows
        for row in self.summaries:
            group = tuple(row[k] if k in row else row['parameters'][k] for k in fields)
            part = groups.setdefault(group, Selection())
            part.sources = self.sources
            part.summaries.append(row)
        return {k: part.select() for k, part in groups.items()}

    def request(self, *, names=None, weights=None, **config):
        """Align components and split gaps. weights maps (chain, replica) to ordered weights."""
        if 'chains' in config or 'labels' in config:
            raise ReaderError('use Job.analyze for explicit chains or labels')
        if self.summaries:
            raise ReaderError('raw samples or coordinates unavailable; inspect summaries and sources')
        if not self.series:
            raise ReaderError('empty selection')
        names = list(dict.fromkeys(k[-1] for k in self.series)) if names is None else list(names)
        if not names or len(set(names)) != len(names):
            raise ReaderError('expected distinct observables')
        if len({key[:2] for key in self.series}) != 1:
            raise ReaderError('group by experiment and point_id before analysis')
        chains = []
        labels = None
        sampling = config.pop('sampling', None)
        for (chain, replica), part in self.groupby('chain', 'replica').items():
            columns = {meta['observable']: (meta, rows) for meta, rows in part.series.values()}
            coordinates = None
            components = []
            for name in names:
                if name not in columns:
                    raise ReaderError(f'missing {name} in chain {chain}')
                meta, rows = columns[name]
                if meta['retention'] != 'Series':
                    raise ReaderError('analysis requires raw samples')
                if sampling is None:
                    sampling = meta['sampling']
                if meta['sampling'] not in (None, sampling):
                    raise ReaderError('incompatible sampling modes')
                if coordinates is None:
                    coordinates = list(rows)
                if list(rows) != coordinates:
                    raise ReaderError(f'unaligned components in chain {chain}')
                if meta['complex']:
                    components.extend([name+'.re', name+'.im'])
                elif meta['shape']:
                    components.extend(f'{name}[{",".join(map(str, idx))}]'
                                      for idx in product(*(range(n) for n in meta['shape'])))
                else:
                    components.append(name)
            if labels is None:
                labels = components
            if components != labels or len(labels) != len(set(labels)):
                raise ReaderError('inconsistent or duplicate components')
            chain_id = json.dumps([chain, replica], separators=(',', ':'))
            weight = None if weights is None else list(weights[chain, replica])
            if weight is not None and len(weight) != len(coordinates):
                raise ReaderError(f'weight count differs for chain {chain}')
            previous = None
            for i, pos in enumerate(coordinates):
                entries = [columns[name][1][pos] for name in names]
                strides = {part.sources[index]['stride'] for _, _, index in entries}
                if len(strides) != 1:
                    raise ReaderError(f'inconsistent measurement stride for chain {chain}')
                stride = strides.pop()
                if previous is None or pos != previous + 1 or stride != fragment.get('stride'):
                    fragment = dict(id=chain_id, start=pos, values=[])
                    if stride is not None:
                        fragment['stride'] = stride
                    if weight is not None:
                        fragment['weights'] = []
                    chains.append(fragment)
                fragment['values'].append([v for flat, _, _ in entries for v in flat])
                if weight is not None:
                    fragment['weights'].append(weight[i])
                previous = pos
        if sampling is None:
            raise ReaderError('specify sampling for unclassified archives')
        return dict(config, chains=chains, labels=labels, sampling=sampling)

    def analyze(self, job, *, code_version=None, parameters=None, sources=None, **config):
        selected = self.select(names=config['names']) if config.get('names') is not None else self
        return job.analyze(selected.request(**config), code_version=code_version, parameters=parameters,
                           sources=dict(inputs=selected.provenance(), extra=sources))

    def custom(self, function, *, code_version, parameters=None, sources=None, **config):
        """Run a Python estimator on a private request copy and retain its provenance."""
        from .analysis import analyze
        selected = self.select(names=config['names']) if config.get('names') is not None else self
        return analyze(selected.request(**config), function, code_version=code_version,
                       parameters=parameters, sources=dict(inputs=selected.provenance(), extra=sources))

    def provenance(self):
        spans = []
        for key, (meta, rows) in self.series.items():
            for pos, (_, count, index) in rows.items():
                if (spans and spans[-1]['series'] == key and spans[-1]['source'] == index
                        and spans[-1]['end'] == pos):
                    spans[-1]['end'] += count
                else:
                    metadata = dict(meta, stride=self.sources[index]['stride'])
                    spans.append(dict(series=key, metadata=metadata, source=index, start=pos, end=pos+count))
        return deepcopy(dict(sources=self.sources, spans=spans))

    def to_numpy(self, name):
        from .export import samples
        return samples(self, name)

    def to_pandas(self):
        from .export import table
        return table(self)

    def to_xarray(self, name):
        from .export import dataset
        return dataset(self, name)
