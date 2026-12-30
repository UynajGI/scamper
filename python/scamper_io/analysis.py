"""Rust and custom analysis snapshots, labelled fits and diagnostic round trips."""
from copy import deepcopy
import json
from pathlib import Path

from .reader import ReaderError, _optional, _number


class Diagnostics(list):
    """One row per component and chain group. Keep reasons attached during reorder."""
    metrics = ('rhat', 'bulk_ess', 'tail_ess')
    fields = ('experiment', 'point_id', 'observable', 'chain_group', 'tail_error')

    def __init__(self, rows=()):
        super().__init__()
        for row in rows:
            item = deepcopy(row)
            for key in self.metrics:
                value = item.get(key)
                item[key] = None if value is None else float(_number(value, key))
            item.setdefault('tail_error', None)
            self.append(item)

    def select(self, **criteria):
        return Diagnostics(row for row in self if all(row.get(k) in v for k, v in criteria.items()))

    def take(self, indices):
        return Diagnostics(self[i] for i in indices)

    def to_numpy(self):
        np = _optional('numpy')
        columns = {}
        for name in self.metrics:
            columns[name] = np.array([row[name] if row[name] is not None else np.nan for row in self],
                                     dtype=np.float64)
            columns[name + '_valid'] = np.array([row[name] is not None for row in self], dtype=bool)
        for name in dict.fromkeys([*self.fields, *(key for row in self for key in row)]):
            if name in columns:
                continue
            column = np.empty(len(self), dtype=object)
            for i, row in enumerate(self):
                column[i] = row.get(name)
            columns[name] = column
        return columns

    def to_pandas(self):
        pd = _optional('pandas')
        columns = self.to_numpy()
        for name in self.metrics:
            columns[name] = pd.array(columns[name], dtype='Float64')
            del columns[name + '_valid']
        return pd.DataFrame(columns, dtype=None)

    def to_xarray(self):
        xr = _optional('xarray')
        columns = self.to_numpy()
        coords = {k: ('diagnostic', columns.pop(k)) for k in self.fields[:-1]}
        return xr.Dataset({k: ('diagnostic', v) for k, v in columns.items()}, coords=coords)

    @classmethod
    def from_numpy(cls, columns):
        rows = []
        for i in range(len(columns['tail_ess'])):
            row = {k: v[i] for k, v in columns.items()}
            for name in cls.metrics:
                row[name] = float(row[name]) if row.pop(name + '_valid') else None
            rows.append(row)
        return cls(rows)

    @classmethod
    def from_xarray(cls, dataset):
        return cls.from_numpy({k: v.values for k, v in dataset.variables.items() if k != 'diagnostic'})

    @classmethod
    def from_pandas(cls, frame):
        pd = _optional('pandas')
        rows = frame.to_dict(orient='records')
        for row in rows:
            for key in (*cls.metrics, 'tail_error'):
                if pd.api.types.is_scalar(row.get(key)) and pd.isna(row.get(key)):
                    row[key] = None
        return cls(rows)

    def save(self, path):
        Path(path).write_text(json.dumps(self, allow_nan=False), encoding='utf-8')

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding='utf-8')))


class Analysis(dict):
    """JSON-compatible result. Snapshots retain exact input and user provenance."""
    def save(self, path):
        # Refuse accidental replacement of an earlier analysis after appending samples.
        text = json.dumps(self, allow_nan=False)
        with Path(path).open('x', encoding='utf-8') as out:
            out.write(text)

    @classmethod
    def load(cls, path):
        result = cls(json.loads(Path(path).read_text(encoding='utf-8')))
        if result['provenance']['format'] != 'scamper.python.analysis/1':
            raise ReaderError('unsupported analysis format')
        if 'diagnostics' in result:
            result['diagnostics'] = Diagnostics(result['diagnostics'])
        return result

    def diagnostics(self, **coordinates):
        provenance = self['provenance']
        request = provenance['request']
        sources = provenance['sources']
        if isinstance(sources, dict) and isinstance(sources.get('inputs'), dict):
            spans = sources['inputs'].get('spans')
            if spans:
                for key in ('experiment', 'point_id'):
                    coordinates.setdefault(key, spans[0]['metadata'][key])
        coordinates.setdefault('chain_group', list(dict.fromkeys(
            chain['id'] for chain in request.get('chains', []))))
        labels = request.get('labels', [])
        rows = []
        for index, row in enumerate(self.get('diagnostics', [])):
            item = dict(coordinates, **row)
            if index < len(labels):
                item.setdefault('observable', labels[index])
            rows.append(item)
        return Diagnostics(rows)

    def to_scipy(self, labels=None):
        """Return ordered component labels, mean vector and square covariance for curve_fit."""
        np = _optional('numpy')
        axes = list(self.get('labels', self['provenance']['request']['labels']))
        mean = np.asarray(self['mean'], dtype=np.float64)
        covariance = np.asarray(self['covariance'], dtype=np.float64)
        if (len(set(axes)) != len(axes) or mean.shape != (len(axes),)
                or covariance.shape != (len(axes), len(axes)) or not np.isfinite(mean).all()
                or not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T)):
            raise ReaderError('invalid labelled fit data')
        selected = axes if labels is None else list(labels)
        if not selected or len(set(selected)) != len(selected):
            raise ReaderError('fit requires distinct components')
        indices = [axes.index(label) for label in selected]
        return selected, mean[indices], covariance[np.ix_(indices, indices)]

    def to_xarray(self):
        xr = _optional('xarray')
        labels, mean, covariance = self.to_scipy()
        return xr.Dataset({'mean': ('component', mean), 'stderr': ('component', self['stderr']),
                           'covariance': (('component', 'component2'), covariance)},
                          coords={'component': labels, 'component2': labels},
                          attrs={'provenance': self['provenance'], 'config': self.get('config')})

    def curve_fit(self, model, x, *, labels=None, **kwargs):
        """x follows the selected label order. No automatic covariance regularization."""
        optimize = _optional('scipy.optimize')
        _, mean, covariance = self.to_scipy(labels)
        kwargs.setdefault('absolute_sigma', True)
        return optimize.curve_fit(model, x, mean, sigma=covariance, **kwargs)


def analyze(request, function, *, code_version, parameters=None, sources=None):
    """Call function(request) once. Capture an independent snapshot before user code runs."""
    snapshot = deepcopy(dict(format='scamper.python.analysis/1', request=request,
                             code_version=code_version, parameters=parameters, sources=sources))
    result = Analysis(function(deepcopy(request)))
    if 'provenance' in result:
        snapshot['upstream'] = result['provenance']
    result['provenance'] = snapshot
    if 'diagnostics' in result:
        result['diagnostics'] = Diagnostics(result['diagnostics'])
    return result
