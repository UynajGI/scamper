"""Optional, lossless conversions. Array padding never denotes a measurement."""
from itertools import product

from .reader import ReaderError, _optional


def _value(meta, flat):
    return complex(*flat) if meta['complex'] else flat[0] if not meta['shape'] else flat


def samples(selection, name):
    """Pack ragged series by ordinal, retaining the actual measurement coordinate."""
    np = _optional('numpy')
    series = [(m, rows) for m, rows in selection.series.values() if m['observable'] == name]
    schema = series[0][0] if series else selection.schema.get(name, {})
    shape = schema.get('shape', ())
    is_complex = schema.get('complex', False)
    size = len(series), max((len(rows) for _, rows in series), default=0)
    values = np.full(size + shape, complex(np.nan, np.nan) if is_complex else np.nan,
                     dtype=np.complex128 if is_complex else np.float64)
    valid = np.zeros(size, dtype=bool)
    coords = {k: np.full(size, None, dtype=object) for k in ('sample', 'count', 'source')}
    for i, (meta, rows) in enumerate(series):
        if meta['shape'] != shape or meta['complex'] != is_complex:
            raise ReaderError(f'incompatible shapes or dtypes for {name}')
        for j, (pos, (flat, count, index)) in enumerate(rows.items()):
            values[i, j] = np.asarray(flat).reshape(shape) if shape else _value(meta, flat)
            valid[i, j] = True
            coords['sample'][i, j] = pos
            coords['count'][i, j] = count
            coords['source'][i, j] = index
    return dict(coords, values=values, valid=valid, series=[m for m, _ in series],
                sources=selection.sources)


def table(selection):
    pd = _optional('pandas')
    columns = ['experiment', 'point_id', 'chain', 'replica', 'observable', 'sample',
               'count', 'component', 'value', 'valid', 'unit', 'units', 'parameters', 'source']
    params = dict.fromkeys(k for m, _ in selection.series.values() for k in m['parameters'])
    columns += ['parameter.' + k for k in params]

    def rows():
        for meta, data in selection.series.values():
            indices = list(product(*(range(n) for n in meta['shape'])))
            fields = {k: meta[k] for k in columns if k in meta}
            fields.update({'parameter.' + k: v for k, v in meta['parameters'].items()})
            for pos, (flat, count, source) in data.items():
                values = flat if meta['shape'] else [_value(meta, flat)]
                for component, value in zip(indices, values):
                    yield dict(fields, sample=pos, count=count, source=source, component=component,
                               value=value, valid=True)

    frame = pd.DataFrame(rows(), columns=columns)
    frame['valid'] = frame['valid'].astype(bool)
    frame.attrs['sources'] = selection.sources
    return frame


def dataset(selection, name):
    xr = _optional('xarray')
    np = _optional('numpy')
    data = samples(selection, name)
    series = data['series']
    dims = ['series', 'observation']
    coords = {k: (dims, data[k]) for k in ('sample', 'source', 'count')}
    # Object coordinates avoid coercing large integer identities to floats/strings.
    def coordinate(values):
        result = np.empty(len(series), dtype=object)
        for i, value in enumerate(values):
            result[i] = value
        return 'series', result

    for key in ('experiment', 'point_id', 'chain', 'replica', 'unit', 'units', 'parameters'):
        coords[key] = coordinate(m[key] for m in series)
    for key in dict.fromkeys(k for m in series for k in m['parameters']):
        coords['parameter.' + key] = coordinate(m['parameters'].get(key) for m in series)
    axes = [f'dim_{i}' for i in range(data['values'].ndim-2)]
    ds = xr.Dataset({'value': (dims + axes, data['values']), 'valid': (dims, data['valid'])},
                    coords=coords, attrs=dict(observable=name, sources=data['sources'], series=series))
    if not series:
        return ds.rename_dims({'series': 'point'})

    # Keep sparse point IDs intact. A local chain slot avoids a Cartesian product
    # of unrelated chain IDs, including when overrides add chains at one point.
    points = {}
    slots = []
    for m in series:
        group = points.setdefault((m['experiment'], m['point_id']), [])
        slots.append(len(group))
        group.append(m)
    point_index = {key: i for i, key in enumerate(points)}
    indices = [point_index[m['experiment'], m['point_id']] for m in series]
    ds = ds.assign_coords(point=('series', indices), chain_slot=('series', slots))
    ds = ds.set_index(series=['point', 'chain_slot']).unstack('series')
    ds['valid'] = ds['valid'].fillna(False).astype(bool)
    ds = ds.transpose('point', 'chain_slot', 'observation', *axes)
    parameter_coords = [key for key in coords if key.startswith('parameter.')]
    for key in ('experiment', 'point_id', 'parameters', 'units', *parameter_coords):
        ds.coords[key] = ds.coords[key].isel(chain_slot=0, drop=True).variable

    # Only expand axes if the observed tuples cover their entire product once.
    params = [group[0]['parameters'] for group in points.values()]
    if len(params) < 2 or any(p.keys() != params[0].keys() for p in params):
        return ds
    varying = []
    size = 1
    for key in params[0]:
        values = [p[key] for p in params]
        if any(type(v) not in (str, int, float, bool) or type(v) != type(values[0]) for v in values):
            return ds
        count = len(set(values))
        if count > 1:
            varying.append(key)
            size *= count
    if size != len(params) or len({tuple(p[k] for k in varying) for p in params}) != size:
        return ds
    names = ['parameter.' + k for k in varying]
    if len(names) == 1:
        return ds.swap_dims({'point': names[0]})
    return ds.set_index(point=names).unstack('point').transpose(*names, 'chain_slot', 'observation', *axes)
