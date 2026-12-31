from copy import deepcopy
import json
from operator import index
from pathlib import Path
import subprocess

from .reader import ReaderError


class PhysicsReport(dict):
    def __init__(self, report):
        if not isinstance(report, dict) or report.get('format') != 'scamper.physics/1':
            raise ReaderError('unsupported physics report')
        super().__init__(report)

    def save(self, path):
        Path(path).write_text(json.dumps(self, allow_nan=False), encoding='utf-8')

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding='utf-8')))

    def select_crossings(self, request_ids):
        selection = deepcopy(self)
        outcome = selection['outcome']
        if outcome['kind'] != 'critical' or outcome['result']['result']['method'] != 'batch_crossings':
            raise ReaderError('batch crossings required')
        batch = outcome['result']['result']
        keyed = {row['request_id']: row for row in batch['rows']}
        ids = list(request_ids)
        if len(keyed) != len(batch['rows']) or len(ids) != len(set(ids)) or not keyed.keys() >= set(ids):
            raise ReaderError('unknown or duplicate crossing request id')
        batch['rows'] = [keyed[key] for key in ids]
        return selection

    def _sampling(self):
        outcome = self['outcome']
        if outcome['kind'] == 'continuation':
            return outcome['result']['sampling']
        if outcome['kind'] == 'sampling':
            return outcome['result']
        raise ReaderError('sampling report required')

    def intervals(self, *, chain=None, phase=None):
        rows = self._sampling()['records']
        if rows is None:
            return None
        return [deepcopy(row) for row in rows
                if (chain is None or row['chain'] == chain)
                and (phase is None or row['phase'] == phase)]

    def components(self, indices=None):
        outcome = self['outcome']
        if outcome['kind'] == 'spectral':
            data = outcome['result']
            values = data['values']
        else:
            data = self._sampling()
            values = data['estimate']
        labels = data['components']
        if labels != self['metadata']['components']:
            raise ReaderError('inconsistent component order')
        n = len(labels)
        order = list(range(n)) if indices is None else [index(i) for i in indices]
        if len(set(order)) != len(order) or any(i < 0 or i >= n for i in order):
            raise ReaderError('invalid or duplicate component index')
        covariance = data['covariance']
        if covariance is not None and (len(covariance) != n or any(len(row) != n for row in covariance)):
            raise ReaderError('inconsistent covariance shape')
        selected = [labels[i] for i in order]
        result = {
            'components': selected,
            'covariance_axes': [selected.copy(), selected.copy()],
            'estimate': None if values is None else [values[i] for i in order],
            'covariance': None if covariance is None else [
                [covariance[i][j] for j in order] for i in order],
            'failure': data.get('failure'),
            'input_digest': self['input_digest'],
            'metadata': deepcopy(self['metadata']),
            'records': deepcopy(self['records']),
        }
        result['metadata']['components'] = selected.copy()
        if 'stderr' in data:
            errors = data['stderr']
            result['stderr'] = None if errors is None else [errors[i] for i in order]
        return result


def physics(request, *, binary='research'):
    process = subprocess.run(
        [str(binary), 'physics', '-', '--json-errors'],
        input=json.dumps(request, allow_nan=False),
        capture_output=True, encoding='utf-8', check=False,
    )
    if process.returncode:
        raise ReaderError(process.stderr.strip() or 'physics analysis failed')
    return PhysicsReport(json.loads(process.stdout))
