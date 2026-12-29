import argparse
import json
import re
from pathlib import Path

import numpy as np
from mesh_reference import endpoint, green


def carlo(path, index, start):
    pattern = re.compile(rf'i={index} seed=(\d+) d=(\S+) v=(\[.*\])')
    rows = [pattern.fullmatch(line) for line in path.read_text().splitlines()]
    runs = sorted((int(m[1]), float(m[2]), json.loads(m[3])) for m in rows if m)
    assert [r[0] for r in runs] == list(range(start, start + 96))
    num = np.asarray([r[2] for r in runs])
    den = np.asarray([r[1] for r in runs])
    assert np.all(den > 0.) and den.mean() >= 3 * den.std(ddof=1) / np.sqrt(len(den))
    deleted = (num.sum(axis=0) - num) / (den.sum() - den[:, None])
    return num.sum(axis=0) / den.sum(), deleted.std(axis=0) * np.sqrt(len(den) - 1)


def upstream(path, model, start):
    stream = [json.loads(line) for line in path.read_text().splitlines() if line.startswith('{')]
    runs = sorted((r['seed'], r['data']) for r in stream if r['model'] == model)
    assert [r[0] for r in runs] == [start + 123 * i for i in range(96)]
    data = np.array([r[1] for r in runs])
    assert len(np.unique(data, axis=0)) == 96
    if model == 'green':
        data = data.mean(axis=1)
    return data.mean(axis=0), data.std(axis=0, ddof=1) / np.sqrt(len(data))


def compare(local, reference):
    g, mesh_g = green()
    d, mesh_d = endpoint()
    static = np.array([.3460329431400303, .65396705685997] * 2)
    exact = np.r_[.2957901857812453, .03711652093261511, g]
    cases = [
        ('static', 61001, 0, 43132, slice(4), static, np.zeros(4)),
        ('endpoint', 81001, 2, 32913, slice(1, 2), np.array([d]), np.array([mesh_d - d])),
        ('green', 101001, 1, 21102, slice(2, 6), g, mesh_g - g),
        ('extended', 121001, 1, 21102, slice(6), exact, np.r_[0., 0., mesh_g - g]),
    ]
    for name, base, index, start, cols, target, delta in cases:
        x, sx = (v[cols] for v in carlo(local, index, start))
        y, sy = upstream(reference, name, base)
        sigma = np.hypot(sx, sy)
        values = np.column_stack((x, sx, y, sy, (x - target) / sx, (y - target - delta) / sy,
                                  (x - y) / sigma, (x - y + delta) / sigma))
        print(name, 'local SE upstream SE local_z upstream_z raw_z adjusted_z')
        print(values)
        assert np.all((sx > 0) & (sy > 0)) and np.all(np.abs(values[:, 4:]) < 5.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('local', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    np.set_printoptions(precision=9, linewidth=150)
    compare(args.local, args.reference)
