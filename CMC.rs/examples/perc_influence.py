"""C04 diagnostic replay. Run from repo root with .venv/bin/python -B.

Only the original bootstrap index stream and stability rule are shared with
perc_shift_audit. Each array starts with the unresampled point. The first
200 draws reproduce R11, followed by nine independent 200-draw blocks.
"""
import json
import os
from multiprocessing import Pool
from pathlib import Path

if __name__ == '__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
try:
    import numpy as np
except ImportError:
    if __name__ == '__main__':
        raise SystemExit('SKIP: optional NumPy missing')
    raise

import perc_shift_audit as original

TARGET = Path(__file__).resolve().parents[2] / 'target'
SOURCE = TARGET / 'cmc-1226-r11/strict-final.json'
OUTPUT = TARGET / 'cmc-1226-r14/perc-influence.json'
SIDES = tuple(32 << i for i in range(8))
NU = np.arange(400, 6001) / 1000
DELTA = 3.841459


def peaks(curves, step):
    i = np.arange(len(curves))
    k = curves.argmax(axis=1)
    top = curves[i, k]
    if (np.any((k == 0) | (k == curves.shape[1]-1)) or
            np.any((curves == top[:, None]).sum(axis=1) != 1)):
        raise ValueError('boundary or tied maximum')
    a = curves[i, k-1] - top
    b = curves[i, k+1] - top
    return .30 + step * (k + (a-b)/(2*(a+b)))


def fields(side, all_fine=False):
    def read(folder, n, width):
        data = np.loadtxt(TARGET / folder / f'perc-{side}.csv', delimiter=',')
        p, m = data[:, 0], data[:, 1:]
        if (data.shape != (n, width+1) or not np.all((p > 0) & (p < 1)) or
                not np.all((m >= 0) & (m <= side**2) & (m == np.floor(m))) or
                np.any(np.diff(m, axis=1) < 0)):
            raise ValueError(f'invalid field at L={side}')
        return data

    n = {512: 4096, 1024: 1536, 2048: 3072, 4096: 1536}.get(side, 8192)
    if side <= 1024:
        def pooled(folder, width):
            return np.vstack([read(folder, n, width), read(folder+'/perc-extra', 3*n, width)])
        coarse = pooled('cmc-1226-r9', 111)
        if not all_fine:
            return coarse
        fine = pooled('cmc-1226-r14/fine', 881)
    else:
        fine = read('cmc-1226-r11/fine', n, 881)
        coarse = read('cmc-1226-r10', n, 111)
    check_pair(fine, coarse)
    return fine


def check_pair(fine, coarse):
    if (fine.shape != (len(coarse), 882) or coarse.shape[1] != 112 or
            not np.array_equal(fine[:, 0], coarse[:, 0]) or
            not np.array_equal(fine[:, 1::8], coarse[:, 1:])):
        raise ValueError('unpaired refinement')


def replay(side, count=2000, all_fine=False):
    return paired_draws(fields(side, all_fine), count, 0x122609a500000000 + 256*side + 255, [14, side])


def index_batches(n, count, seed, extension_seed):
    stream = original.words(seed)
    extra = np.random.Generator(np.random.PCG64(extension_seed))
    for start in range(0, count+1, 50):
        ids = []
        for i in range(start, min(start+50, count+1)):
            if i == 0:
                ids.append(np.arange(n))
            elif i <= 200:
                ids.append(np.fromiter(original.indices(stream, n), np.int64, n))
            else:
                ids.append(extra.integers(n, size=n))
        yield ids


def paired_draws(data, count, seed, extension_seed):
    p, m = data[:, 0], data[:, 1:]
    n = len(p)
    # Multiplicities apply to the entire row. Center before squaring to
    # avoid cancellation, even on the largest lattice.
    centered = m - m.mean(axis=0)
    moments = np.hstack((centered, centered**2))
    draws = []
    for ids in index_batches(n, count, seed, extension_seed):
        weights = np.array([np.bincount(row, minlength=n) for row in ids], dtype=float)
        sums, squares = np.hsplit(weights @ moments, 2)
        chi = squares - sums**2/n
        r10 = np.quantile(p[ids], .1, axis=1)
        coarse = chi[:, ::8] if m.shape[1] == 881 else chi
        columns = [r10, peaks(coarse, .004)]
        if m.shape[1] == 881:
            columns.append(peaks(chi, .0005))
        # Probe grid phase on the same fields, without feeding these
        # decimated peaks back into either fit. Odd sites start at .304.
        columns.append(peaks(coarse[:, ::2], .008) - (.004 + peaks(coarse[:, 1::2], .008)))
        draws.append(np.column_stack(columns))
    values = np.vstack(draws)
    return dict(holdout=values[:, :2], refinement=values[:, [0, -2]],
                even_minus_odd=values[:, -1])


def summary(side, values):
    cov = np.cov(values[1:].T)
    sd = np.sqrt(cov.diagonal())
    return dict(side=side, point=values[0].tolist(), sd=sd.tolist(),
                cov=float(cov[0, 1]), rho=float(cov[0, 1]/sd.prod()))


def fit(rows, joint=True):
    """Independent batched SVD on Cholesky-whitened blocks, R10 first."""
    sides = np.array([r['side'] for r in rows])
    dim = 2 if joint else 1
    cov = np.array([[[r['sd'][0]**2, r['cov']], [r['cov'], r['sd'][1]**2]]
                    for r in rows])[:, :dim, :dim]
    w = np.linalg.inv(np.linalg.cholesky(cov))
    points = np.array([r['point'] for r in rows])[:, :dim]
    y = (w @ points[..., None]).ravel()
    shift = sides[None, :] ** (-1/NU[:, None])
    design = np.empty((len(NU), len(sides), dim, dim+1))
    design[..., :dim] = shift[..., None, None] * w
    design[..., -1] = w.sum(axis=2)
    design = design.reshape(len(NU), len(y), dim+1)
    inverse = np.linalg.pinv(design)
    beta = inverse @ y
    residual = y - (design @ beta[..., None])[..., 0]
    chi = (residual**2).sum(axis=1)
    i = chi.argmin()
    budget = DELTA - (chi-chi[i])
    support = np.flatnonzero(budget >= 0)
    a, b = support[[0, -1]]
    center = beta[support, -1]
    radius = np.sqrt(budget[support] * (inverse[support, -1]**2).sum(axis=1))
    order = np.argsort(center-radius)
    left, right = (center-radius)[order], np.maximum.accumulate((center+radius)[order])
    closed = (0 < a < b < len(NU)-1 and b-a+1 == len(support) and
              0 < left[0] < right[-1] < 1 and np.all(left[1:] <= right[:-1]))
    costs = residual[i].reshape(-1, dim)**2
    dof = len(y)-dim-2
    return dict(lmin=int(sides[0]), nu=float(NU[i]), pc=float(beta[i, -1]),
                amplitudes=beta[i, :-1].tolist(), nu95=NU[[a, b]].tolist(),
                pc95=[float(left[0]), float(right[-1])], closed=bool(closed),
                boundary=bool(i in (0, len(NU)-1)), chi2=float(chi[i]), dof=dof,
                reduced=float(chi[i]/dof), whitened_residuals=residual[i].tolist(),
                by_size=costs.sum(axis=1).tolist(), by_observable=costs.sum(axis=0).tolist())


def analyze(data, start, stop):
    result = {}
    for branch in ('holdout', 'refinement'):
        rows = []
        for side, sample in zip(SIDES, data, strict=True):
            values = sample[branch]
            rows.append(summary(side, np.vstack((values[0], values[start+1:stop+1]))))
        result[branch] = dict(samples=rows[2:], joint=fit(rows[2:]))
    result['primary_large_R10'] = original.stability([fit(rows[i:6], False) for i in range(3)])
    return result


def diagnostics(side, sample):
    phase = sample['even_minus_odd']
    out = dict(side=side, fields_grid='p', even_minus_odd_008=float(phase[0]),
               phase_paired_sd=float(phase[1:].std(ddof=1)))
    for branch, step in [('holdout', .004), ('refinement', .0005)]:
        if branch == 'refinement' and side <= 1024:
            continue
        peaks_drawn = sample[branch][1:, 1]
        bins, counts = np.unique(np.rint((peaks_drawn-.30)/step), return_counts=True)
        # Quarter-cell bins retain structure hidden by the discrete argmax.
        hist, edges = np.histogram(peaks_drawn, bins=.30 + step/4*np.arange(int(.44/step)*4+1))
        out[branch] = dict(argmax_counts={str(round(.30+k*step, 6)): int(n)
                                          for k, n in zip(bins, counts)},
                           histogram_left_counts={str(round(edges[j], 7)): int(hist[j])
                                                  for j in np.flatnonzero(hist)},
                           peak95=np.quantile(peaks_drawn, [.025, .975]).tolist())
    if side > 1024:
        diff = sample['refinement'][:, 1] - sample['holdout'][:, 1]
        out.update(fine_minus_coarse=float(diff[0]), paired_sd=float(diff[1:].std(ddof=1)))
    return out


def grids():
    with Pool(4) as pool:
        data = pool.starmap(replay, [(s, 2000, True) for s in SIDES])
    old = json.loads(OUTPUT.read_text())
    report = {}
    for count in (200, 2000):
        rows, differences = [], []
        for side, sample in zip(SIDES, data, strict=True):
            fine = sample['refinement'][:count+1]
            coarse = sample['holdout'][:count+1]
            rows.append(summary(side, fine))
            diff = fine[:, 1]-coarse[:, 1]
            differences.append(dict(side=side, delta=float(diff[0]), sd=float(diff[1:].std(ddof=1))))
        mixed = [summary(s, v['holdout' if s <= 1024 else 'refinement'][:count+1])
                 for s, v in zip(SIDES, data, strict=True)]
        np.testing.assert_allclose(fit(mixed[2:])['chi2'],
                                   old[str(count)]['refinement']['joint']['chi2'], rtol=1e-10)
        profiles = {}
        for p_name, points in [('mixed', mixed), ('fine', rows)]:
            for c_name, errors in [('mixed', mixed), ('fine', rows)]:
                hybrid = [dict(c, point=p['point']) for p, c in zip(points, errors, strict=True)]
                profiles[f'{p_name}_points_{c_name}_covariance'] = fit(hybrid[2:])
        result = dict(samples=rows, paired=differences, profiles=profiles)
        for name, first in [('fixed', 0), ('shifted', 2)]:
            result[name] = {model: original.window(rows[first:], model)
                            for model in ('R10', 'peak', 'joint')}
            for i, ref in enumerate(result[name]['joint']['fits']):
                fit_row = fit(rows[first+i:])
                for k in ('chi2', 'pc', 'nu', 'reduced', 'whitened_residuals'):
                    np.testing.assert_allclose(fit_row[k], ref[k], rtol=0, atol=1e-8)
                ref['by_size'] = fit_row['by_size']
        report[str(count)] = result
    OUTPUT.with_name('perc-grid.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


def main():
    archive = json.loads(SOURCE.read_text())
    with Pool(6) as pool:
        data = pool.map(replay, SIDES)
    baseline = analyze(data, 0, 200)
    for branch in ('holdout', 'refinement'):
        expected = archive['samples']['pooled'][4:] + archive[branch]['samples']
        for row, ref in zip(baseline[branch]['samples'], expected, strict=True):
            for key in ('side', 'point', 'sd', 'cov', 'rho'):
                np.testing.assert_allclose(row[key], ref[key], rtol=1e-8, atol=1e-15)
        reference = archive[branch]['windows']['shifted']['joint']['fits'][0]
        for key, value in reference.items():
            np.testing.assert_allclose(baseline[branch]['joint'][key], value, rtol=0, atol=1e-8)
    for row, ref in zip(baseline['primary_large_R10']['fits'],
                        archive['windows']['pooled']['large']['R10']['fits'], strict=True):
        for key, value in ref.items():
            np.testing.assert_allclose(row[key], value, rtol=0, atol=1e-8)
    blocks = []
    for i in range(0, 2000, 200):
        part = analyze(data, i, i+200)
        blocks.append(dict(primary_stable=part['primary_large_R10']['stable'],
                           **{b: part[b]['joint']['reduced'] for b in ('holdout', 'refinement')}))
    report = {'200': baseline, '2000': analyze(data, 0, 2000), 'blocks200': blocks,
              'grid': [diagnostics(s, v) for s, v in zip(SIDES[2:], data[2:])],
              'order': ['R10', 'peak conditional on R10'], 'numpy': np.__version__}
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('R11 replay verified. Wrote', OUTPUT.name)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--all-fine', action='store_true')
    args = parser.parse_args()
    try:
        grids() if args.all_fine else main()
    except FileNotFoundError as error:
        parser.error(str(error))
