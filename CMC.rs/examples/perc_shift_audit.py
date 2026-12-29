"""Round 9 paired field audit. Run with Python 3.12 from the repository root.

The original large R10 gate alone decides the experiment. Joint fits and the
correction scan are diagnostics. All profiles condition on estimated covariance.
"""
import argparse
import json
import math
import struct
from multiprocessing import Pool
from pathlib import Path
from statistics import covariance, stdev

ROOT = Path(__file__).resolve().parents[2] / 'target/cmc-1226-r9'
SIDES = (8, 16, 32, 64, 128, 256, 512, 1024)
BATCHES = ('initial', 'extra', 'pooled')
GRID = struct.Struct('<222Q')
FINE_GRID = struct.Struct('<1762Q')
DELTA = 3.841459


def words(seed):
    """SplitMix64 initialization, then the high words of Xoshiro256++."""
    mask = (1 << 64) - 1
    state = []
    for _ in range(4):
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        z = (seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9 & mask
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB & mask
        state.append(z ^ (z >> 31))
    a, b, c, d = state
    while True:
        z = (a + d) & mask
        yield ((((z << 23) | (z >> 41)) + a) & mask) >> 32
        t = (b << 17) & mask
        c ^= a
        d ^= b
        b ^= c
        a ^= d
        c ^= t
        d = ((d << 45) & mask) | (d >> 19)


def indices(rng, n):
    # rand 0.10 UniformInt<u32>::sample_single for these usize ranges.
    for _ in range(n):
        product = next(rng) * n
        if product & 0xffffffff > (1 << 32) - n:
            product += next(rng) * n >> 32
        yield product >> 32


def load(root, batch, side):
    if batch == 'holdout':
        base = {2048: 3072, 4096: 1536}[side]
        sources = [('holdout', root, 1)]
    else:
        if batch not in BATCHES or side not in SIDES:
            raise ValueError('unknown field batch or side')
        base = {512: 4096, 1024: 1536}.get(side, 8192)
        sources = [('initial', root, 1), ('extra', root / 'perc-extra', 3)]
    rows = []
    for name, directory, factor in sources:
        if batch not in (name, 'pooled'):
            continue
        path = directory / f'perc-{side}.csv'
        start = len(rows)
        with path.open() as stream:
            for i, line in enumerate(stream, 1):
                threshold, *values = line.split(',')
                p = float(threshold)
                m = list(map(int, values))
                if not (0 < p < 1 and len(m) == 111 and 0 <= m[0] and
                        m[-1] <= side**2 and m == sorted(m)):
                    raise ValueError(f'{path} row {i}')
                # The largest sum of squares is bounded by 1536 * 4096**4 < 2**64.
                rows.append((p, pack_counts(m, GRID)))
        if len(rows) - start != factor * base:
            raise ValueError(f'wrong count in {path}')
    if len(set(rows)) != len(rows):
        raise ValueError(f'duplicate field observations for {batch} L={side}')
    return rows


def pack_counts(counts, grid):
    return int.from_bytes(grid.pack(*counts, *(x*x for x in counts)), 'little')


def load_refinement(path, reference):
    rows = []
    with path.open() as stream:
        for i, (line, (p, packed)) in enumerate(zip(stream, reference, strict=True), 1):
            threshold, *values = line.split(',')
            m = list(map(int, values))
            if (float(threshold) != p or len(m) != 881 or m[0] < 0 or m != sorted(m)
                    or m[-1] > 4096**2 or pack_counts(m[::8], GRID) != packed):
                raise ValueError(f'field mismatch at {path} row {i}')
            rows.append((p, pack_counts(m, FINE_GRID)))
    return rows


def susceptibility(rows, grid=GRID):
    sums = grid.unpack(sum(r[1] for r in rows).to_bytes(grid.size, 'little'))
    n = len(sums) // 2
    return [q - float(s)**2 / len(rows) for s, q in zip(sums[:n], sums[n:])]


def peak_location(chi, start, stride):
    peak = max(chi)
    if chi.count(peak) != 1:
        raise ValueError('ambiguous peak')
    k = chi.index(peak)
    if k in (0, len(chi)-1):
        raise ValueError('boundary peak')
    left, right = peak - chi[k-1], peak - chi[k+1]
    return 0.30 + 0.004 * (start + stride * (k + 0.5 * (left-right)/(left+right)))


def quantile(x, q):
    h = q * (len(x) - 1)
    i = int(h)
    return x[i] + (h-i) * (x[i+1] - x[i])


def crossing_quantile(rows):
    return quantile(sorted(r[0] for r in rows), .10)


def crossing_width(thresholds):
    x = sorted(thresholds)
    return quantile(x, .90) - quantile(x, .10)


def width_sample(root, batch, side):
    x = [p for p, _ in load(root, batch, side)]
    rng = words(0x122609a500000000 + 256 * side + 255)
    draws = [crossing_width(x[i] for i in indices(rng, len(x))) for _ in range(200)]
    return dict(side=side, width=crossing_width(x), sd=stdev(draws))


def width_fit(rows):
    if (len(rows) < 3 or any(a['side'] >= b['side'] for a, b in zip(rows, rows[1:]))
            or any(not math.isfinite(v) or v <= 0 for r in rows for v in r.values())):
        raise ValueError('invalid crossing width or size ladder')
    y = [r['width']/r['sd'] for r in rows]
    costs = []
    for nu in NUS:
        x = [r['side']**(-1/nu)/r['sd'] for r in rows]
        amplitude = math.sumprod(x, y)/math.sumprod(x, x)
        costs.append((sum((a-amplitude*b)**2 for a, b in zip(y, x)), amplitude))
    chi, amplitude = min(costs)
    best = costs.index((chi, amplitude))
    support = [i for i, (cost, _) in enumerate(costs) if cost-chi <= DELTA]
    lo, hi = support[0], support[-1]
    dof = len(rows)-2
    return dict(lmin=rows[0]['side'], nu=NUS[best], amplitude=amplitude, chi2=chi,
                dof=dof, reduced=chi/dof, nu95=[NUS[lo], NUS[hi]],
                closed=0 < lo < hi < len(NUS)-1 and len(support) == hi-lo+1)


def width_diagnostic(root, holdout_root):
    jobs = [(root, 'pooled', s) for s in SIDES[2:]]
    jobs.extend((holdout_root, 'holdout', s) for s in (2048, 4096))
    with Pool(4) as pool:
        rows = pool.starmap(width_sample, jobs)
    return dict(samples=rows, fits=[width_fit(rows[i:]) for i in range(5)],
                scope='post hoc width using the same fields')


def estimate(rows):
    return crossing_quantile(rows), peak_location(susceptibility(rows), 0, 1)


def refinement(folder, fine, side):
    reference = load(folder, 'holdout', side)
    rows = load_refinement(fine / f'perc-{side}.csv', reference)
    rng = words(0x122609a500000000 + 256 * side + 255)
    curves = []
    for k in range(201):
        subset = rows if k == 0 else [rows[i] for i in indices(rng, len(rows))]
        chi = susceptibility(subset, FINE_GRID)
        if not k:
            width = sum(x >= max(chi) / 2 for x in chi)
        peaks = [peak_location(chi[::m], 0, m / 8) for m in (1, 2, 4, 8)]
        curves.append((crossing_quantile(subset), *peaks))
    shifts = []
    for i in (2, 3, 4):
        shifts.append(dict(spacing=0.0005 * 2**(i-1), peak=curves[0][i],
                           fine_minus_coarse=curves[0][1] - curves[0][i],
                           paired_sd=stdev(c[1]-c[i] for c in curves[1:])))
    sample = summarize(curves[0][:2], [c[:2] for c in curves[1:]])
    return dict(side=side, **sample, fields=len(rows), at_least_half_max=width,
                paired_shifts=shifts, spacing=0.0005)


def grid_sensitivity(folder, side):
    rows = load(folder, 'holdout', side)
    chi = susceptibility(rows)
    full = peak_location(chi, 0, 1)
    coarse = [peak_location(chi[j::2], j, 2) for j in (0, 1)]
    rng = words(0x122609a500000000 + 256 * side + 255)
    contrasts = []
    for _ in range(200):
        curve = susceptibility([rows[i] for i in indices(rng, len(rows))])
        contrasts.append(peak_location(curve[::2], 0, 2) - peak_location(curve[1::2], 1, 2))
    half = max(chi) / 2
    return dict(side=side, at_least_half_max=sum(x >= half for x in chi), full=full,
                even=coarse[0], odd=coarse[1], difference=coarse[0]-coarse[1],
                paired_sd=stdev(contrasts))


def sample(root, batch, side):
    rows = load(root, batch, side)
    rng = words(0x122609a500000000 + 256 * side + 255)
    return estimate(rows), [estimate([rows[i] for i in indices(rng, len(rows))])
                            for _ in range(200)]


def summarize(point, draws):
    x, y = zip(*draws)
    sx, sy, cov = stdev(x), stdev(y), covariance(x, y)
    if (not all(map(math.isfinite, (*point, sx, sy, cov))) or min(sx, sy) < 1e-6
            or abs(cov) >= (1 - 1e-12)*sx*sy):
        raise ValueError('degenerate bootstrap covariance')
    return dict(point=point, sd=[sx, sy], cov=cov, rho=cov/(sx*sy))


def rung(root, batch, side):
    return dict(side=side, **summarize(*sample(root, batch, side)))


def collect(root):
    with Pool(5) as pool:
        return {batch: pool.starmap(rung, [(root, batch, s) for s in SIDES], chunksize=1)
                for batch in BATCHES}


NUS = tuple(i / 1000 for i in range(400, 6001))
OMEGAS = (0.01, 0.05, 0.1, 0.25, 0.5, 1., 2., 4., 8.)


def whiten(rows, model):
    """Inverse Cholesky per independent size, applied to y and both indicators."""
    y, sides = [], []
    columns = [[], []] if model == 'joint' else [[]]
    for row in rows:
        x, z = row['point']
        sx, sz = row['sd']
        sides.append(row['side'])
        if model == 'joint':
            rho = row['rho']
            t = math.sqrt(1 - rho*rho)
            sides.append(row['side'])
            columns[0].extend((1/sx, -rho/(sx*t)))
            columns[1].extend((0., 1/(sz*t)))
            y.extend((x/sx, (z/sz - rho*x/sx)/t))
        else:
            value, sd = (x, sx) if model == 'R10' else (z, sz)
            y.append(value/sd)
            columns[0].append(1/sd)
    return y, sides, columns


def solve(y, design):
    # Modified Gram-Schmidt. With the common intercept last, its conditional
    # variance is 1/R[-1,-1]^2 after eliminating all amplitude columns.
    basis, upper, rhs = [], [], []
    dot = math.sumprod
    for v in design:
        col = []
        for q in basis:
            r = dot(q, v)
            col.append(r)
            v = [a-r*b for a, b in zip(v, q)]
        norm = math.sqrt(dot(v, v))
        q = [a/norm for a in v]
        basis.append(q)
        upper.append(col + [norm])
        rhs.append(dot(q, y))
    for i in reversed(range(len(rhs))):
        rhs[i] /= upper[i][i]
        for j in range(i):
            rhs[j] -= upper[i][j]*rhs[i]
    residual = [a-dot(b, rhs) for a, b in zip(y, zip(*design))]
    return dot(residual, residual), rhs[-1], 1/norm**2, rhs[:-1]


def scan(rows, model, omega=None):
    y, sides, indicators = whiten(rows, model)
    intercept = list(map(sum, zip(*indicators)))
    correction = [s**(-omega) for s in sides] if omega else None
    lines = []
    for nu in NUS:
        shift = [s**(-1/nu) for s in sides]
        design = [[x*w for x, w in zip(shift, col)] for col in indicators]
        if correction:
            design += [[x*w for x, w in zip(correction, col)] for col in design]
        lines.append(solve(y, design + [intercept]))
    return lines


def profile(lines, dof, alternatives=()):
    idx = min(range(len(lines)), key=lambda i: lines[i][0])
    chi, pc, _, amplitudes = lines[idx]
    support = []
    intervals = []
    for i, line in enumerate(lines):
        if line[0] - chi <= DELTA:
            support.append(i)
    # Union over every nuisance value, even when it is suboptimal at fixed nu.
    for curve in alternatives or [lines]:
        for cost, center, variance, _ in curve:
            budget = DELTA - (cost-chi)
            if budget >= 0:
                radius = math.sqrt(budget*variance)
                intervals.append((center-radius, center+radius))
    intervals.sort()
    low, high = intervals[0]
    connected = True
    for left, right in intervals[1:]:
        connected &= left <= high
        high = max(high, right)
    a, b = support[0], support[-1]
    closed = (connected and 0 < a < b < len(lines)-1 and len(support) == b-a+1
              and 0 < low < high < 1)
    return dict(nu=NUS[idx], pc=pc, amplitudes=amplitudes, chi2=chi, dof=dof,
                reduced=chi/dof, nu95=[NUS[a], NUS[b]], pc95=[low, high], closed=closed,
                boundary=idx in (0, len(lines)-1))


def stability(fits):
    if len(fits) != 3 or any(a['lmin'] >= b['lmin'] for a, b in zip(fits, fits[1:])):
        raise ValueError('expected three distinct, increasing cuts')

    def span(key):
        values = [fit[key] for fit in fits]
        return max(values)-min(values)
    dnu, dpc = span('nu'), span('pc')
    resolved = all(f['closed'] and not f['boundary'] and f['reduced'] <= 3 for f in fits)
    return dict(fits=fits, dnu=dnu, dpc=dpc, resolved=resolved,
                stable=resolved and dnu <= 0.5 and dpc <= 0.015)


def window(rows, model):
    if (model not in ('R10', 'peak', 'joint') or len(rows) < 6
            or any(a['side'] >= b['side'] for a, b in zip(rows, rows[1:]))):
        raise ValueError('expected a known model and at least six increasing sizes')
    fits = []
    for cut in range(3):
        data = rows[cut:]
        dof = 2*len(data)-4 if model == 'joint' else len(data)-3
        fit = profile(scan(data, model), dof)
        fit['lmin'] = data[0]['side']
        y, sides, cols = whiten(data, model)
        fit['whitened_residuals'] = [
            value - sum(weights)*fit['pc'] - math.sumprod(weights, fit['amplitudes'])*s**(-1/fit['nu'])
            for value, weights, s in zip(y, zip(*cols), sides)]
        fits.append(fit)
    return stability(fits)


def corrected(data):
    # pc + A_i L^(-1/nu) + B_i L^(-1/nu-omega). A coarse sensitivity
    # grid, not a continuous omega CI or a calibrated model selection test.
    dof = 2*len(data)-6
    curves = [scan(data, 'joint', w) for w in OMEGAS]
    fixed = [dict(omega=w, **profile(c, dof)) for w, c in zip(OMEGAS, curves)]
    envelope = [min(group, key=lambda line: line[0]) for group in zip(*curves)]
    best = profile(envelope, dof-1, curves)
    ids = [i for i, f in enumerate(fixed) if f['chi2']-best['chi2'] <= DELTA]
    return dict(lmin=data[0]['side'], fixed=fixed, grid_profile=best,
                omega=min(fixed, key=lambda f: f['chi2'])['omega'],
                omega_support=[OMEGAS[i] for i in ids],
                omega_closed=0 < ids[0] < ids[-1] < len(OMEGAS)-1
                and len(ids) == ids[-1]-ids[0]+1)


def analyze(rows):
    results = {model: window(rows, model) for model in ('R10', 'peak', 'joint')}
    cuts = [corrected(rows[i:]) for i in range(3)]
    results['correction'] = cuts
    for key in ('nu', 'pc'):
        values = [c['grid_profile'][key] for c in cuts]
        results['corrected_d'+key] = max(values)-min(values)
    return results


def report(samples):
    output = dict(resamples=200, delta=DELTA, seed_base='0x122609a500000000',
                  samples=samples, primary_large_R10={}, windows={})
    jobs = [(batch, name, samples[batch][i:i+6]) for batch in BATCHES
            for name, i in [('original', 0), ('large', 2)]]
    with Pool(5) as pool:
        for (batch, name, _), result in zip(jobs, pool.map(analyze, [j[2] for j in jobs])):
            output['windows'].setdefault(batch, {})[name] = result
            if name == 'large':
                output['primary_large_R10'][batch] = result['R10']['stable']
    return output


def holdout_passes(windows):
    if set(windows) != {'fixed', 'shifted'}:
        raise ValueError('both holdout windows are required')
    return all(windows[w][m]['stable'] for w in windows for m in ('R10', 'peak', 'joint'))


def strict_passes(result):
    if not {'primary_large_R10', 'holdout', 'refinement'} <= result.keys():
        raise ValueError('strict evaluation requires pooled, holdout and refined results')
    flags = (result['primary_large_R10']['pooled'], result['holdout']['stable'],
             result['refinement']['stable'])
    if any(type(v) is not bool for v in flags):
        raise ValueError('invalid decision flags')
    return all(flags)


def holdout(report, folder, fine=None):
    if fine is None:
        extra = [rung(folder, 'holdout', side) for side in (2048, 4096)]
    else:
        extra = [refinement(folder, fine, side) for side in (2048, 4096)]
    baseline = report['windows']['pooled']['large']
    predictions = []
    for row in extra:
        for model in ('R10', 'peak', 'joint'):
            for fit in baseline[model]['fits']:
                for i, amplitude in enumerate(fit['amplitudes']):
                    j = 1 if model == 'peak' else i
                    predicted = fit['pc'] + amplitude * row['side']**(-1/fit['nu'])
                    predictions.append(dict(side=row['side'], model=model, lmin=fit['lmin'],
                                            observable=('R10', 'peak')[j], predicted=predicted,
                                            residual=row['point'][j] - predicted))
    data = report['samples']['pooled'][2:] + extra
    windows = dict(fixed=analyze(data), shifted=analyze(data[2:]))
    sensitivity = []
    for row in extra:
        if fine is not None:
            sensitivity.append(dict(side=row['side'], contrasts=row['paired_shifts']))
            continue
        try:
            sensitivity.append(grid_sensitivity(folder, row['side']))
        except ValueError as error:
            sensitivity.append(dict(side=row['side'], unavailable=str(error)))
    return dict(samples=extra, predictions=predictions, windows=windows,
                grid_sensitivity=sensitivity, stable=holdout_passes(windows),
                scope='finite-size shifts only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--holdout', type=Path)
    parser.add_argument('--fine', type=Path)
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()
    if args.strict and not (args.holdout and args.fine):
        parser.error('--strict requires both --holdout and --fine')
    if args.fine and not args.holdout:
        parser.error('--fine requires --holdout for the same fields')
    try:
        result = report(collect(args.root))
        if args.holdout:
            result['holdout'] = holdout(result, args.holdout)
        if args.fine:
            result['refinement'] = holdout(result, args.holdout, args.fine)
            result['crossing_width'] = width_diagnostic(args.root, args.holdout)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, ArithmeticError, struct.error) as error:
        parser.error(str(error))
    if args.strict:
        raise SystemExit(0 if strict_passes(result) else 1)
