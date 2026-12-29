"""R13 distribution diagnostic. Python 3.12, system LP64 LAPACK (dgels)."""
import argparse
from array import array
import ctypes as ct
import json
import math
from multiprocessing import Pool
from pathlib import Path
from statistics import covariance

import perc_shift_audit as audit

QUANTILES = tuple(i/10 for i in range(1, 10))
SIDES = (*audit.SIDES[2:], 2048, 4096)
OMEGAS = (tuple(i/100 for i in range(1, 11)) + tuple(i/40 for i in range(5, 41))
          + tuple(i/10 for i in range(11, 31)) + tuple(i/4 for i in range(13, 33)))


def sample(target, side):
    folder, batch = ('r9', 'pooled') if side <= 1024 else ('r10', 'holdout')
    fields = [p for p, _ in audit.load(target/f'cmc-1226-{folder}', batch, side)]
    rng = audit.words(0x122609a500000000 + 256*side + 255)

    def measure(values):
        x = sorted(values)
        return [audit.quantile(x, q) for q in QUANTILES]

    draws = [measure(fields[i] for i in audit.indices(rng, len(fields))) for _ in range(200)]
    columns = list(zip(*draws))
    return dict(side=side, fields=len(fields), point=measure(fields),
                covariance=[[covariance(x, y) for y in columns] for x in columns])


def inverse_cholesky(cov):
    if len(cov) != 9 or any(len(r) != 9 for r in cov):
        raise ValueError('expected 9x9 covariance')
    lower = [[0.]*9 for _ in range(9)]
    inverse = [[0.]*9 for _ in range(9)]
    for i in range(9):
        for j in range(i+1):
            if cov[i][j] != cov[j][i] or not math.isfinite(cov[i][j]):
                raise ValueError('invalid covariance')
            v = cov[i][j] - math.sumprod(lower[i], lower[j])
            if i == j:
                if not v > 1e-12*cov[i][i] or not math.isfinite(v):
                    raise ValueError('singular covariance')
                lower[i][j] = math.sqrt(v)
            else:
                lower[i][j] = v/lower[j][j]
        for j in range(i+1):
            inverse[i][j] = ((i == j) - sum(lower[i][k]*inverse[k][j] for k in range(i)))/lower[i][i]
    return inverse


def solver(rows, corrected):
    if len(rows) < 4 or any(a['side'] >= b['side'] for a, b in zip(rows, rows[1:])):
        raise ValueError('invalid size ladder')
    blocks, y = [], []
    for row in rows:
        p = row['point']
        if (row['side'] <= 0 or len(p) != 9 or sorted(p) != p or not all(0 < x < 1 for x in p)):
            raise ValueError('invalid observation')
        weights = inverse_cholesky(row['covariance'])
        blocks.append((row['side']/rows[0]['side'], [(w, sum(w)) for w in weights]))
        y.extend(math.sumprod(w, p) for w in weights)

    # Row-major X is Fortran X^T. DGELS('T') uses LQ on X^T, equivalent to QR
    # on X. The final diagonal isolates pc after eliminating all amplitudes.
    n = 19 if corrected else 10
    m = len(y)
    dgels = ct.CDLL('liblapack.so.3').dgels_
    dgels.restype = None
    work = (ct.c_double * (64*n))()
    info = ct.c_int()
    cols, obs, one, space = [ct.byref(ct.c_int(k)) for k in (n, m, 1, len(work))]
    scale = max(abs(v) for _, block in blocks for w, _ in block for v in w)

    def solve(nu, omega):
        if (not math.isfinite(nu) or nu <= 0 or corrected != (omega is not None)
                or corrected and (not math.isfinite(omega) or omega <= 0)):
            raise ValueError('invalid exponents')
        design = []
        for r, block in blocks:
            x = r**(-1/nu)
            z = x*r**(-omega) if corrected else None
            for w, intercept in block:
                design.extend([x*v for v in w])
                if corrected:
                    design.extend([z*v for v in w])
                design.append(intercept)
        a = (ct.c_double * (n*m)).from_buffer(array('d', design))
        b = (ct.c_double * m)(*y)
        dgels(b'T', cols, obs, one, a, cols, b, obs, work, space, ct.byref(info), ct.c_size_t(1))
        diagonal = [abs(a[i*(n+1)]) for i in range(n)]
        if info.value or min(diagonal) <= 1e-12*scale:
            raise ValueError('singular design')
        residuals = b[n:]
        chi = math.sumprod(residuals, residuals)
        variance = 1/diagonal[-1]**2
        if not variance > 0 or not all(map(math.isfinite, [chi, variance, *b[:n]])):
            raise ValueError('invalid fit')
        return chi, b[n-1], variance, b[:n-1]

    return solve


def merge(intervals):
    result = []
    for lo, hi in sorted(intervals):
        if result and lo <= result[-1][1]:
            result[-1][1] = max(result[-1][1], hi)
        else:
            result.append([lo, hi])
    return result


def support(grid, ids):
    runs = []
    for i in sorted(ids):
        if runs and runs[-1][1]+1 == i:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    edge = [runs[0][0] == 0, runs[-1][1] == len(grid)-1]
    return dict(ranges=[[grid[a], grid[b]] for a, b in runs], edge=edge,
                closed=len(runs) == 1 and len(ids) > 1 and not any(edge))


def components(nodes):
    remaining = set(nodes)
    count = 0
    while remaining:
        count += 1
        stack = [remaining.pop()]
        while stack:
            i, j = stack.pop()
            for p in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
                if p in remaining:
                    remaining.remove(p)
                    stack.append(p)
    return count


def profile(rows, nus, omegas):
    corrected = omegas[0] is not None
    solve = solver(rows, corrected)
    nu_cost = [math.inf]*len(nus)
    omega_cost = [math.inf]*len(omegas)
    best = math.inf
    candidates = []
    for j, omega in enumerate(omegas):
        for i, nu in enumerate(nus):
            cost, center, var, amps = solve(nu, omega)
            nu_cost[i] = min(nu_cost[i], cost)
            omega_cost[j] = min(omega_cost[j], cost)
            if cost < best:
                best, pc, amplitudes, ni, oj = cost, center, amps, i, j
            # The running minimum can only decrease. Keep suboptimal nuisance
            # nodes too, as their conditional pc intervals may extend the union.
            if cost-best <= audit.DELTA:
                candidates.append((i, j, cost, center, var))
    nodes, intervals = set(), []
    for i, j, cost, center, var in candidates:
        budget = audit.DELTA - (cost-best)
        if budget >= 0:
            nodes.add((i, j))
            radius = math.sqrt(budget*var)
            intervals.append((center-radius, center+radius))
    ranges = merge(intervals)
    edge = [ranges[0][0] <= 0, ranges[-1][1] >= 1]
    pc95 = dict(ranges=ranges, edge=edge, closed=len(ranges) == 1 and not any(edge)
                and ranges[0][0] < ranges[0][1])
    nu95 = support(nus, {i for i, _ in nodes})
    omega95 = support(omegas, {j for _, j in nodes}) if corrected else None
    count = components(nodes)
    closed = count == 1 and pc95['closed'] and nu95['closed'] and (not corrected or omega95['closed'])
    dof = 9*len(rows) - (21 if corrected else 11)
    return dict(lmin=rows[0]['side'], nu=nus[ni], omega=omegas[oj], pc=pc, amplitudes=amplitudes,
                chi2=best, dof=dof, reduced=best/dof, nu95=nu95, omega95=omega95, pc95=pc95,
                best_edge=dict(nu=ni in (0, len(nus)-1), pc=not 0 < pc < 1,
                               omega=corrected and oj in (0, len(omegas)-1)),
                components=count, closed=closed, nu_chi2=nu_cost,
                omega_chi2=omega_cost if corrected else None)


def fit_cut(rows):
    return dict(leading=profile(rows, audit.NUS, (None,)), corrected=profile(rows, audit.NUS, OMEGAS))


def analyze(target):
    archive = target/'cmc-1226-r12'
    pair = json.loads((archive/'perc-joint-diagnostic.json').read_text())
    width = json.loads((archive/'width-joint.json').read_text())
    windows = ('fixed', 'shifted')
    previous = dict(original=pair['original'], two={k: pair['refinement']['p'][k] for k in windows},
                    three={k: width[k]['resolved'] for k in windows})
    if (pair['original']['strict'] or width['original_strict'] or any(previous['three'].values())
            or any(w['stable'] for w in previous['two'].values())):
        raise ValueError('unexpected prior decisions')
    with Pool(5) as pool:
        rows = pool.starmap(sample, [(target, side) for side in SIDES])
        for row, old in zip(rows, width['samples'], strict=True):
            p, c, ref = row['point'], row['covariance'], old['covariance']
            if not (row['side'] == old['side'] and p[0] == old['point'][0]
                    and p[-1]-p[0] == old['point'][2] and c[0][0] == ref[0][0]
                    and math.isclose(c[0][-1]-c[0][0], ref[0][2], rel_tol=1e-11)
                    and math.isclose(c[0][0]+c[-1][-1]-2*c[0][-1], ref[2][2], rel_tol=1e-11)):
                raise ValueError(f"R12 mismatch L={row['side']}")
        fits = pool.map(fit_cut, [rows[i:] for i in range(5)])
    return dict(scope='Distribution diagnostic only. Same fields, no independent replication or gate change.',
                previous=previous, samples=rows, paired_draws=200, quantiles=QUANTILES,
                nus=audit.NUS, omegas=OMEGAS, delta=audit.DELTA, fits=fits,
                corrected_resolved=all(f['corrected']['closed'] and f['corrected']['reduced'] <= 3
                                       for f in fits))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    print(json.dumps(analyze(parser.parse_args().target), indent=2, allow_nan=False))
