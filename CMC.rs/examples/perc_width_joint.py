import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path
from statistics import covariance, stdev

import perc_shift_audit as audit


def sample(target, side):
    large = side > 1024
    if large:
        rows = audit.load(target/'cmc-1226-r10', 'holdout', side)
        rows = audit.load_refinement(target/f'cmc-1226-r11/fine/perc-{side}.csv', rows)
    else:
        rows = audit.load(target/'cmc-1226-r9', 'pooled', side)
    rng = audit.words(0x122609a500000000 + 256 * side + 255)

    def measure(fields):
        x = sorted(row[0] for row in fields)
        q = audit.quantile(x, .10)
        chi = audit.susceptibility(fields, audit.FINE_GRID if large else audit.GRID)
        return [q, audit.peak_location(chi, 0, .125 if large else 1), audit.quantile(x, .90)-q]

    draws = [measure([rows[i] for i in audit.indices(rng, len(rows))]) for _ in range(200)]
    cols = list(zip(*draws))
    return dict(side=side, point=measure(rows), sd=list(map(stdev, cols)),
                covariance=[[covariance(x, y) for y in cols] for x in cols])


def inverse_cholesky(cov):
    if len(cov) != 3 or any(len(r) != 3 for r in cov):
        raise ValueError('expected 3x3 covariance')
    lower = [[0.]*3 for _ in range(3)]
    inverse = [[0.]*3 for _ in range(3)]
    for i in range(3):
        for j in range(i+1):
            if cov[i][j] != cov[j][i] or not math.isfinite(cov[i][j]):
                raise ValueError('invalid covariance')
            residual = cov[i][j] - math.sumprod(lower[i], lower[j])
            if i == j:
                if not residual > 1e-12 * cov[i][i] or not math.isfinite(residual):
                    raise ValueError('singular covariance')
                lower[i][j] = math.sqrt(residual)
            else:
                lower[i][j] = residual / lower[j][j]
        for j in range(i+1):
            inverse[i][j] = (int(i == j) - sum(lower[i][k] * inverse[k][j]
                                                for k in range(i))) / lower[i][i]
    return inverse


def scan(rows, omega):
    if len(rows) < 4 or any(a['side'] >= b['side'] for a, b in zip(rows, rows[1:])):
        raise ValueError('invalid size ladder')
    y, weights, sides = [], [], []
    for row in rows:
        if row['side'] <= 0 or not all(0 < x < 1 for x in row['point']):
            raise ValueError('invalid observation')
        for w in inverse_cholesky(row['covariance']):
            y.append(math.sumprod(w, row['point']))
            weights.append(w)
            sides.append(row['side'] / rows[0]['side'])
    intercept = [a+b for a, b, _ in weights]
    columns = list(zip(*weights))
    if omega is not None:
        columns += [[s**(-omega)*v for s, v in zip(sides, c)] for c in columns]
    lines = []
    for nu in audit.NUS:
        shift = [s**(-1/nu) for s in sides]
        design = [[w*x for w, x in zip(c, shift)] for c in columns]
        solution = audit.solve(y, design + [intercept])
        if not all(map(math.isfinite, (*solution[:3], *solution[3]))) or solution[2] <= 0:
            raise ValueError('invalid three-observable fit')
        lines.append(solution)
    return lines


def leading(rows):
    return dict(lmin=rows[0]['side'], **audit.profile(scan(rows, None), 3*len(rows)-5))


def corrected(rows):
    curves = [scan(rows, w) for w in audit.OMEGAS]
    best = [min(lines, key=lambda r: r[0]) for lines in zip(*curves)]
    fit = audit.profile(best, 3*len(rows)-9, curves)
    costs = [min(line[0] for line in curve) for curve in curves]
    ids = [i for i, chi in enumerate(costs) if chi-fit['chi2'] <= audit.DELTA]
    return dict(lmin=rows[0]['side'], omega=audit.OMEGAS[costs.index(min(costs))],
                omega_support=[audit.OMEGAS[i] for i in ids],
                omega_closed=0 < ids[0] < ids[-1] < len(costs)-1 and ids[-1]-ids[0]+1 == len(ids),
                **fit)


def analyze(target):
    old = json.loads((target/'cmc-1226-r11/strict-final.json').read_text())
    previous = old['samples']['pooled'][2:] + old['refinement']['samples']
    with Pool(4) as pool:
        rows = pool.starmap(sample, [(target, s) for s in (*audit.SIDES[2:], 2048, 4096)])
        for row, pair, width in zip(rows, previous, old['crossing_width']['samples'], strict=True):
            if not (row['side'] == pair['side'] == width['side'] and
                    row['point'] == pair['point'] + [width['width']] and
                    row['sd'] == pair['sd'] + [width['sd']] and row['covariance'][0][1] == pair['cov']):
                raise ValueError(f"archive mismatch L={row['side']}")
        cuts = [rows[i:] for i in range(5)]
        plain = pool.map(leading, cuts)
        extra = pool.map(corrected, cuts)
    report = dict(scope='Post hoc joint diagnostic, amplitudes at Lmin, 200 paired field draws',
                  original_strict=audit.strict_passes(old), samples=rows)
    for name, start in [('fixed', 0), ('shifted', 2)]:
        selection = slice(start, start+3)
        profile = audit.stability(extra[selection])
        report[name] = dict(leading=audit.stability(plain[selection]), corrected=profile,
                            resolved=profile['stable'] and all(f['omega_closed'] for f in extra[selection]))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.target), indent=2, allow_nan=False))
    except (OSError, ValueError, ArithmeticError, KeyError, TypeError, IndexError) as error:
        parser.error(str(error))
