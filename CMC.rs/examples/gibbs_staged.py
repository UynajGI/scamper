"""Screen staged particle insertions without extrapolating unsampled weights."""
import argparse
import json
import math
from pathlib import Path
from statistics import stdev

from gibbs_audit import finite_number, require, unique_record
from gibbs_partition import coverage

TARGET = Path(__file__).resolve().parents[2] / 'target'
ROOT = TARGET / 'cmc-1226-r19'
LINKS = [(0, k) for k in (0, 40, 100, 140, 147, 160, 175, 188)] + [(1, 160), (1, 175), (1, 188), (2, 188)]


def ratio(k, v, z, bias, low, high):
    if not low or not high:
        return None
    return math.log(z*v/(k+1)) + math.log(high/low) - bias


def estimate(hist, k, v, shift):
    lo = sum(h[0] for h in hist)
    hi = sum(h[-1] for h in hist)
    if not lo or not hi:
        return None, None
    # Delta method on paired endpoint counts, not on individual block log ratios.
    score = [h[-1]/hi-h[0]/lo for h in hist]
    return ratio(k, v, .025, shift, lo, hi), stdev(score)*math.sqrt(len(hist))


def contrast(a, b):
    if None in (*a, *b):
        return None
    se = math.hypot(a[1], b[1])
    return (a[0]-b[0])/se if se else None


def counts(seq, n):
    return isinstance(seq, list) and len(seq) == n and all(type(x) is int and x >= 0 for x in seq)


def check_path(hist, edges, passages, start, end, seed):
    lo = hi = start
    required = [0]*24
    endpoints = []
    for block in hist:
        occupied = [j for j, n in enumerate(block) if n]
        a, b = occupied[0], occupied[-1]
        require(len(occupied) == b-a+1 and a <= hi+1 and b >= lo-1, seed)
        for j in range(min(a, hi), max(b, lo)):
            required[j] += 1
        lo, hi = a, b
        visited = [j for j in (0, 24) if block[j]]
        if visited:
            endpoints.append(visited)
    require(lo <= end <= hi, seed)
    require(all(sum(edge) >= n for edge, n in zip(edges, required, strict=True)), seed)
    if not endpoints:
        require(passages == [0, 0], seed)
        return
    # The exporter starts counting after the first recorded endpoint, excluding warmup.
    for first in endpoints[0]:
        last = first if passages[0] == passages[1] else 24-first
        if passages[0]-passages[1] != (last-first)//24:
            continue
        if last not in endpoints[-1] or end in (0, 24) and last != end:
            continue
        current = first
        minimum = 0
        for visited in endpoints:
            if 24-current in visited:
                minimum += 1
                current = 24-current
        if sum(passages) < minimum + int(current != last):
            continue
        if all(sum(block[j] for block in hist) >= n+int(j == first)
               for j, n in ((24, passages[0]), (0, passages[1]))):
            return
    raise ValueError(f'inconsistent endpoint passages for {seed}')


def audit(r, index, mobile=False):
    i, k = LINKS[index % 12]
    bank = index//12
    seed = 2300000 + 100000*mobile + 10000*bank + 256*i + k
    return audit_window(r, index, seed, 1000000 if mobile else 200000)


def audit_window(r, index, seed, block):
    require(type(index) is int and 0 <= index < 2*len(LINKS), 'window index')
    require(type(seed) is int and 0 <= seed < 2**64 and type(block) is int and block > 0, 'window design')
    bank, link = divmod(index, len(LINKS))
    i, k = LINKS[link]
    v = 125+695*(i+.5)/16
    require(all(type(r[key]) is int for key in ('k', 'seed', 'bank', 'start', 'end'))
            and (r['seed'], r['k'], r['bank'], r['v']) == (seed, k, bank, v), seed)
    hist, edges, p, bias = (r[key] for key in ('hist', 'edges', 'passages', 'bias'))
    require(len(hist) == 20 and all(counts(h, 25) and sum(h) == block for h in hist), seed)
    require(len(bias) == 25 and all(finite_number(x) for x in bias), seed)
    require(len(edges) == 24 and all(counts(e, 2) for e in edges), seed)
    require(counts(p, 2) and abs(p[0]-p[1]) <= 1 and 0 <= r['start'] <= 24 and 0 <= r['end'] <= 24, seed)
    check_path(hist, edges, p, r['start'], r['end'], seed)
    for j, (up, down) in enumerate(edges):
        require(up-down == int(r['end'] > j)-int(r['start'] > j)
                and up >= p[0] and down >= p[1], seed)
    for j, total in enumerate(map(sum, zip(*hist))):
        require((edges[j-1][0] if j else 0) + (edges[j][1] if j < 24 else 0) <= total, seed)
    minimum = min(map(min, edges))
    occupancy = min(min(h[0], h[-1]) for h in hist)
    shift = bias[-1]-bias[0]
    value, se = estimate(hist, k, v, shift)
    drift = contrast(estimate(hist[:10], k, v, shift), estimate(hist[10:], k, v, shift))
    valid = minimum >= 100 and min(p) >= 32 and occupancy > 0 and drift is not None and abs(drift) <= 3
    if not k:
        valid = valid and abs(value-math.log(.025*v)) <= 3*se
    return dict(seed=seed, v=v, k=k, min_edge=minimum, trips=min(p), min_endpoint=occupancy,
                estimate=value, se=se, half_z=drift, passed=valid)


def report(root, mobile):
    old = coverage(TARGET/'cmc-1226-r18')
    records = []
    prefix = 'mobile' if mobile else 'staged'
    for i in range(24):
        data = json.loads((root/f'{prefix}-{i}.json').read_bytes(), object_pairs_hook=unique_record)
        records.append(audit(data, i, mobile))
    links = []
    recovered = []
    for a, b in zip(records[:12], records[12:], strict=True):
        prior, = [x for x in old['links'] if (x['v'], x['k']) == (a['v'], a['k'])]
        z = contrast((a['estimate'], a['se']), (b['estimate'], b['se']))
        passed = a['passed'] and b['passed'] and z is not None and abs(z) <= 3
        if passed:
            recovered.extend(s for s in prior['seeds'] if s in old['below_100'])
        links.append(dict(prior=prior, banks=[a, b], z=z, passed=passed))
    require(set(old['below_100']) <= {s for x in links for s in x['prior']['seeds']}, 'missing weak windows')
    return dict(links=links, previous_weak=len(old['below_100']), recovered=recovered,
                zero_trips=sum(not r['trips'] for r in records), passed=all(x['passed'] for x in links))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--mobile', action='store_true')
    try:
        result = report(**vars(parser.parse_args()))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, ArithmeticError, TypeError, LookupError, RecursionError) as exc:
        parser.error(str(exc))
    raise SystemExit(int(not result['passed']))
