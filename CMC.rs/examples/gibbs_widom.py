"""Audit frozen C05 observations against archived R16 rows. No acceptance decision."""
import argparse
import gzip
import json
import math
import sys
import zlib
from pathlib import Path
from statistics import fmean, stdev

from gibbs_audit import MIN_LJ_VOLUME, finite_number, require, unique_record

TARGET = Path(__file__).resolve().parents[2] / 'target'
RUN = TARGET / 'cmc-1226-r17'
STEPS = range(0, 32768, 16)


def roles(n, v):
    dense = int(n[1] / v[1] > n[0] / v[0])
    return [1 - dense, dense]


def verify(row, ref, seed, step):
    source = f'{seed} step {step}'
    require(all(type(x) is int for x in (seed, step, row['seed'], row['step'], ref['step'])), source)
    require(all(type(k) is int for k in ref['n']), source)
    require(row['seed'] == seed and row['step'] == ref['step'] == step, source)
    n, v = row['n'], row['v']
    require(n == ref['n'] and v == ref['v'] and len(n) == len(v) == 2, source)
    require(all(type(k) is int and k >= 0 for k in n) and sum(n) == 189, source)
    require(min(v) >= MIN_LJ_VOLUME and abs(sum(v) - 945.) <= 1e-9, source)
    require(len(row['a']) == len(row['peak']) == 2, source)
    for a, peak in zip(row['a'], row['peak']):
        require(finite_number(a) and finite_number(peak) and 0 <= peak <= a, source)


def compare(pairs):
    # Equal-length independent chains, paired within each chain. Log last.
    means = list(map(fmean, zip(*pairs)))
    diffs = [x - y for x, y in pairs]
    return dict(a=means, mu=[-.91 * math.log(x) for x in means],
                difference=fmean(diffs), se=stdev(diffs) / math.sqrt(len(diffs)))


def chain(seed, root):
    with (root / 'cmc-1226-r17' / f'gibbs-{seed}.jsonl').open() as replay:
        rows = [json.loads(line, object_pairs_hook=unique_record) for line in replay]
    require(len(rows) == len(STEPS), seed)
    with gzip.open(root / 'cmc-1226-r16/size' / f'lj-{seed}.jsonl.gz') as archive:
        for step in range(STEPS.stop):
            line = archive.readline()
            if step in STEPS:
                ref = json.loads(line, object_pairs_hook=unique_record)
                verify(rows[step // STEPS.step], ref, seed, step)
        for line in archive:
            pass
        meta = json.loads(line, object_pairs_hook=unique_record)
        expected = dict(seed=seed, particles=189, temperature=.91, warmup=81920,
                        steps=196608, trials=4, initial_dense=seed % 2,
                        initial_density=.625 if seed % 4 < 2 else .42)
        require(isinstance(meta, dict) and all(type(meta.get(key)) is int
                for key, value in expected.items() if type(value) is int), seed)
        require(expected.items() <= meta.items(), seed)

    phases = [[], []]
    peaks = [[], []]
    crossings = off_label = ties = 0
    for row in rows:
        n, v = row['n'], row['v']
        gas, liquid = roles(n, v)
        off_label += liquid != seed % 2
        ties += n[0] / v[0] == n[1] / v[1]
        crossings += (n[gas] + 1) / v[gas] >= n[liquid] / v[liquid]
        for k, j in enumerate((gas, liquid)):
            phases[k].append(row['a'][j])
            peaks[k].append(row['peak'][j])
    fixed = [fmean(r['a'][j] for r in rows) for j in range(2)]
    sorted_a = list(map(fmean, phases))
    counts = [n for r in rows for n in r['n']]
    return dict(seed=seed, checked=len(rows), fixed=fixed, gas_liquid=sorted_a,
                d01=fixed[0] - fixed[1], dgl=sorted_a[0] - sorted_a[1],
                min_n=min(counts), empty=counts.count(0), n_le_5=sum(n <= 5 for n in counts),
                min_v=min(min(r['v']) for r in rows), ties=ties, off_label=off_label,
                insertion_cross_or_tie=crossings,
                largest_probe_share=[max(p) / math.fsum(a) for p, a in zip(peaks, phases)],
                largest_state_share=[max(a) / math.fsum(a) for a in phases])


def report(root):
    chains = [chain(seed, root) for seed in range(1700000, 1700008)]
    return dict(chains=chains, checked=sum(c['checked'] for c in chains),
                fixed=compare([c['fixed'] for c in chains]),
                gas_liquid=compare([c['gas_liquid'] for c in chains]),
                fixed_by_initial_dense=[compare([c['fixed'] for c in chains if c['seed'] % 2 == j])
                                        for j in range(2)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=TARGET)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(report(args.root), indent=2, allow_nan=False))
    except (OSError, EOFError, zlib.error, ValueError, ArithmeticError, KeyError, TypeError, IndexError, RecursionError) as exc:
        print(f'invalid Widom input: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
