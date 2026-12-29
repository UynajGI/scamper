"""Check weighted lineages at T*=0.91 and report first visits by independent seed."""
import argparse
import json
import math
from pathlib import Path

from gibbs_audit import MIN_LJ_VOLUME, finite_number, require
from gibbs_tempering_audit import count, unique_fields


def validate_trace(passage, dense, steps):
    trace = passage['trace']
    streams = passage['streams']
    require(len(trace) == 1 + len(streams)*steps and len(streams) == passage['block']
            and all(count(x) and x < 2**64 for x in [passage['warm_seed'], *streams])
            and len(set(streams)) == len(streams) and finite_number(passage['weight'])
            and 0 < passage['weight'] <= 1, 'lineage')
    gaps = []
    for i, point in enumerate(trace):
        (a, v), (b, w) = point
        require(count(a) and count(b) and a+b == 152 and all(map(finite_number, (v, w)))
                and min(v, w) >= MIN_LJ_VOLUME and abs(v+w-760.) <= 1e-9, i)
        if i:
            (old, x), (_, y) = trace[i-1]
            require(abs(a-old) <= 16 and abs(math.log(v/w)-math.log(x/y)) <= .08+1e-12, i)
        gaps.append((a/v-b/w)*(1-2*dense))
    require(gaps[0] >= .30 and gaps[-1] <= -.30 and min(gaps[:-1:steps]) > -.30, 'endpoints')
    return dict(warm_seed=passage['warm_seed'], weight=passage['weight'], first_block=passage['block'],
                first_sweeps=len(trace)-1, initial=gaps[0], final=gaps[-1])


def check(path, seed, blocks, steps, ranked):
    live, sweeps, hits, mass, lowest = 4, 0, 0, 0., math.inf
    first = None
    with path.open() as stream:
        for block in range(1, blocks+1):
            row = json.loads(next(stream, ''), object_pairs_hook=unique_fields)
            if 'trace' in row:
                require(not hits and first is None and row['block'] == block, path)
                first = validate_trace(row, seed % 2, steps)
                row = json.loads(next(stream, ''), object_pairs_hook=unique_fields)
            sweeps += live*steps
            expected = dict(block=block, block_size=steps, seed=seed, dense=seed % 2,
                            warmup=32768, sweeps=sweeps)
            require(all(count(row[k]) and row[k] == v for k, v in expected.items())
                    and row.get('ranked', False) is ranked, path)
            require(count(row['hits']) and hits <= row['hits'] <= hits+live
                    and count(row['live']) and row['live'] % 4 == 0
                    and 0 < row['live'] <= (24 if ranked else 84), path)
            require(all(finite_number(row[k]) for k in ('absorbed', 'mass', 'minimum_gap'))
                    and mass <= row['absorbed'] <= 1+1e-10 and abs(row['mass']-1.) < 1e-10
                    and row['minimum_gap'] <= lowest, path)
            lowest, live, mass, hits = (row[k] for k in ('minimum_gap', 'live', 'absorbed', 'hits'))
            require((hits > 0) == (lowest <= -.30) == (first is not None) == (mass > 0), path)
            if first:
                require(first['weight'] <= mass and lowest <= first['final']+1e-13, path)
        require(not stream.read().strip(), path)
    return dict(seed=seed, dense=seed % 2, minimum=lowest, absorbed=mass, sweeps=sweeps,
                **(first or {}))


def audit(root):
    experiments = []
    seen = set()
    for prefix, base, blocks, steps in [('path', 1210000, 256, 64), ('rank', 1220000, 256, 64),
                                        ('gap', 1230000, 512, 16)]:
        files = {root / f'{prefix}-{i}.jsonl': i for i in range(base, base+8)}
        require(set(root.glob(f'{prefix}-*.jsonl')) == set(files), prefix)
        paths = [check(p, seed, blocks, steps, prefix != 'path') for p, seed in files.items()]
        successful = [p for p in paths if p['absorbed'] > 0]
        for p in successful:
            require(p['warm_seed'] not in seen, p['seed'])
            seen.add(p['warm_seed'])
        experiments.append(dict(batch=prefix, paths=paths, sweeps=sum(p['sweeps'] for p in paths),
                                first_passages=[sum(p['dense'] == i for p in successful) for i in (0, 1)]))
    return experiments


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    try:
        data = audit(args.root)
        print(json.dumps(data, allow_nan=False, indent=2))
    except (OSError, ValueError, LookupError, ArithmeticError, TypeError, AttributeError) as error:
        parser.error(str(error))
    raise SystemExit(0 if all(data[-1]['first_passages']) else 1)
