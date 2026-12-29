"""Independent closed-shell FCIDUMP and radial ECP references for convergence.rs."""
from os import environ
from pathlib import Path
from hashlib import sha256
import re

import numpy as np
from pyscf import fci
from scipy.linalg import eigh_tridiagonal
from scipy.special import erf


def molecule(path):
    raw = (Path(environ['QMC_REFERENCE_ROOT']) / path).read_bytes()
    header, body = re.split(r'&END|/', raw.decode(), maxsplit=1)
    n, ne = [int(re.search(key + r'\s*=\s*(\d+)', header)[1])
             for key in ('NORB', 'NELEC')]
    h = np.zeros((n, n))
    eri = np.zeros((n, n, n, n))
    for line in body.strip().splitlines():
        value, *indices = line.split()
        x = float(value.replace('D', 'E'))
        i, j, k, l = [int(s) - 1 for s in indices]
        if i < 0:
            core = x
        elif j < 0:
            continue
        elif k < 0:
            h[i, j] = h[j, i] = x
        else:
            for a, b in [(i, j), (j, i)]:
                for c, d in [(k, l), (l, k)]:
                    eri[a, b, c, d] = eri[c, d, a, b] = x
    occ = {'h6': [0, 1, 3], 'n2': [0, 2, 4, 6, 7]}.get(
        Path(path).parent.name.split('_')[0], range(ne // 2))
    ref = core + sum(2*h[i, i] for i in occ) + sum(
        2*eri[i, i, j, j] - eri[i, j, j, i] for i in occ for j in occ)
    print(path, sha256(raw).hexdigest(), ref)
    if n <= 8:
        from itertools import combinations
        from math import comb
        from scipy.linalg import eigh
        from windows import projected

        diagonal, best = min((core + sum(2*h[i, i] for i in o) + sum(
            2*eri[i, i, j, j] - eri[i, j, j, i] for i in o for j in o), o)
            for o in combinations(range(n), ne // 2))
        print('lowest diagonal', diagonal, best)
        ground = fci.direct_spin1.kernel(h, eri, n, ne, ecore=core, tol=1e-12)[0]
        print('FCI', ground)
        # Full determinant basis, with the same bra and ket as repeat_molecules.
        count = comb(n, ne // 2)
        addr, ham = fci.direct_spin1.pspace(h, eri, n, ne, np=count**2)
        index = fci.cistring.str2addr(n, ne // 2, sum(1 << j for j in best))
        start = np.flatnonzero(addr == index * (count + 1)).item()
        assert abs(ham[start, start] + core - diagonal) < 1e-10
        e, v = eigh(ham)
        e += core
        assert abs(e[0] - ground) < 1e-9
        trial = np.zeros(len(e))
        trial[start] = 1
        for dt in (.02, .01):
            print('exact windows', dt, projected(e, v, trial, start, 3, dt))


for name in ('h6', 'n2'):
    molecule(f'HANDE/test_suite/dmqmc/np4/{name}_sto3g/FCIDUMP')
molecule('Rimu.jl/test/examples/h2o.FCIDUMP')
for step in (.02, .01, .005, .0025):
    r = np.arange(1, round(24/step))*step
    v = -erf(r)/r - 1.8*np.exp(-r*r)
    print('radial', step, eigh_tridiagonal(v + step**-2,
          np.full(len(r)-1, -.5/step**2), select='i', select_range=(0, 0),
          eigvals_only=True)[0])
