import argparse
import json

import numpy as np
from triqs.atom_diag import trace_rho_op
from triqs.gfs import iOmega_n, inverse
from triqs.operators import c, c_dag, n
from triqs_cthyb import Solver
from triqs_cthyb.version import version


def density(solver, operator):
    x = trace_rho_op(solver.density_matrix, operator, solver.h_loc_diagonalization)
    assert abs(x.imag) < 1e-10
    return float(x.real)


def static(seed):
    s = Solver(beta=10., gf_struct=[['dn', 2], ['up', 2]], n_tau=10001, n_iw=1025)
    h = sum(2 * n('up', i) * n('dn', i) + 0.05 * (n('up', i) - n('dn', i)) for i in range(2))
    for _, g in s.G0_iw:
        g << inverse(iOmega_n - np.array([[-1., .1], [.1, -1.]])
                     - inverse(iOmega_n - 2.3) - inverse(iOmega_n + 2.3))
    s.solve(perform_post_proc=False, h_int=h, random_seed=seed, random_name='', n_warmup_cycles=1000, n_cycles=10000,
            length_cycle=50, measure_G_tau=False, move_double=False, use_norm_as_weight=True,
            measure_density_matrix=True, verbosity=0)
    return [density(s, n(spin, i)) for i in range(2) for spin in ('up', 'dn')]


def endpoint(seed):
    s = Solver(beta=2.1, gf_struct=[['up', 1], ['do', 1]], n_iw=30, n_tau=61)
    for _, g in s.G0_iw:
        g << inverse(iOmega_n + 2. - 4. * inverse(iOmega_n) - 25. * inverse(iOmega_n - 4.))
    s.solve(perform_post_proc=False, h_int=5. * n('up', 0) * n('do', 0), random_seed=seed, measure_G_tau=True,
            move_double=True, length_cycle=20, n_warmup_cycles=10000, n_cycles=10000,
            measure_O_tau=(n('up', 0), n('do', 0)), verbosity=0)
    return [float(s.O_tau.data[0].real)]


def kanamori(seed, extended):
    names = ['down-0', 'down-1', 'up-0', 'up-1']
    s = Solver(beta=10., gf_struct=[[name, 1] for name in names], n_iw=1025, n_tau=2500)
    h = 1.4 * (n('up-0', 0) * n('up-1', 0) + n('down-0', 0) * n('down-1', 0))
    for i, j in [('0', '1'), ('1', '0')]:
        u, d, v, e = 'up-' + i, 'down-' + i, 'up-' + j, 'down-' + j
        h += 2. * n(u, 0) * n(d, 0) + 1.6 * n(u, 0) * n(e, 0)
        h -= .2 * c_dag(u, 0) * c_dag(d, 0) * c(v, 0) * c(e, 0)
        h -= .2 * c_dag(u, 0) * c_dag(e, 0) * c(v, 0) * c(d, 0)
    for _, g in s.G0_iw:
        g << inverse(iOmega_n + 1. - inverse(iOmega_n - 2.3) - inverse(iOmega_n + 2.3))
    s.solve(perform_post_proc=False, h_int=h, random_seed=seed, random_name='', n_warmup_cycles=1000 if extended else 50,
            n_cycles=10000 if extended else 5000, length_cycle=50, move_double=False,
            measure_density_matrix=extended, use_norm_as_weight=extended, verbosity=0)
    green = np.array([g.data[:, 0, 0].real for _, g in s.G_tau]).reshape(4, 4, 625)
    if not extended:
        return green.mean(axis=2).tolist()
    occ = sum(n(name, 0) for name in names) / 4.
    double = sum(n('up-' + i, 0) * n('down-' + i, 0) for i in ['0', '1']) / 2.
    return [density(s, occ), density(s, double), *green.mean(axis=(0, 2)).tolist()]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=('static', 'endpoint', 'green', 'extended'))
    parser.add_argument('seed', type=int)
    args = parser.parse_args()
    if args.model == 'static':
        data = static(args.seed)
    elif args.model == 'endpoint':
        data = endpoint(args.seed)
    else:
        data = kanamori(args.seed, args.model == 'extended')
    print(json.dumps(dict(version=version, model=args.model, seed=args.seed, data=data), allow_nan=False))
