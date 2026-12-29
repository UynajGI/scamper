"""Regenerate variational_r4a fixtures from trusted local upstream checkouts.

Only selected numerical functions run. Skip package imports, annotations and
framework decorators so the checks require only JAX and NumPy. No source edits.
"""
import ast
import dataclasses as jdc
import functools
import inspect
from functools import partial
from os import environ
from pathlib import Path
from types import SimpleNamespace as Box

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)
root = Path(environ['QMC_REFERENCE_ROOT'])
config = Box(netket_sharding=False)


def load(file, *names):
    path = root / file
    tree = ast.parse(path.read_text())
    for name in names:
        nodes = tree.body
        for part in name.split('.'):
            node = next(n for n in nodes if getattr(n, 'name', '') == part)
            nodes = node.body
        node.decorator_list = []
        unit = ast.Module(body=[node], type_ignores=[])
        exec('from __future__ import annotations\n' + ast.unparse(unit), globals())


class Translations:
    def __len__(self):
        return 4

    def __matmul__(self, spins):
        return jnp.stack([jnp.roll(spins, -k, axis=-1) for k in range(4)])


def to_array(hilbert, apply, parameters, normalize):
    assert not normalize
    return jnp.exp(apply(parameters, hilbert))


def lattice():
    nk = 'NetKet/netket/'
    load(nk + 'nn/blocks/symmetry_sum.py', 'SymmExpSum.__call__')
    load(nk + 'sampler/exact.py', 'ExactSampler._reset')
    load(nk + '_src/ngd/kwargs.py', 'ensure_accepts_kwargs')
    load(nk + '_src/ngd/sr_srt_common.py', '_prepare_weights', '_prepare_input')
    load(nk + '_src/ngd/sr.py', '_compute_sr_update')
    spins = jnp.array([[1. if i >> k & 1 else -1. for k in range(4)]
                       for i in range(16) if i.bit_count() == 2])
    p = jnp.array([.2, -.1, .4, .05, -.3, .7, -.2, .3, .1])

    def apply(p, x):
        def rbm(s):
            return s @ p[:4] + jnp.log(2 * jnp.cosh(p[4] + s @ p[5:]))
        model = Box(symm_group=Translations(), module=rbm, _chi=np.ones(4))
        return __call__(model, x)

    state = _reset(Box(hilbert=spins, machine_pow=2), Box(apply=apply), p,
                   Box(replace=Box))
    print('NetKet projected logs, pdf', apply(p, spins).tolist(), state.pdf.tolist())
    jac = jax.jacrev(apply)(p, spins)
    _, mass = _prepare_weights(state.pdf, len(spins))
    centered = jac - mass @ jac
    energy = jnp.array([1., -2., 3., 0., 2., -1.])
    O, dv = _prepare_input(centered, energy, mode='real', scaling_factor=mass)
    step, _, _ = _compute_sr_update(O, dv, diag_shift=.03, solver_fn=jnp.linalg.solve,
                                    mode='real', params_structure=p)
    print('NetKet SR delta', (-.1 * step).tolist())


@jdc.dataclass
class Geometry:
    r: jax.Array
    R: jax.Array


def molecule():
    load('FermiNet/ferminet/network_blocks.py', 'slogdet', 'logdet_matmul')
    deep = 'DeepQMC/src/deepqmc/'
    load(deep + 'wf/nn_wave_function.py', 'eval_log_slater')
    load(deep + 'utils.py', 'norm', 'triu_flat')
    load(deep + 'geom/general.py', 'pairwise_distance', 'pairwise_self_distance')
    load(deep + 'physics.py', 'Potential.kinetic_term', 'nuclear_energy',
         'electronic_potential', 'NuclearCoulombPotential.local_potential')
    pc = Geometry(jnp.array([[-.4,.2,.1],[.6,-.3,.4],[.3,.5,-.2]]),
                  jnp.array([[-.7,0.,0.],[.7,0.,0.]]))
    charges = jnp.array([2., 1.])
    weights = jnp.array([[.8,.2,-.1,.4],[-.3,.6,.2,-.1],[.7,-.3,.5,.1]])

    def evaluate(pc, ferminet):
        x = pc.r[:, None, :] - pc.R[jnp.array([0,1,0])]
        z = weights[:,0] + (x * weights[:,1:]).sum(-1)
        orbitals = jnp.exp(-(x*x).sum(-1) * jnp.array([.6,.7,.5])) * jnp.tanh(z)
        blocks = [orbitals[None,:2,:2], orbitals[None,2:,2:]]
        if ferminet:
            sign, log = logdet_matmul(blocks)
        else:
            (a,b),(c,d) = map(eval_log_slater, blocks)
            sign, log = (a*c)[0], (b+d)[0]
        pairs = pairwise_self_distance(pc.r)
        return Box(sign=sign, log=log+.13*jnp.tanh(.4*pairs**2-.2).sum())

    def derivatives(f):
        return lambda r: (jnp.trace(jax.hessian(f)(r)), jax.grad(f)(r))

    potential = (nuclear_energy(pc, charges) + electronic_potential(pc)
                 + local_potential(Box(charges=charges), pc))
    for ferminet in (True, False):
        result = evaluate(pc, ferminet)
        kin, lap, g2 = kinetic_term(None, pc, lambda p: evaluate(p, ferminet), derivatives)
        print('FermiNet' if ferminet else 'DeepQMC', 'sign log lap g² T V E',
              *map(float, (result.sign, result.log, lap, g2, kin, potential, kin+potential)))


if __name__ == '__main__':
    lattice()
    molecule()
