import numpy as np
from collections import defaultdict


def sectors(orbitals, epsilon, u, j, levels):
    width = 2 * orbitals
    groups = defaultdict(list)
    for state in range(1 << (width * (len(levels) + 1))):
        groups[(state & 0x5555).bit_count(), (state & 0xaaaa).bit_count()].append(state)
    for key, states in groups.items():
        rows = {s: i for i, s in enumerate(states)}
        h = np.zeros((len(states), len(states)))
        for i, s in enumerate(states):
            n = [(s >> f) & 1 for f in range(width)]
            h[i, i] = epsilon * sum(n) + u * sum(n[f] * n[f + 1] for f in range(0, width, 2))
            if orbitals == 2:
                a, b, c, d = n
                h[i, i] += (u - 2 * j) * (a * d + b * c) + (u - 3 * j) * (a * c + b * d)
                if s & 15 in (3, 6, 9, 12):
                    h[rows[s ^ 15], i] = j if s & 15 in (3, 12) else -j
            for level, (energy, v) in enumerate(levels, 1):
                offset = width * level
                for f, occ in enumerate(n):
                    k = f + offset
                    other = (s >> k) & 1
                    h[i, i] += energy * other
                    if occ != other:
                        parity = ((s >> (f + 1)) & ((1 << (offset - 1)) - 1)).bit_count()
                        h[rows[s ^ (1 << f) ^ (1 << k)], i] = v * (-1) ** parity
        assert np.array_equal(h, h.T)
        yield key, (np.array(states), *np.linalg.eigh(h))


def integral(e, other, weight, beta, a, b):
    gap = e[:, None] - other
    x = gap * (b - a)
    factor = np.divide(np.expm1(x), x, out=np.ones_like(x), where=x != 0.)
    return (b - a) * np.sum(weight * np.exp(-beta * e[:, None] + a * gap) * factor)


def green():
    blocks = dict(sectors(2, -1., 2., .2, [(-2.3, 1.), (2.3, 1.)]))
    beta = 10.
    step = beta / 2499
    z = sum(np.exp(-beta * e).sum() for _, e, _ in blocks.values())
    continuous, grid = np.zeros(4), np.zeros(4)
    for (up, down), (states, e, q) in blocks.items():
        if (up + 1, down) not in blocks:
            continue
        dest, other, v = blocks[up + 1, down]
        weight = (q[states % 2 == 0].T @ v[dest % 2 == 1])**2

        def area(a, b):
            return -integral(e, other, weight, beta, a, b) / z

        for k in range(4):
            continuous[k] += area(2.5 * k, 2.5 * (k + 1)) / 2.5
            a = max(0., (625 * k - .5) * step)
            b = min(beta, (625 * (k + 1) - .5) * step)
            grid[k] += area(a, b) / step
        first = 2 * area(0., step / 2) / step
        last = 2 * area(beta - step / 2, beta) / step
        grid[0] -= last / 2
        grid[-1] -= first / 2
    # TRIQS G_tau.cpp doubles the endpoint cells then enforces G(0)+G(beta)=-1.
    grid[[0, -1]] -= .5
    grid /= 625
    np.testing.assert_allclose(continuous, [-.3364789069741006, -.13443484556808422,
                                            -.10078858666323764, -.1527940067350569], rtol=0, atol=1e-12)
    return continuous, grid


def endpoint():
    beta = 2.1
    half = beta / 120
    z = equal = edge = 0.
    for _, (states, e, q) in sectors(1, -2., 5., 0., [(0., 2.), (4., 5.)]):
        prob = np.exp(-beta * e)
        z += prob.sum()
        equal += np.sum(q[states % 4 == 3]**2 @ prob)
        up = q[states % 2 == 1]
        down = q[states & 2 != 0]
        w = (up.T @ up) * (down.T @ down)
        edge += (integral(e, e, w, beta, 0., half) + integral(e, e, w, beta, beta - half, beta)) / (2 * half)
    assert abs(equal / z - .3062537244608489) < 1e-12
    return equal / z, edge / z


if __name__ == '__main__':
    np.set_printoptions(precision=13)
    for observable in [endpoint, green]:
        exact, mesh = observable()
        print(observable.__name__, 'continuous', exact, 'mesh', mesh, 'difference', mesh - exact)
