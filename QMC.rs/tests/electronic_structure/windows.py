"""Deterministic projection controls for convergence::repeat_* (atomic units)."""
import numpy as np
from scipy.linalg import eigh
from scipy.special import erf


def projected(e, v, trial, start, warm, dt):
    # Eigenbasis expansion of <trial|H exp(-tH)|start> / <trial|exp(-tH)|start>.
    t = warm + np.arange(1, round(12 / dt) + 1) * dt
    w = np.exp(-np.outer(t, e - e[0])) * (trial @ v) * v[start]
    return ((w @ e) / w.sum(axis=1)).reshape(2, -1).mean(axis=1)


def mesh(a, step, radius):
    # On u=r psi, the angular average of a fixed-length translation is
    # the integral from |r-a| to r+a divided by 2a. Zero outside the box.
    i = np.arange(1, round(radius / step))
    r = i * step
    m = round(a / step)
    distance = np.abs(i[:, None] - i)
    total = i[:, None] + i
    k = ((distance < m) & (total > m)).astype(float)
    k[(distance == m) | (total == m)] = 0.5
    k *= 3 * step / (2 * a**3)
    g = np.zeros_like(r)
    kinetic = np.zeros_like(r)
    for c, b in ((0.7, 0.65), (0.3, 0.14)):
        term = c * r * np.exp(-b * r**2)
        g += term
        kinetic += term * (3*b - 2*b*b*r*r)
    local = kinetic / g - erf(r)/r - 1.8*np.exp(-r*r)
    h = np.diag(local + (k @ g) / g) - k
    assert np.max(np.abs(h @ g - local*g)) < 1e-11
    e, v = eigh(h)
    print('mesh', a, step, radius, e[0], projected(e, v, g, round(1/step)-1, 4, .04))


if __name__ == '__main__':
    for spacing in (.4, .2):
        for h, cutoff in ((.04, 12), (.02, 12), (.01, 12), (.01, 16), (.005, 12)):
            mesh(spacing, h, cutoff)
