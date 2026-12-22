"""Resolution-smeared box model on XModFit's XLayers (walkthrough part 2, resolution follow-up).

    data(q) = yscale * sum_k f_k < R(q + qoff + e) >_{e ~ N(0, s_k^2)} / R_F(q)

R is XLayers with rrf=False (the film's own reflectivity); R_F is the bare air/subphase Fresnel curve at
the NOMINAL q, which is what the reducer divided by. The kernel is a list of (fraction, sigma_Q) Gaussians;
each is integrated by 21-point Gauss-Hermite. With the kernel [(1, 0)] this reproduces XLayers(rrf=True)
to 4e-16. `rho_rf` lets R_F use a different subphase density from the model's (the reducer's choice)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import engine as E                                   # part2/engine.py: data, C, the rrf=True model
from XLayers import XLayers

LAM = 1.2398419843320025                             # 10 keV
T_GH, W_GH = np.polynomial.hermite.hermgauss(21)
W_GH = W_GH / np.sqrt(np.pi)

def parratt(q, d, rho):
    """|r|^2 of a slab stack (vectorised over q; the same recursion as XLayers and xrr.py)."""
    q = np.asarray(q, float); f1 = 16.0 * np.pi * 2.818e-5
    r = np.zeros(len(q), complex)
    for i in range(len(d) - 1, 0, -1):
        k1 = np.sqrt(q ** 2 - f1 * (rho[i - 1] - rho[0]) + 0j)
        k2 = np.sqrt(q ** 2 - f1 * (rho[i] - rho[0]) + 0j)
        X = (k1 - k2) / (k1 + k2)
        fact = np.exp(1j * k2.real * d[i]) * np.exp(-k2.imag * d[i])
        r = (X + r * fact) / (1.0 + X * r * fact)
    return np.abs(r) ** 2

def RF(q, rho=E.RB):
    return parratt(q, (0.0, 1.0), (0.0, rho))

_raw = {}
def _xl(N):
    if N not in _raw:
        lay = ['air'] + ['b%d' % i for i in range(N)] + ['water']
        mp = {'Model': {'Layers': lay, 'd': [0.0] + [10.0] * N + [1.0], 'rho': [E.RT] + [0.3] * N + [E.RB],
                        'mu': [0.0] * (N + 2), 'sig': [0.0] + [3.0] * (N + 1)}}
        f = XLayers(x=E.q.copy(), E=10.0, mpar=mp, rrf=False, fix_sig=True); f.y(); _raw[N] = f
    return _raw[N]

def R_film(th, N, x, rho_w=E.RB):
    """The film's R at x; th = [d_1..d_N, rho_1..rho_N, sigma, ...]."""
    f = _xl(N); f.x = np.asarray(x, float)
    for i in range(N):
        f.params['__Model_d_%03d' % (i + 1)].value = th[i]
        f.params['__Model_rho_%03d' % (i + 1)].value = th[N + i]
    for i in range(1, N + 2):
        f.params['__Model_sig_%03d' % i].value = th[2 * N]
    f.params['__Model_rho_%03d' % (N + 1)].value = rho_w
    f.yscale = 1.0; f.qoff = 0.0; f.__fit__ = True
    return np.asarray(f.y(), float)

def model(th, N, x, kern, rho_w=E.RB, rho_rf=E.RB):
    """th = [d.., rho.., sigma, yscale, qoff]; kern = [(fraction, sigma_Q), ...]."""
    x = np.asarray(x, float); ys, qo = th[2 * N + 1], th[2 * N + 2]
    out = np.zeros_like(x)
    for frac, s in kern:
        if s <= 1e-7:
            out += frac * R_film(th, N, x + qo, rho_w)
        else:
            nodes = (x[:, None] + qo + np.sqrt(2) * s * T_GH[None, :]).ravel()
            out += frac * (R_film(th, N, nodes, rho_w).reshape(len(x), -1) @ W_GH)
    return ys * out / RF(x, rho_rf)

if __name__ == '__main__':
    th = np.array([15.11, 9.17, 0.3237, 0.4542, 3.16, 1.06, -3e-4])
    print('kernel [(1,0)] vs XLayers(rrf=True): max rel diff %.1e'
          % np.max(np.abs(model(th, 2, E.q, [(1.0, 0.0)]) / E.model(th, 2) - 1)))
