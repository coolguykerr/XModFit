"""s6: half-line realisability test without fitting (Weyl-function / Herglotz test).

For z < 0 the solution is a e^{ikz} + b e^{-ikz}, so the Weyl function of the half-line problem on [0, inf)
(which includes the substrate) is
        m(k) = f'(0)/f(0) = i k (1 - r(k)) / (1 + r(k)),      lambda = k^2.
For a real potential, Im m(lambda) = Im(lambda) * int_0^inf |f|^2 / |f(0)|^2 > 0 when Im lambda > 0 (first
quadrant of k on the physical sheet). Conversely (Gelfand-Levitan / Marchenko) a Herglotz m with the right
large-lambda asymptotics is the Weyl function of a unique half-line potential. So
    H(k) := Im m(k) / Im(k^2)  > 0  on the first quadrant
is the necessary-and-(essentially-)sufficient condition for r~ to come from SOME potential on [0, inf).
It says nothing about compact support: that is tested by the fits (s3, s3b).

Tested: the parents; every single in-band flip; all in-band flips at once; and the "added zero" control C1.
Reported: min H over a grid of k = x + i y, x in (0, Kmax], y in [1e-6, 6] (log-spaced), and the sign.
"""
import numpy as np
import mpmath as mp
from mb_core import r_np_slabs, AB_mp, kk, w_of_k

RE = 2.8179403e-5
Ls = 47.0
models = {
    'M1': (3.0, np.array([8.0, 25.0, 12.0]), np.array([0.3, 0.4, 0.3]), 45.0),
    'M2s': (float(np.sqrt(4 * np.pi * RE * 0.334)) * Ls, np.array([4 * np.pi * RE * x for x in (0.30, 0.42, 0.38)]) * Ls**2,
            np.array([12.0, 20.0, 15.0]) / Ls, 0.6 * Ls),
    'M3': (3.0, np.array([2.0, 20.0, 5.0]), np.array([1.0, 1.0, 1.0]), 30.0),
}
mp.mp.dps = 25
X = None
for name, (c, V, d, Kmax) in models.items():
    zs = []
    for kr in np.linspace(0.3 * c, 0.8 * Kmax, 120):
        for ki in (-1.0, -0.3, 0.05, 0.3, 1.0):
            try:
                z = mp.findroot(lambda x: AB_mp(x, c, list(V), list(d))[1], w_of_k(mp.mpc(kr, ki), c), tol=1e-20, maxsteps=60)
            except Exception:
                continue
            kz = complex(kk(z, c)[0])
            if abs(z) > c and 1e-6 < kz.real < 0.8 * Kmax and all(abs(kz - y) > 1e-8 for y in zs):
                zs.append(kz)
    x = np.linspace(1e-3, Kmax, 1500)
    y = np.geomspace(1e-6, 6.0, 60)
    K = x[None, :] + 1j * y[:, None]
    r = r_np_slabs(K.ravel(), c, V, d).reshape(K.shape)

    def P(ke, kv):
        return (kv - np.conj(ke)) * (kv + ke) / ((kv - ke) * (kv + np.conj(ke)))

    def H(rr):
        m = 1j * K * (1 - rr) / (1 + rr)
        return (m.imag / (K**2).imag)

    rows = [('parent', H(r).min())]
    for ke in sorted(zs, key=lambda v: v.real):
        rows.append(('flip k=%.3f%+.4fi' % (ke.real, ke.imag), H(r * P(ke, K)).min()))
    rall = r.copy()
    for ke in zs:
        rall = rall * P(ke, K)
    rows.append(('ALL %d in-band flips at once' % len(zs), H(rall).min()))
    k0 = sorted(zs, key=lambda v: abs(v.imag))[0]
    p0 = complex(k0.real + 0.5 * np.pi / d.sum(), 0.3)
    G = (K - p0) * (K + np.conj(p0)) / ((K - np.conj(p0)) * (K + p0))
    rows.append(('control C1 (added zero at %.3f%+.2fi)' % (p0.real, p0.imag), H(r * G).min()))
    print('%s (c=%.3g, %d in-band exterior zeros):' % (name, c, len(zs)))
    for lab, v in rows:
        print('   %-42s min Im m / Im k^2 = %+.3e  %s' % (lab, v, 'Herglotz' if v > 0 else 'NOT Herglotz'))
