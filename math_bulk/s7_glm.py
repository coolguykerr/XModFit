"""s7: fit-free realisation. Reconstruct the potential from the COMPLEX reflection coefficient by the
Gel'fand-Levitan-Marchenko equation of the low (V = 0) side.

Left transformation operator: f(x,k) = e^{-ikx} + int_{-x}^{x} K(x,t) e^{-ikt} dt (V = 0 for x < 0).
GLM:  K(x,y) + F(x+y) + int_{-x}^{x} K(x,t) F(t+y) dt = 0,  |y| < x,   F(s) = (1/2pi) int_R r(k) e^{-iks} dk,
      V(x) = 2 d/dx K(x,x)  (K(x,x) = (1/2) int_0^x V; checked on the parent).
F(s) = 0 for s < 0 because r is bounded and analytic in the upper half-plane (Paley-Wiener); this is the
statement that the film starts at x = 0, and it holds for r~ = P r too. The step to c^2 on the right
needs no extra term on this side (no bound states); the parent reconstruction checks this.

Output for each target: the reconstructed V on [0, 1.5 L], compared with the parent, in particular
**max |V - c^2| on (L, 1.5L]**: zero for a film supported on [0, L] (up to discretisation error, which the
parent reconstruction measures).
Targets: parent; single flips; all in-band flips; control C1 (an added zero, H^infinity and Herglotz but
predicted to need a tail beyond L).
Usage: s7_glm.py MODEL [h]
"""
import sys, json, time
import numpy as np
import mpmath as mp
from mb_core import r_np_slabs, AB_mp, kk, w_of_k

name = sys.argv[1] if len(sys.argv) > 1 else 'M1'
RE = 2.8179403e-5
Ls = 47.0
models = {
    'M1': (3.0, np.array([8.0, 25.0, 12.0]), np.array([0.3, 0.4, 0.3]), 45.0),
    'M2s': (float(np.sqrt(4 * np.pi * RE * 0.334)) * Ls, np.array([4 * np.pi * RE * x for x in (0.30, 0.42, 0.38)]) * Ls**2,
            np.array([12.0, 20.0, 15.0]) / Ls, 0.6 * Ls),
    'M3': (3.0, np.array([2.0, 20.0, 5.0]), np.array([1.0, 1.0, 1.0]), 30.0),
    # M4: thin film (cL = 2.4) with a trapped well against the substrate -> an exterior zero just above the window
    'M4': (3.0, np.array([60.0, 0.0]), np.array([0.25, 0.55]), 45.0),
}
c, V, d, Kband = models[name]
L = d.sum()
h = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0025 * L
X = 1.5 * L
mp.mp.dps = 25

# exterior zeros with Re k > 0 in the band
zs = []
for kr in np.linspace(0.3 * c, 0.8 * Kband, 120):
    for ki in (-1.0, -0.3, 0.05, 0.3, 1.0):
        try:
            z = mp.findroot(lambda x: AB_mp(x, c, list(V), list(d))[1], w_of_k(mp.mpc(kr, ki), c), tol=1e-20, maxsteps=60)
        except Exception:
            continue
        kz = complex(kk(z, c)[0])
        if abs(z) > c and 1e-6 < kz.real < 0.8 * Kband and all(abs(kz - y) > 1e-8 for y in zs):
            zs.append(kz)
zs.sort(key=lambda v: abs(v.imag))

# k grid: uniform + refinement at the branch point and at near-axis zeros
Kmax = 4000.0 / L
parts = [np.arange(0.0, Kmax, 0.004 / L), np.linspace(max(c - 0.05, 0), c + 0.05, 20001)]
for kz in zs:
    if abs(kz.imag) < 0.05:
        s = max(abs(kz.imag), 1e-5)
        parts.append(kz.real + s * np.sinh(np.linspace(-12, 12, 4001)))
kg = np.unique(np.concatenate(parts)); kg = kg[(kg > 0) & (kg <= Kmax)]
kg = np.r_[1e-9, kg]                       # k = 0 node (r(0) = -1); dropping it biases F by dk/pi, which the
                                           # near-singular step-case GLM operator amplifies
kg = kg[np.abs(kg - c) > 1e-12]
wq = np.zeros_like(kg); dk = np.diff(kg); wq[:-1] += dk / 2; wq[1:] += dk / 2
r0 = r_np_slabs(kg, c, V, d)
sgrid = np.arange(0, 2 * X + h / 2, h)
print('%s: c=%.4g L=%.3g h=%.4g, %d k-points up to %.0f, %d exterior zeros in band' % (name, c, L, h, len(kg), Kmax, len(zs)), flush=True)


def Fofs(rk):
    out = np.zeros(len(sgrid))
    for i in range(0, len(kg), 20000):
        sl = slice(i, i + 20000)
        out += np.real((wq[sl] * rk[sl])[None, :] * np.exp(-1j * np.outer(sgrid, kg[sl]))).sum(axis=1)
    return out / np.pi


def glm(F):
    """V on x in [0, X] from F on sgrid (trapezoid, Nystrom)."""
    nx = int(round(X / h))
    Kxx = np.zeros(nx + 1)
    for i in range(1, nx + 1):
        n = 2 * i + 1                          # y_j = -x + j h, j = 0..2i
        jj = np.arange(n)
        S = jj[:, None] + jj[None, :]          # (t_m + y_j + 2x)/h ; F argument index = S - 2i
        idx = S - 2 * i
        Fm = np.where(idx >= 0, F[np.clip(idx, 0, len(F) - 1)], 0.0)
        w = np.full(n, h); w[0] = w[-1] = h / 2
        A = np.eye(n) + Fm * w[None, :]
        rhs = -F[np.clip(jj, 0, len(F) - 1)]   # F(x + y_j) = F(j h)
        Kv = np.linalg.solve(A, rhs)
        Kxx[i] = Kv[-1]
    x = np.arange(nx + 1) * h
    Vr = 2 * np.gradient(Kxx, h)               # K(x,x) = (1/2) int_0^x V
    return x, Vr


def P(ke, kv):
    return (kv - np.conj(ke)) * (kv + ke) / ((kv - ke) * (kv + np.conj(ke)))


t0 = time.time()
F0 = Fofs(r0)
x, V0 = glm(F0)
edges_ = np.cumsum(d)
Vtrue = np.select([x < e for e in edges_], list(V), c**2)
inner = np.ones_like(x, bool)
for zb in np.r_[0, np.cumsum(d)]:
    inner &= np.abs(x - zb) > 4 * h            # ignore the O(h) smearing at the jumps
err0 = np.max(np.abs(V0 - Vtrue)[inner])
beyond = (x > L + 4 * h)
print('parent: max |V_rec - V| away from jumps = %.2e ; max |V_rec - c^2| beyond L = %.2e  [%.0f s]'
      % (err0, np.max(np.abs(V0[beyond] - c**2)), time.time() - t0), flush=True)
res = dict(model=name, h=h, x=list(x), V_parent_rec=list(V0), err_parent=float(err0), targets=[])
targets = [('flip k=%.3f%+.4fi' % (ke.real, ke.imag), P(ke, kg)) for ke in zs[:4]]
allP = np.ones_like(kg, complex)
for ke in zs:
    allP = allP * P(ke, kg)
targets.append(('ALL %d in-band flips' % len(zs), allP))
k0 = zs[0]
for p0 in (complex(k0.real + 0.5 * np.pi / L, 0.3), complex(k0.real + 0.5 * np.pi / L, 2.0)):
    G = (kg - p0) * (kg + np.conj(p0)) / ((kg - np.conj(p0)) * (kg + p0))
    targets.append(('control C1: added zero at %.3f%+.2fi' % (p0.real, p0.imag), G))
for lab, fac in targets:
    Ft = F0 + Fofs(r0 * (fac - 1))             # the difference is O(1/k^3): no truncation issue
    _, Vt = glm(Ft)
    dev_beyond = np.max(np.abs(Vt[beyond] - V0[beyond]))
    jumps = [float(np.mean(Vt[(x > zb - 8 * h) & (x < zb - 3 * h)]) - np.mean(Vt[(x > zb + 3 * h) & (x < zb + 8 * h)]))
             for zb in np.cumsum(d)[:-1]]
    print('%-40s max |V~ - V_parent_rec| on (L, 1.5L] = %.2e ; max |V~ - V| on [0, L] = %.3g ; jumps %s (parent %s) ; min V~ = %.3g'
          % (lab, dev_beyond, np.max(np.abs(Vt - V0)[x <= L]), np.round(jumps, 3), np.round(V[:-1] - V[1:], 3), Vt[x <= L].min()), flush=True)
    res['targets'].append(dict(label=lab, V=list(Vt), dev_beyond=float(dev_beyond), jumps=jumps))
json.dump(res, open('s7_glm_%s.json' % name, 'w'), default=float)
