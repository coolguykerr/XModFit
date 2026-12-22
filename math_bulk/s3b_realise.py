"""s3b (variant of s3): wider band (3x Kfit), weight (1+(k/c)^2), and a homotopy path that keeps
the moving zero away from the cut (radially in to 0.6|zeta|, rotate, radially out). Usage: s3b_realise.py MODEL RANK
where RANK picks the flip: integer index into the |Im k|-sorted list, or "cut" for the zero closest to the cut.

s3: is the flipped amplitude r~ realised by a step-like potential with the SAME support?

Construction (s1 I1, I4): a zero eta of B outside the circle (a zero of r on the k-plane continued across
|k| > c) corresponds to the zero zeta = -c^2/eta of A inside the circle. Swapping the interior pair
{zeta, -conj zeta} -> {conj zeta, -zeta} in A, i.e.  A~ = A h,  B~(w) = -A~(-c^2/w), gives
    r~ = r * P(k),  P(k) = (k - conj k_eta)(k + k_eta) / ((k - k_eta)(k + conj k_eta)),
the ordinary symmetric Blaschke-pair flip in k. |P| = 1 on the whole real k axis (including (-c, c)).

Test: continuation in t. zeta(t) moves inside the disk along |w| = |zeta| from zeta to conj zeta; the
target at t is r_t = B_t/A_t with A_t = A h_t, h_t(w) = (w - zeta_t)(w + conj zeta_t)/((w - zeta)(w + conj zeta)).
At each t a film on the parent's support [0, L] (Chebyshev polynomial of degree p in each parent slab,
discontinuities allowed at the parent's interfaces; 4th-order Magnus with M steps per slab) is fitted to
the COMPLEX target on real k in (0, Kfit], warm-started from t - dt. If r~ is realised on [0, L], the
residual at t = 1 must go to zero as p and M grow (Magnus error O(M^-4)).

Controls (predicted NOT realisable):
 C1 "added zero": r_c = r * G, G the Blaschke pair that ADDS zeros at p0 and -conj p0 in the physical UHP.
    |r_c| = |r| on R and r_c is analytic in the UHP, so it passes every half-plane (H^infinity) test.
    Continued from Im p0 = 40 (G ~ 1) down to the target.
Extra checks at t = 1: off-band extrapolation (k in (Kfit, 2 Kfit]), jumps at the parent interfaces, and a
free extra segment [L, L + 0.3 L] (does the fit want to move the substrate edge?).
Usage: s3_realise.py MODEL   (MODEL = M1 or M2s)
"""
import sys, json, time
import numpy as np
import mpmath as mp
from numpy.polynomial import chebyshev as Ch
from scipy.optimize import least_squares
from mb_core import r_np_smooth, r_np_slabs, kk, w_of_k, AB_mp

name = sys.argv[1] if len(sys.argv) > 1 else 'M1'
rank = sys.argv[2] if len(sys.argv) > 2 else '0'
RE = 2.8179403e-5
if name == 'M1':
    c = 3.0; V = np.array([8.0, 25.0, 12.0]); d = np.array([0.3, 0.4, 0.3]); Kfit = 135.0
elif name == 'M2s':      # air/water film in units of L = 47 A (k' = k L)
    Ls = 47.0
    c = float(np.sqrt(4 * np.pi * RE * 0.334)) * Ls
    V = np.array([4 * np.pi * RE * x for x in (0.30, 0.42, 0.38)]) * Ls**2
    d = np.array([12.0, 20.0, 15.0]) / Ls; Kfit = 1.8 * Ls     # q up to 3.6 1/A
elif name == 'M3':       # well below the critical edge: exterior zeros within 2e-4 of the cut
    c = 3.0; V = np.array([2.0, 20.0, 5.0]); d = np.array([1.0, 1.0, 1.0]); Kfit = 90.0
else:
    raise SystemExit('unknown model')
L = d.sum()
mp.mp.dps = 30

# ---------------- exterior zeros of B (Newton from the Born-like seeds along the band)
def Bfun(x):
    return AB_mp(x, c, list(V), list(d))[1]

zs = []
for kr in np.linspace(0.3 * c, 0.33 * Kfit, 160):
    for ki in (-1.5, -0.8, -0.3, 0.3, 0.8):
        w0 = w_of_k(mp.mpc(kr, ki), c)
        try:
            z = mp.findroot(Bfun, w0, tol=1e-25, maxsteps=60)
        except Exception:
            continue
        if abs(z) > c * 1.0000001 and 0 < mp.re(kk(z, c)[0]) < 0.3 * Kfit and all(abs(z - y) > 1e-10 * abs(z) for y in zs):
            zs.append(z)
kz = [complex(kk(z, c)[0]) for z in zs]
order = np.argsort([abs(x.imag) for x in kz])
print('%s: c=%.4g L=%.3g; %d exterior B-zeros with Re k>0 in band; closest to the real axis:' % (name, c, L, len(zs)))
for j in order[:8]:
    print('   k = %.5f %+.5fi   (w = %s)' % (kz[j].real, kz[j].imag, mp.nstr(zs[j], 8)))

kfit = np.r_[np.linspace(0.02 * c, 0.999 * c, 40), np.linspace(1.001 * c, Kfit, 1100)]
near = [x.real for x in kz if abs(x.imag) < 0.02]       # resolve sharp features of near-cut / near-axis zeros
kfit = np.unique(np.r_[kfit] if not near else np.r_[kfit] .tolist() + [v for x0 in near for v in np.r_[np.linspace(x0 - 0.02, x0 + 0.02, 41), np.linspace(x0 - 0.002, x0 + 0.002, 81)] if abs(v - c) > 1e-3])
kext = np.linspace(Kfit, 2 * Kfit, 200)
wk = np.array([complex(w_of_k(x, c)) for x in kfit]); wke = np.array([complex(w_of_k(x, c)) for x in kext])
r0 = r_np_slabs(kfit, c, V, d); r0e = r_np_slabs(kext, c, V, d)
wt = 1 + (kfit / c)**2


def zeta_path(t, zeta):
    """radially in to 0.6|zeta| (t<1/3), rotate to conj(zeta) through the nearer real-axis crossing (1/3<t<2/3), out."""
    rho, ph = abs(zeta), np.angle(zeta)
    target_ph = -ph
    if t <= 1 / 3:
        return rho * (1 - 0.4 * 3 * t) * np.exp(1j * ph)
    if t <= 2 / 3:
        u = 3 * t - 1
        # rotate through 0 if |ph| < pi/2 else through pi
        if abs(ph) <= np.pi / 2:
            a = ph + (target_ph - ph) * u
        else:
            a = ph + np.sign(ph) * (2 * np.pi - 2 * abs(ph)) * u
        return 0.6 * rho * np.exp(1j * a)
    return rho * (0.6 + 0.4 * (3 * t - 2)) * np.exp(1j * target_ph)


def target(t, zeta, ww, rr):
    zt = zeta_path(t, zeta)
    h = lambda x: (x - zt) * (x + np.conj(zt)) / ((x - zeta) * (x + np.conj(zeta)))
    return rr * h(-c**2 / ww) / h(ww)


def blaschke_add(p0, kv):
    return (kv - p0) * (kv + np.conj(p0)) / ((kv - np.conj(p0)) * (kv + p0))


def make_model(p, M, extra=False):
    nseg = len(d) + (1 if extra else 0)
    dd = np.r_[d, 0.3 * L] if extra else d

    def unpack(x):
        cs = x.reshape(nseg, p + 1)
        return [(lambda s, cc=cc, dj=dj: Ch.chebval(2 * s / dj - 1, cc)) for cc, dj in zip(cs, dd)]

    def rmod(x, kv):
        return r_np_smooth(kv, c, unpack(x), dd, M)

    x0 = np.zeros((nseg, p + 1)); x0[:len(d), 0] = V
    if extra:
        x0[-1, 0] = c**2
    return rmod, x0.ravel(), unpack, dd


def fit(rmod, x, tgt, nfev=200):
    def res(xx):
        e = (rmod(xx, kfit) - tgt) * wt
        return np.r_[e.real, e.imag]
    s = least_squares(res, x, method='lm', max_nfev=nfev * (len(x) + 1), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    rel = np.sqrt(np.sum(s.fun**2) / np.sum(np.abs(tgt * wt)**2))
    return s.x, rel


report = dict(model=name, c=c, V=list(V), d=list(d), flips=[], controls=[], zeros_w=[[complex(z).real, complex(z).imag] for z in zs])
cutd = [abs(complex(z)) / c - 1 for z in zs]
flip_idx = [int(np.argmin(cutd))] if rank == 'cut' else ([int(np.argmin([x.real for x in kz]))] if rank == 'low' else ([int(np.argmin([abs(x.real - float(rank[1:])) + (1e9 if abs(x.real) < 1e-9 else 0) for x in kz]))] if rank.startswith('k') else [int(order[int(rank)])]))
for j in flip_idx:
    eta = complex(zs[j]); zeta = -c**2 / eta; ke = kz[j]
    # consistency: target at t=1 equals r * P(k)
    P = (kfit - np.conj(ke)) * (kfit + ke) / ((kfit - ke) * (kfit + np.conj(ke)))
    chk = np.max(np.abs(target(1.0, zeta, wk, r0) - r0 * P))
    print('\nflip k_eta = %.5f%+.5fi : |target(t=1) - r*P| max = %.1e ; |P| on R: [%.15f, %.15f]'
          % (ke.real, ke.imag, chk, np.abs(P).min(), np.abs(P).max()))
    t0 = time.time()
    p, M = 8, 60
    rmod, x, unpack, _ = make_model(p, M)
    for t in np.linspace(0, 1, 46)[1:]:
        x, rel = fit(rmod, x, target(t, zeta, wk, r0), nfev=60)
    print('   continuation done (p=%d, M=%d): rel. residual %.2e  [%.0f s]' % (p, M, rel, time.time() - t0), flush=True)
    rows = []
    tg1 = target(1.0, zeta, wk, r0); tg1e = target(1.0, zeta, wke, r0e)
    for (p2, M2) in [(12, 120), (16, 240), (20, 400), (26, 600)]:
        rmod2, x2, unpack2, _ = make_model(p2, M2)
        xx = x2.reshape(len(d), p2 + 1); xo = x.reshape(len(d), -1)
        xx[:, :xo.shape[1]] = xo[:, :min(xo.shape[1], p2 + 1)]
        x2, rel2 = fit(rmod2, xx.ravel(), tg1, nfev=100)
        ext = np.sqrt(np.mean(np.abs(rmod2(x2, kext) - tg1e)**2) / np.mean(np.abs(tg1e)**2))
        fs = unpack2(x2)
        jumps = [float(fs[i](d[i]) - fs[i + 1](0)) for i in range(len(d) - 1)]
        edges = [float(fs[0](0)), float(fs[-1](d[-1]))]
        rows.append(dict(p=p2, M=M2, rel_resid=float(rel2), extrap_rel=float(ext), jumps=jumps, edge_values=edges))
        print('   p=%2d M=%3d : rel. residual %.2e | off-band (k in (%.0f, %.0f]) rel. error %.2e | interface jumps %s (parent %s) | V(0+)=%.4f V(L-)=%.4f'
              % (p2, M2, rel2, Kfit, 2 * Kfit, ext, np.round(jumps, 4), np.round(V[:-1] - V[1:], 4), edges[0], edges[1]), flush=True)
        x, p, M = x2, p2, M2
    edges0 = np.r_[0, np.cumsum(d)]
    prof = [[float(edges0[i] + s), float(fs[i](s))] for i in range(len(d)) for s in np.linspace(0, d[i], 60)]
    # free extra segment beyond L
    rmodE, xE, unpackE, ddE = make_model(p, M, extra=True)
    xE = xE.reshape(len(d) + 1, p + 1); xE[:len(d)] = x.reshape(len(d), p + 1)
    xE, relE = fit(rmodE, xE.ravel(), tg1, nfev=60)
    fsE = unpackE(xE)
    dev = max(abs(fsE[-1](s) - c**2) for s in np.linspace(0, ddE[-1], 50))
    print('   with a free segment [L, 1.3L]: rel. residual %.2e, max |V - c^2| there = %.2e (c^2 = %.4g)' % (relE, dev, c**2))
    report['flips'].append(dict(k_eta=[ke.real, ke.imag], w_eta=[eta.real, eta.imag], coef=[float(v) for v in x], p=p, M=M, rows=rows, extra_seg_resid=float(relE), extra_seg_dev=float(dev),
                                profile=prof))

json.dump(report, open('s3b_realise_%s_%s.json' % (name, rank), 'w'), indent=1, default=float)
