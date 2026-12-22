"""s4: zero structure of the numerically realised partner (from s3) against the predicted structure.

Prediction (s1 + the necessity argument in REPORT.md section 2):
 P1 exterior zeros of A (physical resonances) are the same for parent and partner;
 P2 interior zeros of A are the same except the flipped pair {zeta, -conj zeta} -> {conj zeta, -zeta};
 P3 Phi(w) = A(w) A(-w) is the same function for parent and partner (it is fixed by |r| on R);
 P4 r~/r is invariant under the sheet swap w -> c^2/w (it is a function of k alone);
 P5 on the total-reflection arc |w| = c the modulus |A| (i.e. the evanescent transmission |t| = |2ik/A|)
    is NOT preserved: |A~/A| = |h| there, which differs from 1. On the real exterior axis |A~/A| = 1.
Usage: s4_partner_structure.py MODEL
"""
import sys, json
import numpy as np
import mpmath as mp
from numpy.polynomial import chebyshev as Ch
from mb_core import AB_np_smooth_w, AB_mp, w_of_k, kk

name = sys.argv[1] if len(sys.argv) > 1 else 'M1'
R = json.load(open('s3_realise_%s.json' % name))
c = R['c']; V = np.array(R['V']); d = np.array(R['d'])
mp.mp.dps = 30
Kfit = 45.0 if name == 'M1' else 0.6 * 47


def newton(fun, z, it=60):
    for _ in range(it):
        hstep = 1e-7 * max(1.0, abs(z))
        fz = fun(z); dfz = (fun(z + hstep) - fun(z - hstep)) / (2 * hstep)
        dz = fz / dfz; z = z - dz
        if abs(dz) < 1e-12 * max(1, abs(z)):
            break
    return z


parA = lambda w: complex(AB_mp(mp.mpc(w), c, list(V), list(d))[0])
# parent exterior zeros of A (lower exterior), from seeds along the band
ext = []
for kr in np.linspace(0.2 * c, 0.8 * Kfit, 90):
    for ki in (-0.4, -1.0, -2.0, -3.5):
        try:
            z = complex(mp.findroot(lambda x: AB_mp(x, c, list(V), list(d))[0], w_of_k(mp.mpc(kr, ki), c), tol=1e-22, maxsteps=60))
        except Exception:
            continue
        if abs(z) > c and z.imag < 0 and z.real > 0 and abs(z) < 1.6 * Kfit and all(abs(z - y) > 1e-8 * abs(z) for y in ext):
            ext.append(z)
ext.sort(key=lambda z: z.real)
etas = [complex(*x) for x in R['zeros_w']]
ints = [-c**2 / e for e in etas]          # parent interior zeros of A (Re w < 0 here since Re eta > 0)
print('%s: parent has %d exterior A-zeros (resonances, Re w>0 half) and %d interior A-zeros (images of the exterior B-zeros)'
      % (name, len(ext), len(ints)))

out = []
rng = np.random.default_rng(0)
for F in R['flips']:
    p, M = F['p'], F['M']
    cs = np.array(F['coef']).reshape(len(d), p + 1)
    fs = [(lambda s, cc=cc, dj=dj: Ch.chebval(2 * s / dj - 1, cc)) for cc, dj in zip(cs, d)]
    Ap = lambda w: complex(AB_np_smooth_w(np.array([w]), c, fs, d, M)[0][0])
    Bp = lambda w: complex(AB_np_smooth_w(np.array([w]), c, fs, d, M)[1][0])
    eta = complex(*F['w_eta']); zeta = -c**2 / eta
    # P1
    dP1 = max(abs(newton(Ap, z) - z) / abs(z) for z in ext)
    # P2: unflipped interior zeros stay; flipped pair moves
    others = [z for z in ints if abs(z - zeta) > 1e-9 * abs(zeta)]
    dP2 = max(abs(newton(Ap, z) - z) / abs(z) for z in others)
    zf = newton(Ap, np.conj(zeta)); zf2 = newton(Ap, -zeta)
    moved = abs(zf - np.conj(zeta)) / abs(zeta), abs(zf2 + zeta) / abs(zeta)
    stay = newton(Ap, zeta)
    # B~ zero moved from eta to conj eta (exterior)
    zb = newton(Bp, np.conj(eta))
    # P3, P4 at random points of the annulus 1.2c < |w| < 0.5 Kfit (and their images)
    ws = [complex(r * np.cos(t), r * np.sin(t)) for r, t in zip(rng.uniform(1.2 * c, 0.5 * Kfit, 12), rng.uniform(-np.pi, np.pi, 12))]
    e3 = e4 = 0.0
    for w in ws:
        Phi_p = parA(w) * parA(-w); Phi_t = Ap(w) * Ap(-w)
        e3 = max(e3, abs(Phi_t / Phi_p - 1))
        rp = lambda x: complex(AB_mp(mp.mpc(x), c, list(V), list(d))[1] / AB_mp(mp.mpc(x), c, list(V), list(d))[0])
        rt = lambda x: Bp(x) / Ap(x)
        e4 = max(e4, abs((rt(w) / rp(w)) / (rt(c**2 / w) / rp(c**2 / w)) - 1))
    # P5
    th = np.linspace(0.05, np.pi - 0.05, 9)
    arc = [abs(Ap(c * np.exp(1j * t)) / parA(c * np.exp(1j * t))) for t in th]
    h = lambda x: (x - np.conj(zeta)) * (x + zeta) / ((x - zeta) * (x + np.conj(zeta)))
    arc_pred = [abs(h(c * np.exp(1j * t))) for t in th]
    realw = [abs(Ap(x) / parA(x)) for x in (1.5 * c, 4 * c, -2.5 * c)]
    print('\nflip k_eta=%.4f%+.4fi (partner p=%d, M=%d, fit rel. residual %.1e)' % (F['k_eta'][0], F['k_eta'][1], p, M, F['rows'][-1]['rel_resid']))
    print('  P1 max rel. shift of exterior A-zeros: %.1e' % dP1)
    print('  P2 max rel. shift of unflipped interior A-zeros: %.1e ; flipped pair found at conj(zeta), -zeta to %.1e, %.1e ;'
          ' Newton from the old zeta converges to %s (|shift| %.2g)' % (dP2, moved[0], moved[1], np.round(stay, 5), abs(stay - zeta)))
    print('  B~ zero at conj(eta) to rel. %.1e' % (abs(zb - np.conj(eta)) / abs(eta)))
    print('  P3 max |Phi~/Phi - 1| = %.1e ;  P4 max sheet-swap defect of r~/r = %.1e' % (e3, e4))
    print('  P5 |A~/A| on the arc: %s ; predicted |h|: %s ; on the real exterior axis: %s'
          % (np.round(arc, 5), np.round(arc_pred, 5), np.round(realw, 6)))
    out.append(dict(k_eta=F['k_eta'], P1=dP1, P2=dP2, moved=moved, P3=e3, P4=e4, arc=arc, arc_pred=arc_pred, realw=realw))
json.dump(out, open('s4_partner_structure_%s.json' % name, 'w'), indent=1, default=float)
