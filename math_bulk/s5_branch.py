"""s5: branch / sheet questions near the critical edge (model M1 and M3).

 S1 Second-sheet zeros of r (zeros of B inside the circle, reached from the physical UHP by continuing
    DOWN through the total-reflection window (-c, c)) are images of the physical resonances:
    eta_int = -c^2/zeta_ext. Flipping one with the k-plane Blaschke pair P(k) puts a pole of r~ in the
    physical upper half k-plane (r~ unbounded there), so such a flip is never realisable.
 S2 Which continuation lands on which sheet:  kb = k sqrt(1 - c^2/k^2) (route2.py) is the exterior sheet on
    all of C \\ [-c, c];  the principal sqrt(k^2 - c^2) agrees with it only for Re k > 0.
 S3 Labels are topologically protected: tracking every exterior zero of B while the film is scaled
    V -> lam V, c^2 -> lam c^2 (route2's weak-scattering homotopy) from lam = 1 down to lam = 1e-3 never
    meets the circle |w| = c (B != 0 there for real potentials).
"""
import numpy as np
import mpmath as mp
from mb_core import AB_mp, kk, w_of_k

mp.mp.dps = 30
c = 3.0; V = [8.0, 25.0, 12.0]; d = [0.3, 0.4, 0.3]
A = lambda w, cc=c, VV=V: AB_mp(w, cc, VV, d)[0]
B = lambda w, cc=c, VV=V: AB_mp(w, cc, VV, d)[1]

# S1: exterior resonances (zeros of A, lower exterior), their images inside the circle
res = []
for kr in np.linspace(1, 25, 40):
    for ki in (-0.5, -1.5, -3):
        try:
            z = mp.findroot(A, w_of_k(mp.mpc(kr, ki), c), tol=1e-25, maxsteps=60)
        except Exception:
            continue
        if abs(z) > c and mp.im(z) < 0 and mp.re(z) > 0 and all(abs(z - y) > 1e-10 for y in res):
            res.append(z)
res.sort(key=lambda z: mp.re(z))
print('S1: first resonances (zeros of A, physical LHP) and the second-sheet zeros of r they induce:')
for z in res[:4]:
    ei = -c**2 / z
    ki = kk(ei, c)[0]
    wphys = w_of_k(ki, c)                         # physical-sheet point over the same k
    P = lambda kv: (kv - mp.conj(ki)) * (kv + ki) / ((kv - ki) * (kv + mp.conj(ki)))
    probe = ki + mp.mpf('1e-8')
    rt = P(probe) * B(w_of_k(probe, c)) / A(w_of_k(probe, c))
    print('   resonance k=%s -> second-sheet zero of r at k=%s (|B| there %.1e; Im k > 0: %s); '
          'r on the physical sheet at that k = %s ; |r~| at 1e-8 from it = %.2e'
          % (mp.nstr(kk(z, c)[0], 7), mp.nstr(ki, 7), float(abs(B(ei))), bool(mp.im(ki) > 0),
             mp.nstr(B(wphys) / A(wphys), 5), float(abs(rt))))

# S2: branch comparison
print('S2: exterior-sheet w(k) vs principal sqrt(k^2-c^2):')
for kv in (mp.mpc(5, -1), mp.mpc(-5, -1), mp.mpc(-5, 1), mp.mpc(2, -0.1), mp.mpc(-2, -0.1)):
    kb_ext = kv * mp.sqrt(1 - c**2 / kv**2); kb_pr = mp.sqrt(kv**2 - c**2)
    print('   k=%-10s kb_ext=%-24s kb_principal=%-24s same sheet: %s'
          % (mp.nstr(kv, 3), mp.nstr(kb_ext, 6), mp.nstr(kb_pr, 6), bool(abs(kb_ext - kb_pr) < 1e-20)))

# S3: weak-scattering homotopy with zero tracking
zs = []
for kr in np.linspace(2, 30, 50):
    for ki in (-0.4, 0.4, 1.5):
        try:
            z = mp.findroot(B, w_of_k(mp.mpc(kr, ki), c), tol=1e-25, maxsteps=60)
        except Exception:
            continue
        if abs(z) > c and mp.re(z) > 0 and abs(z) < 60 and all(abs(z - y) > 1e-10 for y in zs):
            zs.append(z)
lams = np.r_[1.0, np.geomspace(0.98, 1e-3, 120)]
minmargin = []
for z0 in zs:
    z = z0; mm = np.inf
    for lam in lams[1:]:
        cl = c * np.sqrt(lam); Vl = [lam * v for v in V]
        z = mp.findroot(lambda x: AB_mp(x, cl, Vl, d)[1], z, tol=1e-22, maxsteps=60)
        mm = min(mm, float(abs(z) / cl - 1))
    minmargin.append(mm)
print('S3: %d exterior B-zeros tracked from lam=1 to lam=1e-3; min over the path of (|w|/c - 1) per zero: %s'
      % (len(zs), np.round(sorted(minmargin), 3)))
print('    all stay outside the circle: %s' % all(m > 0 for m in minmargin))
