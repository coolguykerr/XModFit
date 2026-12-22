"""s2: zeros of A (= 2ik a) and B (= 2ik b) in the uniformising plane, with certified counts.

Models
  M1  dimensionless, strong scattering: c = 3, V = (8, 25, 12), d = (0.3, 0.4, 0.3)  (L = 1)
  M1x2 the same film with every thickness doubled (L = 2)
  M2  air/water units (k in 1/A, q = 2k): c = sqrt(4 pi r_e 0.334) = 0.01088,
      film rho = (0.30, 0.42, 0.38) e/A^3, d = (12, 20, 15) A (L = 47 A)

Checks
 Z1 (certified) A has no zeros in the upper exterior half-annulus {c < |w| < R, Im w > 0}
    (the physical upper half k-plane: no bound states, no complex eigenvalues).
 Z2 (certified) #zeros of B in the exterior annulus c < |w| < R  ==  #zeros of A in c^2/R < |w| < c.
 Z3 every located exterior zero eta of B has A(-c^2/eta) = 0 to working precision, and the interior zeros of
    A are exactly {-c^2/eta}  (Z2 + I1).
 Z4 (certified) A and B have no zeros on |w| = c (the cut, both lips), checked as a by-product of Z1/Z2.
 Z5 zero counts versus thickness: N_ext(K) (exterior B-zeros with |w| < 2K, i.e. roughly |k| < K).
"""
import sys, json
import numpy as np
import mpmath as mp
from mb_core import AB_mp, AB_acb, certified_winding, circle_pts, kk

mp.mp.dps = 40
RE = 2.8179403e-5
models = {
    'M1': dict(c=3.0, V=[8.0, 25.0, 12.0], d=[0.3, 0.4, 0.3], R=60.0),
    'M1x2': dict(c=3.0, V=[8.0, 25.0, 12.0], d=[0.6, 0.8, 0.6], R=60.0),
    'M2': dict(c=float(np.sqrt(4 * np.pi * RE * 0.334)), V=[4 * np.pi * RE * x for x in (0.30, 0.42, 0.38)],
               d=[12.0, 20.0, 15.0], R=0.6),
}
out = {}
for name, M in models.items():
    c, V, d, R = M['c'], M['V'], M['d'], M['R']
    fA = lambda wb: AB_acb(wb, c, V, d)[0]
    fB = lambda wb: AB_acb(wb, c, V, d)[1]
    nC = 400
    # Z1: upper exterior half-annulus, counter-clockwise boundary
    path = list(np.linspace(c, R, 800)) + circle_pts(R, 4000, 0, np.pi)[1:] + list(np.linspace(-R, -c, 800))[1:] \
        + circle_pts(c, nC, np.pi, 0)[1:]
    nA_up, s1 = certified_winding(fA, path)
    # Z2
    wB_out, _ = certified_winding(fB, circle_pts(R, 6000))
    wB_c, _ = certified_winding(fB, circle_pts(c, nC))
    wA_c, _ = certified_winding(fA, circle_pts(c, nC))
    wA_in, _ = certified_winding(fA, circle_pts(c**2 / R, 6000))
    nB_ext = wB_out - wB_c
    nA_int = wA_c - wA_in
    print('%s: [certified] zeros of A in upper exterior = %d ; zeros of B in c<|w|<%.3g = %d ; zeros of A in %.3g<|w|<c = %d'
          % (name, nA_up, R, nB_ext, c**2 / R, nA_int), flush=True)
    # locate the exterior zeros of B by Newton from a polar seed grid
    zs = []
    for rad in np.geomspace(c * 1.01, R * 0.98, 70):
        for th in np.linspace(-np.pi, np.pi, 48, endpoint=False):
            w0 = mp.mpc(rad * np.cos(th), rad * np.sin(th))
            try:
                z = mp.findroot(lambda x: AB_mp(x, c, V, d)[1], w0, tol=1e-30, maxsteps=50)
            except Exception:
                continue
            if c < abs(z) < R and all(abs(z - y) > 1e-12 * max(1, abs(z)) for y in zs):
                zs.append(z)
    zs.sort(key=lambda z: (float(mp.re(kk(z, c)[0])), float(mp.im(z))))
    resA = max(abs(AB_mp(-c**2 / z, c, V, d)[0]) / max(1e-300, abs(AB_mp(-c**2 / z * 1.001, c, V, d)[0])) for z in zs) if zs else 0
    nup = sum(1 for z in zs if mp.im(z) > 0)
    print('   located %d exterior B-zeros (%d in the physical UHP, %d in the LHP); max |A(-c^2/eta)| (relative) = %.1e'
          % (len(zs), nup, len(zs) - nup, float(resA)))
    # Z5: counts in growing annuli (certified)
    counts = []
    for K in np.linspace(R / 2 / 6, R / 2, 6):
        wo, _ = certified_winding(fB, circle_pts(2 * K, 5000))
        counts.append((float(K), wo - wB_c))
    print('   N_ext(|w|<2K):', ', '.join('K=%.3g:%d' % kc for kc in counts))
    # closeness to the cut: min over zeros of (|w| - c)/c and the k-values
    kz = [kk(z, c)[0] for z in zs]
    if zs:
        j = int(np.argmin([float(abs(z) - c) for z in zs]))
        print('   closest exterior zero to the cut: w = %s, k = %s, (|w|-c)/c = %.3g'
              % (mp.nstr(zs[j], 8), mp.nstr(kz[j], 8), float((abs(zs[j]) - c) / c)))
    out[name] = dict(c=c, V=V, d=d, R=R, nA_upper_ext=nA_up, nB_ext=nB_ext, nA_int=nA_int,
                     zeros_w=[[float(mp.re(z)), float(mp.im(z))] for z in zs],
                     zeros_k=[[float(mp.re(z)), float(mp.im(z))] for z in kz], counts=counts)
json.dump(out, open('s2_zeros.json', 'w'), indent=1)
ok = all(o['nA_upper_ext'] == 0 and o['nB_ext'] == o['nA_int'] == len(o['zeros_w']) for o in out.values())
print('Z1-Z3 PASS' if ok else 'Z1-Z3: CHECK OUTPUT (count mismatch)')
