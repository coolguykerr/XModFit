"""s7c: as s7b, for model M4 and its near-cut zero (k = 2.809 + 0.0078i, just above the window).

For a target realised on [0, L], the reconstructed V~ beyond L must approach the parent's reconstruction
(both converge to c^2) as h -> 0; for a target that needs a tail, the difference stays O(1).
Targets: the single flip with the largest s7 deviation (k = 9.667 - 0.332i), all in-band flips, and
control C1 (added zero at 18.703 + 0.30i). Also reports the parent's own error beyond L.
"""
import sys
import numpy as np
sys.argv = ['s7_glm.py', 'M4', '0.01']
base = open('s7_glm.py').read()
base = base[:base.index("t0 = time.time()")]
rows = []
for h in (0.008, 0.004, 0.002):
    g = {}
    exec(base.replace("h = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0025 * L", "h = %r" % h), g)
    kg, r0, zs, L, c, Pf = g['kg'], g['r0'], g['zs'], g['L'], g['c'], g['P']
    F0 = g['Fofs'](r0); x, V0 = g['glm'](F0)
    beyond = x > L + 4 * h
    ke = min(zs, key=lambda v: abs(v - (2.809 + 0.0078j)))
    allP = np.ones_like(kg, complex)
    for z in zs:
        allP = allP * Pf(z, kg)
    p0 = complex(zs[0].real + 0.5 * np.pi / L, 0.3)
    G = (kg - p0) * (kg + np.conj(p0)) / ((kg - np.conj(p0)) * (kg + p0))
    out = [np.max(np.abs(V0[beyond] - c**2))]
    for fac in (Pf(ke, kg), allP, G):
        _, Vt = g['glm'](F0 + g['Fofs'](r0 * (fac - 1)))
        out.append(np.max(np.abs(Vt[beyond] - V0[beyond])))
    rows.append((h, out))
    print('h=%.4f: parent |V_rec - c^2| beyond L %.2e | max|V~ - V_rec| beyond L: near-cut flip 2.809+0.008i %.2e, all flips %.2e, control C1 %.2e'
          % ((h,) + tuple(out)), flush=True)
