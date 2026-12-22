"""Does modelling the Qz resolution fix the low-q fit? (walkthrough part 2, resolution follow-up)

    python fit_resolution.py [--raw FILE ...]        # about 10 min on 16 cores

A. NX DPPC (the new reader's file, full covariance in model mode), two-box, with four kernels:
   none; one free Gaussian; the instrument beam measured by LSS_Reader2 (focus at S1: core 11.5 urad,
   79 %; tail 71 urad, 21 %; docs/studies/focus_and_resolution), fixed; and that core with the tail free.
   Each over q >= 0.0174 (all points, plateau and edge included) and q >= 0.03, yscale free and fixed at 1.
B. Where the full-q misfit sits, by q region.
C. The subphase density free in the model, while R_F stays the reducer's (q_c from the sidecar).
D. Optional: raw-R files (columns q, R, dR; independent errors) with a sampled edge, divided by R_F here,
   fitted with no kernel, one free Gaussian, and core + free tail.

Writes ../results/resolution.json.
"""
import os, sys, json, argparse
import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import cholesky, solve_triangular
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import res
E = res.E

SQ = 4 * np.pi / res.LAM                              # dQ = (4 pi / lambda) cos(a) da, cos(a) ~ 1
CORE, TAIL, FT = SQ * 11.5e-6, SQ * 71e-6, 0.21       # sigma_Q of the beam's core and tail
RHO_READER = E.side['terms'][0]['provenance']['qc'] ** 2 / (16 * np.pi * 2.818e-5)
A0 = [15.1, 9.2, 0.324, 0.454, 3.16, 1.06, -3e-4]     # family A (whole head)
B0 = [17.9, 4.0, 0.335, 0.58, 3.5, 1.06, -3e-4]       # family B (dense core)
KX = {'none': ([], [], []), 'gauss': ([3e-4], [0.0], [2e-3]), 'beam': ([], [], []),
      'beam_free': ([0.2, 7e-4], [0.0, 1e-4], [0.8, 3e-3])}

def kern_of(kind, p):
    return {'none': lambda: [(1.0, 0.0)], 'gauss': lambda: [(1.0, p[0])], 'beam': lambda: [(1 - FT, CORE), (FT, TAIL)],
            'beam_free': lambda: [(1 - p[0], CORE), (p[0], p[1])]}[kind]()

def fit(job):
    """job: dict(data, kind, xmin, fixys, seed, k0, free_rho_w, raw)."""
    j = dict(k0=None, free_rho_w=False, raw=None); j.update(job)
    if j['raw'] is None:
        q, y = E.q, E.new[:, 1]; gls = True; rho_rf = RHO_READER if j['free_rho_w'] else E.RB
    else:
        a = np.loadtxt(j['raw']); q = a[:, 0]; F = res.RF(q); y, s = a[:, 1] / F, a[:, 2] / F; gls = False; rho_rf = E.RB
    win = q >= j['xmin']; N = 2
    lb, ub = E.bounds(N, head_prior=True)
    k0, kl, ku = KX[j['kind']]
    if j['k0'] is not None: k0 = j['k0']
    th0 = np.array(j['seed'], float)
    if j['fixys']: th0[2 * N + 1] = 1.0
    free = [i for i in range(2 * N + 3) if not (j['fixys'] and i == 2 * N + 1)]
    xl = [0.30] if j['free_rho_w'] else []; xu = [0.40] if j['free_rho_w'] else []; x0 = [E.RB] if j['free_rho_w'] else []
    def unpack(t):
        th = th0.copy(); th[free] = t[:len(free)]; rest = t[len(free):]
        return th, (rest[:-1] if j['free_rho_w'] else rest), (rest[-1] if j['free_rho_w'] else E.RB)
    def mfull(t):
        th, kp, rw = unpack(t); return res.model(th, N, q, kern_of(j['kind'], kp), rho_w=rw, rho_rf=rho_rf)
    Lc = [None]
    def setC(m): Lc[0] = cholesky(E.build_C(m)[np.ix_(win, win)], lower=True)
    def resid(t):
        r = y[win] - mfull(t)[win]
        return solve_triangular(Lc[0], r, lower=True) if gls else r / s[win]
    t = np.concatenate([np.clip(th0[free], lb[free] + 1e-9, ub[free] - 1e-9), k0, x0])
    lo = np.concatenate([lb[free], kl, xl]); hi = np.concatenate([ub[free], ku, xu])
    if gls: setC(y)
    for _ in range(4 if gls else 1):                  # model mode: rebuild C from the fitted model
        t = least_squares(resid, t, bounds=(lo, hi), method='trf', x_scale='jac', max_nfev=3000).x
        if gls: setC(mfull(t))
    th, kp, rw = unpack(t); m = mfull(t)
    out = dict(j, chi2=float(np.sum(resid(t) ** 2)), n=int(win.sum()), th=th.tolist(), kp=[float(v) for v in kp], rho_w=float(rw))
    if j['raw'] is None:                              # where the misfit sits, in counting-error units
        z = (y - m) / E.sig_meas
        out['regions'] = {lab: [float(np.sum(z[w & win] ** 2)), float(100 * np.mean(((y - m) / y)[w & win])) if np.any(w & win) else None]
                          for lab, w in (('plateau q<0.0215', q < 0.0215), ('edge 0.0215-0.026', (q >= 0.0215) & (q < 0.026)),
                                         ('0.026-0.04', (q >= 0.026) & (q < 0.04)), ('q>=0.04', q >= 0.04))}
    return out

def best_of(rows, keys):
    b = {}
    for o in rows:
        k = tuple(o[x] for x in keys)
        if k not in b or o['chi2'] < b[k]['chi2']: b[k] = o
    return b

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', nargs='*', default=[]); a = ap.parse_args()
    jobs = [dict(data='nx', kind=k, xmin=x, fixys=f, seed=s) for k in KX for x in (0.0174, 0.03) for f in (False, True) for s in (A0, B0)]
    jobs += [dict(data='nx_rho_w', kind=k, xmin=x, fixys=f, seed=s, free_rho_w=True)
             for k in ('none', 'beam') for x in (0.0174, 0.03) for f in (False, True) for s in (A0, B0)]
    S = [[15.5, 4.5, 0.30, 0.52, 3.6, 1.05, 0.0], [13.5, 8.0, 0.24, 0.48, 3.6, 1.05, 0.0], [15.3, 4.9, 0.266, 0.6, 3.9, 1.0, -6e-4]]
    for f in a.raw:
        nm = os.path.splitext(os.path.basename(f))[0]
        jobs += [dict(data=nm, raw=f, kind='none', xmin=x, fixys=False, seed=s) for x in (0.0175, 0.026) for s in S]
        jobs += [dict(data=nm, raw=f, kind='gauss', xmin=x, fixys=False, seed=s, k0=[s0]) for x in (0.0175, 0.026) for s in S for s0 in (1e-4, 3e-4, 6e-4)]
        jobs += [dict(data=nm, raw=f, kind='beam_free', xmin=0.0175, fixys=False, seed=s, k0=k) for s in S for k in ([0.2, 7e-4], [0.1, 1.5e-3])]
    with Pool(min(24, os.cpu_count() or 4)) as P:
        rows = P.map(fit, jobs)
    for o in rows: o.pop('raw', None)
    os.makedirs(os.path.join(HERE, '..', 'results'), exist_ok=True)
    json.dump(dict(rho_reader=RHO_READER, core=CORE, tail=TAIL, tail_fraction=FT, rows=rows),
              open(os.path.join(HERE, '..', 'results', 'resolution.json'), 'w'), indent=1)
    print("R_F of the reducer: q_c %.4f -> rho %.4f; beam kernel sigma_Q core %.2e, tail %.2e (%.0f %%)" % (
        E.side['terms'][0]['provenance']['qc'], RHO_READER, CORE, TAIL, 100 * FT))
    for k, o in sorted(best_of(rows, ('data', 'xmin', 'fixys', 'kind')).items()):
        th = o['th']
        print('%-14s q>=%.4f ys %-5s %-9s n=%2d chi2 %8.1f | d_t %5.2f d_h %5.2f rho_t %.3f rho_h %.3f sig %.2f ys %.4f qoff %+.5f rho_w %.4f kern %s'
              % (k[0], k[1], 'fixed' if k[2] else 'free', k[3], o['n'], o['chi2'], th[0], th[1], th[2], th[3], th[4], th[5], th[6], o['rho_w'],
                 np.round(o['kp'], 5)))
        if o.get('regions') and k[1] < 0.02:
            print('%30s' % '' + ' | '.join('%s: z2 %.0f, %+.1f %%' % (r, v[0], v[1]) for r, v in o['regions'].items()))
