"""Heavy computations for covariance_walkthrough_part2.ipynb (about 6 min on 8 cores).

    XRR_PIPELINE_DIR=<folder with xrr.py>  python compute.py

writes results/part2_results.json and results/pipe_results.json.
"""
import sys, json, time
import numpy as np
from multiprocessing import Pool
import os
import engine as E
OUTD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
from scipy.linalg import cholesky, solve_triangular

XMIN = 0.03
WIN = E.q >= XMIN
A0 = [15.1, 9.2, 0.324, 0.454, 3.16, 1.06, -3.3e-4]     # case-3 physical (family A)
B0 = [17.9, 4.0, 0.335, 0.58, 3.52, 1.07, -3.0e-4]      # thin dense head (family B)

def theta3():
    r = E.multistart(E.Weight('gls', E.new[:, 1], WIN, model_mode=True), 2, [A0, B0, W0])
    return r['th']

TH3 = None
def weight(t, win=WIN, Cmodel=None):
    if t == 'old':  return E.Weight('diag', E.old[:, 1], win, E.old[:, 2])
    if t == 'diag': return E.Weight('diag', E.new[:, 1], win, E.new[:, 2])
    if t == 'meas': return E.Weight('meas', E.new[:, 1], win)
    if t == 'nuis': return E.Weight('nuis', E.new[:, 1], win)
    if t == 'gls':                      # C frozen at the converged model-mode fit (Cmodel = that model's intensity)
        w = E.Weight('gls', E.new[:, 1], win); w.set_C(Cmodel); return w
    if t == 'glsmm': return E.Weight('gls', E.new[:, 1], win, model_mode=True)

W0 = [13.55, 11.6, 0.248, 0.465, 2.9, 1.05, -3.5e-4]   # whole-head, low tail density
REFS = {'W': (13.55, 11.6), 'M': (15.1, 9.2), 'B': (18.0, 3.8)}
def classify(th):
    return min(REFS, key=lambda k: (th[0] - REFS[k][0]) ** 2 + (th[1] - REFS[k][1]) ** 2)

# ---------- 1. profiled landscape over d_t (2-box) ----------
def land_dt(args):
    t, Cm, dts = args
    wt = weight(t, Cmodel=Cm); out = []
    prev = [list(W0), list(A0), list(B0)]
    for dt in dts:
        best = None
        for j, p0 in enumerate(prev + [[dt, 11.5, 0.25, 0.46, 2.9, 1.05, 0], [dt, 9.0, 0.30, 0.46, 3.2, 1.05, 0],
                                       [dt, 5.0, 0.32, 0.56, 3.4, 1.06, 0]]):
            p = list(p0); p[0] = dt
            r = E.fit(wt, 2, p, fix={0: dt})
            if best is None or r['chi2'] < best['chi2']: best = r
            if j < 3: prev[j] = list(r['th'])
        out.append((dt, best['chi2'], *best['th']))
    return t, out

# ---------- 2. profiled landscape over d_h (2-box) ----------
# (A 2-D (d_h, rho_h) map is the wrong tool here: corr(d_h, rho_h) = -0.999, so at fixed d_h the valley floor is
#  ~0.0006 e/A^3 wide in rho_h and any practical grid aliases it. Profiling rho_h out along d_h is exact.)
def land_dh(args):
    t, Cm, dhs = args
    wt = weight(t, Cmodel=Cm); out = []
    prev = [list(W0), list(A0), list(B0)]
    for dh in dhs:
        best = None
        for j, p0 in enumerate(prev + [[15.0, dh, 0.32, min(0.6, 4.2 / dh), 3.2, 1.06, -3e-4],
                                       [18.0, dh, 0.335, min(0.6, 2.4 / dh), 3.5, 1.06, -3e-4]]):
            p = list(p0); p[1] = dh
            r = E.fit(wt, 2, p, fix={1: dh}, head_prior=False)
            if best is None or r['chi2'] < best['chi2']: best = r
            if j < 3: prev[j] = list(r['th'])
        out.append((dh, best['chi2'], *best['th']))
    return t, out

# ---------- 3. low q and fixed yscale ----------
def q11(args):
    t, xmin, fixys = args
    win = E.q >= xmin
    out = {}
    for fam, seeds in (('W', [W0, [13.0, 12.0, 0.24, 0.46, 2.9, 1.0, 0]]), ('M', [A0, [14.5, 10.0, 0.315, 0.44, 3.0, 1.0, 0]]),
                       ('B', [B0, [18.5, 4.5, 0.34, 0.57, 3.5, 1.0, 0]])):
        best = None
        for p0 in seeds:
            p = list(p0)
            if fixys: p[5] = 1.0
            wt = weight('glsmm' if t == 'gls' else t, win=win)
            r = E.fit(wt, 2, p, fix={5: 1.0} if fixys else None)
            if classify(r['th']) != fam: continue
            if best is None or r['chi2'] < best['chi2']: best = r
        out[fam] = None if best is None else dict(chi2=best['chi2'], n=best['n'], th=best['th'].tolist(), err=best['err'].tolist())
    return (t, xmin, fixys), out

# ---------- 4. three boxes ----------
S3X = [[17.9, 3.9, 14.7, 0.327, 0.575, 0.331, 3.57, 1.18, 2e-4], [5.7, 12.1, 11.25, 0.123, 0.323, 0.42, 1.5, 1.12, 0],
       [15.06, 8.35, 6.48, 0.267, 0.515, 0.313, 3.69, 1.15, 1e-4], [15, 9, 6, 0.32, 0.46, 0.36, 3.2, 1.06, 0],
       [15, 4, 6, 0.32, 0.58, 0.44, 3.2, 1.06, 0], [15.1, 9.2, 12, 0.324, 0.454, 0.330, 3.16, 1.1, -3e-4]]

def three(args):
    t, Cm = args
    wt = weight(t, Cmodel=Cm)
    res = []
    for p0 in E.starts3() + S3X:
        try:
            r = E.fit(wt, 3, p0, head_prior=False)
        except Exception:
            continue
        res.append(dict(chi2=r['chi2'], th=r['th'].tolist(), err=r['err'].tolist(), n=r['n']))
    res.sort(key=lambda c: c['chi2'])
    return t, res

def three_fixed(a):
    xmin, fixys, cls = a
    win = E.q >= xmin
    out = []
    for p0 in [s for s in S3X + E.starts3() if (s[1] >= 6.5) == (cls == 'A')]:
        p = list(p0)
        if fixys: p[7] = 1.0
        try:
            r = E.fit(E.Weight('gls', E.new[:, 1], win, model_mode=True), 3, p, fix={7: 1.0} if fixys else None, head_prior=False)
        except Exception:
            continue
        if (r['th'][1] >= 6.5) != (cls == 'A'): continue
        out.append(dict(chi2=r['chi2'], th=r['th'].tolist(), err=r['err'].tolist(), n=r['n']))
    out.sort(key=lambda c: c['chi2'])
    return dict(xmin=xmin, fixys=fixys, cls=cls, best=out[0] if out else None)

def boot(args):
    seed, th2, Cm = args
    rng = np.random.default_rng(seed)
    m = E.model(th2, 2)
    Lw = cholesky(E.build_C(Cm)[np.ix_(WIN, WIN)], lower=True)
    ystar = m.copy(); ystar[WIN] = m[WIN] + Lw @ rng.standard_normal(WIN.sum())
    wt = E.Weight('gls', ystar, WIN); wt.set_C(Cm)
    b2 = E.multistart(wt, 2, [list(th2), B0, W0])
    b3 = E.multistart(wt, 3, S3X + E.starts3()[:2], head_prior=False)
    return b2['chi2'] - b3['chi2']

if __name__ == '__main__':
    t0 = time.time()
    os.makedirs(OUTD, exist_ok=True)
    out = {}
    TH3 = theta3(); Cm = E.model(TH3, 2); out['th3'] = TH3.tolist()
    print('theta3', np.round(TH3, 4), flush=True)
    pool = Pool(8)
    dts = np.arange(10.0, 21.01, 0.25)
    L = dict(pool.map(land_dt, [(t, Cm, dts) for t in ('old', 'diag', 'gls', 'nuis', 'meas')]))
    out['land_dt'] = {k: np.array(v).tolist() for k, v in L.items()}
    print('landscape done %.0fs' % (time.time() - t0), flush=True)
    dhs = np.arange(2.5, 14.01, 0.25)
    out['land_dh'] = {k: np.array(v).tolist() for k, v in pool.map(land_dh, [(t, Cm, dhs) for t in ('old', 'diag', 'gls')])}
    print('d_h landscape done %.0fs' % (time.time() - t0), flush=True)
    jobs = [(t, xmin, fy) for t in ('old', 'diag', 'gls') for xmin in (E.q[0] - 1e-9, 0.022, 0.03) for fy in (False, True)]
    out['q11'] = [dict(t=k[0], xmin=float(k[1]), fixys=k[2], res=v) for k, v in pool.map(q11, jobs)]
    print('q11 done %.0fs' % (time.time() - t0), flush=True)
    out['three'] = dict(pool.map(three, [(t, Cm) for t in ('old', 'diag', 'gls')]))
    print('three done %.0fs' % (time.time() - t0), flush=True)
    out['three_fixed'] = pool.map(three_fixed, [(x, f, c) for x in (0.03, 0.022) for f in (False, True) for c in ('A', 'B')])
    out['boot_dchi2'] = pool.map(boot, [(s, TH3, Cm) for s in range(40)])
    print('boot done %.0fs' % (time.time() - t0), flush=True)
    pool.close(); pool.join()
    json.dump(out, open(os.path.join(OUTD, 'part2_results.json'), 'w'), indent=1, default=float)
    import pipe
    pipe.run_all(OUTD)
    print('all done %.0fs' % (time.time() - t0))
