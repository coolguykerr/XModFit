"""Shared engine for covariance_walkthrough_part2.ipynb (run with the cmc-py39 environment).

Forward model: XModFit's own XLayers (N boxes between air and water, one shared roughness,
R/R_F, refq(q+qoff)/RF(q), yscale), so every number is on the same footing as the
notebook's XModFit fits. Weightings:
  'diag'   : independent errors, a given sigma column
  'gls'    : full covariance C, data mode (D = data) unless model_mode=True (outer iteration)
  'nuis'   : sigma_meas diagonal + explicit per-scan log scale factors a_k with the Gaussian
             prior a ~ N(0, Sigma)  (the 'independent-error' form of the same likelihood)
"""
import os, sys, copy, types, json
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.modules.setdefault('xraydb', types.ModuleType('xraydb'))
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[3])          # the XModJointFit checkout
DATA = str(Path(__file__).resolve().parents[1] / 'data') + '/'
_cwd = os.getcwd(); os.chdir(REPO); sys.path[:0] = [REPO, REPO + '/Functions/XRR']
import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import cholesky, solve_triangular
from XLayers import XLayers
os.chdir(_cwd)

RT, RB = 0.0, 0.334
old = np.loadtxt(DATA + 'old_rrf.txt'); new = np.loadtxt(DATA + 'new_rrf.txt')
side = json.load(open(DATA + 'new_rrf.cov.json'))
q = new[:, 0]
sig_meas = np.array(side['sigma_meas'])
term = side['terms'][0]
W = np.array(term['weights']); Sigma = np.array(term['cov']); labels = term['labels']
scan_of = W.argmax(1)
K = len(labels)

def build_C(intensity, rows=slice(None)):
    Wr, I = W[rows], np.asarray(intensity)[rows]
    G = I[:, None] * Wr
    return np.diag(sig_meas[rows] ** 2) + G @ Sigma @ G.T

_models = {}
def xl(N):
    if N not in _models:
        lay = ['air'] + ['b%d' % i for i in range(N)] + ['water']
        mp = {'Model': {'Layers': lay, 'd': [0.0] + [10.0] * N + [1.0], 'rho': [RT] + [0.3] * N + [RB],
                        'mu': [0.0] * (N + 2), 'sig': [0.0] + [3.0] * (N + 1)}}
        f = XLayers(x=q.copy(), E=10.0, mpar=mp, rrf=True, fix_sig=True)
        f.y()                                  # sets the sig expressions (fix_sig)
        _models[N] = f
    return _models[N]

def model(th, N, x=None, yscale=None):
    """th = [d_1..d_N, rho_1..rho_N, sigma, yscale, qoff]"""
    f = xl(N)
    f.x = q if x is None else np.asarray(x, float)
    for i in range(N):
        f.params['__Model_d_%03d' % (i + 1)].value = th[i]
        f.params['__Model_rho_%03d' % (i + 1)].value = th[N + i]
    for i in range(1, N + 2):
        f.params['__Model_sig_%03d' % i].value = th[2 * N]
    f.yscale = th[2 * N + 1] if yscale is None else yscale
    f.qoff = th[2 * N + 2]
    f.__fit__ = True
    return np.asarray(f.y(), float)

def names(N):
    return ['d%d' % (i + 1) for i in range(N)] + ['rho%d' % (i + 1) for i in range(N)] + ['sig', 'yscale', 'qoff']

def bounds(N, head_prior=True):
    lb = [2.0] * N + [-0.05] * N + [1.0, 0.5, -0.02]
    ub = [40.0] * N + [0.6] * N + [8.0, 1.5, 0.02]
    if head_prior and N == 2:
        lb[1] = 4.0                            # d_h >= 4 as in the notebook
    return np.array(lb), np.array(ub)

class Weight:
    """Residual whitening on the window rows."""
    def __init__(self, kind, y, win, sigma=None, model_mode=False):
        self.kind, self.y, self.win, self.model_mode = kind, y, win, model_mode
        if kind == 'diag':
            self.s = sigma[win]
        elif kind == 'meas':
            self.s = sig_meas[win]
        elif kind in ('gls',):
            self.set_C(y)
        elif kind == 'nuis':
            self.s = sig_meas[win]
            self.Lp = cholesky(Sigma[1:, 1:], lower=True)   # prior on the K-1 non-anchor scans
    def set_C(self, intensity):
        self.C = build_C(intensity)[np.ix_(self.win, self.win)]
        self.L = cholesky(self.C, lower=True)
    def n_extra(self):
        return K - 1 if self.kind == 'nuis' else 0
    def resid(self, m, extra=None):
        r = self.y[self.win] - m[self.win]
        if self.kind == 'gls':
            return solve_triangular(self.L, r, lower=True)
        if self.kind == 'nuis':
            a = np.concatenate([[0.0], extra])
            mm = m[self.win] * np.exp(W[self.win] @ a)
            rr = (self.y[self.win] - mm) / self.s
            return np.concatenate([rr, solve_triangular(self.Lp, extra, lower=True)])
        return r / self.s

def fit(wt, N, p0, fix=None, head_prior=True, nfev=4000, x_scale=None):
    """Least squares under weighting wt. fix: dict index->value of fixed parameters."""
    fix = fix or {}
    lb, ub = bounds(N, head_prior)
    P = 2 * N + 3
    free = [i for i in range(P) if i not in fix]
    ne = wt.n_extra()
    def unpack(t):
        th = np.empty(P); th[free] = t[:len(free)]
        for i, v in fix.items(): th[i] = v
        return th, t[len(free):]
    def res(t):
        th, ex = unpack(t)
        return wt.resid(model(th, N), ex)
    t0 = np.concatenate([np.clip(np.asarray(p0, float)[free], lb[free] + 1e-9, ub[free] - 1e-9), np.zeros(ne)])
    lo = np.concatenate([lb[free], -0.2 * np.ones(ne)]); hi = np.concatenate([ub[free], 0.2 * np.ones(ne)])
    rounds = 1
    while True:
        sol = least_squares(res, t0, bounds=(lo, hi), method='trf', x_scale='jac', max_nfev=nfev)
        if not (wt.kind == 'gls' and wt.model_mode) or rounds >= 6:
            break
        th, _ = unpack(sol.x)
        wt.set_C(model(th, N)); rounds += 1
        if np.max(np.abs(sol.x - t0) / np.maximum(np.abs(sol.x), 1e-3)) < 1e-4 and rounds > 2:
            break
        t0 = sol.x
    th, ex = unpack(sol.x)
    J = sol.jac
    try:
        cov = np.linalg.inv(J.T @ J); err = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        cov = None; err = np.full(len(sol.x), np.nan)
    e = np.full(P, 0.0); e[free] = err[:len(free)]
    return dict(th=th, err=e, extra=ex, extra_err=err[len(free):], chi2=float(sol.fun @ sol.fun),
                n=int(wt.win.sum()), nfree=len(free), cov=cov, free=free, sol=sol, rounds=rounds)

def multistart(wt, N, starts, **kw):
    best = None
    for p0 in starts:
        try:
            r = fit(wt, N, p0, **kw)
        except Exception as ex:
            continue
        if best is None or r['chi2'] < best['chi2']:
            best = r
    return best

def starts2():
    S = []
    for dt in (12.0, 15.0, 18.0):
        for dh, rh in ((9.0, 0.46), (5.0, 0.56)):
            S.append([dt, dh, 0.30, rh, 3.2, 1.05, 0.0])
    return S

def starts3():
    S = []
    for d1, d2, d3, r1, r2, r3 in ((15, 9, 10, 0.31, 0.46, 0.35), (15, 6, 6, 0.31, 0.50, 0.40),
                                   (4, 12, 9, 0.22, 0.32, 0.46), (16, 4, 8, 0.32, 0.58, 0.42),
                                   (14, 9, 15, 0.30, 0.45, 0.34), (17, 5, 12, 0.32, 0.55, 0.36)):
        S.append([d1, d2, d3, r1, r2, r3, 3.2, 1.05, 0.0])
    return S

def tension(th, N, win):
    """eps_hat = Sigma W^T D C^-1 r and its pull, under C(model)."""
    m = model(th, N)
    C = build_C(m)[np.ix_(win, win)]
    r = new[win, 1] - m[win]
    G = m[win][:, None] * W[win]
    Ci_r = np.linalg.solve(C, r)
    eps = Sigma @ G.T @ Ci_r
    # per-join increments
    Dm = np.eye(K)[1:] - np.eye(K)[:-1]      # a_{k+1} - a_k
    inc = Dm @ eps
    # pulls against the reduction's own prior sd (the notebook's convention)
    sp = np.sqrt(np.diag(Sigma)); pp = np.where(sp > 0, eps / np.where(sp > 0, sp, 1), 0)
    dsd = np.sqrt(np.diag(Dm @ Sigma @ Dm.T)); pinc_p = inc / dsd
    return dict(eps=eps, pull_prior=pp, inc=inc, pull_inc_prior=pinc_p)
