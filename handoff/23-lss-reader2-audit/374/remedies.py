"""Candidate remedies for LSS_Reader2 #374 (the joint fit's step error is too small because the guard
selects the rung from the data). Each is a drop-in ``fitter`` for ``lss_core.patching.chain``
(f(a, b, **kw) -> JoinFit), so nothing in LSS_Reader2 is modified.

* ``guard``    : today, ``patching.joint_factor``.
* ``boot``     : today's delta; the error is the SD of delta over a parametric bootstrap of the whole guard
                 procedure (remedy 2 of #374), times the chosen fit's chi2 inflation.
* ``ma``       : AIC model averaging over orders (remedy 1), within one window. AIC compares fits of the
                 same data only, so rungs of different windows cannot be averaged; the window is the
                 largest one where some order reaches the guard's p, else the guard's fallback.
                 delta = sum w delta_r, var = (sum w sqrt(s_r^2 + (delta_r - delta)^2))^2 (Buckland 1997).
* ``ma_boot``  : ``ma``'s delta, its error from a bootstrap of the ``ma`` procedure.
"""
import math
import numpy as np
from scipy.stats import chi2 as C2

P = None          # lss_core.patching, set by init()
unc = None


def init(patching, uncertainty):
    global P, unc
    P, unc = patching, uncertainty


def guard(a, b, **kw):
    return P.joint_factor(a, b, **kw)


GEN = 'top'      # 'top': highest order at the largest window; 'guard': the guard's rule at the largest window


def _generator(a, b, kw):
    if GEN == 'guard':
        return _generator_guard(a, b, kw)
    return _generator_top(a, b, kw)


def _generator_guard(a, b, kw):
    """The guard's own rule restricted to the largest window: the lowest order with p >= GUARD_P, else the
    order with the highest p (the fitted model, as a parametric bootstrap should use)."""
    e = P.N_EXT
    best, bestp = None, -1.0
    for (o, ee) in P.guard_ladder(a, b):
        if ee != e:
            continue
        try:
            rf = P.rung_fit(a, b, o, ee, **{k: v for k, v in kw.items() if k in ('space', 'qc', 'qoff')})
        except (ValueError, np.linalg.LinAlgError):
            continue
        if rf.p_chi2 >= P.GUARD_P:
            return rf
        if rf.p_chi2 > bestp:
            best, bestp = rf, rf.p_chi2
    return best


def _generator_top(a, b, kw):
    """A smooth curve for both scans over the largest window: the highest-order fit there that the
    ladder allows (flexible, so its curve is close to unbiased), its delta, and the fit variance law."""
    e = P.N_EXT
    best = None
    for (o, ee) in P.guard_ladder(a, b):
        if ee != e:
            continue
        try:
            best = P.rung_fit(a, b, o, ee, **{k: v for k, v in kw.items() if k in ('space', 'qc', 'qoff')})
        except (ValueError, np.linalg.LinAlgError):
            continue
    return best


def _draws(a, b, rf, rng, nboot, qc, qoff):
    ia, ib = rf.ia, rf.ib
    base_a = np.log(P.fresnel(a.q[ia] + qoff, qc)) if rf.space == 'rrf' else 0.0
    base_b = np.log(P.fresnel(b.q[ib] + qoff, qc)) if rf.space == 'rrf' else 0.0
    mu_a = np.exp(base_a + rf.curve(a.q[ia]))
    mu_b = np.exp(base_b + rf.curve(b.q[ib]) - rf.delta)
    # the fit's own variance law, var = sigma^2 mu / max(|y|, sigma)
    va = a.sigma[ia] ** 2 / np.maximum(np.abs(a.y[ia]), a.sigma[ia]) * mu_a
    vb = b.sigma[ib] ** 2 / np.maximum(np.abs(b.y[ib]), b.sigma[ib]) * mu_b
    for _ in range(nboot):
        ya, yb = a.y.copy(), b.y.copy()
        sa, sb = a.sigma.copy(), b.sigma.copy()
        ya[ia] = mu_a + rng.standard_normal(len(ia)) * np.sqrt(va)
        yb[ib] = mu_b + rng.standard_normal(len(ib)) * np.sqrt(vb)
        # the drawn point's stated error, as the reduction would state it (variance per unit intensity)
        sa[ia] = np.sqrt(va / mu_a * np.maximum(np.abs(ya[ia]), 1e-300))
        sb[ib] = np.sqrt(vb / mu_b * np.maximum(np.abs(yb[ib]), 1e-300))
        yield P.Scan(a.q, ya, sa), P.Scan(b.q, yb, sb)


def _boot_sd(a, b, proc, nboot, seed, kw):
    rf = _generator(a, b, kw)
    if rf is None:
        return math.nan
    rng = np.random.default_rng(seed)
    d = []
    for aa, bb in _draws(a, b, rf, rng, nboot, kw.get('qc', P.QC), kw.get('qoff', 0.0)):
        try:
            d.append(proc(aa, bb, **kw).delta)
        except (ValueError, np.linalg.LinAlgError):
            pass
    return float(np.std(d, ddof=1)) if len(d) > 10 else math.nan


def _seed_of(a, b):
    return int(abs(hash((round(float(np.sum(a.y)), 12), round(float(np.sum(b.y)), 12)))) % (2 ** 31))


def make_boot(nboot=200, gen=None, inflate=True):
    def boot(a, b, **kw):
        global GEN
        if gen:
            GEN = gen
        j = P.joint_factor(a, b, **kw)
        sd = _boot_sd(a, b, P.joint_factor, nboot, _seed_of(a, b), kw)
        if np.isfinite(sd):
            infl = unc.inflate(1.0, j.chi2, j.dof) if inflate else 1.0
            j.err_counting_selection = sd
            j.err = sd * infl
            j.flags = list(j.flags) + ['error from a %d-draw bootstrap of the guard' % nboot]
        return j
    boot.__name__ = 'boot'
    return boot


def ma2(a, b, **kw):
    """``ma``, but when no window reaches the guard's p, the largest window where some order is adequate
    (p >= ADEQUATE_P) is averaged, instead of falling back on the guard's single best rung."""
    j = _ma(a, b, P.GUARD_P, kw)
    return j if j is not None else (_ma(a, b, P.ADEQUATE_P, kw) or P.joint_factor(a, b, **kw))


def ma(a, b, **kw):
    j = _ma(a, b, P.GUARD_P, kw)
    return j if j is not None else P.joint_factor(a, b, **kw)     # no window reached the guard's p


def make_ma2_boot(nboot=200):
    def ma2_boot(a, b, **kw):
        j = ma2(a, b, **kw)
        sd = _boot_sd(a, b, ma2, nboot, _seed_of(a, b), kw)
        if np.isfinite(sd):
            j.err = sd * unc.inflate(1.0, j.chi2, j.dof)
        return j
    ma2_boot.__name__ = 'ma2_boot'
    return ma2_boot


def _ma(a, b, gp, kw):
    ladder = P.guard_ladder(a, b)
    windows = []
    for (o, e) in ladder:
        if e not in windows:
            windows.append(e)
    for e in windows:
        fits = []
        for (o, ee) in ladder:
            if ee != e:
                continue
            try:
                r = P._fit_once(a, b, o, e, kw.get('space', 'rrf'), kw.get('qc', P.QC), kw.get('qoff', 0.0),
                                'poisson', None, 0.0)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if not (np.isfinite(r['delta']) and np.isfinite(r['err_c']) and np.isfinite(r['chi2'])):
                continue
            p = C2.sf(r['chi2'], r['dof']) if r['dof'] > 0 else 1.0
            fits.append((o, r, p))
        if not fits or max(f[2] for f in fits) < gp:
            continue
        ok = [f for f in fits if f[2] >= P.ADEQUATE_P]
        k = np.array([f[0] + 2 for f in ok], float)            # coefficients: order+1 and delta
        aic = np.array([f[1]['chi2'] for f in ok]) + 2 * k
        w = np.exp(-(aic - aic.min()) / 2)
        w /= w.sum()
        dl = np.array([f[1]['delta'] for f in ok])
        sc = np.array([f[1]['err_c'] for f in ok])
        infl = np.array([unc.inflate(1.0, f[1]['chi2'], f[1]['dof']) for f in ok])
        dbar = float(w @ dl)
        err_c = float(w @ np.sqrt(sc ** 2 + (dl - dbar) ** 2))  # Buckland et al. 1997, eq. (9)
        err = float(w @ np.sqrt((sc * infl) ** 2 + (dl - dbar) ** 2))
        top = ok[int(np.argmax(w))]
        sens = sum(wi * f[1]['sens'] for wi, f in zip(w, ok) if len(f[1]['sens']) == len(top[1]['sens']))
        return P.JoinFit(dbar, err, err_c, top[1]['chi2'], top[1]['dof'], top[0], e, kw.get('space', 'rrf'),
                         'poisson', 'ma', top[1]['ia'], top[1]['ib'], sens, None, False, None, '',
                         ['AIC average of %d orders at %d either side' % (len(ok), e)])
    return None


def make_ma_boot(nboot=200):
    def ma_boot(a, b, **kw):
        j = ma(a, b, **kw)
        sd = _boot_sd(a, b, ma, nboot, _seed_of(a, b), kw)
        if np.isfinite(sd):
            j.err = sd * unc.inflate(1.0, j.chi2, j.dof)
        return j
    ma_boot.__name__ = 'ma_boot'
    return ma_boot


def make_boot3(eps=0.05, b0=100, bmax=1000):
    """``boot2`` with (a) the number of draws chosen from the draws' kurtosis, B = (kappa-1)/(4 eps^2), after a
    first ``b0``, capped at ``bmax``, and (b) the error never below the chosen rung's own (today's) error."""
    from scipy.stats import kurtosis

    def boot3(a, b, **kw):
        j = P.joint_factor(a, b, **kw)
        gen = _generator_guard(a, b, kw)
        if gen is None:
            return j
        rng = np.random.default_rng(_seed_of(a, b))
        qc, qoff = kw.get('qc', P.QC), kw.get('qoff', 0.0)

        def run(n):
            out = []
            for aa, bb in _draws(a, b, gen, rng, n, qc, qoff):
                try:
                    out.append(P.joint_factor(aa, bb, **kw).delta)
                except (ValueError, np.linalg.LinAlgError):
                    pass
            return out
        d = run(b0)
        if len(d) < 20:
            return j
        k = kurtosis(d, fisher=False)
        need = min(bmax, int(math.ceil((k - 1) / (4 * eps ** 2))))
        if need > len(d):
            d += run(need - len(d))
        sd = float(np.std(d, ddof=1))
        infl = unc.inflate(1.0, j.chi2, j.dof)
        j.err = max(j.err, sd * infl)
        j.flags = list(j.flags) + ['error: bootstrap of the guard, %d draws (kurtosis %.2f), floored at the rung error'
                                   % (len(d), k)]
        j.n_boot = len(d)
        return j
    boot3.__name__ = 'boot3'
    return boot3
