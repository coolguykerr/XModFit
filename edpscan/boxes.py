"""Box-model screen of an EDP (2026-12-21): how many boxes a model needs to fit the data.

For one grid EDP and N = 1, 2, ... boxes: start from the optimal split of its cells into N boxes
(``edpfit.segmentations``), refit the N-box model to the REFLECTIVITY, and score it by AIC.
The box model is XLayers' own layer profile (an erf at every interface, one sigma), on the
scan's fast Parratt kernel with an exact Jacobian (``parratt.parratt_grad``), so each refit is a
second or so:

    u = [d_1..d_N, rho_1..rho_N, sigma, qoff]          (2N + 2 numbers; yscale profiled)
    rho(z) = rho_top + sum_j Delta_j Phi((z - Z_j) / (sqrt(2) sigma)),  Z_0 = offset, Z_j = Z_0 + d_1 + .. + d_j
    Delta_0 = rho_1 - rho_top, Delta_j = rho_j+1 - rho_j, Delta_N = rho_bottom - rho_N

and AIC = chi2 + 2 (2N + 3). The screen reports every N's chi2 and the N with the lowest AIC,
which the dialog shows as the initial box count, and its fitted boxes seed the XLayers fit.

Why not read N off the EDP: on film17 (K 55) even 22 optimally split boxes stayed ~10x outside
the EDP's own 1-sigma band, and unrefined box profiles missed the data chi2 by thousands of
acceptance windows at every N -- the reflectivity is far more sensitive to the profile than a
z-space comparison can tell, so N has to be judged on the data.

The top interface position (offset) is held: R does not depend on a translation of the profile.
"""
import math
import numpy as np
from scipy.special import erf

from . import grid as GR
from . import parratt as P



class BoxObjective(object):
    """Residuals and their exact Jacobian for an N-box model (module docstring). Has what
    ``certify.polish`` needs (``resid``, ``jac``, ``lo``, ``hi``, ``jacobian``, ``stall``, ``q``)."""
    jacobian = 'analytic'
    stall = 0

    def __init__(self, q, r, noise, st, N, offset, L_max, E=None, per_sigma=False):
        self.q = np.asarray(q, float)
        self.r = np.asarray(r, float)
        self.noise = GR.as_noise(noise)
        self.st = st
        self.N = int(N)
        self.offset = float(offset)
        self.rt, self.rb = float(st.rho_top), float(st.rho_bottom)
        self.lam = P.lam_from_E(float(st.E if E is None else E))
        pad = 5.0 * float(st.sig_hi) + 0.5
        n = int(np.ceil((offset + L_max + 2.0 * pad) / 0.5))
        self.zs = -pad + (np.arange(n) + 0.5) * 0.5
        self._d = np.concatenate([[0.0], np.full(n, 0.5), [1.0]])
        self._beta = np.zeros(n + 2)
        self.RF = P.fresnel(self.q, self.rt, self.rb, self.lam)
        N = self.N
        self.nsig = N + 1 if per_sigma else 1          # one sigma per interface, or one for all
        dmax = max(float(L_max), 2.0)
        self.lo = np.r_[np.full(N, 1.0), np.full(N, st.rho_lo), np.full(self.nsig, st.sig_lo), -st.qoff_max]
        self.hi = np.r_[np.full(N, dmax), np.full(N, st.rho_hi), np.full(self.nsig, st.sig_hi), st.qoff_max]
        if st.qoff_max <= 0:
            self.lo[-1], self.hi[-1] = -1e-12, 1e-12
        self.ys_lo, self.ys_hi = st.ys_lo, st.ys_hi
        self.nev = 0

    def unpack(self, u):
        """(d, rho, sigma per interface (N+1), qoff)"""
        N, k = self.N, self.nsig
        s = np.asarray(u[2 * N:2 * N + k], float)
        return (np.asarray(u[:N], float), np.asarray(u[N:2 * N], float),
                np.broadcast_to(s, (N + 1,)).astype(float), float(u[2 * N + k]))

    def _steps(self, d, rho):
        Z = self.offset + np.r_[0.0, np.cumsum(d)]
        D = np.diff(np.r_[self.rt, rho, self.rb])
        return Z, D

    def profile(self, u, z=None):
        d, rho, s, _ = self.unpack(u)
        Z, D = self._steps(d, rho)
        z = self.zs if z is None else np.asarray(z, float)
        x = (z[:, None] - Z[None, :]) / (math.sqrt(2.0) * s[None, :])
        E = np.where(x >= 6.0, 1.0, np.where(x <= -6.0, -1.0, erf(np.clip(x, -6.0, 6.0))))
        return self.rt + 0.5 * ((1.0 + E) @ D)

    def _ys(self, m):
        ys = GR.profiled_yscale(m, self.r, self.noise)
        if self.ys_lo is not None:
            ys = max(ys, self.ys_lo)
        if self.ys_hi is not None:
            ys = min(ys, self.ys_hi)
        return ys

    def model(self, u):
        _, _, _, qo = self.unpack(u)
        rho = np.r_[self.rt, self.profile(u), self.rb]
        return P.parratt_fast(np.ascontiguousarray(self.q + qo), self.lam, self._d, rho, self._beta) / self.RF

    def resid(self, u):
        self.nev += 1
        m = self.model(u)
        return self.noise.w(self._ys(m) * m - self.r)

    def chi2(self, u):
        rr = self.resid(u)
        return float(rr @ rr)

    def jac(self, u):
        N = self.N
        d, rho, s, qo = self.unpack(u)
        Z, D = self._steps(d, rho)
        x = (self.zs[:, None] - Z[None, :]) / (math.sqrt(2.0) * s[None, :])
        live = np.abs(x) < 6.0
        E = np.where(x >= 6.0, 1.0, np.where(x <= -6.0, -1.0, erf(np.where(live, x, 0.0))))
        Phi = 0.5 * (1.0 + E)                                   # (ns, N+1)
        ex = np.where(live, np.exp(-x * x), 0.0)
        g = ex / (math.sqrt(2.0 * math.pi) * s[None, :])        # dPhi/dz
        rho_s = self.rt + Phi @ D
        rr = np.r_[self.rt, rho_s, self.rb]
        frozen = np.ones(len(rr), dtype=np.bool_)
        frozen[1:-1] = ~live.any(1)
        qq = np.ascontiguousarray(self.q + qo)
        R, dRr, dRq = P.parratt_grad(qq, self.lam, self._d, rr, self._beta, frozen)
        dRs = dRr[:, 1:-1]
        # d rho_s / d rho_i = Phi(interface i-1) - Phi(interface i)
        Drho = Phi[:, :-1] - Phi[:, 1:]                          # (ns, N)
        # d rho_s / d d_k = sum_{j >= k} -Delta_j g_sj (every interface below box k moves with it)
        G = -(g * D[None, :])                                     # (ns, N+1): d rho_s / d Z_j
        Dd = np.cumsum(G[:, ::-1], axis=1)[:, ::-1][:, 1:]        # sum over j >= k, k = 1..N
        # d rho_s / d sigma_j = Delta_j (-x_sj / sigma_j) exp(-x^2) / sqrt(pi); shared: summed over j
        Dsig = ex * (-x / (math.sqrt(math.pi) * s[None, :])) * D[None, :]       # (ns, N+1)
        if self.nsig == 1:
            Dsig = Dsig.sum(axis=1, keepdims=True)
        k = self.nsig
        J = np.empty((len(self.q), 2 * N + k + 1))
        J[:, :N] = dRs @ Dd
        J[:, N:2 * N] = dRs @ Drho
        J[:, 2 * N:2 * N + k] = dRs @ Dsig
        J[:, 2 * N + k] = dRq
        m = R / self.RF
        Jm = J / self.RF[:, None]
        mw, rw, Jw = self.noise.w(m), self.noise.w(self.r), self.noise.w(Jm)
        den = float(mw @ mw)
        ys_raw = float(mw @ rw / den) if den > 0 else 1.0
        ys = self._ys(m)
        dys = (rw @ Jw - 2.0 * ys_raw * (mw @ Jw)) / den if (den > 0 and ys == ys_raw) else np.zeros(J.shape[1])
        return ys * Jw + np.outer(mw, dys)


def seed(res, i, N):
    """The optimal N-box split of EDP ``res.minima[i]`` (cells read as edpfit.propose_layers):
    (d, rho, offset, n_cells)."""
    from .edpfit import cell_means, segmentations
    m = res.minima[i]
    st = res.settings
    rt, rb = st.rho_top, st.rho_bottom
    dz, sg = float(m.dz), float(m.sigma)
    cells = m.rho_cells(rt) if sg <= 0.5 * dz else cell_means(m, rt, rb, sig_hi=st.sig_hi)
    c = abs(rb - rt) or 1.0
    edge = min(0.2, 0.5 * 0.05 / c) * c
    i0, i1 = 0, len(cells)
    while i0 < i1 and abs(cells[i0] - rt) < edge:
        i0 += 1
    while i1 > i0 and abs(cells[i1 - 1] - rb) < edge:
        i1 -= 1
    seg = np.asarray(cells[i0:i1], float)
    if len(seg) == 0:
        return None
    ed = segmentations(seg, N)(N)
    d = np.array([(b - a) * dz for a, b in zip(ed[:-1], ed[1:])])
    rho = np.array([seg[a:b].mean() for a, b in zip(ed[:-1], ed[1:])])
    return d, rho, i0 * dz, len(seg)


FINE = 4                      # samples per cell for the fine-profile split (seed_fine)
BEAM = 3                      # nested starts split each of the best BEAM fits of N-1 boxes (beam search):
                              # splitting only the best one is path dependent (synthetic 3-box data:
                              # a better 1-box fit led to a 2-box fit 5x worse)


def seed_fine(res, i, N):
    """The optimal N-box split of EDP ``res.minima[i]``'s smoothed PROFILE sampled FINE times per
    cell over the film (between the first and last cells away from the bulks): box edges are not
    tied to the cell grid. On synthetic 3-box data with sigma > dz/2 the cell split missed the thin
    top box (chi2/N 89 at N = 3) where this one found it. Returns (d, rho, offset) or None."""
    from .edpfit import segmentations
    from .scan import profile_of
    s0 = seed(res, i, 1)
    if s0 is None:
        return None
    m = res.minima[i]
    dz = float(m.dz)
    off, ncell = s0[2], s0[3]
    h = dz / FINE
    z = off + (np.arange(ncell * FINE) + 0.5) * h
    p = profile_of(res, m, z)
    N = max(1, min(int(N), len(p)))
    ed = segmentations(p, N)(N)
    d = np.array([(b - a) * h for a, b in zip(ed[:-1], ed[1:])])
    rho = np.array([p[a:b].mean() for a, b in zip(ed[:-1], ed[1:])])
    return d, rho, off


def box_fit(q, r, noise, st, K, dz, qoff, sigma, d0, rho0, offset, nfev=400, per_sigma=False):
    """Refit one N-box model (N = len(d0)) to the data; ``per_sigma``: one roughness per interface
    (N+1) instead of one for all. ``sigma`` a number or N+1 values. Returns a dict with d, rho,
    sig (N+1 values), qoff, offset, chi2, aic = chi2 + 2 p (p = free numbers + yscale), yscale."""
    from .certify import polish
    N = len(d0)
    ob = BoxObjective(q, r, noise, st, N, offset, L_max=2.0 * K * dz, per_sigma=per_sigma)
    s0 = np.broadcast_to(np.asarray(sigma, float), (N + 1,))
    s0 = s0 if per_sigma else np.array([float(np.mean(s0))])
    u0 = np.clip(np.r_[d0, rho0, s0, qoff], ob.lo + 1e-9 * (ob.hi - ob.lo), ob.hi - 1e-9 * (ob.hi - ob.lo))
    res = polish(ob, u0, nfev=nfev, stall=0)
    d, rho, s, qo = ob.unpack(res.x)
    chi2 = 2.0 * float(res.cost)
    npar = len(u0) + 1
    return dict(N=N, d=d, rho=rho, sig=np.asarray(s), qoff=qo, offset=float(offset), chi2=chi2,
                aic=chi2 + 2.0 * npar, yscale=float(ob._ys(ob.model(res.x))), nfev=int(res.nfev),
                converged=bool(res.status > 0), per_sigma=bool(per_sigma))


def _starts(res, i, N, prevs, sigma0, qoff0):
    """Refit starts for N boxes: the optimal N-split of the EDP's cells and of its finely sampled
    profile (``seed_fine``), and -- from N = 2 -- the best
    (N-1)-box fit with each of its boxes split in two (nested). Measured on film17 row 2: the
    nested starts made the AIC curve monotone and were up to 6x closer to the EDP (N 20)."""
    d0, rho0, off, _ = seed(res, i, N)
    out = [(d0, rho0, np.full(N + 1, float(sigma0)), qoff0, off)]
    fs = seed_fine(res, i, N)
    if fs is not None:
        out.append((fs[0], fs[1], np.full(N + 1, float(sigma0)), qoff0, fs[2]))
    for prev in (prevs or []):
        for k in range(N - 1):
            d = np.r_[prev['d'][:k], prev['d'][k] / 2.0, prev['d'][k] / 2.0, prev['d'][k + 1:]]
            rho = np.r_[prev['rho'][:k], prev['rho'][k] - 0.02, prev['rho'][k] + 0.02, prev['rho'][k + 1:]]
            sg = np.asarray(prev['sig'], float)
            sg = np.r_[sg[:k + 1], np.mean(sg[k:k + 2]), sg[k + 1:]]      # the new interface inside box k
            out.append((d, rho, sg, prev['qoff'], prev['offset']))
    return out


def _merges(f):
    """(d, rho, sigma) starts with N-1 boxes from the N-box fit ``f``: each pair of neighbouring
    boxes merged (thickness-weighted density; the interface between them dropped)."""
    d, rho, sg = np.asarray(f['d'], float), np.asarray(f['rho'], float), np.asarray(f['sig'], float)
    out = []
    for k in range(len(d) - 1):
        w = d[k] + d[k + 1]
        out.append((np.r_[d[:k], w, d[k + 2:]],
                     np.r_[rho[:k], (rho[k] * d[k] + rho[k + 1] * d[k + 1]) / w, rho[k + 2:]],
                     np.r_[sg[:k + 1], sg[k + 2:]]))
    return out


def screen_many(res, indices, n_max=None, pool=None, progress=None, cancel=None, per_sigma=False):
    """Box screens of several EDPs at once (module docstring): for N = 1..n_max every EDP's starts
    (``_starts``) go to the pool as ONE batch, the best refit per EDP is kept as that N's fit and
    seeds N+1. Returns {minimum index: screen dict} (see ``screen``). ``n_max`` None = K/2.5 per
    EDP (and never more boxes than the EDP has cells)."""
    from . import scan as SC
    st = res.settings
    noise = SC.noise_of(res)
    q, r = np.asarray(res.q, float), np.asarray(res.r, float)
    info = {}
    for i in indices:
        m = res.minima[i]
        s0 = seed(res, i, 1)
        nmx = max(1, int(m.K / 2.5)) if n_max is None else max(1, int(n_max))
        info[i] = dict(best=0, fits={}, beam={}, n_max=0 if s0 is None else min(nmx, s0[3]),
                       edp_chi2=float(m.chi2), edp_aic=float(res.aic(m)))
    top = max([v['n_max'] for v in info.values()] + [0])
    for N in range(1, top + 1):
        if cancel is not None and cancel():
            break
        args, owner = [], []
        for i, sc in info.items():
            if N > sc['n_max']:
                continue
            m = res.minima[i]
            for d, rho, sg, qo, off in _starts(res, i, N, sc['beam'].get(N - 1), float(m.sigma), float(m.qoff)):
                args.append((q, r, noise, st, int(m.K), float(m.dz), float(qo), np.asarray(sg, float), d, rho, off,
                             400, bool(per_sigma)))
                owner.append(i)
        if not args:
            break
        if pool is not None:
            out = pool.map('boxfit', args, box_fit)
        else:
            out = [box_fit(*a) for a in args]
        got = {}
        for i, o in zip(owner, out):
            got.setdefault(i, []).append(o)
        for i, lst in got.items():
            lst.sort(key=lambda o: o['aic'])
            info[i]['fits'][N] = lst[0]
            info[i]['beam'][N] = lst[:BEAM]
        if progress is not None:
            progress(N, 2 * top - 1)
    # backward pass: N boxes from the (N+1)-box fit with two neighbours merged. Splitting only
    # refines; a thick box the forward pass cut in two (synthetic 3-box data: found as 4 boxes,
    # chi2/N 0.70, while every 3-box start ended at 89) is recovered by merging them.
    for N in range(top - 1, 0, -1):
        if cancel is not None and cancel():
            break
        args, owner = [], []
        for i, sc in info.items():
            up = sc['fits'].get(N + 1)
            if up is None or N not in sc['fits']:
                continue
            m = res.minima[i]
            for d, rho, sg in _merges(up):
                args.append((q, r, noise, st, int(m.K), float(m.dz), float(up['qoff']), sg, d, rho, float(up['offset']),
                             400, bool(per_sigma)))
                owner.append(i)
        if not args:
            continue
        out = pool.map('boxfit', args, box_fit) if pool is not None else [box_fit(*a) for a in args]
        for i, o in zip(owner, out):
            if o['aic'] < info[i]['fits'][N]['aic']:
                info[i]['fits'][N] = o
        if progress is not None:
            progress(top + (top - N), 2 * top - 1)
    # final pass: chi2 must not rise with N (an N-box model contains the N-1-box one with a box cut
    # in two). Where it does, refit N from the UNPERTURBED splits of the N-1 fit, which start
    # exactly at that fit, so the local polish can only go down from it.
    for N in range(2, top + 1):
        if cancel is not None and cancel():
            break
        args, owner = [], []
        for i, sc in info.items():
            lo_, hi_ = sc['fits'].get(N - 1), sc['fits'].get(N)
            if lo_ is None or hi_ is None or hi_['chi2'] <= lo_['chi2']:
                continue
            m = res.minima[i]
            d, rho, sg = np.asarray(lo_['d'], float), np.asarray(lo_['rho'], float), np.asarray(lo_['sig'], float)
            for k in range(N - 1):
                args.append((q, r, noise, st, int(m.K), float(m.dz), float(lo_['qoff']),
                             np.r_[sg[:k + 1], np.mean(sg[k:k + 2]), sg[k + 1:]],
                             np.r_[d[:k], d[k] / 2.0, d[k] / 2.0, d[k + 1:]],
                             np.r_[rho[:k], rho[k], rho[k], rho[k + 1:]], float(lo_['offset']), 400, bool(per_sigma)))
                owner.append(i)
        if not args:
            continue
        out = pool.map('boxfit', args, box_fit) if pool is not None else [box_fit(*a) for a in args]
        for i, o in zip(owner, out):
            if o['chi2'] < info[i]['fits'][N]['chi2']:
                info[i]['fits'][N] = o
    for sc in info.values():
        sc.pop('beam', None)
        if sc['fits']:
            sc['best'] = int(min(sc['fits'], key=lambda n: sc['fits'][n]['aic']))
    return info


def screen(res, i, n_max=None, pool=None, progress=None, per_sigma=False):
    """The box screen of one EDP: dict(best = the N with the lowest AIC, fits = {N: box_fit dict},
    n_max, edp_chi2, edp_aic). See ``screen_many``."""
    return screen_many(res, [i], n_max=n_max, pool=pool, progress=progress, per_sigma=per_sigma)[i]
