"""The resolution-limited grid, its smooth Parratt forward model, and the kinematic a-fit.

Smoothness by construction (the certification needs it):

* the parameter lattice is FIXED -- K cells of width dz between K+1 step positions
  ``z_k = k*dz``; the free parameters are the cell densities, one global sigma and qoff;
* the Parratt slicing is FIXED -- 0.5 A slabs over a z-range set by K*dz and the sigma
  UPPER bound, never by the current sigma, so every slab density is an analytic erf sum;
* there is no clipping of negative densities (XLayers' ``max(rho, 0)``); positivity is a
  bound, and a minimum on a bound is labelled ``-BOUND``.

Kinematic identity used by :func:`afit` (Born, R/R_F normalisation, global roughness):

    data(q) = yscale * exp(-q'^2 sigma^2) * A(q') / drho^2 * R_F(q')/R_F(q),  q' = q + qoff
    A(q)    = a_0 + 2 sum_{k=1..K} a_k cos(q k dz),   a_k = sum_j g_j g_{j+k}

so at fixed (K, sigma, qoff) the model is LINEAR in c = yscale * a. Realisability
(A >= 0 for every q, Fejer-Riesz) is a set of linear inequalities on c, imposed on a dense
grid of omega = q*dz in [0, pi] (the whole period of the cosine polynomial).
"""
import math
import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import erf
from scipy.signal import find_peaks

from . import parratt as P


class Grid(object):
    """Fixed lattice + fixed fine slicing. ``g`` has K+1 entries, ``cells`` K."""

    def __init__(self, K, dz, rho_top, rho_bottom, sig_hi=8.0, slab=0.5, E=10.0):
        self.K = int(K)
        self.dz = float(dz)
        self.rt = float(rho_top)
        self.rb = float(rho_bottom)
        self.E = float(E)
        self.lam = P.lam_from_E(self.E)
        self.sig_hi = float(sig_hi)
        self.slab = float(slab)
        self.zpos = np.arange(self.K + 1) * self.dz
        pad = 5.0 * self.sig_hi + self.slab
        n = int(np.ceil((self.K * self.dz + 2.0 * pad) / self.slab))
        self.zs = -pad + (np.arange(n) + 0.5) * self.slab
        self._d = np.concatenate([[0.0], np.full(n, self.slab), [1.0]])
        self._beta = np.zeros(n + 2)

    # -- conversions --------------------------------------------------------------
    @property
    def contrast(self):
        return self.rb - self.rt

    def g_from_cells(self, cells):
        return np.diff(np.concatenate([[self.rt], np.asarray(cells, float), [self.rb]]))

    def cells_from_g(self, g):
        return self.rt + np.cumsum(np.asarray(g, float))[:-1]

    # -- profile and forward models ---------------------------------------------------
    def profile(self, g, sigma, z=None):
        z = self.zs if z is None else np.asarray(z, float)
        x = (z[:, None] - self.zpos[None, :]) / (math.sqrt(2.0) * float(sigma))
        return self.rt + 0.5 * ((1.0 + erf(x)) * np.asarray(g, float)[None, :]).sum(1)

    def parratt_rrf(self, q, g, sigma, qoff=0.0):
        """data(q) = R(q+qoff) / R_F(q) -- the XLayers / ``qoff_factor`` convention. Evaluated with
        the fast kernel (``parratt.parratt_fast`` + ``slab_profile``); ``parratt_rrf_ref`` is the
        same model through the verbatim XLayers recursion and ``profile``."""
        rho = np.empty(len(self.zs) + 2)
        rho[0], rho[-1] = self.rt, self.rb
        rho[1:-1] = P.slab_profile(self.zs, self.zpos, np.ascontiguousarray(g, dtype=float), float(sigma), self.rt)
        qq = np.ascontiguousarray(np.asarray(q, float) + qoff)
        return P.parratt_fast(qq, self.lam, self._d, rho, self._beta) / \
            P.fresnel(q, self.rt, self.rb, self.lam)

    def parratt_rrf_jac(self, q, g, sigma, qoff=0.0):
        """``parratt_rrf`` and its exact Jacobian in the objective's coordinates
        u = [cells (K), sigma, qoff]: returns ``(m, J)``, J of shape (len(q), K+2).

        Chain rule through the slab densities rho_s = rt + 0.5 sum_k (1 + erf(x_sk)) g_k,
        x_sk = (z_s - z_k)/(sqrt(2) sigma), with the same saturation as ``slab_profile``
        (erf = +-1 exactly where |x| >= 6, so those terms carry no derivative):
        d rho_s / d cell_j = 0.5 (erf(x_sj) - erf(x_s,j+1)) (cell j raises g_j, lowers g_j+1);
        d rho_s / d sigma = -sum_k g_k exp(-x_sk^2) x_sk / (sqrt(pi) sigma). A slab with every
        |x| >= 6 is frozen (density independent of u), the flag ``parratt_grad`` merges on.
        qoff shifts q: dm/dqoff = (dR/dq)(q + qoff) / R_F(q)."""
        g = np.asarray(g, float)
        s = float(sigma)
        x = (self.zs[:, None] - self.zpos[None, :]) / (math.sqrt(2.0) * s)
        live = np.abs(x) < 6.0
        E = np.where(x >= 6.0, 1.0, np.where(x <= -6.0, -1.0, erf(np.where(live, x, 0.0))))
        rho = np.empty(len(self.zs) + 2)
        rho[0], rho[-1] = self.rt, self.rb
        rho[1:-1] = self.rt + 0.5 * ((1.0 + E) @ g)
        frozen = np.ones(len(rho), dtype=np.bool_)
        frozen[1:-1] = ~live.any(1)
        q = np.asarray(q, float)
        qq = np.ascontiguousarray(q + qoff)
        R, dRr, dRq = P.parratt_grad(qq, self.lam, self._d, rho, self._beta, frozen)
        dRs = dRr[:, 1:-1]
        gauss = np.where(live, np.exp(-x * x), 0.0) * (-x / (math.sqrt(math.pi) * s))
        J = np.empty((len(q), self.K + 2))
        J[:, :self.K] = dRs @ (0.5 * (E[:, :-1] - E[:, 1:]))
        J[:, self.K] = dRs @ (gauss @ g)
        J[:, self.K + 1] = dRq
        RF = P.fresnel(q, self.rt, self.rb, self.lam)
        return R / RF, J / RF[:, None]

    def parratt_rrf_ref(self, q, g, sigma, qoff=0.0):
        rho = np.concatenate([[self.rt], self.profile(g, sigma), [self.rb]])
        qq = np.ascontiguousarray(np.asarray(q, float) + qoff)
        return P.parratt_numba(qq, self.lam, self._d, rho, self._beta) / \
            P.fresnel(q, self.rt, self.rb, self.lam)

    def kin_rrf(self, q, g, sigma, qoff=0.0):
        q = np.asarray(q, float)
        qq = q + qoff
        F = (np.asarray(g, float)[None, :] * np.exp(1j * np.outer(qq, self.zpos))).sum(1) / self.contrast
        k = np.abs(F) ** 2 * np.exp(-qq ** 2 * float(sigma) ** 2)
        if qoff:
            k = k * P.fresnel(qq, self.rt, self.rb, self.lam) / P.fresnel(q, self.rt, self.rb, self.lam)
        return k


class Noise(object):
    """The error model of the fitted points: independent errors ``e``, or a full
    covariance ``C`` (an LSS_Reader2 sidecar assembled on these points). Every residual
    the package forms goes through :meth:`w`: v / e, or L^-1 v with C = L L^T. Because the
    whitening is linear, the kinematic a-fit stays a convex weighted least squares and the
    Parratt objective stays smooth, so certification is unchanged."""

    def __init__(self, e=None, C=None):
        if C is not None:
            C = np.asarray(C, float)
            C = 0.5 * (C + C.T)
            self.C = C
            self.L, self.jitter = _cholesky(C)
            self.e = np.sqrt(np.diag(C))
        else:
            self.C = None
            self.L = None
            self.jitter = 0.0
            self.e = np.asarray(e, float)

    @property
    def correlated(self):
        return self.L is not None

    def w(self, v):
        v = np.asarray(v, float)
        if self.L is None:
            return v / (self.e if v.ndim == 1 else self.e[:, None])
        from scipy.linalg import solve_triangular
        return solve_triangular(self.L, v, lower=True, check_finite=False)


def _cholesky(C):
    """Lower Cholesky factor; a small diagonal jitter if C is numerically indefinite."""
    try:
        return np.linalg.cholesky(C), 0.0
    except np.linalg.LinAlgError:
        d = float(np.mean(np.diag(C)))
        for k in range(-12, -2):
            jit = d * 10.0 ** k
            try:
                return np.linalg.cholesky(C + jit * np.eye(len(C))), jit
            except np.linalg.LinAlgError:
                continue
        raise


def as_noise(e):
    return e if isinstance(e, Noise) else Noise(e=e)


def profiled_yscale(m, r, e):
    nz = as_noise(e)
    mw, rw = nz.w(m), nz.w(r)
    den = float(mw @ mw)
    return float(mw @ rw / den) if den > 0 else 1.0


# ------------------------------------------------------------------ Patterson ---
def patterson_span(q, r, e):
    """Patterson of R/R_F and its outermost resolved peak (the vendored rule)."""
    from fastscan import _xrr_vendor as V
    e = as_noise(e).e
    qu, ru, eu, dq = V.precondition(np.asarray(q, float), np.asarray(r, float), np.asarray(e, float))
    z, G, dzp, taper = V.patterson(qu, ru, dq, beta=6.0)
    Gerr = V.patterson_error(qu, eu, dq, taper, len(z), dzp)
    pos = z > 5.0
    Ga = np.abs(G)
    pk, _ = find_peaks(Ga[pos], height=0.05 * Ga[pos].max())
    zpk = z[pos][pk]
    span = float(zpk.max()) if len(zpk) else 30.0
    return dict(z=z, G=G, Gerr=Gerr, zpk=zpk, hpk=G[pos][pk], span=span,
                faint_outer=bool(len(zpk) and abs(G[pos][pk][-1]) < 0.15 * Ga[pos].max()))


# ------------------------------------------------------------------ the a-fit ----
def kin_design(q, grid, sigma, qoff):
    q = np.asarray(q, float)
    qq = q + qoff
    env = np.exp(-qq ** 2 * float(sigma) ** 2) / grid.contrast ** 2
    if qoff:
        env = env * P.fresnel(qq, grid.rt, grid.rb, grid.lam) / P.fresnel(q, grid.rt, grid.rb, grid.lam)
    X = 2.0 * np.cos(np.outer(qq, np.arange(grid.K + 1) * grid.dz))
    X[:, 0] = 1.0
    return X * env[:, None]


_TRIG = {}


def trig_rows(K, n=721):
    key = (K, n)
    if key not in _TRIG:
        w = np.linspace(0.0, np.pi, n)
        T = 2.0 * np.cos(np.outer(w, np.arange(K + 1)))
        T[:, 0] = 1.0
        _TRIG[key] = T
    return _TRIG[key]


BAND_POINTS = 40


def unmeasured_band(qmax, dz, n=BAND_POINTS):
    """q points of the band the grid can carry but the data do not cover: (q_max, pi/dz]."""
    top = np.pi / dz
    if top <= qmax * (1 + 1e-9):
        return np.zeros(0)
    return np.linspace(qmax, top, n + 1)[1:]


def _lsi(E, f, G):
    """min ||E x - f|| subject to G x >= 0, exactly (Lawson & Hanson, ch. 23: LSI -> LDP -> NNLS).

    Columns of E are scaled and E is factored by SVD, so the transformed constraint matrix
    stays usable at the a-fit's condition numbers (1e7 and more). Finite and deterministic
    (an active-set method): the replacement for SLSQP, which failed on most constrained
    a-fits -- measured 2026-12-14 on hTIM3_A2 (K 16, sigma 5 +- 1e-8): SLSQP returned chi2
    60.7 once and 4280-10029 otherwise, so the kinematic shortlist, the K probe and the
    (sigma, qoff) basins depended on rounding (and on the BLAS thread count). Returns None
    only if NNLS reports an infeasible LDP, which cannot happen for these homogeneous
    constraints (x = 0 is feasible)."""
    s = np.linalg.norm(E, axis=0)
    s[s == 0] = 1.0
    U, S, Vt = np.linalg.svd(E / s, full_matrices=False)
    keep = S > S[0] * 1e-13
    U, S, Vt = U[:, keep], S[keep], Vt[keep]
    f1 = U.T @ f
    Gt = ((G / s) @ Vt.T) / S
    ht = -Gt @ f1
    Eh = np.vstack([Gt.T, ht[None, :]])
    fh = np.zeros(Eh.shape[0])
    fh[-1] = 1.0
    u, _ = nnls(Eh, fh, maxiter=50 * Eh.shape[1])
    rr = Eh @ u - fh
    if abs(rr[-1]) < 1e-14:
        return None
    z = -rr[:-1] / rr[-1]
    return (Vt.T @ ((z + f1) / S)) / s


def afit(q, r, e, grid, sigma, qoff, eps_rel=1e-6, bandlimit=0.0):
    """Positivity-constrained WLS for c = yscale*a at fixed (K, sigma, qoff).

    Convex: the unconstrained solution is used when it is already realisable, otherwise
    the exact constrained least squares (:func:`_lsi`) with A(omega) >= eps_rel * A(0).
    Returns a dict; ``ok`` is False when no positive-scale solution exists.

    The band-limit penalty is NOT applied here. Tried 2026-12-11 as a linear term in c (it
    is linear in the autocorrelation): with a strong term SLSQP returned infeasible points
    (negative "penalties" at large K), so the kinematic stage stays penalty-free and the
    penalty lives in the Parratt objective (``certify.Objective``), where it is a sum of
    squares. ``bandlimit`` is accepted and ignored for call compatibility.
    """
    q = np.asarray(q, float); r = np.asarray(r, float)
    nz = as_noise(e)
    X = kin_design(q, grid, sigma, qoff)
    Xw = nz.w(X)
    rw = nz.w(r)
    H = Xw.T @ Xw
    f = Xw.T @ rw
    b = np.zeros(grid.K + 1)
    c, *_ = np.linalg.lstsq(Xw, rw, rcond=None)
    T = trig_rows(grid.K)
    t0 = T[0]
    feas = bool(np.min(T @ c) >= eps_rel * (t0 @ c))
    qp = None
    if not feas:
        A = T - eps_rel * t0[None, :]
        fb = f - 0.5 * b
        x = _lsi(Xw, rw, A)
        how = 'lsi'
        if x is None:                       # not expected (homogeneous constraints); keep a fallback
            res = minimize(lambda x: 0.5 * x @ H @ x - fb @ x, c, jac=lambda x: H @ x - fb,
                           constraints=[dict(type='ineq', fun=lambda x: A @ x, jac=lambda x: A)],
                           method='SLSQP', options=dict(maxiter=500, ftol=1e-14))
            x, how = res.x, 'slsqp'
        c = x
        g_kkt = H @ c - fb
        qp = dict(success=True, message=how, nit=0,
                  min_constraint=float(np.min(A @ c)), grad_norm=float(np.linalg.norm(g_kkt)))
    resid = nz.w(X @ c - r)
    chi2 = float(resid @ resid)
    pen = float(b @ c)
    ys = float(t0 @ c) / grid.contrast ** 2
    sv = np.linalg.svd(Xw, compute_uv=False)
    base = dict(c=c, yscale=ys, chi2=chi2, chi2n=chi2 / len(q), penalty=pen, obj=chi2 + pen,
                feasible_unconstrained=feas, qp=qp,
                sigma=float(sigma), qoff=float(qoff), K=grid.K, cond=float(sv[0] / sv[-1]))
    if not np.isfinite(ys) or ys <= 0:
        base.update(a=None, minA=np.nan, ok=False)
        return base
    a = c / ys
    base.update(a=a, minA=float(np.min(T @ a)), ok=True)
    return base


def _local_minima_2d(M):
    out = []
    n, m = M.shape
    for i in range(n):
        for j in range(m):
            v = M[i, j]
            if not np.isfinite(v):
                continue
            nb = [M[a, b] for a in range(max(0, i - 1), min(n, i + 2))
                  for b in range(max(0, j - 1), min(m, j + 2)) if (a, b) != (i, j)]
            if all(v <= x for x in nb):
                out.append((i, j))
    return out


def afit_basins(q, r, e, grid, sig_b, qoff_b, n_sig=29, n_qoff=5, bandlimit=0.0, starts=(), checkpoint=None):
    """Profile the a-fit chi2 over (sigma, qoff): grid scan, local minima, bounded polish.

    ``starts``: extra (sigma, qoff) polish starts -- the scan passes the previous K's
    solutions, because a (K+1)-cell grid contains every K-cell profile (one more zero
    step), so its optimum can be no worse; seeding from them makes that hold in practice.
    The polish works in unit-scaled (sigma, qoff) coordinates: the two differ by ~1e3 in
    scale, which a finite-difference gradient in raw units handles badly.

    ``checkpoint(done, total, phase)``: progress and cancellation hook, called before every
    a-fit; ``phase`` is 'grid' (the (sigma, qoff) grid scan) or 'basins' (the polish starts).

    Each returned dict is one kinematic (Axis-2) solution at this K."""
    chk = checkpoint if checkpoint is not None else (lambda done, total, phase: None)
    sig_grid = np.linspace(sig_b[0], sig_b[1], n_sig)
    has_q = qoff_b[1] > qoff_b[0]
    qoff_grid = np.linspace(qoff_b[0], qoff_b[1], n_qoff) if has_q else np.array([qoff_b[0]])
    M = np.full((len(sig_grid), len(qoff_grid)), np.inf)
    for i, s in enumerate(sig_grid):
        for j, qo in enumerate(qoff_grid):
            chk(i * len(qoff_grid) + j, M.size, 'grid')
            d = afit(q, r, e, grid, s, qo, bandlimit=bandlimit)
            if d['ok']:
                M[i, j] = d['obj']

    s0, s1 = float(sig_b[0]), float(sig_b[1])
    q0, q1 = float(qoff_b[0]), float(qoff_b[1])

    def unpack(x):
        s = s0 + float(x[0]) * (s1 - s0)
        qo = q0 + float(x[1]) * (q1 - q0) if has_q else qoff_grid[0]
        return s, qo

    at = [0, 1]                               # (current polish start, number of starts)

    def f(x):
        chk(at[0], at[1], 'basins')
        d = afit(q, r, e, grid, *unpack(x), bandlimit=bandlimit)
        return d['obj'] if d['ok'] else 1e30

    # starts: the 2-D grid's local minima, plus the local minima in sigma of the chi2 profiled
    # over qoff -- two sigma basins 0.5 A apart with a 0.1 chi2 barrier (hTIM3_A2, K 16) are
    # otherwise one 2-D grid minimum, and which basin its polish reaches depends on rounding
    ij = set(_local_minima_2d(M))
    prof = M.min(axis=1)
    jbest = M.argmin(axis=1)
    for i in range(len(sig_grid)):
        if np.isfinite(prof[i]) and all(prof[i] <= prof[k] for k in (i - 1, i + 1) if 0 <= k < len(sig_grid)):
            ij.add((i, int(jbest[i])))
    pts = [(sig_grid[i], qoff_grid[j]) for (i, j) in sorted(ij)]
    pts += [(float(np.clip(s, s0, s1)), float(np.clip(qo, q0, q1))) for s, qo in starts]
    sols = []
    at[1] = len(pts)
    for n_pt, (s, qo) in enumerate(pts):
        at[0] = n_pt
        x0 = [(s - s0) / (s1 - s0)] + ([(qo - q0) / (q1 - q0)] if has_q else [])
        res = minimize(f, x0, method='L-BFGS-B', bounds=[(0.0, 1.0)] * len(x0),
                       options=dict(ftol=1e-13, gtol=1e-9, eps=1e-7))
        s, qo = unpack(res.x)
        if f(x0) < res.fun:                 # never return worse than the start
            s, qo = unpack(x0)
        d = afit(q, r, e, grid, s, qo, bandlimit=bandlimit)
        if d['ok']:
            d['sigma_railed'] = bool(min(s - sig_b[0], sig_b[1] - s) < 1e-3 * (sig_b[1] - sig_b[0]))
            sols.append(d)
    # identity in a-space at this K (homometric members share a)
    # At fixed (sigma, qoff) the a-fit is convex with one optimum, so two solutions at the same
    # (sigma, qoff) are the same basin; two polishes of one basin stop a few 1e-3 A apart in
    # sigma on these flat valleys, and their a differ by more than a tight a-space tolerance.
    qspan = max(q1 - q0, 1e-12)
    uniq = []
    for d in sorted(sols, key=lambda d: d['obj']):
        if not any(abs(u['sigma'] - d['sigma']) < 0.02 and abs(u['qoff'] - d['qoff']) < 0.01 * qspan
                   and abs(u['obj'] - d['obj']) < 1e-3 * max(1.0, abs(u['obj'])) for u in uniq):
            uniq.append(d)
    return uniq
