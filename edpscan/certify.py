"""The smooth grid objective, polish, and curvature certification.

Certification uses the FULL Hessian of the profiled chi2 by central finite differences
(two step sizes, Richardson-style agreement recorded), never Gauss-Newton J^T J: J^T J is
positive semi-definite by construction and cannot see a saddle. The Hessian is taken in
the unit-cube metric (scale invariant) and classified by ``fastscan.modes.classify`` on the
coordinates not railed at a bound. Convergence is the Newton decrement
0.5 g^T H^-1 g -- the predicted chi2 drop still available -- not a raw gradient norm,
compared with DECREMENT_TOL * max(1, chi2/nu).

Step size: the objective is very stiff in the cell densities (unit-cube curvature ~1e7
on real data), so the stencil is 1e-5 of each bound span. 1e-3 was measured to put
cubic error into the gradient and make converged points look unconverged.

Stall stop (2026-12-17): at large K the polish creeps along flat directions until its
4000-iteration cap. On the DPPC fixture at K=36 it was within 0.006 of its final chi2 after
30 % of its 267 s, and certified as converged there. ``polish`` therefore watches chi2 per
iteration: once it has fallen by less than the decrement tolerance over ``stall`` iterations it
runs the certificate, and stops if that already says converged (otherwise it carries on and
checks again after another ``stall`` iterations). A Gauss-Newton (J^T J) decrement cannot
stand in for the certificate: it stayed at 0.03..2 to the very end on the same polishes
(saddle endpoints near the bounds), where the full-Hessian decrement was 1e-6.

Analytic Jacobian (2026-12-18): the polish's Jacobian is ``Objective.jac`` -- exact derivatives
of every residual: the Parratt part by an adjoint pass through the recursion
(``parratt.parratt_grad``) chained through the erf slab densities (``Grid.parratt_rrf_jac``),
the profiled scale by its quotient rule (constant when clipped at a scale bound), and both
penalties in closed form. It replaced scipy's 2-point differences, which cost n + 1 residual
evaluations per iteration (~97 % of a polish). Agreement with Richardson-extrapolated central
differences: ~1e-10 relative. ``jacobian='fd'`` (Settings.polish_jacobian) restores the old
Jacobian, and the old certificate with it.

Certificate from the exact gradient (2026-12-18): with the analytic Jacobian the certificate's
Hessian is the difference of the exact gradient 2 J^T r (``_hessian_from_gradient``), not second
differences of chi2. That is 4n gradient evaluations instead of ~2n^2 chi2 values, and the
second differences' rounding error (~eps chi2 / h^2, the reason for the step-size compromise
above) is gone: what is left is O(h^2) truncation, removed to O(h^4) by combining both steps.
The gradient in the decrement and the KKT slopes of railed coordinates are exact.
"""
import numpy as np
from scipy.optimize import least_squares, OptimizeResult
from scipy.optimize._numdiff import approx_derivative

from .grid import profiled_yscale, as_noise

REL_STEP = 1e-5
DECREMENT_TOL = 1e-3          # chi2 units
STALL_ITERS = 100             # polish: check the certificate after this many iterations without
                              # a chi2 drop of the decrement tolerance (0 = run to the tolerances)
JACOBIANS = ('analytic', 'fd')
JACOBIAN = 'analytic'         # polish Jacobian: Objective.jac, or scipy's 2-point differences


def decrement_tol(obj, chi2, n):
    """The certificate's convergence tolerance: DECREMENT_TOL in units of max(1, chi2/nu)."""
    nq = len(getattr(obj, 'q', ()))
    return DECREMENT_TOL * (max(1.0, chi2 / max(nq - n, 1)) if nq else 1.0)


class _Stalled(Exception):
    def __init__(self, x, f, cert):
        Exception.__init__(self, 'stalled and certified')
        self.x, self.f, self.cert = x, f, cert


class Objective(object):
    """Profiled (yscale) Parratt chi2 over u = [cell rho (K), sigma, qoff], plus the optional
    band-limit penalty lambda * N * mean(kinematic R/R_F over (q_max, pi/dz]) as extra
    residuals (linear in the steps, so the objective stays smooth and certifiable), and the
    optional curvature penalty lambda_c * N * roughness, roughness = int rho''(z)^2 dz over that of
    one interface of the same contrast blurred at the data resolution 1/q_max (1 = as curved as a
    single resolution-limited interface). rho'' of the erf profile is analytic and linear in the
    steps, so this term is smooth too. Both penalties depend on the profile only through its power
    spectrum |F(k)|^2, which exact homometric partners share: they cannot prefer one exact partner
    over another (measured: spread 6e-16 across a 64-member family).
    ``chi2`` is the TOTAL (what is minimised and certified); ``chi2_data`` the data part."""

    def __init__(self, q, r, e, grid, lo, hi, bandlimit=0.0, ys_bounds=(None, None), checkpoint=None,
                 curvature=0.0, stall=STALL_ITERS, jacobian=JACOBIAN):
        from .grid import unmeasured_band
        self.stall = int(stall or 0)        # polish stall stop (see the module docstring); 0 = off
        if jacobian not in JACOBIANS:
            raise ValueError('jacobian must be one of %s, not %r' % (JACOBIANS, jacobian))
        self.jacobian = jacobian            # the polish's Jacobian: 'analytic' (jac) or 'fd' (2-point)
        self.njev = 0
        # checkpoint(): called on every residual evaluation; the scan passes one that raises
        # Cancelled, so Cancel acts inside a long polish or certificate, not only between them
        self.checkpoint = checkpoint
        self.q = np.asarray(q, float)
        self.r = np.asarray(r, float)
        self.noise = as_noise(e)
        self.e = self.noise.e
        self.grid = grid
        self.lo = np.asarray(lo, float)
        self.hi = np.asarray(hi, float)
        self.nev = 0
        self.bandlimit = float(bandlimit)
        # Scale bounds (v2, 2026-12-15): the profiled scale is clipped to [ys_lo, ys_hi]. A free scale
        # runs away on grids that are too small (1.24-1.37 measured) and keeps AIC falling with K
        # (Tim4_F2: to K 19 at 0.87), so the model-order test needs it bounded. None = free on that side.
        self.ys_lo, self.ys_hi = ys_bounds
        # the certificate's scale branch (``scale_branch``): None = clipped to the bounds (what is
        # minimised), 'free' = the unclipped profiled scale, a number = the scale held there
        self.scale_branch = None
        self.qu = unmeasured_band(self.q.max(), grid.dz) if self.bandlimit > 0 else np.zeros(0)
        if len(self.qu):
            self._Eu = np.exp(1j * np.outer(self.qu, grid.zpos))
            self._wu = np.sqrt(self.bandlimit * len(self.q) / len(self.qu))
        # curvature: rho'' on a z grid covering every step +- 5 sigma_max
        self.curvature = float(curvature)
        zp = np.asarray(grid.zpos, float)
        smax = float(self.hi[grid.K]) if len(self.hi) > grid.K else 8.0
        self._hc = min(grid.dz / 4.0, 0.5)
        self._zc = np.arange(zp.min() - 5 * smax, zp.max() + 5 * smax + self._hc, self._hc)
        self._Xc = self._zc[:, None] - zp[None, :]
        s_res = 1.0 / float(self.q.max())
        self._Rref = abs(grid.contrast) ** 2 / (4.0 * np.sqrt(np.pi) * s_res ** 3)

    def _curv(self, u):
        """rho''(z) on the curvature grid."""
        g, s, _ = self.unpack(u)
        X = self._Xc
        return (np.exp(-0.5 * (X / s) ** 2) / (np.sqrt(2 * np.pi) * s) * (-X / s ** 2)) @ g

    def roughness(self, u):
        """int rho''^2 dz / (contrast^2 / (4 sqrt(pi) sigma_res^3)), sigma_res = 1/q_max."""
        v = self._curv(u)
        return float(v @ v) * self._hc / self._Rref

    @property
    def n(self):
        return len(self.lo)

    def unpack(self, u):
        K = self.grid.K
        return self.grid.g_from_cells(u[:K]), float(u[K]), float(u[K + 1])

    def model(self, u):
        g, s, qo = self.unpack(u)
        return self.grid.parratt_rrf(self.q, g, s, qo)

    def _penalty_resid(self, u, ys):
        g, s, _ = self.unpack(u)
        G = self._Eu @ g
        amp = self._wu * np.sqrt(max(ys, 0.0)) * np.exp(-0.5 * self.qu ** 2 * s ** 2) / abs(self.grid.contrast)
        return np.concatenate([amp * G.real, amp * G.imag])

    def resid(self, u):
        self.nev += 1
        if self.checkpoint is not None:
            self.checkpoint()
        m = self.model(u)
        ys = self._ys(m)
        rd = self.noise.w(ys * m - self.r)
        parts = [rd]
        if len(self.qu):
            parts.append(self._penalty_resid(u, ys))
        if self.curvature > 0:
            parts.append(np.sqrt(self.curvature * len(self.q) * self._hc / self._Rref) * self._curv(u))
        return np.concatenate(parts) if len(parts) > 1 else rd

    def jac(self, u):
        """Exact Jacobian of ``resid`` (module docstring, "Analytic Jacobian")."""
        self.njev += 1
        if self.checkpoint is not None:
            self.checkpoint()
        u = np.asarray(u, float)
        K = self.grid.K
        n = K + 2
        g, s, qo = self.unpack(u)
        m, Jm = self.grid.parratt_rrf_jac(self.q, g, s, qo)
        # profiled scale: ys = (mw.rw)/(mw.mw), clipped; a clipped scale is constant
        mw, rw, Jw = self.noise.w(m), self.noise.w(self.r), self.noise.w(Jm)
        den = float(mw @ mw)
        ys_raw = float(mw @ rw / den) if den > 0 else 1.0
        ys = self._ys(m)
        b = self.scale_branch
        free = den > 0 and (b == 'free' or (b is None and ys == ys_raw))
        dys = (rw @ Jw - 2.0 * ys_raw * (mw @ Jw)) / den if free else np.zeros(n)
        parts = [ys * Jw + np.outer(mw, dys)]
        D = np.zeros((K + 1, K))                    # dg/dcell: cell j raises g_j and lowers g_j+1
        D[np.arange(K), np.arange(K)] = 1.0
        D[np.arange(1, K + 1), np.arange(K)] = -1.0
        if len(self.qu):
            G = self._Eu @ g
            base = self._wu * np.exp(-0.5 * self.qu ** 2 * s ** 2) / abs(self.grid.contrast)
            sy = np.sqrt(max(ys, 0.0))
            Jt = np.zeros((len(self.qu), n), complex)
            Jt[:, :K] = (base * sy)[:, None] * (self._Eu @ D)
            Jt[:, K] = base * sy * (-self.qu ** 2 * s) * G
            if sy > 0:
                Jt += np.outer(base * (0.5 / sy) * G, dys)
            parts.append(np.vstack([Jt.real, Jt.imag]))
        if self.curvature > 0:
            c = np.sqrt(self.curvature * len(self.q) * self._hc / self._Rref)
            X = self._Xc
            ex = np.exp(-0.5 * (X / s) ** 2) / np.sqrt(2 * np.pi)
            Jc = np.zeros((len(self._zc), n))
            Jc[:, :K] = c * ((ex * (-X / s ** 3)) @ D)
            Jc[:, K] = c * ((-X * ex * (X * X / s ** 6 - 3.0 / s ** 4)) @ g)
            parts.append(Jc)
        return np.vstack(parts) if len(parts) > 1 else parts[0]

    def chi2(self, u):
        rr = self.resid(u)
        return float(rr @ rr)

    def chi2_data(self, u):
        if self.checkpoint is not None:
            self.checkpoint()
        m = self.model(u)
        rd = self.noise.w(self._ys(m) * m - self.r)
        return float(rd @ rd)

    def _ys(self, m):
        ys = profiled_yscale(m, self.r, self.noise)
        b = self.scale_branch
        if b == 'free':
            return ys
        if b is not None:
            return float(b)
        if self.ys_lo is not None:
            ys = max(ys, self.ys_lo)
        if self.ys_hi is not None:
            ys = min(ys, self.ys_hi)
        return ys

    def yscale(self, u):
        return self._ys(self.model(u))


def bounds_for(grid, settings):
    lo = np.r_[np.full(grid.K, settings.rho_lo), settings.sig_lo, -settings.qoff_max]
    hi = np.r_[np.full(grid.K, settings.rho_hi), settings.sig_hi, settings.qoff_max]
    if settings.qoff_max <= 0:
        lo[-1], hi[-1] = -1e-12, 1e-12
    return lo, hi


def polish(obj, u0, nfev=4000, stall=None):
    """Trust-region polish of ``obj`` from ``u0``. With ``stall`` iterations > 0 (default: the
    objective's ``stall``) it stops early at a point the certificate already calls converged
    (module docstring); the result then carries that certificate as ``cert`` and ``status`` 5.
    The Jacobian is ``obj.jac`` (exact) when ``obj.jacobian == 'analytic'``, else scipy's own
    2-point estimate -- with 'fd' the stall wrapper makes the same call with the same steps, so up
    to the stop the trajectory is identical to the plain least_squares call (checked bit for bit,
    K 24 and 36)."""
    span = obj.hi - obj.lo
    u0 = np.clip(np.asarray(u0, float), obj.lo + 1e-9 * span, obj.hi - 1e-9 * span)
    W = int(getattr(obj, 'stall', 0) if stall is None else stall)
    analytic = getattr(obj, 'jacobian', 'fd') == 'analytic'
    kw = dict(bounds=(obj.lo, obj.hi), method='trf', x_scale='jac', xtol=1e-12, ftol=1e-14, gtol=1e-12,
              max_nfev=nfev)
    if W <= 0:
        return least_squares(obj.resid, u0, jac=obj.jac if analytic else '2-point', **kw)
    last = {}
    c2 = []
    nf = [0]
    checked = [-W]

    def fun(u):
        nf[0] += 1
        f = obj.resid(u)
        last['x'], last['f'] = np.array(u, float), f
        return f

    def jac(u):
        # least_squares asks for J at the point it has just evaluated (the accepted step)
        f = last['f'] if ('x' in last and np.array_equal(last['x'], u)) else obj.resid(u)
        i = len(c2)
        c2.append(float(f @ f))
        if i >= W and i - checked[0] >= W and c2[i - W] - c2[i] < decrement_tol(obj, c2[i], len(u)):
            checked[0] = i
            cert = certify(obj, u)
            if cert['converged']:
                raise _Stalled(np.array(u, float), f, cert)
        if analytic:
            return obj.jac(u)
        return approx_derivative(obj.resid, u, method='2-point', f0=f, bounds=(obj.lo, obj.hi))

    try:
        return least_squares(fun, u0, jac=jac, **kw)
    except _Stalled as s:
        return OptimizeResult(x=s.x, fun=s.f, cost=0.5 * float(s.f @ s.f), cert=s.cert, status=5,
                              success=True, nfev=nf[0], njev=len(c2),
                              message='stalled for %d iterations at a certified point' % W)


def fd_hessian(f, u, h):
    n = len(u)
    H = np.zeros((n, n))
    f0 = f(u)
    for i in range(n):
        ei = np.zeros(n); ei[i] = h[i]
        H[i, i] = (f(u + ei) - 2.0 * f0 + f(u - ei)) / h[i] ** 2
        for j in range(i + 1, n):
            ej = np.zeros(n); ej[j] = h[j]
            H[i, j] = H[j, i] = (f(u + ei + ej) - f(u + ei - ej) - f(u - ei + ej) + f(u - ei - ej)) \
                / (4.0 * h[i] * h[j])
    return H


def fd_hessian_railed(f, u, uc, h, railed):
    """``fd_hessian`` with the free-free block (and every free diagonal) evaluated at the TRUE
    point ``u``; only rows/columns of railed coordinates use the inward-shifted point ``uc``
    (their stencils would leave the box at ``u``). With nothing railed this is fd_hessian(f, u, h)."""
    n = len(u)
    H = np.zeros((n, n))
    f0 = {False: f(u)}
    if railed.any():
        f0[True] = f(uc)
    for i in range(n):
        base = uc if railed[i] else u
        ei = np.zeros(n); ei[i] = h[i]
        H[i, i] = (f(base + ei) - 2.0 * f0[bool(railed[i])] + f(base - ei)) / h[i] ** 2
        for j in range(i + 1, n):
            b = uc if (railed[i] or railed[j]) else u
            ej = np.zeros(n); ej[j] = h[j]
            H[i, j] = H[j, i] = (f(b + ei + ej) - f(b + ei - ej) - f(b - ei + ej) + f(b - ei - ej)) \
                / (4.0 * h[i] * h[j])
    return H


def exact_gradient(obj):
    """True when ``obj`` supplies an exact Jacobian the certificate may use (``Objective`` with
    jacobian='analytic'); objectives with only ``chi2`` (and 'fd') get the chi2-difference path."""
    return getattr(obj, 'jacobian', 'fd') == 'analytic' and hasattr(obj, 'jac') and hasattr(obj, 'resid')


def unit_gradient(obj, u):
    """chi2 and its exact gradient in the unit cube: d chi2/du = 2 J^T r, times the bound span."""
    r = obj.resid(u)
    return float(r @ r), 2.0 * (obj.jac(u).T @ r) * (obj.hi - obj.lo)


def scale_branch(obj, u, f0, n):
    """Which smooth branch of chi2 the certificate's Hessian is taken on (2026-12-21).

    The profiled scale is clipped to [ys_lo, ys_hi], so chi2 is C1 but not C2 where the
    unclipped scale crosses a bound: on the clipped side the scale is held, on the free side it
    is profiled, and the free side's Hessian is lower by a rank-1 term. A stencil that crosses
    the kink mixes the two, so the label depended on the step size (measured at K 24/36 on DPPC:
    SADDLE at rel 1e-5, MIN at 1e-6). Each branch is smooth, so the Hessian is differenced on ONE:

    * 'free' -- the scale is inside its bounds: the profiled branch (no change);
    * 'on bound' -- clipped, but clipping changes chi2 here by no more than the decrement
      tolerance: the point is on the kink to within what the certificate resolves. It is a
      minimum only if chi2 rises on both sides; a quadratic form is even (d and -d), so that
      means each branch's Hessian has no negative direction at all, and since the free one is
      the lower of the two, the FREE branch decides;
    * 'clipped' -- clipping changes chi2 by more than the tolerance: the bound acts as a hard
      constraint and the clipped branch (scale held) decides.

    Returns ``(branch, state)`` with branch as for ``Objective.scale_branch``."""
    lo, hi = getattr(obj, 'ys_lo', None), getattr(obj, 'ys_hi', None)
    if not hasattr(obj, 'scale_branch') or (lo is None and hi is None):
        return None, 'free'
    from .grid import profiled_yscale
    raw = profiled_yscale(obj.model(u), obj.r, obj.noise)
    if (lo is None or raw >= lo) and (hi is None or raw <= hi):
        return 'free', 'free'
    held = float(lo if (lo is not None and raw < lo) else hi)
    prev = obj.scale_branch
    obj.scale_branch = 'free'
    try:
        fp = obj.chi2(u)
    finally:
        obj.scale_branch = prev
    if f0 - fp <= decrement_tol(obj, f0, n):
        return 'free', 'on bound'
    return held, 'clipped'


def _hessian_from_gradient(obj, u, h1, h2, railed, sgn):
    """Unit-cube Hessian by differences of the exact gradient (2026-12-18).

    Column i is the derivative of the exact gradient along u_i: a central difference for a free
    coordinate, the second-order one-sided inward difference (-3 g0 + 4 g(h) - g(2h)) / 2h for a
    railed one -- every stencil point is inside the box, and every column is taken at ``u`` itself
    (no inward-shifted copy). Each step size gives an O(h^2) estimate; the result is their
    Richardson combination (4 H(h2) - H(h1)) / 3, symmetrised, and ``agree`` is the relative
    difference of the two estimates over the whole matrix. Returns ``(H, agree, g0, chi2)``."""
    n = len(u)
    span = obj.hi - obj.lo
    f0, g0 = unit_gradient(obj, u)

    def hess(h):
        H = np.empty((n, n))
        for i in range(n):
            hu = h[i] / span[i]
            ei = np.zeros(n); ei[i] = h[i]
            if railed[i]:
                s = sgn[i]
                g1 = unit_gradient(obj, u + s * ei)[1]
                g2 = unit_gradient(obj, u + 2.0 * s * ei)[1]
                H[:, i] = s * (-3.0 * g0 + 4.0 * g1 - g2) / (2.0 * hu)
            else:
                H[:, i] = (unit_gradient(obj, u + ei)[1] - unit_gradient(obj, u - ei)[1]) / (2.0 * hu)
        return 0.5 * (H + H.T)
    Ha, Hb = hess(h1), hess(h2)
    agree = float(np.max(np.abs(Ha - Hb)) / max(np.max(np.abs(Hb)), 1e-300))
    return (4.0 * Hb - Ha) / 3.0, agree, g0, f0


def certify(obj, u, rel=REL_STEP):
    """Full-Hessian certificate at ``u``. Returns a dict (see keys below).

    The gradient, the decrement and the free-free Hessian block are taken at ``u`` itself.
    Until 2026-12-15 they were taken at a copy with every railed coordinate shifted 2 stencil
    steps inward; with unit-cube curvatures ~1e7 that shift alone put a gradient of ~1e2 into
    the free coordinates and a fake decrement of 2e-3..7e-3 into every endpoint with a cell on
    the density window (f7/hTIM4 exact partners: true decrement ~1e-7, measured by taking the
    Newton step). Those endpoints were never certified, so dense-film accepted sets and exact
    families were undercounted.

    With an exact gradient (``exact_gradient(obj)``, the scan's default since 2026-12-18) the
    Hessian is differenced from that gradient (``_hessian_from_gradient``: 4n gradients instead of
    ~2n^2 chi2 values, and no second differences of chi2 itself), the gradient and the railed
    coordinates' KKT slopes are exact, and ``agree`` compares the two step sizes over the whole
    matrix. Otherwise (``chi2``-only objectives, jacobian='fd') everything is differenced from chi2
    as before."""
    from fastscan.modes import classify
    u = np.asarray(u, float)
    n = len(u)
    span = obj.hi - obj.lo
    h1 = rel * span
    h2 = 0.5 * h1
    room = np.minimum(u - obj.lo, obj.hi - u)
    railed = room < 4.0 * h1
    # every stencil stays inside the box: free coordinates have room >= 4 h1 for their own
    # stencils. Railed ones: with the exact gradient, one-sided inward columns at u itself; on the
    # chi2-difference path, stencils at a copy of the point shifted inward (only those)
    sgn = np.where(u - obj.lo <= obj.hi - u, 1.0, -1.0)        # inward direction
    free = ~railed
    scale_state = 'n/a'
    if exact_gradient(obj):
        f0, gvec = unit_gradient(obj, u)
        branch, scale_state = scale_branch(obj, u, f0, n)
        if hasattr(obj, 'scale_branch'):
            prev = obj.scale_branch
            obj.scale_branch = branch
            try:
                H2, agree, _, _ = _hessian_from_gradient(obj, u, h1, h2, railed, sgn)
            finally:
                obj.scale_branch = prev
        else:
            H2, agree, _, _ = _hessian_from_gradient(obj, u, h1, h2, railed, sgn)
    else:
        uc = np.where(railed, np.clip(u, obj.lo + 2.0 * h1, obj.hi - 2.0 * h1), u)
        S = np.diag(span)
        H2 = S @ fd_hessian_railed(obj.chi2, u, uc, h2, railed) @ S
        # step-size agreement on the diagonal only (2n extra evaluations instead of 2n^2)
        f0 = obj.chi2(u)
        f0c = obj.chi2(uc) if railed.any() else f0
        d1 = np.empty(n)
        for i in range(n):
            base, fb = (uc, f0c) if railed[i] else (u, f0)
            ei = np.zeros(n); ei[i] = h1[i]
            d1[i] = (obj.chi2(base + ei) - 2.0 * fb + obj.chi2(base - ei)) / h1[i] ** 2 * span[i] ** 2
        agree = float(np.max(np.abs(d1 - np.diag(H2))) / max(np.max(np.abs(np.diag(H2))), 1e-300))
        gvec = None
    if free.any():
        label, eigmin, cond, null_free = classify(H2[np.ix_(free, free)])
    else:
        label, eigmin, cond, null_free = 'MIN', None, None, None
    null = None
    if null_free is not None:
        null = np.zeros(n); null[free] = null_free
    if railed.any() and not label.endswith('-BOUND'):
        label = label + '-BOUND'
    if gvec is None:
        gvec = np.zeros(n)
        for i in range(n):
            if railed[i]:
                continue
            ei = np.zeros(n); ei[i] = h2[i]
            gvec[i] = (obj.chi2(u + ei) - obj.chi2(u - ei)) / (2.0 * h2[i]) * span[i]
    # Decrement with KKT on the railed coordinates. A bound is active only if chi2 does not fall
    # inward; a railed coordinate with an inward descent slope (curvature-corrected one-sided
    # difference from u) joins the free set. The Newton decrement is then taken over that active
    # set with the full Hessian -- a per-coordinate test misses descent along a stiff coupled
    # valley -- and a railed coordinate whose Newton step points outward is dropped again.
    if not exact_gradient(obj):
        for i in np.where(railed)[0]:
            ei = np.zeros(n); ei[i] = sgn[i] * h2[i]
            hu = h2[i] / span[i]
            gvec[i] = sgn[i] * (obj.chi2(u + ei) - f0 - 0.5 * H2[i, i] * hu * hu) / hu
    act = free | (railed & (sgn * gvec < 0))
    dec = np.nan
    dec_free = np.nan
    for _ in range(n + 1):
        if not act.any():
            dec = 0.0
            break
        try:
            p = np.linalg.solve(H2[np.ix_(act, act)], gvec[act])
        except np.linalg.LinAlgError:
            dec = np.inf
            break
        dec = float(0.5 * gvec[act] @ p)
        step = np.zeros(n); step[act] = -p
        out = act & railed & (sgn * step < 0)
        if not out.any():
            break
        act &= ~out
    if free.any():
        try:
            dec_free = float(0.5 * gvec[free] @ np.linalg.solve(H2[np.ix_(free, free)], gvec[free]))
        except np.linalg.LinAlgError:
            dec_free = np.inf
    kkt = float(max(dec - dec_free, 0.0)) if np.isfinite(dec) and np.isfinite(dec_free) else \
        (float(dec) if not free.any() else 0.0)
    kkt_active = int((act & railed).sum())
    # The tolerance is in units of the misfit scale max(1, chi2/nu): a chi2 drop of 1e-3 means
    # nothing when chi2/nu is 100 (FD gradients carry noise in proportion to chi2 itself), and
    # the absolute 1e-3 left every K >= 10 polish on the Si/DOPC bilayer (chi2/N ~100)
    # "unconverged" at decrements of 0.03 (2026-12-14), so those minima were never accepted.
    dec_tol = decrement_tol(obj, f0, n)
    converged = bool(np.isfinite(dec) and abs(dec) <= dec_tol)
    return dict(label=label, eigmin=eigmin, cond=cond, null=null, H=H2, agree=agree,
                gnorm=float(np.linalg.norm(gvec)), decrement=dec, converged=converged,
                railed=railed, dec_tol=dec_tol, kkt=kkt, kkt_active=kkt_active, scale=scale_state)


def polish_and_certify(obj, u0, max_saddle_steps=3, step=0.02):
    """Polish from ``u0``; if the endpoint is a SADDLE, step down its negative-curvature
    direction (both signs) and re-polish, keeping the lower endpoint. Returns
    ``(u, chi2, cert, origin_note)``."""
    res = polish(obj, u0)
    u = res.x
    cert = res.cert if 'cert' in res else certify(obj, u)
    note = ''
    n_steps = 0
    span = obj.hi - obj.lo
    while cert['label'].startswith('SADDLE') and n_steps < max_saddle_steps and cert['null'] is not None:
        n_steps += 1
        best = None
        for sgn in (+1.0, -1.0):
            u1 = np.clip(u + sgn * step * cert['null'] / max(np.max(np.abs(cert['null'])), 1e-12) * span,
                         obj.lo, obj.hi)
            r1 = polish(obj, u1)
            c1 = 2.0 * r1.cost
            if best is None or c1 < best[1]:
                best = (r1.x, c1)
        u = best[0]
        cert = certify(obj, u)
        note = 'saddle-descent x%d' % n_steps
    return u, obj.chi2(u), cert, note


def profile_band(obj, u, H_unit, z, chi2_scale=1.0):
    """1-sigma rho(z) band from the certified Hessian (covariance = 2 H^-1, unit cube),
    optionally inflated by chi2/nu. Railed coordinates are held fixed."""
    n = len(u)
    span = obj.hi - obj.lo
    free = np.ones(n, bool)
    room = np.minimum(u - obj.lo, obj.hi - u)
    free &= room >= 4.0 * REL_STEP * span
    if not free.any():
        return np.zeros_like(z)
    Hf = H_unit[np.ix_(free, free)]
    w, V = np.linalg.eigh(0.5 * (Hf + Hf.T))
    w = np.maximum(w, 1e-12 * max(w.max(), 1e-300))
    Cf = (V / w) @ V.T * 2.0 * max(chi2_scale, 1.0)        # unit-cube covariance
    # profile Jacobian wrt the free unit-cube coordinates
    g0, s0, q0 = obj.unpack(u)
    p0 = obj.grid.profile(g0, s0, z=z)
    J = np.zeros((len(z), int(free.sum())))
    col = 0
    for i in range(n):
        if not free[i]:
            continue
        h = 1e-4 * span[i]
        up = u.copy(); up[i] += h
        gp, sp, _ = obj.unpack(up)
        J[:, col] = (obj.grid.profile(gp, sp, z=z) - p0) / h * span[i]
        col += 1
    return np.sqrt(np.maximum(np.einsum('zi,ij,zj->z', J, Cf, J), 0.0))
