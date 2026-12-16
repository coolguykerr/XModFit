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
"""
import numpy as np
from scipy.optimize import least_squares

from .grid import profiled_yscale, as_noise

REL_STEP = 1e-5
DECREMENT_TOL = 1e-3          # chi2 units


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
                 curvature=0.0):
        from .grid import unmeasured_band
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


def polish(obj, u0, nfev=4000):
    span = obj.hi - obj.lo
    u0 = np.clip(np.asarray(u0, float), obj.lo + 1e-9 * span, obj.hi - 1e-9 * span)
    return least_squares(obj.resid, u0, bounds=(obj.lo, obj.hi), method='trf', x_scale='jac',
                         xtol=1e-12, ftol=1e-14, gtol=1e-12, max_nfev=nfev)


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


def certify(obj, u, rel=REL_STEP):
    """Full-Hessian certificate at ``u``. Returns a dict (see keys below).

    The gradient, the decrement and the free-free Hessian block are taken at ``u`` itself.
    Until 2026-12-15 they were taken at a copy with every railed coordinate shifted 2 stencil
    steps inward; with unit-cube curvatures ~1e7 that shift alone put a gradient of ~1e2 into
    the free coordinates and a fake decrement of 2e-3..7e-3 into every endpoint with a cell on
    the density window (f7/hTIM4 exact partners: true decrement ~1e-7, measured by taking the
    Newton step). Those endpoints were never certified, so dense-film accepted sets and exact
    families were undercounted."""
    from fastscan.modes import classify
    u = np.asarray(u, float)
    n = len(u)
    span = obj.hi - obj.lo
    h1 = rel * span
    h2 = 0.5 * h1
    room = np.minimum(u - obj.lo, obj.hi - u)
    railed = room < 4.0 * h1
    # stencils along a railed coordinate must stay inside the box: only those use a copy of the
    # point shifted inward; everything a free coordinate needs is evaluated at u (free
    # coordinates have room >= 4 h1, so their own stencils stay inside)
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
    free = ~railed
    if free.any():
        label, eigmin, cond, null_free = classify(H2[np.ix_(free, free)])
    else:
        label, eigmin, cond, null_free = 'MIN', None, None, None
    null = None
    if null_free is not None:
        null = np.zeros(n); null[free] = null_free
    if railed.any() and not label.endswith('-BOUND'):
        label = label + '-BOUND'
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
    sgn = np.where(u - obj.lo <= obj.hi - u, 1.0, -1.0)        # inward direction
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
    nq = len(getattr(obj, 'q', ()))
    dec_tol = DECREMENT_TOL * (max(1.0, f0 / max(nq - n, 1)) if nq else 1.0)
    converged = bool(np.isfinite(dec) and abs(dec) <= dec_tol)
    return dict(label=label, eigmin=eigmin, cond=cond, null=null, H=H2, agree=agree,
                gnorm=float(np.linalg.norm(gvec)), decrement=dec, converged=converged,
                railed=railed, dec_tol=dec_tol, kkt=kkt, kkt_active=kkt_active)


def polish_and_certify(obj, u0, max_saddle_steps=3, step=0.02):
    """Polish from ``u0``; if the endpoint is a SADDLE, step down its negative-curvature
    direction (both signs) and re-polish, keeping the lower endpoint. Returns
    ``(u, chi2, cert, origin_note)``."""
    res = polish(obj, u0)
    u = res.x
    cert = certify(obj, u)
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
