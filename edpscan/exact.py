"""Exact (dynamical) homometric families: zero flips of the Parratt reflection amplitude.

The data are |r(q)|^2 on the real axis, and r(q) continues analytically into complex q.
Multiplying r by a factor of modulus 1 on the real axis (a flip of one of its complex zeros) leaves
the data unchanged at every q, including near the critical edge. For compactly supported profiles,
inverse-scattering theory says the flipped function is again the amplitude of a real profile of the
same extent (Korotyaev, Inverse Problems 21 (2005) 325; Korotyaev & Mokeev arXiv:2009.07031 Thm 2.6;
Aktosun & Sacks, SIAM J. Appl. Math. 60 (2000) 1340 eq. 5.2). For two DIFFERENT bulks (air/water)
that statement is not proven in a text read so far. Here every partner is checked instead: the
flipped amplitude must invert onto the same grid within ``INV_TOL``, or the partner is not reported.

Pipeline for one parent (a certified grid minimum):
 1. kinematic roots x of sum_i g_i x^i, q = -i log(x)/dz. Flip units:
    - Re q > 0: a PAIR (q, -q*);
    - Re q = 0 (x real > 0): a SINGLE.
 2. Each unit's dynamical zero is tracked from the weak-scattering limit (rho -> lam rho,
    lam 1e-3 -> 1) with adaptive steps and a local-scale Newton acceptance. Measured: deep zeros
    (|Im q| ~ 0.15) sit under round-off, and absolute tests lose them.
 3. For each flip pattern: r~ = r * prod B, each B normalised so B(0) = 1.
    - Measured: a single's raw factor is -1 at q = 0. That would turn r(0) = -1 into +1, and the
      partner then fails to invert.
    - The complex r~ is inverted by a least-squares fit of (cells, sigma, shift) on the same grid,
      started from the kinematic flip of the same pattern.
 4. A partner's |r| equals the parent's, so its chi2 does too. Translation does not change |r|, so the
    fitted shift is dropped and the cells are used directly.

The amplitude uses the transfer matrix on the grid's own fixed slicing (the same slices as
``Grid.parratt_rrf``). Inside the film only cos(kh), sin(kh)/k and k sin(kh) appear (even in k),
so there is no branch ambiguity there. The subphase uses k_b = k0 sqrt(1 - kc^2/k0^2), whose only
cut is (-q_c, q_c) on the real axis.
"""
import itertools
import math

import numpy as np
from numba import njit
from scipy.optimize import least_squares

R_E = 2.818e-5            # the constant parratt.py uses
INV_TOL = 0.05            # 'exact' partner: inversion residual below this (chi2 per point of the complex fit)
INV_NEAR = 1.0            # 'near' partner: polished and judged by the normal acceptance window. Measured on i2
                          # K 13 (parent sigma 2.35): residuals 0-0.35 because the exact partner is not exactly a
                          # 13-cell, one-sigma profile; physical ones at 0.05-0.06 already sit at chi2/N 1.23-1.24
                          # vs the parent's 1.21 before polishing. On K 14-15 grids all were < 0.1.
MAX_UNITS = 10            # cap: 2^10 patterns
ANALYTIC = True           # inversions use amplitude_jac (2026-12-21); False = 2-point differences


@njit(cache=False)
def _amp(Qr, Qi, h, U, kc2):
    """Complex amplitude at complex Q = Qr + i Qi for slices of thickness h and potentials U
    (relative to the top medium); subphase potential kc2."""
    n = Qr.shape[0]
    out = np.zeros(n, dtype=np.complex128)
    for j in range(n):
        k0 = complex(Qr[j], Qi[j]) / 2.0
        kb = k0 * np.sqrt(1.0 - kc2 / (k0 * k0))
        psi = complex(1.0, 0.0)
        dpsi = 1j * kb
        for s in range(U.shape[0] - 1, -1, -1):
            k2 = k0 * k0 - U[s]
            k = np.sqrt(k2)
            kh = k * h
            c = np.cos(kh)
            if abs(k) > 1e-14:
                sk = np.sin(kh) / k
            else:
                sk = complex(h, 0.0)
            p1 = c * psi - sk * dpsi
            d1 = k2 * sk * psi + c * dpsi
            psi = p1
            dpsi = d1
        A = 0.5 * (psi + dpsi / (1j * k0))
        B = 0.5 * (psi - dpsi / (1j * k0))
        out[j] = B / A
    return out


@njit(cache=False)
def _amp_grad(Qr, Qi, h, U, kc2):
    """``_amp`` and d r / d U_s for every slice (2026-12-21): one forward pass keeping each slice's
    input state, one reverse (adjoint) pass. The slice map is linear,
    (psi, dpsi) -> M_s (psi, dpsi), M_s = [[c, -sk], [k2 sk, c]], c = cos(kh), sk = sin(kh)/k,
    k2 = k0^2 - U_s, all even in k; dM/dk2 = [[-h sk/2, -(h c - sk)/(2 k2)], [(sk + h c)/2, -h sk/2]]
    and dk2/dU = -1. Returns (r (n,), dr/dU (n, nslices)), complex."""
    n = Qr.shape[0]
    ns = U.shape[0]
    out = np.zeros(n, dtype=np.complex128)
    dU = np.zeros((n, ns), dtype=np.complex128)
    pin = np.empty(ns, dtype=np.complex128)
    din = np.empty(ns, dtype=np.complex128)
    cc = np.empty(ns, dtype=np.complex128)
    ss = np.empty(ns, dtype=np.complex128)
    kk2 = np.empty(ns, dtype=np.complex128)
    for j in range(n):
        k0 = complex(Qr[j], Qi[j]) / 2.0
        kb = k0 * np.sqrt(1.0 - kc2 / (k0 * k0))
        psi = complex(1.0, 0.0)
        dpsi = 1j * kb
        for s in range(ns - 1, -1, -1):
            k2 = k0 * k0 - U[s]
            k = np.sqrt(k2)
            kh = k * h
            c = np.cos(kh)
            if abs(k) > 1e-14:
                sk = np.sin(kh) / k
            else:
                sk = complex(h, 0.0)
            pin[s] = psi
            din[s] = dpsi
            cc[s] = c
            ss[s] = sk
            kk2[s] = k2
            p1 = c * psi - sk * dpsi
            d1 = k2 * sk * psi + c * dpsi
            psi = p1
            dpsi = d1
        A = 0.5 * (psi + dpsi / (1j * k0))
        B = 0.5 * (psi - dpsi / (1j * k0))
        out[j] = B / A
        # adjoint of the final state: d r / d psi, d r / d dpsi
        lp = 0.5 * (A - B) / (A * A)
        ld = -0.5 * (A + B) / (1j * k0 * A * A)
        for s in range(0, ns):                     # M_0 was applied last
            c = cc[s]
            sk = ss[s]
            k2 = kk2[s]
            if abs(k2) > 1e-10:
                dsk = (h * c - sk) / (2.0 * k2)      # d sk / d k2
            else:
                dsk = -h * h * h / 6.0               # its k2 -> 0 limit
            m11 = -h * sk / 2.0
            m12 = -dsk
            m21 = (sk + h * c) / 2.0
            m22 = -h * sk / 2.0
            ps = pin[s]
            ds = din[s]
            # d r / d U_s = -(lambda . dM/dk2 . v_in)
            dU[j, s] = -(lp * (m11 * ps + m12 * ds) + ld * (m21 * ps + m22 * ds))
            # lambda <- lambda M_s (the adjoint of the input of M_s)
            lp, ld = lp * c + ld * k2 * sk, -lp * sk + ld * c
    return out, dU


def amplitude_jac(grid, g, sigma, Q, shift=0.0):
    """``amplitude`` and its exact derivatives in the inversion's coordinates
    (cells (K), sigma, shift): returns (r, J) with J complex, shape (len(Q), K + 2). The slab
    densities are those of ``Grid.profile`` at z - shift; the trimmed pure-bulk slices and the
    reference-plane phase are held (piecewise constant in the parameters)."""
    from scipy.special import erf
    Q = np.asarray(Q, complex).ravel()
    zz = grid.zs - shift
    x = (zz[:, None] - grid.zpos[None, :]) / (math.sqrt(2.0) * float(sigma))
    rho = grid.rt + 0.5 * ((1.0 + erf(x)) @ np.asarray(g, float))
    tol = 1e-13
    live = np.flatnonzero((np.abs(rho - grid.rt) > tol) & (np.abs(rho - grid.rb) > tol))
    i0, i1 = (int(live[0]), int(live[-1])) if len(live) else (0, len(rho) - 1)
    cst = 4.0 * np.pi * R_E
    U = cst * (rho[i0:i1 + 1] - grid.rt)
    kc2 = cst * (grid.rb - grid.rt)
    r, dU = _amp_grad(np.ascontiguousarray(Q.real), np.ascontiguousarray(Q.imag), grid.slab, U, kc2)
    ph = np.exp(1j * Q * i0 * grid.slab)
    xs = x[i0:i1 + 1]
    E = erf(xs)
    ex = np.exp(-xs * xs)
    K = grid.K
    Dc = 0.5 * (E[:, :-1] - E[:, 1:])                                 # d rho / d cell_j
    Ds = (ex * (-xs / (math.sqrt(math.pi) * float(sigma)))) @ np.asarray(g, float)
    Dsh = (ex * (-1.0 / (math.sqrt(2.0 * math.pi) * float(sigma)))) @ np.asarray(g, float)
    J = np.empty((len(Q), K + 2), dtype=complex)
    dUw = dU * cst * ph[:, None]
    J[:, :K] = dUw @ Dc
    J[:, K] = dUw @ Ds
    J[:, K + 1] = dUw @ Dsh
    return r * ph, J


def amplitude(grid, g, sigma, Q, shift=0.0, scale=1.0):
    """Complex r at (complex) Q for the profile (g, sigma) on ``grid``, shifted by ``shift`` (A).
    ``scale`` multiplies the profile and both bulks (the weak-scattering continuation)."""
    Q = np.asarray(Q, complex).ravel()
    rho = grid.profile(g, sigma, z=grid.zs - shift)
    # Pure-bulk slices are dropped: bottom ones are identical to the semi-infinite subphase, and top
    # (air) ones are free propagation, restored exactly by the phase e^{2 i k0 Delta}. This keeps the
    # reference plane at the stack's top edge, so the phase is smooth in every parameter. Without it,
    # deep zeros (|Im q| ~ 0.3) were lost to round-off: e^{|Im q| z} grows ~1e22 over the padded stack
    # (measured, p3r2).
    tol = 1e-13
    live = np.flatnonzero((np.abs(rho - grid.rt) > tol) & (np.abs(rho - grid.rb) > tol))
    i0, i1 = (int(live[0]), int(live[-1])) if len(live) else (0, len(rho) - 1)
    U = 4.0 * np.pi * R_E * scale * (rho[i0:i1 + 1] - grid.rt)
    kc2 = 4.0 * np.pi * R_E * scale * (grid.rb - grid.rt)
    r = _amp(np.ascontiguousarray(Q.real), np.ascontiguousarray(Q.imag), grid.slab, U, kc2)
    return r * np.exp(1j * Q * i0 * grid.slab)          # 2 k0 Delta = Q * i0 * slab


def units_from_g(g, dz):
    """(roots x, flip units). One unit per symmetric zero pair, or per self-paired zero."""
    x = np.roots(np.asarray(g, float)[::-1])
    units = []
    # a root at x = 0 comes from an empty leading cell (g_0 = 0): it is a shift, not a flip unit
    with np.errstate(divide='ignore', invalid='ignore'):
        qk = -1j * np.log(x.astype(complex)) / dz
    for i, qv in enumerate(qk):
        if not np.isfinite(qv) or abs(x[i]) < 1e-12:
            continue
        if qv.real > 1e-9:
            units.append(dict(kind='pair', q_kin=complex(qv), ix=i))
        elif abs(qv.real) <= 1e-9:
            units.append(dict(kind='single', q_kin=complex(qv), ix=i))
    return x, units


def _newton(f, z0, tol=1e-9, maxit=60, h=1e-7):
    z = complex(z0)
    for _ in range(maxit):
        fz = f(z)
        d = (f(z + h) - f(z - h)) / (2 * h)
        if d == 0:
            break
        step = fz / d
        z -= step
        if abs(step) < tol:
            return z, True
    scale = max(abs(f(z + 0.01)), abs(f(z - 0.01)), abs(f(z + 0.01j)), 1e-300)
    return z, abs(f(z)) < 1e-3 * scale


def track(grid, g, sigma, q0, lam0=1e-2, max_halvings=12):
    """Continue a kinematic root to the dynamical zero of r (lam = 1). Returns (q, ok)."""
    f = lambda qv, l: amplitude(grid, g, sigma, np.array([qv]), scale=l)[0]
    lam = lam0
    zc, ok = _newton(lambda qv: f(qv, lam), q0)
    if not ok:
        return zc, False
    dlam, halv = lam0, 0
    while lam < 1.0:
        step = min(max(dlam, 0.25 * lam), 1.0 - lam)
        z1, ok = _newton(lambda qv: f(qv, lam + step), zc)
        if ok and abs(z1 - zc) < 0.02 + 0.2 * abs(zc.imag):
            lam += step
            zc = z1
            dlam = step * 1.5
            halv = 0
        else:
            dlam = step / 2
            halv += 1
            if halv > max_halvings:
                return zc, False
    return zc, True


def flip_factor(Q, units, pattern):
    """prod of the flip factors, each normalised to 1 at Q = 0 (modulus 1 on the real axis)."""
    B = np.ones(len(Q), complex)
    for u, on in zip(units, pattern):
        if not on:
            continue
        qj = u['q_dyn']
        if u['kind'] == 'pair':
            B *= (Q - np.conj(qj)) * (Q + qj) / ((Q - qj) * (Q + np.conj(qj)))
        else:
            B *= -(Q - np.conj(qj)) / (Q - qj)
    return B


def kin_flip(x, units, pattern, contrast):
    """Steps of the kinematic member with the same flip pattern (the inversion start)."""
    x2 = x.astype(complex).copy()
    for u, on in zip(units, pattern):
        if not on:
            continue
        i = u['ix']
        xi = x[i]
        if u['kind'] == 'single' or abs(np.imag(xi)) < 1e-12:
            x2[i] = 1.0 / xi
        else:
            j = int(np.argmin(np.abs(x - np.conj(xi))))
            x2[i] = 1.0 / np.conj(xi)
            x2[j] = 1.0 / xi
    gk = np.real(np.poly(x2)[::-1])
    return gk * (contrast / gk.sum())


def invert(grid, target, Q, sig_r, cells0, sigma0, sig_bounds, nfev=300, checkpoint=None, analytic=None):
    """Fit (cells, sigma, shift) on ``grid`` to the complex amplitude ``target``.
    Returns (cells, sigma, shift, chi2 per point). ``checkpoint()`` (optional) is called on every
    residual evaluation (the process pool's cancel). ``analytic`` (2026-12-21): the exact
    Jacobian of ``amplitude_jac`` instead of 2-point differences (K + 2 amplitudes per iteration)."""
    K, dz = grid.K, grid.dz
    lo = np.r_[np.full(K, -1.0), sig_bounds[0], -2.0 * dz]
    hi = np.r_[np.full(K, 2.0), sig_bounds[1], 2.0 * dz]

    def resid(xv):
        if checkpoint is not None:
            checkpoint()
        rr = amplitude(grid, grid.g_from_cells(xv[:K]), xv[K], Q, shift=xv[K + 1])
        dd = (rr - target) / sig_r
        return np.r_[dd.real, dd.imag]

    analytic = ANALYTIC if analytic is None else bool(analytic)

    def jac(xv):
        if checkpoint is not None:
            checkpoint()
        _, J = amplitude_jac(grid, grid.g_from_cells(xv[:K]), xv[K], Q, shift=xv[K + 1])
        Jw = J / np.asarray(sig_r, float)[:, None]
        return np.vstack([Jw.real, Jw.imag])

    best = None
    for z0 in (0.0, -dz, dz):
        x0 = np.clip(np.r_[cells0, sigma0, z0], lo + 1e-9, hi - 1e-9)
        sol = least_squares(resid, x0, jac=jac if analytic else '2-point', bounds=(lo, hi), x_scale='jac',
                            max_nfev=nfev)
        if best is None or sol.cost < best.cost:
            best = sol
        if 2 * best.cost / len(Q) < 0.1 * INV_TOL:
            break
    return best.x[:K], float(best.x[K]), float(best.x[K + 1]), float(2 * best.cost / len(Q))


def family(grid, g, sigma, qoff, q, r, e, rho_lo, rho_hi, sig_bounds, max_units=MAX_UNITS,
           progress=None, cancel=None, invert_many=None):
    """The exact family of the parent (g, sigma, qoff). ``e`` = errors on R/R_F (diagonal).

    Returns dict(units, lost, n_patterns, members), where members is a list of dict(pattern, resid,
    cells, sigma, phys, ok, near, start_phys). ``ok``: the inversion residual is below INV_TOL (an exact
    partner on this grid). ``near``: below INV_NEAR (worth polishing; the acceptance window decides). The
    parent itself is pattern (0, ..., 0).

    ``invert_many(arglist, done)`` (optional, e.g. ``workers.Polisher.invert_many``): runs the
    pattern inversions as one batch (in a process pool), results in pattern order; ``done(i, k, out)``
    reports progress. Without it they run here one by one, as before."""
    Q = np.asarray(q, float) + qoff
    rpar = amplitude(grid, g, sigma, Q)
    # error on |r| from the error on R/R_F: |r| = sqrt(r_data * R_F); sigma_|r| = e R_F / (2 |r|)
    RF = _fresnel_R(np.asarray(q, float), grid)
    sig_r = np.asarray(e, float) * RF / (2.0 * np.sqrt(np.maximum(np.asarray(r, float), 1e-12) * RF))
    x, units = units_from_g(g, grid.dz)
    for u in units:
        u['q_dyn'], u['ok'] = track(grid, g, sigma, u['q_kin'])
    live = [u for u in units if u['ok']]
    lost = [u for u in units if not u['ok']]
    if len(live) > max_units:
        live = sorted(live, key=lambda u: abs(u['q_dyn'].imag))[:max_units]
    members = []
    pats = list(itertools.product((0, 1), repeat=len(live)))
    if invert_many is not None:
        args, starts = [], []
        for pat in pats:
            if not any(pat):
                continue
            gk = kin_flip(x, live, pat, grid.contrast)
            ck = grid.cells_from_g(gk)
            starts.append(ck)
            args.append((grid, rpar * flip_factor(Q, live, pat), Q, sig_r, ck, sigma, sig_bounds))
        inv = invert_many(args, None if progress is None else (lambda i, k, out: progress(k, len(pats))))
        it = iter(zip(starts, inv))
    for n, pat in enumerate(pats):
        if invert_many is None:
            if cancel is not None and cancel():
                break
            if progress is not None:
                progress(n, len(pats))
        if not any(pat):
            members.append(dict(pattern=pat, resid=0.0, cells=grid.cells_from_g(g), sigma=float(sigma), ok=True,
                                near=True, phys=True, start_phys=True))
            continue
        if invert_many is None:
            target = rpar * flip_factor(Q, live, pat)
            gk = kin_flip(x, live, pat, grid.contrast)
            ck = grid.cells_from_g(gk)
            cells, s1, _, res = invert(grid, target, Q, sig_r, ck, sigma, sig_bounds)
        else:
            ck, (cells, s1, _, res) = next(it)
        phys = bool(np.all(cells >= rho_lo - 1e-9) and np.all(cells <= rho_hi + 1e-9))
        members.append(dict(pattern=pat, resid=res, cells=cells, sigma=s1, ok=res < INV_TOL, near=res < INV_NEAR, phys=phys,
                            start_phys=bool(np.all(ck >= rho_lo) and np.all(ck <= rho_hi))))
    return dict(units=units, live=live, lost=lost, n_patterns=len(pats), members=members)


def _fresnel_R(q, grid):
    from . import parratt as P
    return P.fresnel(q, grid.rt, grid.rb, grid.lam)

