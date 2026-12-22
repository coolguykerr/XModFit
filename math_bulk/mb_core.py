"""Shared helpers for the step-like zero-flip study (math_bulk/).

Conventions (see s1_identities.py): psi'' + (k^2 - V) psi = 0, V = 0 for z < 0, piecewise-constant film
on [0, L], V = c^2 for z > L. Uniformising variable w = k + kb, k = (w + c^2/w)/2, kb = (w - c^2/w)/2.
Physical (exterior) sheet: |w| > c. Real k-axis = real |w| > c  plus the upper semicircle |w| = c.
f = e^{i kb (z-L)} (z > L) = a e^{ikz} + b e^{-ikz} (z < 0);  A = 2ik a,  B = 2ik b,  r = B/A.
Identity (s1, I1): B(w) = -A(-c^2/w).
"""
import numpy as np
import mpmath as mp


# ---------------------------------------------------------------- mpmath (high precision)
def kk(w, c):
    return (w + c**2 / w) / 2, (w - c**2 / w) / 2


def w_of_k(k, c):
    """Exterior-sheet w for complex k (continuation across |k| > c); real k in (-c, c) -> upper arc."""
    k = mp.mpc(k)
    if k.imag == 0 and abs(k.real) < c:
        return k + 1j * mp.sqrt(c**2 - k**2)
    kb = k * mp.sqrt(1 - c**2 / k**2)      # cut only on [-c, c]; kb ~ k at infinity
    return k + kb


def AB_mp(w, c, V, d):
    k, kb = kk(w, c)
    f, fp = mp.mpf(1), 1j * kb
    for Vj, dj in zip(reversed(V), reversed(d)):
        x = k**2 - Vj
        q = mp.sqrt(x)
        C = mp.cos(q * dj)
        S = dj * mp.sinc(q * dj) if q != 0 else mp.mpf(dj)
        f, fp = C * f - S * fp, x * S * f + C * fp
    return 1j * k * f + fp, 1j * k * f - fp


def r_mp(w, c, V, d):
    A, B = AB_mp(w, c, V, d)
    return B / A


# ---------------------------------------------------------------- arb (validated) evaluation
def AB_acb(wb, c, V, d):
    """A, B on an acb ball wb (python-flint). C_j, S_j are computed through an explicit root choice that
    avoids the principal-sqrt cut (both are even in q, so any root of q^2 = x is valid)."""
    from flint import acb
    k = (wb + c * c / wb) / 2
    kb = (wb - c * c / wb) / 2
    f, fp = acb(1), acb(0, 1) * kb
    for Vj, dj in zip(reversed(V), reversed(d)):
        x = k * k - Vj
        if x.real.mid() > 0:
            q = x.sqrt()
        else:
            q = acb(0, 1) * (-x).sqrt()
        C = (q * dj).cos()
        S = dj * (q * dj).sinc()
        f, fp = C * f - S * fp, x * S * f + C * fp
    return acb(0, 1) * k * f + fp, acb(0, 1) * k * f - fp


def certified_winding(fun_acb, path_pts, prec=128, max_depth=18):
    """Rigorous winding number of fun around 0 along the closed polygon/arc sampled by path_pts
    (list of complex points; consecutive points joined by straight segments). Each segment is enclosed
    in a ball; if the ball image excludes 0 it lies in an open half-plane through 0, so the argument
    change on the segment equals the principal arg of f(end)/f(start). Otherwise the segment is bisected.
    Returns (winding, n_segments) or raises if max_depth is exceeded (zero on/near the contour)."""
    from flint import acb, arb, ctx
    ctx.prec = prec

    def ball(z0, z1):
        m = (z0 + z1) / 2; rad = abs(z1 - z0) / 2 * 1.0000001 + 1e-30
        return acb(arb(m.real, rad), arb(m.imag, rad))

    def val(z):
        return complex(fun_acb(acb(z.real, z.imag)).mid())

    total = 0.0; nseg = 0
    stack = [(complex(path_pts[i]), complex(path_pts[i + 1]), 0) for i in range(len(path_pts) - 1)][::-1]
    while stack:
        z0, z1, dep = stack.pop()
        img = fun_acb(ball(z0, z1))
        if not img.contains(0):
            total += np.angle(val(z1) / val(z0)); nseg += 1
        else:
            if dep >= max_depth:
                raise RuntimeError('winding: cannot exclude 0 near %s' % z0)
            zm = (z0 + z1) / 2
            stack.append((zm, z1, dep + 1)); stack.append((z0, zm, dep + 1))
    n = total / (2 * np.pi)
    assert abs(n - round(n)) < 1e-6, n
    return int(round(n)), nseg


def circle_pts(R, n, th0=0.0, th1=2 * np.pi):
    th = np.linspace(th0, th1, n + 1)
    return list(R * np.exp(1j * th))


# ---------------------------------------------------------------- numpy, vectorised (fits)
def r_np_slabs(k, c, V, d):
    """Complex r at real or complex k (exterior sheet), piecewise-constant film. Vectorised over k."""
    k = np.asarray(k, complex)
    kb = k * np.sqrt(1 - c**2 / k**2 + 0j)
    # real k inside (-c, c): upper lip
    inside = (np.abs(k.imag) == 0) & (np.abs(k.real) < c)
    kb = np.where(inside, 1j * np.sqrt(np.maximum(c**2 - k.real**2, 0)), kb)
    f = np.ones_like(k); fp = 1j * kb
    for Vj, dj in zip(V[::-1], d[::-1]):
        x = k**2 - Vj
        q = np.sqrt(x)
        C = np.cos(q * dj)
        S = np.where(np.abs(q) > 1e-12, np.sin(q * dj) / np.where(np.abs(q) > 1e-12, q, 1), dj)
        f, fp = C * f - S * fp, x * S * f + C * fp
    return (1j * k * f - fp) / (1j * k * f + fp)


def kb_real(k, c):
    k = np.asarray(k, float)
    return np.where(np.abs(k) >= c, np.sign(k) * np.sqrt(np.maximum(k**2 - c**2, 0)), 1j * np.sqrt(np.maximum(c**2 - k**2, 0)))


def r_np_smooth(k, c, Vfun_list, d, M):
    """r at real k for a film made of segments; segment j has thickness d[j] and potential Vfun_list[j](s),
    s in [0, d_j] measured from the segment's LEFT edge. 4th-order Magnus (2-point Gauss) with M steps per
    segment; exact for constant V. Integrates from z = L leftwards."""
    k = np.asarray(k, float).astype(complex)
    kb = kb_real(k.real, c).astype(complex)
    f = np.ones_like(k); fp = 1j * kb
    g = np.sqrt(3) / 6
    for Vf, dj in zip(Vfun_list[::-1], d[::-1]):
        h = dj / M
        for m in range(M - 1, -1, -1):          # step from s = (m+1)h down to s = m h
            s0 = m * h
            Va = Vf(s0 + (0.5 - g) * h); Vb_ = Vf(s0 + (0.5 + g) * h)
            # Y' = A(s) Y, A = [[0,1],[V-k^2,0]];  backward step: Y(s0) = exp(-Omega) Y(s0+h)
            a1 = Va - k**2; a2 = Vb_ - k**2
            # Omega = h/2 (A1 + A2) + sqrt(3) h^2/12 [A2, A1]
            # [A2,A1] for A_i = [[0,1],[a_i,0]]:  A2A1 - A1A2 = [[a1 - a2, 0],[0, a2 - a1]]
            w11 = np.sqrt(3) * h**2 / 12 * (a1 - a2)
            w12 = h * np.ones_like(k)
            w21 = h / 2 * (a1 + a2)
            # exp(-Omega), Omega traceless: Omega^2 = mu^2 I, mu^2 = w11^2 + w12 w21
            mu2 = w11**2 + w12 * w21
            mu = np.sqrt(mu2)
            ch = np.cosh(mu)
            sh = np.where(np.abs(mu) > 1e-14, np.sinh(mu) / np.where(np.abs(mu) > 1e-14, mu, 1), 1.0)
            # exp(-Om) = ch I - sh Om
            f, fp = (ch - sh * w11) * f - sh * w12 * fp, -sh * w21 * f + (ch + sh * w11) * fp
    return (1j * k * f - fp) / (1j * k * f + fp)


def AB_np_smooth_w(w, c, Vfun_list, d, M):
    """A = 2ik a, B = 2ik b at complex w (any sheet) for a smooth-segment film; 4th-order Magnus."""
    w = np.asarray(w, complex)
    k = (w + c**2 / w) / 2; kb = (w - c**2 / w) / 2
    f = np.ones_like(w); fp = 1j * kb
    g = np.sqrt(3) / 6
    for Vf, dj in zip(Vfun_list[::-1], d[::-1]):
        h = dj / M
        for m in range(M - 1, -1, -1):
            s0 = m * h
            a1 = Vf(s0 + (0.5 - g) * h) - k**2; a2 = Vf(s0 + (0.5 + g) * h) - k**2
            w11 = np.sqrt(3) * h**2 / 12 * (a1 - a2); w12 = h; w21 = h / 2 * (a1 + a2)
            mu = np.sqrt(w11**2 + w12 * w21)
            ch = np.cosh(mu)
            sh = np.where(np.abs(mu) > 1e-14, np.sinh(mu) / np.where(np.abs(mu) > 1e-14, mu, 1), 1.0)
            f, fp = (ch - sh * w11) * f - sh * w12 * fp, -sh * w21 * f + (ch + sh * w11) * fp
    return 1j * k * f + fp, 1j * k * f - fp
