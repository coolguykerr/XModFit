"""Parratt recursion and Fresnel reflectivity.

``parratt_numba`` is the recursion of ``Functions/XRR/XLayers.parratt_numba`` copied
verbatim (only the unused amplitude output is dropped). It is copied rather than imported
because importing ``Functions.XRR.XLayers`` pulls ``sqlalchemy`` and mutates ``sys.path``;
``validate_edpscan.py`` part G checks the two stay identical.

``parratt_fast`` + ``slab_profile`` (2026-12-17) are what the scan evaluates: the same
recursion and the same slab densities, computed with less work (part T checks them against
``parratt_numba`` + ``Grid.profile``):

* each layer's wavevector k is carried to the next interface instead of being computed twice;
  exp(i k d) is one complex exponential instead of cos, sin and a real exp;
* consecutive layers with EXACTLY equal (rho, beta) are merged by summing their thickness. Their
  Fresnel coefficient is exactly 0, so the merge is exact (only the order of the rounding
  changes). On the scan's grids this is the bulk padding (5 sigma_hi each side), whose slabs are
  exactly rho_top / the same bulk value wherever every erf has saturated;
* ``slab_profile`` skips the erf where |x| >= 6, where erf is exactly +-1 in double precision
  (scipy's and math's alike), and otherwise uses math.erf (agrees with scipy's to ~1 ulp).
"""
import math
import numpy as np
from numba import njit

R_E = 2.818e-5          # classical electron radius, Angstrom


def lam_from_E(E):
    """Wavelength (Angstrom) from energy (keV), with the constants XLayers uses."""
    return 6.62607004e-34 * 2.99792458e8 * 1e10 / E / 1e3 / 1.60217662e-19


@njit(cache=False)
def parratt_numba(q, lam, d, rho, beta):
    Nl = len(d)
    Nq = len(q)
    ref = np.ones(Nq)
    f1 = 16.0 * np.pi * 2.818e-5
    f2 = -32.0 * np.pi ** 2 / lam ** 2
    qc = f1 * (rho - rho[0])
    betaf = f2 * beta
    for j in range(Nq):
        r = complex(0.0, 0.0)
        for it in range(1, Nl):
            i = Nl - it
            k1 = np.sqrt(complex(q[j] ** 2 - qc[i - 1], betaf[i - 1]))
            k2 = np.sqrt(complex(q[j] ** 2 - qc[i], betaf[i]))
            X = (k1 - k2) / (k1 + k2)
            fact1 = complex(np.cos(k2.real * d[i]), np.sin(k2.real * d[i]))
            fact2 = np.exp(-k2.imag * d[i])
            fact = fact1 * fact2
            r = (X + r * fact) / (1.0 + X * r * fact)
        ref[j] = np.abs(r) ** 2
    return ref


@njit(cache=False)
def parratt_amp(q, lam, d, rho, beta):
    """Complex reflection amplitude, same recursion (for coherent mixtures)."""
    Nl = len(d)
    Nq = len(q)
    out = np.zeros(Nq, dtype=np.complex128)
    f1 = 16.0 * np.pi * 2.818e-5
    f2 = -32.0 * np.pi ** 2 / lam ** 2
    qc = f1 * (rho - rho[0])
    betaf = f2 * beta
    for j in range(Nq):
        r = complex(0.0, 0.0)
        for it in range(1, Nl):
            i = Nl - it
            k1 = np.sqrt(complex(q[j] ** 2 - qc[i - 1], betaf[i - 1]))
            k2 = np.sqrt(complex(q[j] ** 2 - qc[i], betaf[i]))
            X = (k1 - k2) / (k1 + k2)
            fact = complex(np.cos(k2.real * d[i]), np.sin(k2.real * d[i])) * np.exp(-k2.imag * d[i])
            r = (X + r * fact) / (1.0 + X * r * fact)
        out[j] = r
    return out


@njit(cache=False)
def parratt_fast(q, lam, d, rho, beta):
    """|r|^2 of the same recursion as ``parratt_numba`` (see the module docstring)."""
    Nl = len(d)
    f1 = 16.0 * np.pi * 2.818e-5
    f2 = -32.0 * np.pi ** 2 / lam ** 2
    qc = np.empty(Nl)
    bf = np.empty(Nl)
    dm = np.empty(Nl)
    qc[0] = 0.0
    bf[0] = f2 * beta[0]
    dm[0] = d[0]
    m = 1
    for i in range(1, Nl):
        qci = f1 * (rho[i] - rho[0])
        bfi = f2 * beta[i]
        # merge into the layer above when identical; the top medium and the substrate stay apart
        if i < Nl - 1 and m > 1 and qci == qc[m - 1] and bfi == bf[m - 1]:
            dm[m - 1] += d[i]
        else:
            qc[m] = qci
            bf[m] = bfi
            dm[m] = d[i]
            m += 1
    Nq = len(q)
    ref = np.ones(Nq)
    for j in range(Nq):
        q2 = q[j] * q[j]
        r = complex(0.0, 0.0)
        kb = np.sqrt(complex(q2 - qc[m - 1], bf[m - 1]))
        for i in range(m - 1, 0, -1):
            ka = np.sqrt(complex(q2 - qc[i - 1], bf[i - 1]))
            X = (ka - kb) / (ka + kb)
            fact = np.exp(1j * kb * dm[i])
            r = (X + r * fact) / (1.0 + X * r * fact)
            kb = ka
        ref[j] = r.real * r.real + r.imag * r.imag
    return ref


@njit(cache=False)
def slab_profile(zs, zpos, g, sigma, rt):
    """rt + 0.5 sum_k (1 + erf((z - z_k) / (sqrt(2) sigma))) g_k at every slab centre z."""
    n = len(zs)
    out = np.empty(n)
    inv = 1.0 / (math.sqrt(2.0) * sigma)
    for i in range(n):
        acc = 0.0
        for k in range(len(zpos)):
            x = (zs[i] - zpos[k]) * inv
            if x >= 6.0:
                acc += 2.0 * g[k]
            elif x > -6.0:
                acc += (1.0 + math.erf(x)) * g[k]
        out[i] = rt + 0.5 * acc
    return out


def fresnel(q, rho_top, rho_bottom, lam):
    q = np.ascontiguousarray(q, dtype=float)
    return parratt_numba(q, lam, np.array([0.0, 1.0]), np.array([float(rho_top), float(rho_bottom)]),
                         np.zeros(2))


def q_critical(rho_top, rho_bottom):
    """Critical momentum transfer of the bare interface (1/Angstrom)."""
    d = float(rho_bottom) - float(rho_top)
    return float(np.sqrt(16.0 * np.pi * R_E * d)) if d > 0 else 0.0
