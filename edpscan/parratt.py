"""Parratt recursion and Fresnel reflectivity.

``parratt_numba`` is the recursion of ``Functions/XRR/XLayers.parratt_numba`` copied
verbatim (only the unused amplitude output is dropped). It is copied rather than imported
because importing ``Functions.XRR.XLayers`` pulls ``sqlalchemy`` and mutates ``sys.path``;
``validate_edpscan.py`` part G checks the two stay identical.
"""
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


def fresnel(q, rho_top, rho_bottom, lam):
    q = np.ascontiguousarray(q, dtype=float)
    return parratt_numba(q, lam, np.array([0.0, 1.0]), np.array([float(rho_top), float(rho_bottom)]),
                         np.zeros(2))


def q_critical(rho_top, rho_bottom):
    """Critical momentum transfer of the bare interface (1/Angstrom)."""
    d = float(rho_bottom) - float(rho_top)
    return float(np.sqrt(16.0 * np.pi * R_E * d)) if d > 0 else 0.0
