"""Axis 1: the exact zero-flip family of an autocorrelation, and profile identity.

Members of one family share the kinematic |F|^2 exactly (``spectral_members``, vendored).
Reflectivity is translation invariant, so two profiles that differ only by a shift are
the SAME structure; an oversized K also reproduces a smaller-K member padded with empty
cells. Identity here is therefore translation-aligned (:func:`aligned_deviation`).
"""
import numpy as np
from numba import njit


def factor(a, contrast, max_units=None):
    """``(members, m, info)`` -- the exact homometric family of ``a`` (vendored).
    ``max_units``: above it no members are built (``info['not_expanded']``)."""
    from fastscan import _xrr_vendor as V
    mem, m, info = V.spectral_members(np.asarray(a, float), float(contrast), return_info=True,
                                      max_units=max_units)
    return [np.asarray(g, float) for g in mem], int(m), info


def is_physical(g, rho_top, rho_lo, rho_hi):
    cells = float(rho_top) + np.cumsum(np.asarray(g, float))[:-1]
    return bool(np.all(cells >= rho_lo) and np.all(cells <= rho_hi))


def physical_members(members, rho_top, rho_lo, rho_hi):
    return [g for g in members if is_physical(g, rho_top, rho_lo, rho_hi)]


def aligned_deviation(p1, p2, max_shift, stride=1):
    """min over shifts s = k*stride, |s| <= max_shift samples, of max|p1 - p2(shifted)|.

    Both profiles must be sampled on the same uniform z grid with their bulk values
    reached at both ends. Grid solutions share the lattice dz, so a translate of one is
    an integer number of CELLS away: sample at dz/stride and pass ``stride``."""
    n = len(p1)
    max_shift = min(int(max_shift), (n - 1) // stride * stride)
    return float(_aligned_dev(np.ascontiguousarray(p1, dtype=np.float64), np.ascontiguousarray(p2, dtype=np.float64),
                              int(max_shift), int(stride), np.inf))


def within(p1, p2, max_shift, stride, tol):
    """``aligned_deviation(p1, p2, max_shift, stride) <= tol``, answered early (2026-12-21): a
    shift is abandoned at its first sample further than ``tol`` apart and the search stops at
    the first shift within it. Identity clustering of ~200 distinct EDPs spent ~20 s in
    aligned_deviation (80 000 pairs x shifts), one re-apply of a saved result taking that long."""
    n = len(p1)
    max_shift = min(int(max_shift), (n - 1) // stride * stride)
    return bool(_aligned_dev(np.ascontiguousarray(p1, dtype=np.float64), np.ascontiguousarray(p2, dtype=np.float64),
                             int(max_shift), int(stride), float(tol)) <= tol)


@njit(cache=False)
def _aligned_dev(p1, p2, max_shift, stride, tol):
    """min over shifts of max |p1 - p2(shifted)|; with a finite ``tol``, any value <= tol may be
    returned as soon as one shift is within it, and shifts further than tol are cut short."""
    n = p1.shape[0]
    best = np.inf
    cut = tol if tol < np.inf else np.inf
    sh = -max_shift
    while sh <= max_shift:
        v = 0.0
        lim = best if best < cut else cut
        if sh >= 0:
            for i in range(n - sh):
                d = abs(p1[i + sh] - p2[i])
                if d > v:
                    v = d
                    if v > lim:
                        break
        else:
            for i in range(n + sh):
                d = abs(p1[i] - p2[i - sh])
                if d > v:
                    v = d
                    if v > lim:
                        break
        if v < best:
            best = v
            if tol < np.inf and best <= tol:
                return best
        sh += stride
    return best


def best_shift(p_ref, p, max_shift, stride=1):
    """The sample shift aligning ``p`` onto ``p_ref`` (for display)."""
    best, arg = np.inf, 0
    n = len(p)
    max_shift = min(int(max_shift), (n - 1) // stride * stride)
    for sh in range(-max_shift, max_shift + 1, stride):
        a, b = (p_ref[sh:], p[:n - sh]) if sh >= 0 else (p_ref[:sh], p[-sh:])
        v = float(np.max(np.abs(a - b)))
        if v < best:
            best, arg = v, sh
    return arg


def cluster_profiles(profiles, tol, max_shift, stride=1):
    """Greedy translation-aligned clustering in the given (pre-sorted) order.

    Returns a list of representative indices and, for each input, its cluster id."""
    reps = []
    lab = np.full(len(profiles), -1, dtype=int)
    for i, p in enumerate(profiles):
        for ci, j in enumerate(reps):
            if within(profiles[j], p, max_shift, stride, tol):
                lab[i] = ci
                break
        else:
            reps.append(i)
            lab[i] = len(reps) - 1
    return reps, lab


def near_vacuum_top(cells, rho_top, frac=0.15, contrast=None):
    """True when the first cell is within ``frac`` of the contrast of the top bulk --
    the "empty top box" pattern the skill records (often a translation artefact)."""
    c = contrast if contrast is not None else max(np.max(np.abs(cells - rho_top)), 1e-12)
    return bool(abs(cells[0] - rho_top) < frac * abs(c))
