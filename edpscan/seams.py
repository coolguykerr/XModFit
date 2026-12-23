"""Scan seams for files with no stitching metadata (legacy reductions, stock XModFit).

**Detection.** Within one scan the counting error follows the count rate, so the relative
error sigma/R scales as 1/sqrt(R_raw) (times a slowly varying factor). When the next scan
starts with fewer absorbers the count rate jumps and sigma/R drops abruptly. A point is
flagged when its observed sigma/R ratio to the previous point is below ``thresh`` times the
counting prediction sqrt(R_raw[i-1]/R_raw[i]). For R/R_F data R_raw = (R/R_F) * R_F.

Measured on the NX DPPC scans 6-9 (legacy LSS_Reader file, true joins from the LSS_Reader2
sidecar of the same scans): flags q = 0.0350, 0.0425, 0.0900, 0.1700, 0.2000 -- all three joins
(0.035, 0.090, 0.170) plus the ends of two averaged overlaps (the legacy merge halves the
error there). A drop must persist to the next point (2026-12-14): a point re-measured within
one segment -- the same q twice, the repeat counted longer -- drops once and comes back, and
was every false seam the old rule found in the bilayer bundle (13 false; 6 remain, all where
the counting time changes inside one attenuator segment, which the error column alone cannot
tell from a join). Extra boundaries are not free: each adds a segment to the random walk.
Error bars that were floored, rescaled or set to a constant percentage defeat the
detector: check the result on the reflectivity plot.

**Model.** The seams become a multiplicative "stitch" term -- the same form as an
LSS_Reader2 sidecar's: C = diag(e^2) + (r W) Sigma (r W)^T, W one-hot by segment, Sigma a
random walk of independent per-join log steps of size ``step`` (first segment anchored;
yscale is profiled anyway). It goes through the tool's existing GLS path, so nothing new is
fitted and certification is unchanged. Large ``step`` approaches free per-segment scales
(the 2026-12-11 Lipid1 experiment); small ``step`` approaches ignoring the seams. By default
the scan estimates ``step`` from the data (:func:`estimate_step`, maximum likelihood); the
fixed 2 % prior inflated the errors 2.3-6.4x on the real-data campaign and hid misfits.
"""
import numpy as np

from . import parratt as P

DEFAULT_STEP = 0.02         # 2 % per join: covers the 1-2 % steps fitted on Lipid1_Data1
DEFAULT_THRESH = 0.8


def detect(q, r, e, rho_top=0.0, rho_bottom=0.334, E=10.0, rrf=True, thresh=DEFAULT_THRESH, min_gap=2):
    """First q of each new segment (sorted q). ``rrf``: r is R/R_F (else raw R)."""
    q = np.asarray(q, float); r = np.asarray(r, float); e = np.asarray(e, float)
    o = np.argsort(q)
    q, r, e = q[o], r[o], e[o]
    raw = r * P.fresnel(q, rho_top, rho_bottom, P.lam_from_E(E)) if rrf else r
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = e / np.abs(r)
        pred = np.sqrt(np.abs(raw[:-1]) / np.abs(raw[1:]))
        ratio = (rel[1:] / rel[:-1]) / pred
    ok = np.isfinite(ratio) & (r[1:] > 0) & (r[:-1] > 0)
    out = []
    last = -10
    for i in np.flatnonzero(ok & (ratio < thresh)) + 1:
        if i - last < min_gap:
            continue
        # Persistence: a new segment keeps its higher count rate, so the next point must sit
        # below the counting prediction from the point before the candidate as well. A point
        # re-measured within one segment (the same q twice, the repeat counted longer: every
        # false seam in the four bilayer-bundle files, 2026-12-11) drops once and comes back.
        # The last point cannot be checked and is not flagged (a one-point segment).
        if i + 1 >= len(q) or not (r[i + 1] > 0):
            continue
        with np.errstate(divide='ignore', invalid='ignore'):
            pred2 = np.sqrt(abs(raw[i - 1]) / abs(raw[i + 1]))
            ratio2 = (rel[i + 1] / rel[i - 1]) / pred2
        if not (np.isfinite(ratio2) and ratio2 < thresh):
            continue
        out.append(float(q[i]))
        last = i
    return out


def labels(q, seams):
    """Segment index of each point (0 for the first segment)."""
    return np.searchsorted(np.sort(np.asarray(seams, float)) - 1e-9, np.asarray(q, float))


def _stitch_term(q, r, seams):
    """(r W) Sigma_1 (r W)^T for a unit step: the stitch covariance is diag(e^2) + step^2 * this."""
    q = np.asarray(q, float); r = np.asarray(r, float)
    lab = labels(q, seams)
    K = int(lab.max()) + 1 if len(lab) else 1
    W = np.zeros((len(q), K))
    W[np.arange(len(q)), lab] = 1.0
    m = np.arange(K)
    Sigma = np.minimum.outer(m, m).astype(float)    # random walk, segment 0 anchored
    G = r[:, None] * W
    return G @ Sigma @ G.T


def stitch_covariance(q, r, e, seams, step=DEFAULT_STEP):
    """C (N x N, aligned with the inputs) for independent errors ``e`` plus a random-walk
    stitch term with one log step of size ``step`` at every seam, loaded by ``r``: the data in
    data mode, the model curve in model mode (``scan.run_scan``, Settings.cov_mode)."""
    e = np.asarray(e, float)
    return np.diag(e ** 2) + float(step) ** 2 * _stitch_term(q, r, seams)


STEP_BOUNDS = (0.001, 0.10)


def estimate_step(q, r, e, seams, model, bounds=STEP_BOUNDS, load=None):
    """``(step, info)``: the per-seam log step that maximises the Gaussian likelihood of the
    residual ``r - model`` under C(step) = diag(e^2) + step^2 B (B: :func:`_stitch_term`).

    Empirical Bayes: the step is as large as the residual's segment-wise level shifts say,
    not a fixed prior. A fixed 2 % (the old default) inflated the effective errors 2.3-6.4x on
    the TIM/bilayer files, so seam-mode chi2/N near 1 hid misfits of 3-22 on the error column
    (P3, real-data campaign 2026-12-11). The residual should come from a fit made with the
    seams modelled (any reasonable step): that keeps the model from bending into the steps.
    ``info['at_bound']`` marks an estimate on either bound.

    ``load``: the intensity the multiplicative step is loaded by (None: the data ``r``, data mode;
    the model curve in model mode, which avoids Peelle's bias -- see ``scan.run_scan``)."""
    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import minimize_scalar
    q = np.asarray(q, float); r = np.asarray(r, float); e = np.asarray(e, float)
    res = r - np.asarray(model, float)
    B = _stitch_term(q, r if load is None else np.asarray(load, float), seams)
    D = np.diag(e ** 2)

    def nll(ls):
        C = D + np.exp(2.0 * ls) * B
        try:
            cf = cho_factor(C, lower=True)
        except np.linalg.LinAlgError:
            return 1e300
        return 0.5 * float(res @ cho_solve(cf, res)) + float(np.sum(np.log(np.diag(cf[0]))))

    lo, hi = np.log(bounds[0]), np.log(bounds[1])
    grid = np.linspace(lo, hi, 25)
    vals = [nll(x) for x in grid]
    k = int(np.argmin(vals))
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    if b > a:
        opt = minimize_scalar(nll, bounds=(a, b), method='bounded', options=dict(xatol=1e-4))
        ls = float(opt.x) if opt.fun <= vals[k] else float(grid[k])
    else:
        ls = float(grid[k])
    step = float(np.exp(ls))
    at_bound = bool(ls <= lo + 0.05 or ls >= hi - 0.05)
    return step, dict(nll=float(nll(ls)), at_bound=at_bound,
                      nll_no_step=float(nll(lo)), seams=len(seams))
