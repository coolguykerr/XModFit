"""Dataset preparation from the XModFit host: guards, window, normalisation, defaults.

Only :func:`from_host` touches the host; everything else takes arrays so it is testable
without Qt.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import os

import numpy as np

from . import parratt as P

# Functions whose output is RAW R times a beam-footprint factor: the footprint must be
# removed before a model-independent analysis, so these are refused rather than divided.
FOOTPRINT_MODELS = ('XLayers_Beamfootprint',)
MIXTURE_MODELS = ('XLayers_Biphasic', 'XLayers_Triphasic')
RAW_R_HIGH_Q_MAX = 1e-3       # same discriminator as fastscan.homometry.convention_warning


class NotApplicable(Exception):
    """The tool cannot run on the current selection (the message says why)."""


@dataclass
class Prepared:
    q: np.ndarray
    r: np.ndarray                 # R/R_F
    e: np.ndarray
    dataset: str                  # the host key "<n><>path"
    path: str
    model: str                    # class name of the current function
    rho_top: float
    rho_bottom: float
    E: float
    normalised_here: bool         # True when raw R was divided by R_F in this tool
    lateral: str                  # default lateral regime suggested by the model
    notes: List[str] = field(default_factory=list)
    C: Optional[np.ndarray] = None          # covariance of (q, r), R/R_F units (None: independent e)
    C_native: Optional[np.ndarray] = None   # the same in the model's own units (for the R check/refine)
    cov_source: str = ''
    sidecar: str = ''                       # a sidecar attached to, or lying next to, the data file ('' = none)
    cov_native: Optional[object] = None     # f -> C_native with the multiplicative terms loaded by the curve f (the
                                            # model's own units, same points as C_native): model mode (Settings.cov_mode)


def joint_fit_active(host):
    if hasattr(getattr(host, 'fit', None), 'objectives'):
        return True
    jp = getattr(host, 'jointFitPanel', None)
    try:
        return bool(getattr(host, 'jointFitEnabled', False) and jp is not None
                    and len(jp.datasetList.selectedItems()) > 0 and len(jp.spec.datasets) >= 2)
    except Exception:
        return False


def looks_raw(q, r):
    q = np.asarray(q, float); r = np.asarray(r, float)
    hi = q >= (q.min() + 0.5 * (q.max() - q.min()))
    return bool(hi.any() and np.median(r[hi]) < RAW_R_HIGH_Q_MAX)


def layer_bulks(func):
    """(rho_top, rho_bottom) from the first layer table of an XLayers-family model."""
    mpar = getattr(func, '__mpar__', None)
    params = getattr(func, 'params', None)
    if not mpar:
        return None
    mkey = list(mpar.keys())[0]
    tab = mpar[mkey]
    if 'rho' not in tab:
        return None
    n = len(tab['rho'])
    try:
        top = params['__%s_rho_%03d' % (mkey, 0)].value
        bot = params['__%s_rho_%03d' % (mkey, n - 1)].value
    except Exception:
        top, bot = tab['rho'][0], tab['rho'][-1]
    return float(top), float(bot)


def lateral_default(func):
    name = type(func).__name__
    if name in MIXTURE_MODELS:
        if getattr(func, 'coherrent', False):
            return 'coherent'
        return 'incoherent'
    # models with an explicit lateral-averaging switch (e.g. XLayers_Periodic_Dist: domains of
    # different repeat number N averaged incoherently) -- one curve, many profiles
    if str(getattr(func, 'averaging', '')).lower() == 'incoherent':
        return 'incoherent'
    return 'coherent'


def host_fit_like(host, fname):
    """A stand-in with a Fit's ``x``, ``y``, ``yerr`` for dataset ``fname``, read straight from the
    host's data store, for when the main window has no function (so no Fit)."""
    d = getattr(host, 'data', {}).get(fname)
    if not d:
        raise NotApplicable('The selected dataset has no data.')

    class _FitLike(object):
        func = None
        cov = None
    f = _FitLike()
    if len(d) > 1:
        f.x = {k: np.asarray(v['x'], float) for k, v in d.items()}
        return f
    col = d[list(d.keys())[0]]
    f.x, f.y, f.yerr = (np.asarray(col['x'], float), np.asarray(col['y'], float),
                        np.asarray(col['yerr'], float))
    return f


def sidecar_next_to(path):
    """The LSS_Reader2 sidecar written beside a data file (``<stem>.cov.json``), or ''."""
    if not path:
        return ''
    cand = os.path.splitext(path)[0] + '.cov.json'
    return cand if os.path.isfile(cand) else ''


def seam_policy(prep):
    """``(detect, note)``: whether the dialog may detect and model scan seams by default.

    Not when a sidecar exists for the data -- attached or merely lying next to the file,
    used or not. Its stitch term is the patching's own account of the seams, and an
    LSS_Reader2 file's error column (sqrt diag C) already contains each point's share of the
    stitch variance, so detected seams on top would count the same uncertainty twice; on
    such files the detector also over-flags (interleaved overlap points: 9 "seams" for 3
    joins on the NX file). Seams the user types in are still honoured."""
    if prep is None:
        return False, ''
    if prep.C is not None:
        return False, 'the sidecar models the seams'
    if prep.sidecar:
        return False, ('a sidecar exists for these data (%s): seams are not detected -- attach it '
                       '(Load covariance) rather than modelling seams; seams typed in are still used'
                       % os.path.basename(prep.sidecar))
    return True, ''


def active_index(fit, xmin, xmax):
    """Indices of the points ``Fit.perform_fit`` would fit (window, then mask) -- the same
    selection as ``fastscan.core.active_arrays``, returned as indices so a covariance can
    be restricted to the same rows."""
    from Fit_Routines import _window_indices
    x = np.asarray(fit.x, dtype=float)
    imin, imax = _window_indices(x, xmin, xmax)
    idx = np.arange(imin, imax + 1)
    mask = getattr(fit, 'mask', None)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)[imin:imax + 1]
        idx = idx[m[:len(idx)]]
    return idx


def aligned_covariance(cov, x):
    """``cov`` restricted to the points ``x`` (the host keeps a sidecar on the FULL dataset
    and the Fit may hold a pre-sliced window). None when ``x`` is not a subset of cov.x."""
    x = np.asarray(x, float)
    if cov.n == len(x):
        return cov
    cx = np.asarray(cov.x, float)
    j = np.clip(np.searchsorted(cx, x), 0, len(cx) - 1)
    jm = np.clip(j - 1, 0, len(cx) - 1)
    pick = np.where(np.abs(cx[jm] - x) < np.abs(cx[j] - x), jm, j)
    if not np.allclose(cx[pick], x, rtol=1e-6, atol=0.0):
        return None
    return cov.subset(pick)


def covariance_for(cov, x, y, idx):
    """``(C, y_fit, note)``: the covariance of rows ``idx`` of a ``covariance_core``
    DatasetCovariance (e.g. an LSS_Reader2 sidecar), assembled the way the main fit does on
    a Linear scale in DATA mode (multiplicative terms loaded by the data); C is None, with
    the reason in ``note``, when the covariance does not belong to these data."""
    import covariance_core as cc
    x = np.asarray(x, float)
    probs = cov.match_problems(x, y)
    if cov.n != len(x) and not probs:
        probs = ['covariance has %d points but the data have %d' % (cov.n, len(x))]
    src = getattr(cov, 'source', '') or '<in memory>'
    if probs:
        return None, None, 'covariance %s does not match the data (%s): independent errors used' % (
            os.path.basename(src), '; '.join(probs))
    yf = np.asarray(cov.y_for_fit(np.asarray(y, float)), float)
    sub = cov.subset(np.asarray(idx))
    d = yf[np.asarray(idx)]
    C, warn = cc.assemble([cc.Block(sub, d, np.asarray(sub.sigma_meas, float), d, name='')], 'Linear')
    terms = ', '.join(t.name for t in sub.terms) or 'measurement only'
    note = 'covariance %s (terms: %s; data mode)' % (os.path.basename(src), terms)
    if warn:
        note += '; ' + '; '.join(warn)
    return C, d, note


def covariance_model_for(cov, x, y, idx):
    """``f -> C``: the covariance of rows ``idx`` (as :func:`covariance_for`) with its
    multiplicative terms loaded by the curve ``f`` on those rows instead of the data -- the main
    fit's model mode (spec 17 4.4), which avoids Peelle's bias. None when the covariance does not
    belong to these data."""
    import covariance_core as cc
    x = np.asarray(x, float)
    if cov.match_problems(x, y) or cov.n != len(x):
        return None
    yf = np.asarray(cov.y_for_fit(np.asarray(y, float)), float)
    sub = cov.subset(np.asarray(idx))
    d = yf[np.asarray(idx)]
    sig = np.asarray(sub.sigma_meas, float)

    def build(f):
        return cc.assemble([cc.Block(sub, d, sig, np.asarray(f, float), name='')], 'Linear')[0]
    return build


def normalise(q, r, e, rho_top, rho_bottom, E):
    rf = P.fresnel(q, rho_top, rho_bottom, P.lam_from_E(E))
    return r / rf, e / rf


def from_host(host, use_covariance=True):
    """Prepare the currently selected individual dataset. Raises :class:`NotApplicable`.

    With ``use_covariance`` and a covariance attached to the dataset's fit (``fit.cov``,
    e.g. an LSS_Reader2 sidecar), the prepared data carry its full matrix C on the fitted
    points; otherwise only the error column is used."""
    if joint_fit_active(host):
        raise NotApplicable('A joint fit is active. This tool analyses ONE individual dataset: '
                            'select it in the individual data list.')
    names = getattr(host, 'sfnames', None) or []
    if not names:
        raise NotApplicable('No dataset is selected in the individual data list.')
    fname = names[-1]
    fit = getattr(host, 'fit', None)
    func = getattr(fit, 'func', None) if fit is not None else None
    notes = []
    if func is None:
        # 2026-12-21: no function needed -- the tool picks its own box model; the data come from
        # the host's data store (a Fit-like stand-in, so the fit window and an attached
        # covariance are read as for a Fit)
        fit = host_fit_like(host, fname)
        notes.append('no function in the main window: bulk densities and energy from the boxes below, '
                     'raw R vs R/R_F guessed from the data')
    if isinstance(fit.x, dict):
        raise NotApplicable('The selected dataset has several columns; the tool needs a single '
                            'reflectivity curve.')
    from fastscan.core import active_arrays
    q, y, err = active_arrays(fit, host.xmin[fname], host.xmax[fname])
    model = type(func).__name__ if func is not None else '(none)'
    if len(names) > 1:
        notes.append('%d datasets are selected; analysing the detail dataset %s only'
                     % (len(names), fname.split('<>')[-1]))
    if model in FOOTPRINT_MODELS:
        raise NotApplicable('%s fits raw R including a beam-footprint factor. Remove the footprint '
                            '(footprint-corrected R/R_F) before a model-independent analysis.' % model)
    bulks = layer_bulks(func) if func is not None else None
    if bulks is None:
        rt, rb = 0.0, 0.334
        notes.append('bulk densities not taken from the model (no layer table): using 0 / 0.334')
    else:
        rt, rb = bulks
    E = float(getattr(func, 'E', 10.0))
    rrf = getattr(func, 'rrf', None) if func is not None else None
    raw = (rrf is False) or (rrf is None and looks_raw(q, y))
    if rrf is True and looks_raw(q, y):
        notes.append('the model says R/R_F but the data look like raw R; treated as raw')
        raw = True
    elif rrf is False and not looks_raw(q, y):
        # the converse: dividing R/R_F by R_F again would scramble the curve without an error
        notes.append('the model is set to raw R but the data look like R/R_F (median %.3g over the upper '
                     'half of q, raw R is below %g there); treated as R/R_F' % (
                         float(np.median(np.asarray(y, float)[np.asarray(q, float) >= q.min() + 0.5 * (q.max() - q.min())])),
                         RAW_R_HIGH_Q_MAX))
        raw = False
    C = C_native = cov_native = None
    cov_source = ''
    cov = None
    attached = (getattr(host, 'covariances', None) or {}).get(fname) or getattr(fit, 'cov', None)
    sidecar = (os.path.basename(getattr(attached, 'source', '') or '') or 'attached') if attached is not None \
        else sidecar_next_to(fname.split('<>')[-1])
    if use_covariance:
        # the host keeps the sidecar per dataset (Load covariance) and hands it to the Fit
        # only at fit/plot time, so read it there first, then fall back to fit.cov
        cov = (getattr(host, 'covariances', None) or {}).get(fname) or getattr(fit, 'cov', None)
        if cov is not None and hasattr(cov, 'match_problems'):
            cov = aligned_covariance(cov, fit.x) or cov
    if cov is not None and hasattr(cov, 'match_problems'):
        try:
            idx = active_index(fit, host.xmin[fname], host.xmax[fname])
            C_native, y_fit, note = covariance_for(cov, fit.x, fit.y, idx)
            notes.append(note)
            cov_native = covariance_model_for(cov, fit.x, fit.y, idx) if C_native is not None else None
            if C_native is not None:
                y = y_fit
                err = np.sqrt(np.diag(C_native))
                cov_source = os.path.basename(getattr(cov, 'source', '') or '')
        except Exception as exc:                 # degrade and report
            notes.append('covariance not used (%s): independent errors' % exc)
            C_native = cov_native = None
    if raw:
        rf = P.fresnel(q, rt, rb, P.lam_from_E(E))
        y, err = y / rf, err / rf
        if C_native is not None:
            C = C_native / rf[:, None] / rf[None, :]
        notes.append('raw R divided by R_F(q; %.4g, %.4g) at %.3g keV' % (rt, rb, E))
    elif C_native is not None:
        C = C_native
    e = np.maximum(np.asarray(err, float), 1e-12)
    return Prepared(q=np.asarray(q, float), r=np.asarray(y, float), e=e, dataset=fname,
                    path=fname.split('<>')[-1], model=model, rho_top=rt, rho_bottom=rb, E=E,
                    normalised_here=bool(raw), lateral=lateral_default(func) if func is not None else 'coherent',
                    notes=notes, C=C, C_native=C_native, cov_source=cov_source, sidecar=sidecar,
                    cov_native=cov_native)
