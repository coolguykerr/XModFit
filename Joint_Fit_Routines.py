"""
Joint_Fit_Routines.py  --  the XModJointFit joint-fit engine ("Option B")
=========================================================================

A generalized joint / global objective for XModFit, modelled on refnx's
``GlobalObjective`` pattern.  It sits *alongside* the stock single-dataset
``Fit`` (in ``Fit_Routines.py``) and is only used when the user explicitly
requests a joint fit; a 1-dataset, no-covariance ``JointFit`` reduces exactly
to the stock ``Fit`` behaviour (regression-tested).

Two orthogonal mechanisms (see the implementation plan, sections 3 / 5 / 5a):

  * **Axis 1 -- parameter sharing.**  Structural parameters (e.g. theta / phi /
    protins for XLayersPDB, or any XLayers scalar) can be tied across datasets.
    A shared parameter keeps a BARE global name in ``master_params``; every
    per-dataset parameter is namespaced ``d{i}_<name>`` (scalars) or
    ``__d{i}_<mkey>_<pkey>_<num>`` (multipar).  Sharing is expressed with lmfit
    ``expr`` / a single shared key, so it round-trips through the ``.par`` format
    unchanged and needs no minimizer change.

  * **Axis 2 -- cross-dataset error covariance.**  When a covariance is attached,
    the residual concatenates the *raw* (data - fit) in absolute units and
    returns the whitened residual ``L^{-1} (d - f)`` where ``L = chol(C_full)``.
    Under ``leastsq`` / ``least_squares`` this makes the minimized quantity
    ``(d-f)^T C^{-1} (d-f)`` = generalized least squares, and lmfit's
    Jacobian-based ``.covar`` then gives correct GLS parameter uncertainties --
    NO MCMC required.  Under emcee (``is_weighted=True``) the same whitened
    residual is exactly the multivariate-normal log-likelihood (the det(C) term
    is parameter-independent and drops out).

The two are kept composable per plan section 5a: the residual branches ONLY on
"is a covariance attached?", never on "are parameters shared?".  So a future
combined fit (shared params AND cross-dataset covariance) is a no-rewrite
addition.

The class is head-less testable: PyQt5 is imported if available, otherwise a
no-op shim stands in for QObject / pyqtSignal so the numerical core runs under
plain Python for validation.
"""

import contextlib
import numpy as np
from lmfit import fit_report, Minimizer, Parameters
from lmfit.minimizer import SEED_UNIFORM_FRAC, WALKERS_PER_BASIN, SEED_BASIN_REL_TOL
from Fit_Routines import _window_indices   # one definition of the x window

try:
    from scipy.linalg import solve_triangular as _solve_tri
except Exception:                                        # pragma: no cover
    _solve_tri = None

import joint_covariance as jcov
import covariance_core as cc

# --------------------------------------------------------------------------- #
#  Optional-PyQt shim (so the engine runs head-less for validation)
# --------------------------------------------------------------------------- #
try:
    from PyQt5.QtCore import pyqtSignal, QObject
    _HAVE_QT = True
except Exception:                                        # pragma: no cover
    _HAVE_QT = False

    class QObject:                                       # minimal stand-in
        def __init__(self, parent=None):
            pass

    class _DummySignal:
        def connect(self, *a, **k):
            pass

        def disconnect(self, *a, **k):
            pass

        def emit(self, *a, **k):
            pass

    def pyqtSignal(*a, **k):
        return _DummySignal()


# --------------------------------------------------------------------------- #
#  JointFit
# --------------------------------------------------------------------------- #
class ShareMismatchError(ValueError):
    """The endpoints of one share-group disagree on ``min``, ``max`` or ``vary``.

    A shared parameter is ONE master parameter, so it can only have one set of
    bounds and one vary flag. Different start *values* are normal (each dataset
    seeded from its own individual fit) and only warn; different bounds or vary
    are a real conflict and refuse unless ``on_mismatch='first'``."""


class _RunWarning(str):
    """A ``JointFit.warnings`` entry added by ``perform_fit`` (run-time), as
    opposed to one added by ``build_master_params`` (build-time). The subclass is
    the bookkeeping: the next ``perform_fit`` drops exactly these entries."""


class _Downgrade(_RunWarning):
    """A run-time warning recording a covariance downgrade (spec 6.5): the fit
    continued in a weaker mode. Any of these puts ``DEGRADED FIT:`` on the
    report's first line."""


def _fmt_num(v):
    return '%.10g' % v


def chisqr_on(func, x, y, yerr, idx, masked_x=False, imin=None, imax=None):
    """Plain chi-square Sum(((y-f)/yerr)^2) of ``func`` on the points ``idx``.

    ``idx`` are integer indices into the full ``x``/``y``/``yerr`` (see
    JointFit.active_index). The model is evaluated on the objective's whole
    window x[imin:imax+1], as JointFit.residual does, and ``idx`` is then
    selected. Pass the objective's ``imin``/``imax``; without them the window
    falls back to x[idx.min():idx.max()+1], which differs when the mask drops
    points at a window edge (only matters for a model that is not pointwise
    in x). With ``masked_x`` (a ``__masked_x__`` model; the objective's
    ``yfit_masked``) the model is evaluated on the active points only, so its
    output is already selected and must not be masked again.
    Returns (chisqr, len(idx)).
    """
    idx = np.asarray(idx, dtype=int)
    if len(idx) == 0:
        return 0.0, 0
    x, y, yerr = np.asarray(x), np.asarray(y), np.asarray(yerr)
    func.__fit__ = False
    if masked_x:
        func.x = x[idx]
        f = np.asarray(func.y(), dtype=float)
    else:
        lo = int(idx.min()) if imin is None else int(imin)
        hi = int(idx.max()) if imax is None else int(imax)
        func.x = x[lo:hi + 1]
        f = np.asarray(func.y(), dtype=float)[idx - lo]
    e = np.where(np.abs(yerr[idx]) < 1e-30, 1.0, yerr[idx])
    return float(np.sum(((y[idx] - f) / e) ** 2)), int(len(idx))


def _library_result(jf, record):
    """The stand-in result of a fit reopened from a library entry (WS3 spec 6.4 step 5):
    an ``lmfit.minimizer.MinimizerResult`` filled from the record, its attributes set
    through lmfit's public API only. This is the one place that builds one, so a future
    lmfit change is one edit here. ``params`` is a copy of ``jf.master_params`` with the
    stored standard errors."""
    from lmfit.minimizer import MinimizerResult
    res = record.result or {}
    params = jf.master_params.copy()
    for k, p in params.items():
        se = (record.params.get(k) or {}).get('stderr')
        p.stderr = None if se is None else float(se)
    r = MinimizerResult()
    r.params = params
    r.chisqr = float(res['chisqr'])
    r.redchi = None if res.get('redchi') is None else float(res['redchi'])
    r.ndata = int(res['ndata'])
    r.nvarys = int(res['nvarys'])
    r.nfree = r.ndata - r.nvarys
    r.nfev = None if res.get('nfev') is None else int(res['nfev'])
    r.method = str(res.get('method') or '')
    r.success = bool(res.get('success'))
    r.message = str(res.get('message') or '')
    r.var_names = list(record.var_names or ())
    r.covar = None if record.covar is None else np.array(record.covar, float)
    r.errorbars = r.covar is not None
    r.aborted = False
    if r.ndata > 0:                     # as lmfit's own statistics (its chisqr floor)
        n2ll = r.ndata * np.log(max(r.chisqr, 1.e-250 * r.ndata) / r.ndata)
        r.aic = float(n2ll + 2 * r.nvarys)
        r.bic = float(n2ll + np.log(r.ndata) * r.nvarys)
    else:                               # never unset: fit_report reads them
        r.aic = r.bic = float('nan')
    r._cov_stamp = jf._cov_data_stamp()
    r._from_library = record.id
    mc = res.get('mcmc')                # spec 34 5.10: older records have none
    jf.mcmc_summary = None if mc is None else dict(mc)
    return r


class JointFit(QObject):
    # same signature as Fit.functionCalled so the GUI callbacks are reusable
    functionCalled = pyqtSignal(dict, int, np.ndarray, str)

    def __init__(self, parent=None):
        QObject.__init__(self, parent)
        self.objectives = []          # list of dicts (see add_dataset)
        self.master_params = Parameters()
        self.param_map = {}           # master_key -> [(obj_idx, local_key), ...]
        self.shared = []              # bare param names tied across datasets
        self.fitter = None
        self.result = None
        self.Niter = 0
        self.fit_abort = False
        self._current = 0             # index of the "current" objective (viewer)
        # covariance state: each objective's "cov" is a DatasetCovariance or None
        # (_use_cov / _use_footprint are read-only properties derived from them)
        self._L = None
        self._lik = None              # covariance_core.FrozenGaussian; _L is its L
        self._mcmc_cov = False        # the cov_on of the last perform_fit (MCMC decisions)
        self._mcmc_lik = None         # (stamp, lik, cov_mask, frozen) of the last cov MCMC
        self._mcmc_pool = None        # the one spawn pool of a running MCMC (spec 34 5.5)
        self.mcmc_summary = None      # JSON-able convergence summary of the last emcee run
        self.last_loo = None          # (stamp, joint_fit_stats.LOOResult) of the last LOO
        self._mcmc_post_sd = {}       # {master: posterior sd} of that run (post-burn)
        self._seeding = None          # 'joint' | 'individual' | 'per-dataset' | 'mixed' | None
        self._seed_basins = None
        self._cov_mask = None
        self._jitter = 0.0
        self._cov_scale = None        # fit scale _L was assembled for
        self._cov_warnings = []       # assemble/factorize warnings of this fit
        self._cov_factor_warnings = []  # factorize warnings of the last build
        self._cov_info_notes = []     # non-downgrade notes (points dropped)
        self._cov_ready = False
        self.covariance_mode = 'model'   # 'model' | 'data' (spec 4.4)
        self.cov_info = {}
        # optional per-parameter Gaussian priors (soft constraints):
        #   {master_key: (mu, sigma)} -> append (value - mu)/sigma to the residual.
        self._priors = {}
        # human-readable notes about the fit set-up (see _add_run_warning)
        self.warnings = []
        # WS2 reporting plumbing: quiet-evaluation flag, the masked blocks of the
        # last _build_chol, and the scale / method of the last perform_fit
        self._quiet = False
        self._last_blocks = None
        self._fit_scale = None
        self._fit_method = None
        self.last_snapshot = None     # joint_fit_stats.JointSnapshot of the last fit
        self.last_diagnostics = None  # the diagnostics dict _report rendered (WS3 records)
        # opt-in per-dataset error rescaling by sqrt(chi2_red) (WS2 spec 6.3), off by
        # default: None | 'per_dataset'; rescale_s are the factors in use (one per
        # objective, None when off) and rescale_info {'rounds','converged','nu'}
        self.rescale_errors = None
        self.rescale_inflate_only = False
        self.rescale_s = None
        self.rescale_info = {}
        # end-of-fit diagnostics in _report: 'full' (spec 6) or 'cheap' (no model
        # evaluations: the Fisher shares and the distance to the exact optimum are
        # skipped). Settable in code only.
        self.report_diagnostics = 'full'
        # the arguments of the last perform_fit and its windows as (imin, imax) per
        # objective name (leave-one-out refits reuse them); _window_override, when set,
        # makes _set_ranges take those indices instead of x values
        self._fit_args = None
        self._window_override = None
        # WS3 library (joint_fit_library.FitLibrary): the attached library (Task 9's
        # autosave hook), the id of the entry this fit was reopened from (lineage), and
        # that entry's FitRecord (set by restore_from_record)
        self.library = None
        self.library_parent = None
        self.library_record = None
        self.library_autosave_id = None      # the entry the last fit was autosaved as
        # the ``sources`` the autosave passes to spec_from_jointfit (the GUI sets the
        # data path, limit text, columns and x expression of each dataset; WS3 T13)
        self.library_sources = None

    # ----------------------------------------------------------------- #
    #  dataset registration
    # ----------------------------------------------------------------- #
    def add_dataset(self, name, funcClass=None, x=None, y=None, yerr=None,
                    func=None, cov=None, mask=None):
        """Register one dataset as a joint-fit objective.

        Parameters
        ----------
        name : str          dataset key (unique).
        funcClass : type    model class (e.g. XLayers); ignored if ``func`` given.
        func : instance      a pre-built model instance (alternative to funcClass).
        x, y, yerr : arrays  the data.  A legacy covariance (``replaces_y``)
                             OVERRIDES y / yerr with its ``y_corr`` / ``sigma_meas``.
        cov : covariance_core.DatasetCovariance, a legacy dict, or None.
                             A legacy dict (keys y_corr, sigma_meas, k_index,
                             SF_LIST, Sigma_logc[, v, var_fwhm], as returned by
                             ``joint_covariance.load_dataset_cov``) is converted
                             with ``covariance_core.from_legacy_meta``. A
                             covariance whose x (or v1 y) does not match the data
                             is dropped with a warning (spec 6.5, fit-time row).
                             Attaching a cov on ANY dataset turns on the joint
                             covariance-whitening residual for the whole fit.
        """
        if func is None:
            if funcClass is None:
                raise ValueError("add_dataset needs funcClass or func")
            func = funcClass()
        x = np.asarray(x, dtype=float)
        func.x = x
        if not getattr(func, "params", None):
            func.init_params()

        cov_notes = []
        legacy = None                 # a legacy covariance whose y_corr is fitted
        if cov is not None and not isinstance(cov, cc.DatasetCovariance):
            cov = cc.from_legacy_meta(cov, x, source='<dict>', loader='legacy-dict')
        if cov is not None:
            probs = cov.match_problems(x, y)
            if probs and cov.replaces_y is not None and cov.n == len(x):
                # legacy of the data's length: fall back to y_corr with sigma_meas,
                # as Fit does (spec 6.5; final review I1)
                cov_notes.append(_Downgrade(
                    "%s: covariance %s does not match the data (%s); fitted without its "
                    "correlated terms (corrected y with the measurement errors only)"
                    % (name, cov.source or '<in memory>', '; '.join(probs))))
                legacy, cov = cov, None
            elif probs:
                cov_notes.append(_Downgrade(
                    "%s: covariance %s does not match the data (%s); fitted without it"
                    % (name, cov.source or '<in memory>', '; '.join(probs))))
                cov = None
            else:
                legacy = cov if cov.replaces_y is not None else None
        y_use = np.zeros_like(x) if y is None else np.asarray(y, dtype=float)
        yerr_use = np.ones_like(x) if yerr is None else np.asarray(yerr, dtype=float)
        if legacy is not None:
            # legacy: the corrected data with the measurement-only error is the
            # dataset (also its no-covariance fallback, spec 6.5)
            y_use = np.asarray(legacy.y_for_fit(y_use), dtype=float)
            yerr_use = np.asarray(legacy.sigma_meas, dtype=float)

        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            # Assert rather than trust: the host builds masks from a DataFrame
            # column while _primary_curve registers x from the FIRST sub_key only.
            # Those are row-aligned today, and this is what makes a future
            # violation fail here at registration instead of silently
            # misaligning the covariance whitening later.
            if len(mask) != len(x):
                raise ValueError("mask for %r has %d points but x has %d"
                                 % (name, len(mask), len(x)))
        obj = {
            "name": name,
            "func": func,
            "x": x,
            "y": y_use,
            "yerr": yerr_use,
            "imin": 0,
            "imax": len(x) - 1,
            "imask": None,      # window-restricted mask, frozen by _set_ranges
            "yfit_masked": False,  # did evaluate() already apply imask to yfit?
            "mask": mask,       # full-length eligibility mask, or None
            "cov": cov,         # covariance_core.DatasetCovariance or None
            "cov_notes": cov_notes,   # downgrades decided here (re-added per fit)
            "legacy_y": legacy is not None,   # y/yerr are a legacy covariance's y_corr
        }
        self.objectives.append(obj)
        self._mcmc_lik = None           # a stored MCMC target belongs to the old datasets
        return obj

    def remove_dataset(self, name_or_index):
        """Remove one registered objective (by name or index).

        The caller must re-run ``build_master_params`` afterwards, because the
        per-dataset master keys are position-based (``d{i}_...``) and renumber
        when an earlier objective is dropped.  Covariance/Cholesky state is
        invalidated so the next ``perform_fit`` rebuilds it.  Also clears any
        Gaussian priors whose (now-stale) master keys may no longer exist.
        """
        idx = self._resolve_idx(name_or_index)
        del self.objectives[idx]
        if self._current >= len(self.objectives):
            self._current = max(0, len(self.objectives) - 1)
        # covariance is a property of the concatenation, which just changed
        self._L = None
        self._lik = None
        self._cov_ready = False
        # priors are keyed on master names that build_master_params will rebuild
        self._priors = {}

    def clear(self):
        """Drop all objectives and reset covariance/param state (fresh JointFit)."""
        self.objectives = []
        self.master_params = Parameters()
        self.param_map = {}
        self.shared = []
        self._current = 0
        self._L = None
        self._lik = None
        self._cov_mask = None
        self._jitter = 0.0
        self._cov_scale = None
        self._cov_ready = False
        self.cov_info = {}
        self._priors = {}
        self.warnings = []
        self._reset_mcmc_state()

    def _reset_mcmc_state(self):
        """Forget the last MCMC run's frozen target, summary and leave-one-out result (the
        datasets changed; final review I1)."""
        self._mcmc_lik = None
        self.mcmc_summary = None
        self._mcmc_post_sd = {}
        self._frozen_c_draws = None
        self.last_loo = None

    # ---- warnings bookkeeping ---------------------------------------- #
    # ``self.warnings`` holds build-time entries (reset by build_master_params)
    # and run-time entries (added by perform_fit). A perform_fit call replaces
    # only the run-time entries of its previous call, so build-time warnings
    # reach the report and neither kind piles up across re-fits.
    def _reset_run_warnings(self):
        self.warnings = [w for w in self.warnings if not isinstance(w, _RunWarning)]

    def _add_run_warning(self, msg):
        """Append a run-time warning (call from inside perform_fit)."""
        self.warnings.append(_RunWarning(msg))

    def _check_share_group(self, mkey, members, on_mismatch):
        """Compare every endpoint of one share-group to the first (01 6.8).
        Returns the group's warnings; mutates nothing.

        value differs        -> one build-time warning for the group.
        min/max/vary differs -> ShareMismatchError, or a warning if
                                ``on_mismatch == 'first'``.
        Bounds compare with ``==`` after ``float()``, so ``inf == inf``."""
        names = self.objective_names
        ps = [(names[idx], lk, self.objectives[idx]["func"].params[lk])
              for (idx, lk) in members]
        d0, lk0, p0 = ps[0]
        out = []
        if any(float(p.value) != float(p0.value) for (_, _, p) in ps[1:]):
            out.append(
                "shared %s: endpoints start at different values (%s); using %s=%s"
                % (mkey, ', '.join('%s=%s' % (d, _fmt_num(p.value)) for (d, _, p) in ps),
                   d0, _fmt_num(p0.value)))

        def bounds(p):
            return (float(p.min), float(p.max), bool(p.vary))
        if all(bounds(p) == bounds(p0) for (_, _, p) in ps[1:]):
            return out
        listing = ', '.join('(%s %r: min=%s, max=%s, vary=%s)'
                            % (d, lk, _fmt_num(bounds(p)[0]), _fmt_num(bounds(p)[1]),
                               bounds(p)[2])
                            for (d, lk, p) in ps)
        if on_mismatch == 'raise':
            raise ShareMismatchError(
                "shared %r (local %r): endpoints disagree on min/max/vary: %s. "
                "Make them agree, or apply the first endpoint's bounds/vary to all "
                "members (on_mismatch='first'; the GUI offers this as a Yes/No "
                "prompt)." % (mkey, lk0, listing))
        out.append(
            "shared %s: endpoints disagree on min/max/vary %s; bounds unified: "
            "every endpoint now uses the first endpoint's (%s) min/max/vary"
            % (mkey, listing, d0))
        return out

    def _unify_share_group(self, members):
        """Copy the first endpoint's min/max/vary onto every other endpoint's
        local Parameter (``on_mismatch='first'``). Without this, push_params
        writes the master value into a narrower local Parameter and lmfit's
        value setter clips it silently, so that dataset is evaluated at a
        different value from the one the master reports (final review I1)."""
        idx0, lk0 = members[0]
        p0 = self.objectives[idx0]["func"].params[lk0]
        for (idx, lk) in members[1:]:
            p = self.objectives[idx]["func"].params[lk]
            p.set(min=p0.min, max=p0.max, vary=p0.vary)

    @property
    def _use_cov(self):
        """True when any objective has a covariance attached (read-only; callers
        outside this file read it: lmfit/minimizer.py, xmodfit.py)."""
        return any(o.get("cov") is not None for o in self.objectives)

    @property
    def _use_footprint(self):
        """True when any attached covariance carries a ``beam_fwhm`` term."""
        return any(o.get("cov") is not None
                   and any(t.name == 'beam_fwhm' for t in o["cov"].terms)
                   for o in self.objectives)

    # ----------------------------------------------------------------- #
    #  parameter namespacing / master params
    # ----------------------------------------------------------------- #
    def _master_key(self, idx, local_key):
        """Map a per-objective local parameter name to its master name.

        Shared params keep a BARE global name; individuals are namespaced.
        Multipar keys ``__<mkey>_<pkey>_<num>`` become ``__d{i}_<mkey>_<pkey>_<num>``
        (pkey/num are underscore-free, so a downstream ``rsplit('_',2)`` recovers
        the parts even with a '_'-containing namespaced mkey -- this is the
        ``loadParameters`` fix at xmodfit.py lines ~3246/3254).
        """
        if local_key in self.shared:
            return local_key
        if local_key.startswith("__"):
            body = local_key[2:]
            mkey, pkey, num = body.rsplit("_", 2)
            return "__d%d_%s_%s_%s" % (idx, mkey, pkey, num)
        return "d%d_%s" % (idx, local_key)

    # ---- dataset-reference resolution (name or index -> index) ------- #
    def _resolve_idx(self, ref):
        if isinstance(ref, str):
            return self.objective_names.index(ref)
        return int(ref)

    # ---- share-group builders (convenience) -------------------------- #
    def share_all(self, local_key):
        """A share-group tying ``local_key`` across EVERY dataset that has it.

        Returns a group dict with ``bare=True`` so the master parameter keeps an
        un-namespaced global name -- this preserves the emcee angle gate
        (``var_names=='theta'``) for a shared XLayersPDB orientation (Axis-1)."""
        members = [(i, local_key) for i, o in enumerate(self.objectives)
                   if local_key in o["func"].params]
        if not members:
            raise ValueError(f"no dataset exposes parameter '{local_key}'")
        return {"members": members, "bare": True}

    def share_within(self, local_key, dataset_refs):
        """A share-group tying ``local_key`` across a SUBSET of datasets.

        ``dataset_refs`` is a list of dataset names or indices (e.g. all datasets
        on one wafer sharing a substrate parameter). Use this when the SAME local
        key names the parameter in every member (true for scalars, and for a
        layer row that sits at the same index in every member)."""
        members = [(self._resolve_idx(r), local_key) for r in dataset_refs]
        return {"members": members}

    def share_endpoints(self, endpoints):
        """A share-group over explicit ``(dataset_ref, local_key)`` endpoints.

        REQUIRED when a physically-shared parameter has DIFFERENT local keys in
        different datasets -- e.g. the SiO2 layer is ``__Model_d_005`` in a
        bilayer run but ``__Model_d_001`` in a bare-buffer run, yet both name the
        one oxide thickness on the same wafer.  ``push_params`` already routes one
        master value to heterogeneous local keys, so this Just Works."""
        return {"members": [(self._resolve_idx(r), lk) for (r, lk) in endpoints]}

    def build_master_params(self, shared=None, groups=None, on_mismatch='raise'):
        """Build ``master_params`` + ``param_map`` from the registered objectives.

        Two ways to declare sharing (they may be combined):

        * ``shared`` -- iterable of bare local names tied across ALL datasets
          (legacy convenience; each becomes a ``share_all`` group).  Default
          None.  ``shared=None, groups=None`` -> share nothing (pure Axis-2 /
          independent structural params).

        * ``groups`` -- list of share-group specs for ARBITRARY-SUBSET sharing
          (the substrate-per-wafer / bilayer-per-replicate case).  Each spec is a
          dict ``{'members': [(idx, local_key), ...], 'bare': bool, 'name': str}``
          -- build them with ``share_all`` / ``share_within`` / ``share_endpoints``.
          Every endpoint in a spec is tied to ONE master parameter; endpoints not
          claimed by any group become per-dataset (namespaced) parameters.

        This is the "per-parameter list of which datasets share it" scheme
        (equality via a shared lmfit parameter): substrate-across-a-wafer-subset,
        bilayer-across-a-replicate-subset, and per-dataset yscale/bkg can coexist
        in one fit.  It is Axis-1 (parameter sharing); it composes freely with the
        Axis-2 covariance because the residual branches only on "covariance
        attached?", never on "params shared?" (plan section 5a).

        The master parameter for a group inherits value/vary/bounds/brute_step
        from its FIRST endpoint's local parameter. The endpoints are checked
        first (``_check_share_group``): different start values add a warning to
        ``self.warnings``; different ``min``/``max``/``vary`` raise
        ``ShareMismatchError`` unless ``on_mismatch='first'``, which copies the
        first endpoint's min/max/vary onto every other endpoint's local
        Parameter (so push_params cannot clip a later endpoint) and warns.
        ``self.warnings`` is reset on every call.
        """
        if on_mismatch not in ('raise', 'first'):
            raise ValueError("on_mismatch must be 'raise' or 'first', got %r"
                             % (on_mismatch,))
        specs = []
        for nm in (shared or []):
            specs.append(self.share_all(nm))
        for g in (groups or []):
            specs.append(dict(g))

        # 0) resolve + check every group BEFORE mutating any state, so a
        #    refused build (ShareMismatchError) leaves the object as it was
        resolved, warnings, used_names = [], [], set()
        for gid, spec in enumerate(specs):
            members = [(self._resolve_idx(i) if not isinstance(i, int) else i, lk)
                       for (i, lk) in spec["members"]]
            if not members:
                continue
            mkey = spec.get("name") or self._group_master_key(
                gid, members[0][1], bare=spec.get("bare", False), used=used_names)
            used_names.add(mkey)
            warnings += self._check_share_group(mkey, members, on_mismatch)
            resolved.append((mkey, members))

        # every group passed the check: under 'first', unify the endpoints'
        # bounds/vary on the local Parameters so push_params cannot clip
        if on_mismatch == 'first':
            for (_mk, members) in resolved:
                self._unify_share_group(members)

        self.warnings = warnings
        self.shared = [nm for nm in (shared or [])]
        self.master_params = Parameters()
        self.param_map = {}

        # 1) claimed endpoints -> group master keys
        claimed = {}                       # (idx, lkey) -> master key
        for mkey, members in resolved:
            first_idx, first_lk = members[0]
            p0 = self.objectives[first_idx]["func"].params[first_lk]
            self.master_params.add(mkey, value=p0.value, vary=p0.vary,
                                   min=p0.min, max=p0.max, expr=None,
                                   brute_step=p0.brute_step)
            self.param_map[mkey] = []
            for (idx, lk) in members:
                if (idx, lk) in claimed:
                    raise ValueError(
                        f"endpoint ({idx},{lk}) is in more than one share-group")
                claimed[(idx, lk)] = mkey
                self.param_map[mkey].append((idx, lk))

        # 2) everything else -> individual (namespaced) master keys
        for idx, obj in enumerate(self.objectives):
            for lkey in obj["func"].params.keys():
                if (idx, lkey) in claimed:
                    continue
                mkey = self._master_key(idx, lkey)   # namespaced d{i}_ / __d{i}_
                p = obj["func"].params[lkey]
                if mkey not in self.master_params:
                    self.master_params.add(mkey, value=p.value, vary=p.vary,
                                           min=p.min, max=p.max, expr=None,
                                           brute_step=p.brute_step)
                    self.param_map[mkey] = []
                self.param_map[mkey].append((idx, lkey))
        return self.master_params

    def _group_master_key(self, gid, local_key, bare=False, used=None):
        """Master key for a share-group.

        ``bare`` (all-datasets share) keeps the local name un-namespaced so the
        emcee angle gate keeps firing (``theta``/``phi``).  A subset share is
        group-namespaced (``g{gid}_<name>`` / ``__g{gid}_<mkey>_<pkey>_<num>``);
        the ``g{gid}_`` prefix contains an underscore, which the loadParameters
        ``rsplit('_',2)`` fix (xmodfit.py ~3246/3254) already tolerates -- exactly
        like the per-dataset ``d{i}_`` scheme."""
        used = used or set()
        if local_key.startswith("__"):
            mkey, pkey, num = local_key[2:].rsplit("_", 2)
            cand = ("__%s_%s_%s" % (mkey, pkey, num) if bare
                    else "__g%d_%s_%s_%s" % (gid, mkey, pkey, num))
        else:
            cand = local_key if bare else "g%d_%s" % (gid, local_key)
        # guarantee uniqueness even if two bare groups collide (shouldn't happen)
        base, n = cand, 1
        while cand in used:
            cand = "%s_g%d" % (base, gid + n); n += 1
        return cand

    def set_shared_expr(self, master_key, expr):
        """Tie one master parameter to an expression of others (Axis 1 helper).
        Thin wrapper so callers/GUI don't touch lmfit directly."""
        self.master_params[master_key].set(expr=expr)

    def set_priors(self, priors):
        """Attach optional per-parameter Gaussian priors (soft constraints).

        ``priors`` is ``{master_key: (mu, sigma)}``.  Each entry appends one extra
        residual element ``(params[master_key].value - mu) / sigma`` to the
        (whitened, if a covariance is attached) residual vector, so least-squares
        minimizes ... + Σ_k ((v_k - mu_k)/sigma_k)^2 -- a Gaussian log-prior /
        Tikhonov term.  Composes with the Axis-2 covariance path and TRF: it is
        appended AFTER the whitening, because the prior is on a parameter, not on
        a data point, so it must not be mixed into the data covariance C.

        Use it to inform a low-leverage parameter (e.g. the buried Si/SiO2
        roughness, which the full cross-dataset covariance otherwise pulls to its
        bound) from an individual/diagonal fit value ± its stderr, WITHOUT hard-
        fixing it -- the parameter still floats and its posterior uncertainty is
        propagated.  Each prior adds 1 to ``ndata``/dof, exactly like an extra
        measurement, which is the correct accounting for a soft constraint.
        """
        bad = [k for k in priors if k not in self.master_params]
        if bad:
            raise KeyError(f"set_priors: unknown master keys {bad}")
        self._priors = {k: (float(mu), float(sig)) for k, (mu, sig) in priors.items()}

    # ----------------------------------------------------------------- #
    #  push master -> per-objective, evaluate
    # ----------------------------------------------------------------- #
    def push_params(self, params):
        """Write master parameter values into every objective's model.

        Mirrors Fit.residual's dual update: scalar attributes (read directly in
        ``XLayers.y()`` as ``self.qoff`` etc.) AND the lmfit Parameters (read by
        ``update_parameters()`` for multipar).  Local dynamic exprs are cleared
        so the master value is authoritative (share-nothing GLS); Axis-1 sharing
        is expressed at master level instead.
        """
        for mkey, targets in self.param_map.items():
            mp = params[mkey]
            v = mp.value
            for (idx, lkey) in targets:
                func = self.objectives[idx]["func"]
                func.__dict__[lkey] = v            # scalar attribute path
                lp = func.params[lkey]
                if lp.expr:
                    lp.expr = None
                if not (lp.min <= v <= lp.max):
                    # lmfit's value setter clips to the LOCAL bounds; a master bound widened after
                    # build_master_params would otherwise be ignored silently (the master reports v,
                    # the model sits at the old bound). Widen the local bounds to the master's
                    # (validate_push_params_bounds.py, 2026-12-23).
                    lp.set(min=min(lp.min, mp.min), max=max(lp.max, mp.max))
                lp.value = v                       # multipar path (update_parameters)

    def evaluate(self):
        """Evaluate every objective's model on its [imin, imax] slice.

        A model declaring ``__masked_x__ = True`` receives only the ACTIVE points
        (see Fit.evaluate for the safety taxonomy). ``obj["yfit_masked"]`` records
        whether that happened, so residual() knows not to mask the result twice.
        """
        yfits = []
        for obj in self.objectives:
            func = obj["func"]
            func.__fit__ = True
            seg = obj["x"][obj["imin"]:obj["imax"] + 1]
            im = obj.get("imask")
            if im is not None and bool(getattr(func, "__masked_x__", False)):
                seg = seg[im[:len(seg)]]
                obj["yfit_masked"] = True
            else:
                obj["yfit_masked"] = False
            func.x = seg
            yfits.append(np.asarray(func.y(), dtype=float))
        return yfits

    # ----------------------------------------------------------------- #
    #  covariance / Cholesky over the concatenation
    # ----------------------------------------------------------------- #
    def _build_chol(self, fit_scale='Linear', model=False):
        """Assemble C over the concatenated active points of all objectives (in
        residual order) through covariance_core and cache its Cholesky factor.

        Per objective: slice -> imask (``cov.subset`` of the active index) -> one
        ``Block`` (no covariance: diag(yerr^2), or its log equivalent). The finite
        mask over the concatenation (finite y, sigma > 0, finite intensity; in Log
        also y > 0 and intensity > 0) is ``_cov_mask``, frozen on the first build
        of a fit; C is assembled on the masked rows only. ``model=False`` uses the
        data as the intensity D (the data-based C, round 0); ``model=True`` the
        current model (the caller pushes the parameters first).

        MASK COMPOSITION ORDER, and it matters: (1) slice [imin,imax], (2) apply
        this objective's imask, (3) concatenate, (4) apply _cov_mask. _cov_mask is
        DEFINED against the output of (3), so imask must be folded in here AND in
        residual()'s assembly, or the whitening rows silently misalign with the
        data rows -- no exception, no warning, just a plausible wrong answer."""
        scale = 'Log' if fit_scale == 'Log' else 'Linear'
        blocks, ycat, scat, icat = self._raw_blocks(model)

        if model and self._cov_mask is not None and len(self._cov_mask) == len(ycat):
            # the mask is frozen once per fit (rule 4): a model intensity that is
            # unusable on an active row falls back to the data there, with a note
            m = self._cov_mask
            self._cov_warnings.extend(self._substitute_unusable(blocks, icat, m, scale))
        else:
            m = np.isfinite(ycat) & np.isfinite(scat) & (scat > 0) & np.isfinite(icat)
            if scale == 'Log':
                with np.errstate(invalid='ignore'):
                    m &= (ycat > 0) & (icat > 0)
            self._cov_mask = m
            off, dropped = 0, []
            for b in blocks:
                nb = len(b.y)
                nd = int(nb - m[off:off + nb].sum())
                if nd:
                    dropped.append('%s: %d' % (b.name, nd))
                off += nb
            if dropped:
                self._cov_info_notes.append(
                    'covariance fit (%s): points excluded (non-finite, sigma <= 0%s): %s'
                    % (scale, ' or y <= 0' if scale == 'Log' else '', ', '.join(dropped)))

        self._factor_blocks(self._mask_blocks(blocks, m), fit_scale)

    def _factor_blocks(self, masked, fit_scale):
        """Assemble C from the masked blocks and cache its Cholesky factor (the tail of
        ``_build_chol``; ``restore_from_record`` calls it with stored intensities)."""
        self._last_blocks = masked
        self._lik = cc.FrozenGaussian(masked, fit_scale)
        self._L = self._lik.L                # read by joint_fit_stats, restore, validators
        self._jitter = self._lik.jitter
        for w in self._lik.warnings:
            if w not in self._cov_warnings:
                self._cov_warnings.append(w)
        self._cov_factor_warnings = list(self._lik.factor_warnings)
        self._cov_scale = fit_scale
        self._cov_ready = True

    # ----------------------------------------------------------------- #
    #  quiet evaluation, row ranges, covariance blocks (WS2 reporting)
    # ----------------------------------------------------------------- #
    def _raw_blocks(self, model, evaluated=None):
        """One ``Block`` per objective over its active points (no covariance mask
        yet) and the concatenated y, sigma and intensity. ``model=False`` takes the
        data as the intensity, ``model=True`` the model at the pushed parameters, or,
        with ``evaluated = (yfits, yfit_masked flags)``, those model outputs (no
        evaluation)."""
        masked = None
        if model and evaluated is not None:
            yfits, masked = evaluated
        else:
            yfits = self.evaluate() if model else None
        blocks, ycat, scat, icat = [], [], [], []
        for k, obj in enumerate(self.objectives):
            idx = self.active_index(k)
            y = np.asarray(obj["y"], dtype=float)[idx]
            yerr = np.asarray(obj["yerr"], dtype=float)[idx]
            cov = obj["cov"]
            cs = None if cov is None else cov.subset(idx)
            if model:
                f = np.asarray(yfits[k], dtype=float)
                im = obj.get("imask")
                ym = obj.get("yfit_masked") if masked is None else masked[k]
                if im is not None and not ym:
                    f = f[im]
                inten = f
            else:
                inten = y
            blocks.append(cc.Block(cs, y, yerr, inten, name=obj["name"]))
            ycat.append(y)
            scat.append(yerr if cs is None else np.asarray(cs.sigma_meas, dtype=float))
            icat.append(inten)
        ycat, scat, icat = (np.concatenate(a) for a in (ycat, scat, icat))
        return blocks, ycat, scat, icat

    @staticmethod
    def _substitute_unusable(blocks, icat, m, scale):
        """Where the frozen mask keeps a row whose model intensity is non-finite
        (or <= 0 in Log), put the data there. Mutates ``blocks``; returns the notes."""
        bad = m & ~np.isfinite(icat)
        if scale == 'Log':
            with np.errstate(invalid='ignore'):
                bad |= m & (icat <= 0)
        if not bad.any():
            return []
        off = 0
        for b in blocks:
            nb = len(b.y)
            sub = bad[off:off + nb]
            b.intensity = np.where(sub, b.y, b.intensity)
            off += nb
        return ['model intensity not usable at %d active points (non-finite%s); '
                'the data are used there' % (int(bad.sum()),
                                             ' or <= 0' if scale == 'Log' else '')]

    @staticmethod
    def _mask_blocks(blocks, m):
        masked, off = [], 0
        for b in blocks:
            nb = len(b.y)
            keep = np.flatnonzero(m[off:off + nb])
            off += nb
            masked.append(cc.Block(None if b.cov is None else b.cov.subset(keep),
                                   b.y[keep], b.yerr[keep], np.asarray(b.intensity)[keep],
                                   name=b.name))
        return masked

    def model_blocks(self, params, fit_scale, evaluated=None):
        """The masked blocks ``_build_chol(fit_scale, model=True)`` would assemble at
        ``params`` (model intensity; data substituted where it is unusable) and the
        substitution notes. Touches no fit state: not ``_L``, ``_cov_mask``,
        ``_cov_warnings``, ``_jitter`` nor any model (evaluated inside ``quiet()``).
        ``evaluated = (yfits, yfit_masked flags)`` -- the outputs of one ``evaluate()``
        at ``params`` -- is used instead of evaluating again (no model call)."""
        if self._cov_mask is None:
            raise RuntimeError("model_blocks needs the frozen covariance mask "
                               "(run a covariance fit first)")
        scale = 'Log' if fit_scale == 'Log' else 'Linear'
        if evaluated is not None:
            blocks, ycat, _scat, icat = self._raw_blocks(True, evaluated)
        else:
            with self.quiet():
                self.push_params(params)
                blocks, ycat, _scat, icat = self._raw_blocks(True)
        m = self._cov_mask
        if len(m) != len(ycat):
            raise RuntimeError("covariance mask length %d != active rows %d"
                               % (len(m), len(ycat)))
        notes = self._substitute_unusable(blocks, icat, m, scale)
        return self._mask_blocks(blocks, m), notes

    @contextlib.contextmanager
    def quiet(self):
        """Evaluate without side effects: ``residual`` neither counts ``Niter`` nor
        emits ``functionCalled``; on exit (also on an exception) ``Niter``, every
        model's ``x`` / ``__fit__``, the pushed parameter values (attribute and
        ``params`` entry) and ``yfit_masked`` are restored."""
        _missing = object()
        saved = []
        for i, obj in enumerate(self.objectives):
            func = obj["func"]
            pv = {}
            for targets in self.param_map.values():
                for (idx, lkey) in targets:
                    if idx == i and lkey not in pv:
                        lp = func.params[lkey]
                        pv[lkey] = (func.__dict__.get(lkey, _missing), lp.value, lp.expr)
            saved.append((getattr(func, 'x', _missing), getattr(func, '__fit__', _missing),
                          pv, obj.get("yfit_masked", _missing)))
        n0, q0 = self.Niter, self._quiet
        self._quiet = True
        try:
            yield self
        finally:
            self._quiet = q0
            self.Niter = n0
            for obj, (x, fitflag, pv, ym) in zip(self.objectives, saved):
                func = obj["func"]
                if x is not _missing:
                    func.x = x
                if fitflag is not _missing:
                    func.__fit__ = fitflag
                for lkey, (attr, val, expr) in pv.items():
                    if attr is _missing:
                        func.__dict__.pop(lkey, None)
                    else:
                        func.__dict__[lkey] = attr
                    lp = func.params[lkey]
                    lp.value = val
                    lp.expr = expr
                if ym is _missing:
                    obj.pop("yfit_masked", None)
                else:
                    obj["yfit_masked"] = ym

    def prior_rows(self, params):
        """The Gaussian-prior residual elements ``(value - mu)/sigma`` (length 0
        without priors)."""
        return np.asarray([(params[k].value - mu) / sig
                           for k, (mu, sig) in self._priors.items()], dtype=float)

    def row_ranges(self):
        """Per objective, in fit order, the half-open ``(start, stop)`` of its rows in
        the residual vector (prior rows excluded)."""
        cov_path = self._use_cov and self._fit_scale in ('Linear', 'Log')
        if cov_path:
            if self._cov_mask is None:
                raise RuntimeError("row_ranges on the covariance path needs the frozen "
                                   "covariance mask (run a covariance fit first)")
            sizes, off = [], 0
            for k in range(len(self.objectives)):
                n = len(self.active_index(k))
                sizes.append(int(np.count_nonzero(self._cov_mask[off:off + n])))
                off += n
        else:
            sizes = [len(self.active_index(k)) for k in range(len(self.objectives))]
        out, a = [], 0
        for n in sizes:
            out.append((a, a + n))
            a += n
        return out

    # ----------------------------------------------------------------- #
    #  residual
    # ----------------------------------------------------------------- #
    def residual(self, params, fit_scale):
        self.push_params(params)
        yfits = self.evaluate()
        y = self._assemble_residual(params, fit_scale, yfits)
        if not self._quiet:
            self.Niter += 1
            self.functionCalled.emit(params, self.Niter, y, fit_scale)
        return y

    def _assemble_residual(self, params, fit_scale, yfits):
        """The residual vector ``residual`` returns, from the model outputs ``yfits`` of
        the ``evaluate()`` just run at ``params`` (reads its ``yfit_masked`` flags). No
        model call, no counting, no emission."""
        if self._use_cov and fit_scale in ('Linear', 'Log'):
            # ---- Axis-2 / combined: whitened residual over concatenation ----
            # absolute units (no max-normalisation): whitened (d - f) is
            # scale-invariant. 'w/o error' scales take the no-covariance branch.
            if self._lik is None or self._cov_scale != fit_scale:
                self._build_chol(fit_scale)
            d, f = self._cov_rows(yfits)
            r = d - f if fit_scale == 'Linear' else np.log(d) - np.log(f)
            if self.rescale_s is not None:
                # C -> S C S: chol(S C S) = S L, so divide by s_i BEFORE whitening
                r = r / self._rescale_rows()
            # L is lower-triangular (Cholesky): O(N^2) forward-substitution, NOT
            # a general O(N^3) solve -- this matters a lot at N~10^3 over many
            # least-squares iterations. The likelihood object is the seam (spec 34
            # 5.1): the parallel workers and seed scans whiten through the same one.
            y = self._lik.whitened(r, f)
        else:
            # ---- no covariance: byte-identical to Fit per-curve behaviour ----
            y = []
            for _k, (obj, fit) in enumerate(zip(self.objectives, yfits)):
                i0, i1 = obj["imin"], obj["imax"] + 1
                data = obj["y"][i0:i1]
                err = obj["yerr"][i0:i1]
                im = obj.get("imask")
                if im is not None:
                    # before maxd: an excluded hot point must not rescale the
                    # residual vector, and before any log10 of the data
                    data, err = data[im], err[im]
                    if not obj.get("yfit_masked"):
                        fit = np.asarray(fit)[im]
                maxd = np.max(data)
                data = data / maxd
                err = err / maxd
                fit = fit / maxd
                if fit_scale == "Log":
                    yi = (np.log(data) - np.log(fit)) * data / err
                elif fit_scale == "Log w/o error":
                    yi = np.log10(data) - np.log10(fit)
                elif fit_scale == "Linear w/o error":
                    yi = data - fit
                else:
                    yi = (data - fit) / err
                if self.rescale_s is not None and 'w/o' not in fit_scale:
                    yi = yi / self.rescale_s[_k]          # sigma -> sigma * s_i
                y.append(yi)
            y = np.concatenate(y)

        # ---- optional Gaussian priors: append (value - mu)/sigma terms -------
        # A prior constrains a PARAMETER, not a data point, so it is appended
        # after any whitening (it must not enter the data covariance C).
        if self._priors:
            y = np.concatenate([y, self.prior_rows(params)])
        return y

    def _cov_rows(self, yfits):
        """The data and model rows of the covariance residual: window, imask (the fit side
        only when ``evaluate()`` did not already apply it), concatenate, then the frozen
        ``_cov_mask`` -- dropped BEFORE any log (Log: y <= 0 rows are masked)."""
        d, f = [], []
        for obj, fit in zip(self.objectives, yfits):
            i0, i1 = obj["imin"], obj["imax"] + 1
            data = obj["y"][i0:i1]
            im = obj.get("imask")
            fit = np.asarray(fit)
            if im is None:
                d.append(data); f.append(fit)
            else:                            # see _build_chol on the order
                if not obj.get("yfit_masked"):
                    fit = fit[im]            # else evaluate() already masked it
                d.append(data[im]); f.append(fit)
        d, f = np.concatenate(d), np.concatenate(f)
        if len(d) != len(self._cov_mask):
            raise RuntimeError(
                "joint residual length %d != covariance mask length %d: the "
                "column mask was applied inconsistently between _build_chol "
                "and residual" % (len(d), len(self._cov_mask)))
        return d[self._cov_mask], f[self._cov_mask]

    def _rescale_rows(self):
        """The per-row error factor on the covariance path: ``rescale_s[i]`` repeated over
        dataset i's rows kept by the frozen ``_cov_mask``."""
        sizes, off = [], 0
        for k in range(len(self.objectives)):
            n = len(self.active_index(k))
            sizes.append(int(np.count_nonzero(self._cov_mask[off:off + n])))
            off += n
        return np.repeat(np.asarray(self.rescale_s, float), sizes)

    def callback(self, params, iterations, residual, fit_scale):
        return True if self.fit_abort else None

    # ----------------------------------------------------------------- #
    #  fit driver
    # ----------------------------------------------------------------- #
    def active_index(self, i):
        """Integer indices (into objective ``i``'s full x) of the points actually
        fitted: arange(imin, imax+1) filtered by the frozen window mask. Mirrors
        Fit.active_index. imask is frozen by _set_ranges inside perform_fit, so
        before a fit this is the whole dataset (imin=0, imax=len-1, imask=None)."""
        obj = self.objectives[i]
        idx = np.arange(obj["imin"], obj["imax"] + 1)
        im = obj.get("imask")
        return idx if im is None else idx[im[:len(idx)]]

    def _set_ranges(self, xmin, xmax, ranges=None):
        """Set each objective's [imin, imax] fit window.

        Without ``ranges`` every objective uses the scalar (xmin, xmax) -- the
        original behavior. With ``ranges`` (a dict keyed by objective NAME, or
        by index, mapping to a ``(lo, hi)`` pair) each objective uses its own
        bounds; a missing entry, a ``None`` pair, or a ``None`` within a pair
        falls back to the scalar. Empty slices are avoided by clamping to the
        full data extent. ``_window_override`` ({name: (imin, imax)}, set only by
        leave-one-out refits) takes those indices as they are.
        """
        override = self._window_override or {}
        for idx, obj in enumerate(self.objectives):
            if obj["name"] in override:
                obj["imin"], obj["imax"] = (int(v) for v in override[obj["name"]])
                m = obj.get("mask")
                obj["imask"] = (None if m is None
                                else np.asarray(m, bool)[obj["imin"]:obj["imax"] + 1])
                continue
            x = obj["x"]
            lo, hi = xmin, xmax
            if ranges:
                pair = ranges.get(obj["name"], ranges.get(idx, None))
                if pair is not None:
                    plo, phi = pair
                    if plo is not None:
                        lo = plo
                    if phi is not None:
                        hi = phi
            # shared with Fit.perform_fit: the old 0.99*lo factor moved a
            # NEGATIVE bound the wrong way and disagreed with the scalar branch
            obj["imin"], obj["imax"] = _window_indices(x, lo, hi)
            m = obj.get("mask")
            obj["imask"] = (None if m is None
                            else np.asarray(m, bool)[obj["imin"]:obj["imax"] + 1])

    # ----------------------------------------------------------------- #
    #  per-dataset orientation seeding (theta/phi not both-shared)
    # ----------------------------------------------------------------- #
    def _is_protein(self, i):
        """True when objective ``i``'s model is one of the protein-orientation models
        (``lmfit.minimizer.PDB_FUNCNAMES``). Orientation seeding, basin detection and
        angle wrapping apply to these only (spec 34 section 1; fix list A1.20): a
        non-protein model's ``theta``/``phi`` (e.g. an ASAXS volume fraction) is an
        ordinary parameter."""
        from lmfit.minimizer import PDB_FUNCNAMES
        return type(self.objectives[i]["func"]).__name__ in PDB_FUNCNAMES

    def orientation_layout(self, params=None):
        """Describe the theta/phi columns of a fit for orientation seeding/wrapping.

        Uses ``param_map`` to find, per dataset, the master key driving its ``theta``
        and ``phi`` (bare-shared or ``d{i}_theta``/``d{i}_phi``) and that key's
        column in the varying-parameter order. Only protein datasets (``_is_protein``)
        count; every other dataset gets ``{'theta': None, 'phi': None}``. Returns
        ``None`` if no protein theta/phi varies, else a dict with:
          ``col``          master_key -> column index (varying params only)
          ``datasets``     per dataset: {'theta': mkey|None, 'phi': mkey|None}
          ``both_shared``  one theta AND one phi, each shared across ALL datasets
          ``neither_shared`` every dataset has its OWN (per-dataset) theta AND phi
        """
        p = params if params is not None else self.master_params
        var_names = [k for k in p if p[k].vary]
        col = {k: i for i, k in enumerate(var_names)}
        loc2master = {}
        for mkey, targets in self.param_map.items():
            for (idx, lk) in targets:
                loc2master[(idx, lk)] = mkey
        K = len(self.objectives)
        datasets = []
        any_angle = False
        for i in range(K):
            if not self._is_protein(i):
                datasets.append({'theta': None, 'phi': None})
                continue
            tk = loc2master.get((i, 'theta'))
            pk = loc2master.get((i, 'phi'))
            tk = tk if tk in col else None
            pk = pk if pk in col else None
            if tk is not None or pk is not None:
                any_angle = True
            datasets.append({'theta': tk, 'phi': pk})
        if not any_angle:
            return None
        # the sharing layout is judged over the protein datasets only (a mixed fit's
        # non-protein datasets carry no orientation)
        prot = [d for i, d in enumerate(datasets) if self._is_protein(i)]
        Kp = len(prot)
        tkeys = set(d['theta'] for d in prot if d['theta'] is not None)
        pkeys = set(d['phi'] for d in prot if d['phi'] is not None)
        both_shared = (len(tkeys) == 1 and len(pkeys) == 1
                       and all(d['theta'] is not None and d['phi'] is not None for d in prot)
                       and len(self.param_map.get(next(iter(tkeys)), [])) == Kp
                       and len(self.param_map.get(next(iter(pkeys)), [])) == Kp)
        neither_shared = (all(d['theta'] is not None and d['phi'] is not None for d in prot)
                          and all(len(self.param_map.get(d['theta'], [])) == 1 and
                                  len(self.param_map.get(d['phi'], [])) == 1 for d in prot))
        return {'col': col, 'datasets': datasets, 'loc2master': loc2master,
                'both_shared': both_shared, 'neither_shared': neither_shared}

    def _build_orientation_seed(self, emcee_params, fit_scale, workers, temperature, rng,
                                both_shared_mode='joint'):
        """Precompute (p0, angleindex, anglepairs) from per-dataset single-model
        orientation landscapes. Each dataset's (theta,phi) is scanned on its OWN model
        with the shared params PINNED at the joint best-fit, so only orientation basins
        consistent with the shared structure survive; the scans reuse the single-model
        grid scan (parallel). Handles neither-shared (per-dataset pairs) and mixed
        (marginal + conditional). If both-shared and ``both_shared_mode=='individual'``,
        the single shared (theta,phi) is seeded from the SUM of the per-dataset maps.
        Returns None when both-shared and the caller wants the JOINT landscape."""
        from lmfit import minimizer as _mz
        import pdb_seed_worker as _psw

        lay = self.orientation_layout(emcee_params)
        if lay is None:
            return None
        if lay['both_shared'] and both_shared_mode != 'individual':
            return None
        col = lay['col']
        loc2master = lay['loc2master']
        ds = lay['datasets']
        var_names = [k for k in emcee_params if emcee_params[k].vary]
        nvar = len(var_names)
        nwalkers = int(self._emcee_nwalkers)

        # pin the shared structure: push the joint best-fit into every model, so the
        # per-dataset scans hold shared params fixed (only local nuisances profiled).
        self.push_params(emcee_params)

        base = np.array([emcee_params[k].value for k in var_names], dtype=float)
        p0 = (1.0 + rng.randn(nwalkers, nvar) * 1e-4) * base
        angleindex = np.zeros(nvar)
        anglepairs = []
        for d in ds:
            if d['theta'] is not None:
                angleindex[col[d['theta']]] = 1
            if d['phi'] is not None:
                angleindex[col[d['phi']]] = 2
            anglepairs.append((col[d['theta']] if d['theta'] is not None else None,
                               col[d['phi']] if d['phi'] is not None else None))

        thetameshrange, phires, phimeshrange, cells = _mz.build_orientation_grid(thetares=10)
        ufrac, kpb = getattr(self, '_seed_knobs', (SEED_UNIFORM_FRAC, WALKERS_PER_BASIN))
        nbasins = []

        # per-dataset cost maps M_i (single-model scans, shared structure pinned)
        Mi, ndata_i, ndof_i = {}, {}, {}
        for i, d in enumerate(ds):
            if d['theta'] is None and d['phi'] is None:
                continue
            func = self.objectives[i]["func"]
            imin, imax = self.objectives[i]["imin"], self.objectives[i]["imax"]
            xs = np.asarray(self.objectives[i]["x"])[imin:imax + 1]
            ys = np.asarray(self.objectives[i]["y"])[imin:imax + 1]
            es = np.asarray(self.objectives[i]["yerr"])[imin:imax + 1]
            nuis = [lk for lk in func.params.keys()
                    if lk not in ('theta', 'phi')
                    and loc2master.get((i, lk)) in col
                    and len(self.param_map.get(loc2master.get((i, lk)), [])) == 1]
            start = [func.params[lk].value for lk in nuis]
            # A1.3: the frozen imask (set by _set_ranges), applied after evaluating on
            # the window. yfit_masked is derived as evaluate() would set it -- no
            # evaluate() has run since _set_ranges, so the stored flag may be stale.
            im = self.objectives[i].get("imask")
            ym = im is not None and bool(getattr(func, "__masked_x__", False))
            costs = _psw.map_cell_costs(cells, func, xs, ys, es, fit_scale, nuis, start, workers,
                                        mask=im, yfit_masked=ym,
                                        pool=getattr(self, '_mcmc_pool', None), index=i)
            Mi[i] = np.array([c[2] for c in costs], dtype=float)
            ndata_i[i] = len(xs) if im is None else int(np.count_nonzero(im[:len(xs)]))
            ndof_i[i] = len(nuis) + 2

        # both-shared 'individual' mode: ONE shared (theta,phi) seeded from the SUM of
        # the per-dataset landscapes (shared params pinned above).
        if lay['both_shared']:
            tcol = col[ds[0]['theta']]; pcol = col[ds[0]['phi']]
            combined = np.sum([Mi[i] for i in Mi], axis=0)
            th, ph, nb = _mz.seed_thetaphi_from_costmap(
                cells, phires, 10, combined,
                ndata=sum(ndata_i.values()), ndof=sum(ndof_i.values()),
                nwalkers=nwalkers, rng=rng, temperature=temperature,
                uniform_frac=ufrac, walkers_per_basin=kpb, return_basins=True)
            p0[:, tcol] = th; p0[:, pcol] = ph
            self._seed_basins = int(nb)
            return p0, angleindex, anglepairs

        theta_members, phi_members = {}, {}
        for i, d in enumerate(ds):
            if d['theta'] is not None:
                theta_members.setdefault(col[d['theta']], []).append(i)
            if d['phi'] is not None:
                phi_members.setdefault(col[d['phi']], []).append(i)
        done_t, done_p = set(), set()

        # (1) per-dataset pairs: theta col AND phi col each used by exactly one dataset
        for i, d in enumerate(ds):
            tk, pk = d['theta'], d['phi']
            if tk is None or pk is None:
                continue
            tcol, pcol = col[tk], col[pk]
            if len(theta_members[tcol]) == 1 and len(phi_members[pcol]) == 1:
                th, ph, nb = _mz.seed_thetaphi_from_costmap(
                    cells, phires, 10, Mi[i], ndata_i[i], ndof_i[i],
                    nwalkers, rng, temperature, uniform_frac=ufrac,
                    walkers_per_basin=kpb, return_basins=True)
                nbasins.append(int(nb))
                p0[:, tcol] = th; p0[:, pcol] = ph
                done_t.add(tcol); done_p.add(pcol)

        # (2) shared theta + per-dataset phi (mixed): marginal theta + conditional phi_i
        for tcol, members in theta_members.items():
            if tcol in done_t or len(members) < 2:
                continue
            nbasins.append(self._seed_shared_axis(
                p0, members, ds, col, Mi, ndata_i, ndof_i, thetameshrange, phires,
                phimeshrange, cells, nwalkers, rng, temperature, shared='theta',
                shared_col=tcol, done_other=done_p, seed_uniform_frac=ufrac,
                walkers_per_basin=kpb))
            done_t.add(tcol)

        # (3) shared phi + per-dataset theta (mixed): marginal phi + conditional theta_i
        for pcol, members in phi_members.items():
            if pcol in done_p or len(members) < 2:
                continue
            nbasins.append(self._seed_shared_axis(
                p0, members, ds, col, Mi, ndata_i, ndof_i, thetameshrange, phires,
                phimeshrange, cells, nwalkers, rng, temperature, shared='phi',
                shared_col=pcol, done_other=done_t, seed_uniform_frac=ufrac,
                walkers_per_basin=kpb))
            done_p.add(pcol)

        # the largest count over the seeded angle pairs / shared axes (spec 34 5.7)
        self._seed_basins = max(nbasins) if nbasins else None
        return p0, angleindex, anglepairs

    def _resample_regular(self, chi2, thetameshrange, phires, phimeshrange, cells, nphi=72):
        """Resample a ragged (theta,phi) cost map onto a regular nt x nphi grid by
        nearest cell, so marginalizing over either axis is a simple array op."""
        nt = len(thetameshrange)
        cellcost = {}
        for (ti, pi, th, ph), c in zip(cells, chi2):
            cellcost[(ti, pi)] = c
        R = np.full((nt, nphi), np.inf)
        for t in range(nt):
            npc = len(phimeshrange[t])
            for j in range(nphi):
                phi = j * 360.0 / nphi
                pj = int(round(phi / phires[t])) % npc if npc > 0 else 0
                R[t, j] = cellcost.get((t, pj), np.inf)
        return R

    def _seed_shared_axis(self, p0, members, ds, col, Mi, ndata_i, ndof_i,
                          thetameshrange, phires, phimeshrange, cells, nwalkers, rng,
                          temperature, shared, shared_col, done_other, nphi=72,
                          seed_uniform_frac=SEED_UNIFORM_FRAC,
                          walkers_per_basin=WALKERS_PER_BASIN):
        """Seed a SHARED angle (marginalized over the other, summed across members)
        and each member's per-dataset OTHER angle conditional on the shared draw.

        B7 (spec 34 5.6): basins are detected on the summed shared-axis cost (a 1-D
        detector, ``_axis_basins``) and each gets ``walkers_per_basin`` walkers, capped at
        half the walkers, as the in-emcee block does for a (theta, phi) pair. Returns the
        number of detected basins."""
        from lmfit import minimizer as _mz
        nt = len(thetameshrange)
        # regular maps per member: rows=theta, cols=phi
        Rs = {i: self._resample_regular(Mi[i], thetameshrange, phires, phimeshrange, cells, nphi)
              for i in members}
        thetavals = np.asarray(thetameshrange, dtype=float)
        phivals = np.arange(nphi) * 360.0 / nphi
        thetares = thetavals[1] - thetavals[0] if nt > 1 else 10.0
        # solid-angle weight per theta ring; uniform over phi
        lo = np.clip(thetavals - thetares / 2, 0, 180) * np.pi / 180
        hi = np.clip(thetavals + thetares / 2, 0, 180) * np.pi / 180
        ring_area = np.clip(np.cos(lo) - np.cos(hi), 1e-12, None)
        ndata_sum = sum(ndata_i[i] for i in members)
        ndof_sum = sum(ndof_i[i] for i in members)

        if shared == 'theta':
            c_shared = np.sum([np.min(Rs[i], axis=1) for i in members], axis=0)   # (nt,)
            area = ring_area
            svals, sres = thetavals, thetares
        else:  # shared == 'phi'
            c_shared = np.sum([np.min(Rs[i], axis=0) for i in members], axis=0)   # (nphi,)
            area = np.ones(nphi)
            svals, sres = phivals, 360.0 / nphi

        chimin = np.min(c_shared) / max(ndata_sum - ndof_sum, 1)
        probs = _mz._seed_cell_probs(c_shared, area, chimin, temperature=temperature,
                                     uniform_frac=seed_uniform_frac)
        sidx = _mz._inverse_cdf_draw(probs, nwalkers, rng)
        basins = self._axis_basins(c_shared, svals, wrap=(shared == 'phi'),
                                   merge=15.0 if shared == 'theta' else 25.0)
        if basins:
            per = max(int(walkers_per_basin), 1)
            forced = [b for b in basins for _ in range(per)][:max(nwalkers // 2, 1)]
            sidx = np.array(sidx)
            sidx[:len(forced)] = forced
        sdraw = svals[sidx] + (rng.random_sample(nwalkers) - 0.5) * sres
        sdraw = np.clip(sdraw, 0, 180) if shared == 'theta' else (sdraw % 360.0)
        p0[:, shared_col] = sdraw

        # conditional OTHER angle per member, given each walker's shared bin
        for i in members:
            R = Rs[i]
            other_key = 'phi' if shared == 'theta' else 'theta'
            ocol = col[ds[i][other_key]]
            ovals = phivals if shared == 'theta' else thetavals
            ores = (360.0 / nphi) if shared == 'theta' else thetares
            cm = np.min(R) / max(ndata_i[i] - ndof_i[i], 1)
            odraw = np.empty(nwalkers)
            for w in range(nwalkers):
                row = R[sidx[w], :] if shared == 'theta' else R[:, sidx[w]]
                pw = np.exp(-0.5 * (row - np.min(row)) / (max(temperature, 1e-6) * max(cm, 1e-12)))
                s = pw.sum()
                pw = pw / s if s > 0 else np.ones_like(row) / len(row)
                j = int(_mz._inverse_cdf_draw(pw, 1, rng)[0])
                odraw[w] = ovals[j] + (rng.random_sample() - 0.5) * ores
            odraw = (odraw % 360.0) if shared == 'theta' else np.clip(odraw, 0, 180)
            p0[:, ocol] = odraw
            done_other.add(ocol)
        return len(basins)

    @staticmethod
    def _axis_basins(cost, vals, wrap, merge, rel_tol=SEED_BASIN_REL_TOL):
        """Indices of the basins of a 1-D orientation cost (lmfit.minimizer.
        _detect_orientation_basins on one axis): a finite point no higher than its
        neighbours (wrapped for phi) whose relative excess over the global minimum is
        <= ``rel_tol``; minima within ``merge`` degrees are one basin, keeping the
        lowest."""
        c = np.asarray(cost, dtype=float)
        v = np.asarray(vals, dtype=float)
        n = len(c)
        fin = np.isfinite(c)
        if not fin.any():
            return []
        gmin = float(np.min(c[fin]))
        cand = []
        for k in range(n):
            if not fin[k]:
                continue
            if wrap:
                nb = [c[(k - 1) % n], c[(k + 1) % n]] if n > 1 else []
            else:
                nb = ([c[k - 1]] if k > 0 else []) + ([c[k + 1]] if k < n - 1 else [])
            if nb and c[k] <= np.min(nb) + 1e-12 \
                    and (c[k] - gmin) / (abs(gmin) + 1e-12) <= rel_tol:
                cand.append(k)
        kept = []
        for k in sorted(cand, key=lambda i: c[i]):
            d = [abs(((v[k] - v[j] + 180.0) % 360.0) - 180.0) if wrap else abs(v[k] - v[j])
                 for j in kept]
            if all(x > merge for x in d):
                kept.append(k)
        return kept

    _FALLBACK_WARNING = ("parallel MCMC setup failed (traceback above); sampling ran "
                         "serial on one core")

    def _add_fallback_warning(self):
        if not any(str(w) == self._FALLBACK_WARNING for w in self.warnings):
            self._add_run_warning(self._FALLBACK_WARNING)

    def worker_payload(self):
        """``(models, datas)`` shipped to the MCMC pool workers: every objective's model
        and its ``(x, y, yerr, imask, yfit_masked)`` over the fit window (A1.18: the model
        is evaluated on the window and the active points selected in the worker)."""
        models = [obj["func"] for obj in self.objectives]
        datas = [(obj["x"][obj["imin"]:obj["imax"] + 1],
                  obj["y"][obj["imin"]:obj["imax"] + 1],
                  obj["yerr"][obj["imin"]:obj["imax"] + 1],
                  obj.get("imask"),
                  obj.get("imask") is not None
                  and bool(getattr(obj["func"], "__masked_x__", False)))
                 for obj in self.objectives]
        return models, datas

    def joint_seed_scan(self, var_names, params, fit_scale):
        """The picklable joint orientation cost-scan objective (pdb_joint_seed_worker.
        JointSeedScan) over ``var_names``, at ``params`` (copied), with this fit's priors.
        Minimizer.emcee builds the both-shared joint scan and the per-walker refits from
        it."""
        import pdb_joint_seed_worker as _pjs
        cov = bool(getattr(self, '_mcmc_cov', False))
        return _pjs.JointSeedScan(list(var_names), self.param_map, fit_scale, params.copy(),
                                  dict(self._priors or {}), theta_key='theta', phi_key='phi',
                                  cov=cov, lik=self._lik if cov else None,
                                  cov_mask=self._cov_mask if cov else None)

    _SEED_NOTE = 'orientation seed maps use per-dataset errors; sampling uses the covariance'

    def _note_per_dataset_seed_maps(self):
        """Spec 34 5.4: the per-dataset (and mixed, and both-shared 'individual') seed maps
        place walkers with each dataset's diagonal errors; under the covariance say so."""
        if getattr(self, '_mcmc_cov', False) and self._SEED_NOTE not in self._cov_info_notes:
            self._cov_info_notes.append(self._SEED_NOTE)
            print(self._SEED_NOTE)

    def _open_mcmc_pool(self, fit_scale, emcee_cores):
        """Spec 34 5.5: the one spawn pool of an MCMC run. Its initializer
        (``pdb_joint_logprob.init_worker``) ships every model and dataset in their current
        (pushed) state, plus the frozen likelihood and mask under the covariance. It serves
        the per-dataset and joint seed scans, the per-walker refits and the sampling, and
        ``perform_fit`` closes it. Returns the pool, or None for one core or on failure
        (traceback printed, fallback warning added: the run goes serial)."""
        self._mcmc_pool = None
        if not (isinstance(emcee_cores, int) and emcee_cores > 1):
            return None
        try:
            import multiprocessing as mp
            import pdb_joint_logprob as _pjl
            models, datas = self.worker_payload()
            cov = bool(getattr(self, '_mcmc_cov', False))
            lik, cmask = (self._lik, self._cov_mask) if cov else (None, None)
            # pickle here first: spawn starts a worker before pickling its arguments, so
            # an unpicklable model would otherwise also kill a half-started child
            import pickle
            pickle.dumps((models, datas, lik, cmask))
            self._mcmc_pool = mp.get_context('spawn').Pool(
                int(emcee_cores), initializer=_pjl.init_worker,
                initargs=(models, datas, lik, cmask))
            # final review M2: a payload that pickles here but cannot be unpickled in a
            # worker kills every worker at start-up, and a spawn pool then respawns them
            # forever (the first map would hang). Wait for one worker to come up.
            t = float(getattr(self, '_pool_start_timeout', 300.0))
            try:
                up = self._mcmc_pool.apply_async(_pjl.ping).get(timeout=t)
            except mp.TimeoutError:
                up = False
            if not up:
                raise RuntimeError('no MCMC pool worker started within %g s (a model that '
                                   'cannot be unpickled in a worker?)' % t)
            return self._mcmc_pool
        except Exception:
            import traceback; traceback.print_exc()
            self._add_fallback_warning()
            if self._mcmc_pool is not None:
                self._mcmc_pool.terminate()
            self._mcmc_pool = None
            return None

    def _close_mcmc_pool(self, ok):
        """Close (``ok``) or terminate (an exception or an abort) the run's pool."""
        pool, self._mcmc_pool = getattr(self, '_mcmc_pool', None), None
        if pool is None:
            return
        try:
            if ok:
                pool.close()
                pool.join()
            else:
                pool.terminate()
                pool.join()
        except Exception:                         # noqa: BLE001 -- never mask the run
            import traceback; traceback.print_exc()

    def _attach_joint_parallel(self, fitter, fit_scale, is_weighted, emcee_cores):
        """Attach a picklable ``JointLogProb`` + spawn-Pool initializer so the emcee
        SAMPLING runs across ``emcee_cores`` processes.

        Shared by every parallel joint-MCMC path -- the orientation-seeded ones
        (both-shared / per-dataset / mixed, which sample via the angle-aware
        ``CustomSampler.custom_run_mcmc`` over the pool) and the generic non-PDB path
        (which steps the ``EnsembleSampler`` manually). ``Minimizer.emcee`` builds the
        pool from ``fitter._ext_obj_init`` and swaps in ``fitter._ext_objective`` when
        ``workers > 1``. Returns True on success.

        Under the covariance of this run (``_mcmc_cov``, spec 34 5.3) the objective is
        ``JointLogProb(cov=True)`` and the workers receive the frozen likelihood
        ``self._lik`` and mask ``self._cov_mask`` in the initializer; call this only after
        ``perform_fit`` has frozen C. A failure prints the traceback, adds the fallback
        run warning and leaves the run serial (error policy: degrade and report)."""
        if not (isinstance(emcee_cores, int) and emcee_cores > 1):
            return False
        try:
            import pdb_joint_logprob as _pjl
            var_names = [k for k in self.emcee_params if self.emcee_params[k].vary]
            bounds = [(self.emcee_params[k].min, self.emcee_params[k].max) for k in var_names]
            models, datas = self.worker_payload()
            priors = {k: v for k, v in self._priors.items()} if self._priors else {}
            cov = bool(getattr(self, '_mcmc_cov', False))
            lik, cmask = (self._lik, self._cov_mask) if cov else (None, None)
            if cov and lik is None:
                raise RuntimeError('covariance MCMC without a frozen likelihood')
            obj = _pjl.JointLogProb(var_names, bounds, fit_scale, is_weighted,
                                    self.param_map, priors, self.emcee_params.copy(),
                                    has_lnsigma=('__lnsigma' in self.emcee_params),
                                    cov=cov)
            fitter._ext_objective = obj
            fitter._ext_obj_init = (_pjl.init_worker, (models, datas, lik, cmask))
            fitter._ext_workers = int(emcee_cores)
            return True
        except Exception:
            import traceback; traceback.print_exc()
            self._add_fallback_warning()
            return False

    def set_emcee_minimizer(self, fit_scale='Linear', emcee_walkers=100, emcee_steps=100,
                            emcee_cores=1, emcee_burn=0, reuse_sampler=False, emcee_thin=1,
                            backend=None, seed_temperature=1.0, seed_mode='joint',
                            seed_uniform_frac=SEED_UNIFORM_FRAC,
                            walkers_per_basin=WALKERS_PER_BASIN):
        """Build a Minimizer configured for emcee on the JOINT objective.

        Samples the global master_params via the whitened/concatenated joint residual.
        funcname is 'JointFit'. When the SHARED master params include varying theta &
        phi (an XLayersPDB joint with one shared orientation), orientation seeding is
        enabled (``fitter._orient_seed``): Minimizer.emcee runs the (theta,phi) grid
        scan over the concatenated joint residual and uses the angle-aware CustomSampler
        (so theta/phi wrap -- else phi random-walks unbounded). That path is SERIAL.
        Otherwise the generic sampler path is used; the no-covariance branch may run
        parallel via a picklable JointLogProb."""
        # the seeding knobs (B7, spec 34 5.6) for the precomputed seeds; perform_fit
        # passes them to Minimizer.emcee for the in-emcee joint scan
        self._seed_knobs = (float(seed_uniform_frac), int(walkers_per_basin))
        self._seed_basins = None
        self._seeding = None
        # no prior fit (e.g. a reopened fit whose data were not all found): sample from
        # the current values; perform_fit has already said C is the data-based one
        self.emcee_params = (self.result.params if self.result is not None
                             else self.master_params).copy()
        if 'w/o' in fit_scale:
            self.emcee_params.add('__lnsigma', value=-1.0, vary=True,
                                  min=np.log(0.001), max=np.log(2.0))
            is_weighted = False
        else:
            is_weighted = True

        # One pool per run (spec 34 5.5), created with the models pinned at the start
        # values (the per-dataset scans hold the shared parameters there). If it cannot
        # be created the whole run -- scans and sampling -- goes serial.
        self.push_params(self.emcee_params)
        pool = self._open_mcmc_pool(fit_scale, emcee_cores)
        if pool is None:
            emcee_cores = 1

        # Orientation seeding/wrapping. Classify the theta/phi sharing layout.
        _pdb = any(self._is_protein(i) for i in range(len(self.objectives)))
        lay = self.orientation_layout(self.emcee_params)
        both_shared = lay is not None and lay['both_shared']

        workers = 1
        fitter = Minimizer(self.residual, self.emcee_params, fcn_args=(fit_scale,),
                           iter_cb=self.callback, nan_policy='propagate',
                           burn=emcee_burn, steps=emcee_steps, thin=emcee_thin,
                           is_weighted=is_weighted, backend=backend, fiterr=0,
                           funcname='JointFit', nwalkers=emcee_walkers, workers=workers,
                           reuse_sampler=reuse_sampler, run_mcmc_kwargs={'store': True},
                           seed_temperature=seed_temperature)
        if pool is not None:
            fitter._ext_pool = pool

        if both_shared:
            fitter._orient_seed = True
            # Parallel SAMPLING (no-cov): attach the picklable joint objective so the
            # angle-aware CustomSampler evaluates the joint residual across the pool
            # while wrapping theta/phi in the main process. Applies to both seed_modes.
            _par = self._attach_joint_parallel(fitter, fit_scale, is_weighted, emcee_cores)
            if seed_mode == 'individual':
                # seed the shared (theta,phi) from the SUM of per-dataset single-model
                # landscapes (shared params pinned at the joint best-fit); parallel scans.
                try:
                    self._emcee_nwalkers = emcee_walkers
                    seed = self._build_orientation_seed(self.emcee_params, fit_scale,
                                                        emcee_cores, seed_temperature,
                                                        np.random.RandomState(),
                                                        both_shared_mode='individual')
                except Exception:
                    import traceback; traceback.print_exc(); seed = None
                if seed is not None:
                    p0, angleindex, anglepairs = seed
                    fitter._angleindex = angleindex
                    fitter._anglepairs = anglepairs
                    fitter._seed_pos = p0
                    self._seeding = 'individual'
                    self._note_per_dataset_seed_maps()
                    print('Joint XLayersPDB both-shared: seeding from INDIVIDUAL per-dataset '
                          'landscapes (shared params pinned); sampling is %s.'
                          % ('parallel across %d cores' % emcee_cores if _par else 'serial'))
                    return fitter
                # fall through to the joint landscape on failure
            # 'joint' (default): the in-emcee single-pair joint scan. Cells are
            # independent and each re-profiles the shared params jointly, so the scan
            # parallelizes exactly (pdb_joint_seed_worker) while SAMPLING stays serial
            # (joint objective unpicklable). `_seed_workers` decouples the two.
            self._seeding = 'joint'
            if isinstance(emcee_cores, int) and emcee_cores > 1:
                # with or without the covariance (spec 34 5.4): the scan residual is the
                # one the sampler uses
                fitter._seed_workers = int(emcee_cores)
                print('Joint XLayersPDB both-shared: JOINT-landscape grid scan runs across '
                      '%d cores; sampling is %s.'
                      % (emcee_cores, 'parallel across the same cores' if _par else 'serial'))
            return fitter

        # Per-dataset orientations (neither-shared): precompute p0 + angleindex from
        # per-dataset single-model scans (shared structure pinned at the joint best-fit).
        # Seeding scans parallelize across cores; sampling is serial (joint objective
        # is unpicklable), same as the both-shared case.
        if lay is not None and not both_shared:
            try:
                self._emcee_nwalkers = emcee_walkers
                seed = self._build_orientation_seed(self.emcee_params, fit_scale,
                                                    emcee_cores, seed_temperature,
                                                    np.random.RandomState())
            except Exception:
                import traceback; traceback.print_exc(); seed = None
            if seed is not None:
                p0, angleindex, anglepairs = seed
                fitter._orient_seed = True
                fitter._angleindex = angleindex
                fitter._anglepairs = anglepairs
                fitter._seed_pos = p0
                self._seeding = 'per-dataset' if lay['neither_shared'] else 'mixed'
                self._note_per_dataset_seed_maps()
                # Parallel SAMPLING (no-cov): same picklable joint objective; the
                # per-dataset angle pairing wraps in the main process each step.
                _par = self._attach_joint_parallel(fitter, fit_scale, is_weighted, emcee_cores)
                if isinstance(emcee_cores, int) and emcee_cores > 1:
                    print('Joint XLayersPDB per-dataset orientations: seeding scans parallel; '
                          'sampling is %s.'
                          % ('parallel across %d cores' % emcee_cores if _par else 'serial'))
                return fitter
            if _pdb:
                print('Joint fit: orientation seeding could not be built (unexpected); '
                      'using the generic path (no seeding/wrapping).')

        # Generic (non-orientation) parallel joint sampling: only the no-covariance
        # branch is supported for now (the whitened GLS residual needs bit-for-bit
        # validation against a covariance dataset first). The generic EnsembleSampler
        # steps manually over the pool (no angle wrapping needed here).
        self._attach_joint_parallel(fitter, fit_scale, is_weighted, emcee_cores)
        return fitter

    def perform_fit(self, xmin, xmax, fit_scale="Linear", fit_method="leastsq",
                    maxiter=1000, emcee_walkers=100, emcee_steps=100, emcee_burn=0,
                    emcee_cores=1, reuse_sampler=False, emcee_thin=1, backend=None,
                    ranges=None, seed_temperature=1.0, seed_mode='joint',
                    covariance_mode=None, seed_uniform_frac=SEED_UNIFORM_FRAC,
                    walkers_per_basin=WALKERS_PER_BASIN, n_check=50, **fit_kws):
        """Run a joint fit. Least-squares family as before; emcee samples the
        joint objective, in PARALLEL across ``emcee_cores`` when >1 (a picklable
        JointLogProb attached by set_emcee_minimizer; under the covariance it carries
        the frozen likelihood, spec 34 5.3).

        With a covariance attached and a weighted scale ('Linear' / 'Log'):
        least squares runs with ``scale_covar=False`` (absolute errors, spec
        6.2); ``covariance_mode`` ('model' | 'data'; default
        ``self.covariance_mode``) selects the intensity in C. In 'model' mode,
        when a term depends on the intensity at this scale, the fit is wrapped
        in ``covariance_core.outer_iterate`` (round 0 data-based, then C from
        the model at the latest result, up to 5 rounds). emcee freezes C before
        sampling: at ``self.result.params`` in 'model' mode, else from the data.
        ``self.cov_info`` records mode, scale, rounds, converged, factor_warnings.

        Extra keyword args (e.g. ``ftol``/``xtol``/``gtol`` for the
        ``least_squares`` TRF backend) are forwarded to ``Minimizer.minimize``
        and thence to the underlying scipy solver.

        ``least_squares`` defaults to ``x_scale='jac'`` (pass ``x_scale=1.0`` for
        scipy's own default). Joint parameters span ~1e-8 (bkg) to ~10 (d); with an
        unscaled trust region TRF stopped on xtol after 2 evaluations, short of the
        minimum (13-set bilayer, 2026-11-19: chi2 93,569 -> 92,755 once scaled).
        MINPACK ``leastsq`` already scales by the Jacobian column norms."""
        mode = self.covariance_mode if covariance_mode is None else covariance_mode
        if mode not in ('model', 'data'):
            raise ValueError("covariance_mode must be 'model' or 'data', got %r" % (mode,))
        if fit_method == "least_squares":
            fit_kws.setdefault('x_scale', 'jac')
        self.Niter = 0
        self.fit_abort = False
        self.mcmc_summary = None            # set again only by an emcee run (spec 34 5.7)
        self._mcmc_post_sd = {}
        self.last_snapshot = None           # never describe a previous fit
        self.last_diagnostics = None
        self._reset_run_warnings()          # build-time warnings stay
        for obj in self.objectives:         # add_dataset downgrades, every fit
            for w in obj.get("cov_notes") or []:
                self.warnings.append(_Downgrade(w))
            # an applied optional term the user left out: a warning, not a downgrade
            # (spec 27 3.2), and not a cov_note, which would mark a library entry lost
            for w in cc.optional_excluded_warnings(obj.get("cov"),
                                                   cc.dataset_label(obj["name"])):
                self.warnings.append(_RunWarning(w))
        for w in getattr(self, 'pending_warnings', None) or []:   # e.g. a host's MCMC note
            self.warnings.append(w if isinstance(w, _RunWarning) else _RunWarning(w))
        self.pending_warnings = []
        cov_on = self._use_cov and fit_scale in ('Linear', 'Log')
        self._mcmc_cov = bool(cov_on)       # every covariance decision of the MCMC reads this
        if self._use_cov and not cov_on:
            leg = [o["name"] for o in self.objectives if o.get("legacy_y")]
            self.warnings.append(_Downgrade(
                "covariance ignored: fit scale %r is unweighted, so the fit runs "
                "exactly as without a covariance (use 'Linear' or 'Log')%s"
                % (fit_scale, '; the corrected y of the legacy covariance is fitted for %s'
                   % ', '.join(leg) if leg else '')))
        self.cov_info = {}
        self._cov_warnings = []
        self._cov_info_notes = []
        rescale = self.rescale_errors
        if rescale not in (None, 'per_dataset'):
            raise ValueError("rescale_errors must be None or 'per_dataset', got %r" % (rescale,))
        self.rescale_s, self.rescale_info = None, {}
        if rescale and 'w/o' in fit_scale:
            self.warnings.append(_Downgrade(
                "error rescaling needs a weighted least-squares fit; not applied"))
            rescale = None
        elif rescale and fit_method == "emcee":
            # not a downgrade: MCMC samples the stated errors, as it always did
            self._add_run_warning(
                "error rescaling applies to least-squares fits only; MCMC samples the "
                "errors as given (not rescaled)")
            rescale = None
        if (len(self.objectives) >= 2 and not cov_on
                and fit_scale == 'Linear w/o error'):
            # 01 6.7: per-dataset 1/max(y) weighting is silent otherwise
            self._add_run_warning(
                "fit scale 'Linear w/o error' divides each dataset by its own "
                "maximum, so datasets are weighted by 1/max(y); use 'Linear' "
                "(error-weighted) for a comparable joint objective")
        self._set_ranges(xmin, xmax, ranges=ranges)
        self._fit_args = {'xmin': xmin, 'xmax': xmax, 'fit_scale': fit_scale,
                          'fit_method': fit_method, 'maxiter': maxiter,
                          'covariance_mode': mode, 'fit_kws': dict(fit_kws),
                          'windows': {o["name"]: (int(o["imin"]), int(o["imax"]))
                                      for o in self.objectives}}
        self._L = None                      # force Cholesky rebuild for new range
        self._lik = None
        self._last_blocks = None
        self._fit_scale, self._fit_method = fit_scale, fit_method
        self._cov_mask = None               # refrozen by the first build below
        self._cov_ready = False
        needs, frozen = False, 'data'
        # spec 34 5.3: a resumed sampling run keeps the frozen likelihood of the run it
        # continues (else each segment would sample a C refrozen at the last medians)
        resume = fit_method == "emcee" and bool(reuse_sampler)
        prev = getattr(self, '_mcmc_lik', None) if fit_method == "emcee" else None
        restored = False
        if fit_method == "emcee" and not cov_on:
            self._mcmc_lik = None
        if cov_on:
            self._build_chol(fit_scale)     # data-based C (round 0); freezes the mask
            needs = mode == 'model' and cc.needs_intensity(
                [cc.Block(o["cov"], o["y"], o["yerr"], o["y"]) for o in self.objectives],
                'Log' if fit_scale == 'Log' else 'Linear')
            stamp = (self._cov_data_stamp(), self._cov_fingerprint(), fit_scale, mode)
            if resume and prev is not None and prev[0] == stamp:
                self._restore_mcmc_lik(prev, fit_scale)
                frozen = prev[3]
                restored = True
            elif fit_method == "emcee" and needs:
                if self.result is None:
                    self.warnings.append(_Downgrade(
                        "model-based covariance needs a prior fit to freeze C at; "
                        "none exists, so MCMC uses the data-based covariance"))
                elif getattr(self.result, '_cov_stamp', None) != self._cov_data_stamp():
                    self.warnings.append(_Downgrade(
                        "model-based covariance needs a prior covariance fit of these data "
                        "and fit ranges to freeze C at; the last result belongs to other "
                        "data (or ranges, or was fitted without the covariance), so MCMC "
                        "uses the data-based covariance"))
                else:
                    self.push_params(self.result.params)
                    self._build_chol(fit_scale, model=True)   # frozen for the run
                    frozen = 'model'
            if fit_method == "emcee":
                # no stored target: only a model-based refreeze can differ (a data-based
                # one of the same data is identical); a stored, mismatched one always does
                if resume and not restored and (prev is not None or frozen == 'model'):
                    self._add_run_warning("the covariance was refrozen for this segment; "
                                          "the chain mixes two targets")
                self._mcmc_lik = (stamp, self._lik, self._cov_mask, frozen)

        if fit_method == "emcee":
            ok = False
            try:
                self.fitter = self.set_emcee_minimizer(
                    fit_scale=fit_scale, emcee_walkers=emcee_walkers, emcee_steps=emcee_steps,
                    emcee_cores=emcee_cores, emcee_burn=emcee_burn, reuse_sampler=reuse_sampler,
                    emcee_thin=emcee_thin, backend=backend, seed_temperature=seed_temperature,
                    seed_mode=seed_mode, seed_uniform_frac=seed_uniform_frac,
                    walkers_per_basin=walkers_per_basin)
                # Parallel whenever set_emcee_minimizer attached the picklable objective
                # (with or without the covariance, spec 34 5.3); else serial.
                _workers = emcee_cores if (isinstance(emcee_cores, int) and emcee_cores > 1
                                           and getattr(self.fitter, '_ext_objective', None) is not None) else 1
                self.result = self.fitter.minimize(
                    method='emcee', params=self.emcee_params, burn=0, steps=emcee_steps,
                    thin=emcee_thin, is_weighted=('w/o' not in fit_scale), nwalkers=emcee_walkers,
                    workers=_workers, reuse_sampler=reuse_sampler,
                    seed_uniform_frac=seed_uniform_frac, walkers_per_basin=walkers_per_basin)
                if getattr(self.fitter, '_seed_basins', None) is not None:
                    self._seed_basins = int(self.fitter._seed_basins)   # the in-emcee scan
                ok = not (self.fit_abort or getattr(self.result, 'aborted', False))
            finally:
                self._close_mcmc_pool(ok)           # also on an abort or an exception
            fallback = bool(getattr(self.fitter, '_ext_fallback', False))
            if fallback:
                self._add_fallback_warning()
            try:                                    # beside the result, never in place of it
                self.mcmc_summary = self._summarize_mcmc(
                    emcee_burn, emcee_thin, 1 if fallback else int(_workers),
                    frozen if cov_on else None, bool(getattr(self.result, 'aborted', False)))
            except Exception as e:                  # noqa: BLE001 -- degrade, report
                self.mcmc_summary = None
                self._add_run_warning('MCMC summary unavailable: %s' % e)
            # spec 34 5.9: does C(theta) move across the posterior? Only when model mode
            # was asked for and C depends on the intensity (the data-frozen downgrade too)
            if self.mcmc_summary is not None and cov_on and needs and n_check and n_check > 0:
                try:
                    v = self._frozen_c_check(
                        self.fitter.sampler.get_chain(discard=int(emcee_burn or 0)),
                        fit_scale, int(n_check))
                    if v is not None:
                        self.mcmc_summary['frozen_c_check'] = v
                except Exception as e:              # noqa: BLE001 -- degrade, report
                    self._add_run_warning('frozen-covariance check unavailable: %s' % e)
            if cov_on:
                self._finish_cov(mode, fit_scale, 0, True, mcmc_frozen=frozen)
            self._take_snapshot()
            return self._autosave_to_library(self._report()), 'None'

        # with a covariance the errors are absolute (spec 6.2): no chi2_red rescale
        _sc = {'scale_covar': False} if cov_on else {}
        _objective = self._tracking_residual()   # remembers the lowest-chi2 point visited
        if fit_method == "leastsq":
            self.fitter = Minimizer(_objective, self.master_params,
                                    fcn_args=(fit_scale,), iter_cb=self.callback,
                                    nan_policy="raise", max_nfev=maxiter, **_sc)
        elif fit_method == "least_squares":
            self.fitter = Minimizer(_objective, self.master_params,
                                    fcn_args=(fit_scale,), iter_cb=self.callback,
                                    nan_policy="raise", max_nfev=maxiter, **_sc)
        elif fit_method == "differential_evolution":
            self.fitter = Minimizer(_objective, self.master_params,
                                    fcn_args=(fit_scale,), iter_cb=self.callback,
                                    nan_policy="raise", calc_covar=True,
                                    max_nfev=maxiter, popsize=300,
                                    updating="immediate", **_sc)
        else:
            self.fitter = Minimizer(_objective, self.master_params,
                                    fcn_args=(fit_scale,), iter_cb=self.callback,
                                    nan_policy="raise", max_nfev=maxiter, **_sc)

        def ls_round(start):
            """One least-squares fit from ``start`` (the whole model-based outer iteration
            when C depends on the model). Returns ``(rounds, converged, aborted)``."""
            if not needs:
                self.result = self._minimize_keep_best(fit_method, start, fit_kws, fit_scale)
                return 0, True, False
            # model-based C by outer iteration (spec 4.4); L frozen within a round
            state = {'params': start, 'last': None}

            def fit_once():
                if self.fit_abort and state['last'] is not None:
                    return state['last']             # aborted: stop iterating
                res = self._minimize_keep_best(fit_method, state['params'], fit_kws,
                                               fit_scale)
                state['params'], state['last'] = res.params, res
                return res

            def rebuild(res):
                self.push_params(res.params)
                self._build_chol(fit_scale, model=True)

            self.result, rounds, converged = cc.outer_iterate(fit_once, rebuild)
            return rounds, converged, bool(self.fit_abort)

        rounds, converged, aborted = ls_round(self.master_params)
        if rescale:
            self._last_ls = (rounds, converged, aborted)
            self._rescale_loop(ls_round, cov_on, mode, fit_scale)
            rounds, converged, aborted = self._last_ls
        if needs:
            if aborted:
                self._add_run_warning(
                    "fit stopped by the user during the model-based covariance iteration "
                    "(round %d); the last result is kept, not converged" % rounds)
            elif not converged:
                self.warnings.append(_Downgrade(
                    "model-based covariance did not converge in %d rounds (some varying "
                    "parameter still moved >= 0.1 stderr); the last result is kept"
                    % rounds))
            self._finish_cov(mode, fit_scale, rounds, converged, aborted=aborted)
        elif cov_on:
            self._finish_cov(mode, fit_scale, 0, True)
        self._take_snapshot()
        return self._autosave_to_library(self._report()), self.result.message

    def _tracking_residual(self):
        """``self.residual`` as the least-squares objective, recording the lowest-chi2
        point it evaluates in ``self._best_seen`` = (chi2, {name: value}).

        lmfit (1.0.3) returns the LAST evaluated point when a fit stops early (at
        ``max_nfev`` = the Fit Iterations box, or on Stop); that is often a finite-
        difference or rejected trial point, worse than points already visited (A1.23)."""
        self._best_seen = None

        def objective(params, fit_scale):
            r = self.residual(params, fit_scale)
            try:
                c = float(np.dot(r, r))
            except Exception:                       # noqa: BLE001 -- tracking is advisory
                return r
            if np.isfinite(c) and (self._best_seen is None or c < self._best_seen[0]):
                self._best_seen = (c, {k: p.value for k, p in params.items()})
            return r
        return objective

    def _minimize_keep_best(self, fit_method, start, fit_kws, fit_scale):
        """One ``self.fitter.minimize``; when lmfit reports it aborted (evaluation limit
        or Stop), the lowest-chi2 point visited replaces the last evaluated one (A1.23).
        A converged fit is returned untouched."""
        self._best_seen = None
        res = self.fitter.minimize(method=fit_method, params=start, **fit_kws)
        if not getattr(res, 'aborted', False) or self._best_seen is None:
            return res
        c_best, vals = self._best_seen
        # An aborted least_squares result carries no residual, and its chisqr/redchi are
        # garbage (1e-250 seen): evaluate the returned point and recompute the statistics.
        try:
            r_last = np.asarray(self.residual(res.params, fit_scale), float)
            c_last = float(r_last @ r_last)
        except Exception:                           # noqa: BLE001
            r_last, c_last = None, np.inf
        why = 'stopped by the user' if self.fit_abort else 'reached the evaluation limit'
        if c_best < c_last:
            for k, p in res.params.items():
                if k in vals and p.vary and not p.expr:
                    p.value = vals[k]
            res.params.update_constraints()
            r_last = np.asarray(self.residual(res.params, fit_scale), float)
        if r_last is not None:
            res.residual = r_last
            res._calculate_statistics()
        # model-covariance rounds and the rescale loop each call this: keep the last one
        self.warnings = [w for w in self.warnings if 'before converging;' not in str(w)]
        if c_best < c_last:
            self._add_run_warning(
                "the fit %s before converging; the lowest chi-square point it visited "
                "(%.6g) is kept instead of the last one evaluated (%.6g); no error bars"
                % (why, c_best, c_last))
        else:
            self._add_run_warning("the fit %s before converging; no error bars" % why)
        return res

    def _restore_mcmc_lik(self, stored, fit_scale):
        """Put back the frozen likelihood ``_mcmc_lik`` of the run being resumed."""
        _stamp, lik, cmask, _frozen = stored
        self._lik, self._L, self._cov_mask = lik, lik.L, cmask
        self._last_blocks = lik.blocks
        self._jitter = lik.jitter
        self._cov_factor_warnings = list(lik.factor_warnings)
        self._cov_scale = fit_scale
        self._cov_ready = True

    # spec 34 5.7/5.9 wording in ASCII (tau, >=, -2 ln L, section): warnings get printed,
    # and a cp1252 console or redirected stream cannot encode the Greek letters
    _NTAU_WARN = ("chain is N/tau = %.3g long; emcee advises >= 50: the posterior "
                  "widths are not reliable yet")
    _BASIN_WARN = ("; walkers were seeded in %d orientation basins, so a long tau can mean "
                   "the ensemble has not mixed between them")
    _ACC_WARN = "low acceptance (%.3g): walkers in separate basins or a poorly scaled start"

    def _summarize_mcmc(self, burn, thin, workers, frozen, aborted):
        """Spec 34 5.7: the convergence summary of the last emcee run, from the whole
        stored chain (earlier segments of a resumed run included) after discarding
        ``burn`` steps. Plain Python values only (JSON-able). Adds the N/tau and the
        low-acceptance run warnings; stores the post-burn posterior sd per varying master
        as ``_mcmc_post_sd``. Touches neither ``result`` nor the chain."""
        sampler = self.fitter.sampler
        names = list(getattr(self.result, 'var_names', None) or
                     [k for k in self.emcee_params if self.emcee_params[k].vary])
        burn = int(burn or 0)
        try:
            chain = np.asarray(sampler.get_chain(discard=burn), float)
        except (AttributeError, ValueError):            # nothing stored (aborted at once)
            chain = np.zeros((0, 0, len(names)))
        steps, nw = int(chain.shape[0]), int(chain.shape[1]) if chain.ndim == 3 else 0
        try:
            acc = np.asarray(sampler.acceptance_fraction, float)
        except Exception:                               # noqa: BLE001
            acc = np.zeros(0)
        tau = None
        if steps > 1:
            try:
                tau = np.asarray(sampler.get_autocorr_time(discard=burn, tol=0), float)
            except Exception:                           # noqa: BLE001 -- e.g. angle backend
                try:
                    import emcee
                    tau = np.asarray(emcee.autocorr.integrated_time(chain, tol=0), float)
                except Exception:                       # noqa: BLE001
                    tau = None
        tau_d = ({k: (float(t) if np.isfinite(t) else None) for k, t in zip(names, tau)}
                 if tau is not None and len(tau) == len(names) else {k: None for k in names})
        fin = [t for t in tau_d.values() if t is not None and t > 0]
        ntau = float(steps / max(fin)) if (fin and steps) else None
        basins = getattr(self, '_seed_basins', None)
        out = {'nwalkers': nw or int(getattr(self, '_emcee_nwalkers_run', 0) or 0),
               'steps': steps, 'burn': burn, 'thin': int(thin or 1),
               'workers': int(workers), 'frozen_c': frozen, 'seeding': self._seeding,
               'acceptance': ({'mean': float(np.mean(acc)), 'min': float(np.min(acc)),
                               'max': float(np.max(acc))} if acc.size else None),
               'tau': tau_d, 'n_over_tau_min': ntau,
               'converged': bool(ntau is not None and ntau >= 50),
               'aborted': bool(aborted),
               'basins': None if basins is None else int(basins)}
        flat = chain.reshape(-1, chain.shape[-1]) if steps else np.zeros((0, len(names)))
        self._mcmc_post_sd = ({k: float(np.std(flat[:, i], ddof=1)) for i, k in enumerate(names)}
                              if flat.shape[0] > 1 and flat.shape[1] == len(names) else {})
        if not out['converged']:
            msg = self._NTAU_WARN % (ntau if ntau is not None else 0.0)
            if basins is not None and basins > 1:
                msg += self._BASIN_WARN % basins
            self._add_run_warning(msg)
        if out['acceptance'] is not None and out['acceptance']['mean'] < 0.1:
            self._add_run_warning(self._ACC_WARN % out['acceptance']['mean'])
        rows = self._loo_rows()
        if rows is not None:
            out['loo'] = rows
        return out

    _NO_LOO_WARN = ("no leave-one-out result for these data and ranges; a narrow posterior "
                    "can be narrow and wrong. Run joint_fit_stats.leave_one_out to compare")

    def _loo_stamp(self):
        """Identity of what a leave-one-out result describes (spec 34 5.8): the active
        rows, the windows and the shared varying masters."""
        windows = tuple(sorted((o["name"], (int(o["imin"]), int(o["imax"])))
                               for o in self.objectives))
        shared = tuple(sorted(k for k, t in self.param_map.items()
                              if len(t) >= 2 and k in self.master_params
                              and self.master_params[k].vary))
        return (self._cov_data_stamp(), self._cov_fingerprint(), windows, shared)

    def _loo_rows(self):
        """The LOO comparison rows of spec 34 5.8 for the last MCMC run, or None (and the
        no-LOO run warning) when no leave-one-out result matches these data and ranges."""
        loo = getattr(self, 'last_loo', None)
        if loo is None or loo[0] != self._loo_stamp():
            if len(self.objectives) >= 2:
                self._add_run_warning(self._NO_LOO_WARN)
            return None
        res = loo[1]
        rows = []
        for m in res.spread:
            n = sum(1 for v in res.estimates.get(m, []) if v is not None)
            spread = float(res.spread[m])
            rows.append({'master': m, 'posterior_sd': self._mcmc_post_sd.get(m),
                         'loo_spread': spread,
                         'jackknife_sd': float((n - 1) / np.sqrt(n) * spread) if n else None,
                         'n': int(n)})
        return rows

    _FROZEN_WARN = ("the covariance changes across the posterior (sd of -2 ln L "
                    "difference %.3g); the frozen C may misstate the widths: see spec 34 section 3")

    def _frozen_c_check(self, chain, fit_scale, n_check):
        """Spec 34 5.9: on ``n_check`` rows of the post-burn ``chain`` (drawn with
        RandomState(0)), Delta_s = [r C(f_s)^-1 r + ln det C(f_s)] - [r C_frozen^-1 r +
        ln det C_frozen], with C(f_s) assembled densely from ``model_blocks``. Returns
        sd(Delta) (ddof 1), or None with fewer than two usable draws; warns above 1.
        Runs inside ``quiet()``; ``result.params`` is pushed back afterwards. The draws and
        their Delta are kept as ``_frozen_c_draws`` (the test oracle of a future exact
        likelihood, spec 34 5.11)."""
        chain = np.asarray(chain, float)
        names = [k for k in self.emcee_params if self.emcee_params[k].vary]
        flat = chain.reshape(-1, chain.shape[-1]) if chain.size else np.zeros((0, len(names)))
        self._frozen_c_draws = None
        if flat.shape[0] < 2 or flat.shape[1] != len(names):
            return None
        rs = np.random.RandomState(0)
        idx = rs.choice(flat.shape[0], size=min(int(n_check), flat.shape[0]), replace=False)
        scale = 'Log' if fit_scale == 'Log' else 'Linear'
        lik = self._lik
        ld0 = 2.0 * float(np.sum(np.log(np.diag(lik.L))))
        deltas = []
        try:
            with self.quiet():
                for i in idx:
                    p = self.emcee_params.copy()
                    for k, v in zip(names, flat[i]):
                        p[k].value = v
                    p.update_constraints()
                    self.push_params(p)
                    yfits = self.evaluate()
                    flags = [o.get("yfit_masked") for o in self.objectives]
                    d, f = self._cov_rows(yfits)
                    r = d - f if scale == 'Linear' else np.log(d) - np.log(f)
                    blocks, _ = self.model_blocks(p, fit_scale, evaluated=(yfits, flags))
                    C, _ = cc.assemble(blocks, scale)
                    L, _ = cc.factorize(C)
                    q1 = float(np.sum(cc.whiten(L, r) ** 2)) + 2.0 * float(np.sum(np.log(np.diag(L))))
                    q0 = lik.neg2loglike(r, f) + ld0
                    deltas.append(q1 - q0)
        finally:
            if self.result is not None:
                self.push_params(self.result.params)
        self._frozen_c_draws = ([int(i) for i in idx], [float(x) for x in deltas])
        good = [x for x in deltas if np.isfinite(x)]
        if len(good) < 2:
            return None
        sd = float(np.std(good, ddof=1))
        if sd > 1.0:
            self._add_run_warning(self._FROZEN_WARN % sd)
        return sd

    def _shared_masters(self):
        """Varying master keys driving more than one dataset (all varying ones when none
        are shared, e.g. a single dataset)."""
        vary = [k for k in self.master_params if self.master_params[k].vary]
        shared = [k for k in vary if len(self.param_map.get(k, [])) > 1]
        return shared or vary

    def _mcmc_block(self):
        """The report's ``MCMC:`` block (spec 34 5.7)."""
        s = self.mcmc_summary
        if not s:
            return ''
        acc = s.get('acceptance') or {}
        nt = s.get('n_over_tau_min')
        lines = ['MCMC:',
                 '  %d walkers x %d steps after burn %d, %d worker%s; frozen C: %s; seeding: %s'
                 % (s['nwalkers'], s['steps'], s['burn'], s['workers'],
                    '' if s['workers'] == 1 else 's', s['frozen_c'] or 'none (no covariance)',
                    s['seeding'] or 'none'),
                 '  N/tau = %s (%s); acceptance mean %s (min %s, max %s)'
                 % ('%.3g' % nt if nt is not None else 'n/a',
                    'converged' if s['converged'] else 'NOT converged',
                    *('%.3g' % acc[k] if acc else 'n/a' for k in ('mean', 'min', 'max')))]
        if s.get('basins'):
            lines.append('  orientation basins seeded: %d' % s['basins'])
        lines.append('  %-28s %12s %14s' % ('parameter', 'tau', 'posterior sd'))
        for k in self._shared_masters():
            t = (s.get('tau') or {}).get(k)
            sd = self._mcmc_post_sd.get(k)
            lines.append('  %-28s %12s %14s' % (k, '%.4g' % t if t is not None else 'n/a',
                                                 '%.4g' % sd if sd is not None else 'n/a'))
        if s.get('loo'):
            lines.append('  leave-one-out (%s):' % 'jackknife sd = (n-1)/sqrt(n) x LOO spread; '
                         'compare it with the posterior sd')
            lines.append('  %-28s %14s %12s %14s %3s' % ('shared master', 'posterior sd',
                                                       'LOO spread', 'jackknife sd', 'n'))
            for r in s['loo']:
                f = lambda v: '%.4g' % v if v is not None else 'n/a'
                lines.append('  %-28s %14s %12s %14s %3d' % (
                    r['master'], f(r['posterior_sd']), f(r['loo_spread']),
                    f(r['jackknife_sd']), r['n']))
            lines.append('  note: with few datasets the jackknife sd is crude')
        mw = [w for w in self.warnings if isinstance(w, _RunWarning) and (
            str(w).startswith('chain is N/') or str(w).startswith('low acceptance')
            or str(w).startswith('no leave-one-out'))]
        for w in mw:
            lines.append('  - %s' % w)
        return '\n'.join(lines)

    def _autosave_to_library(self, report):
        """WS3 (spec 6.1): with a library attached, store this fit as an autosaved
        entry. Runs after ``_report`` so the record carries ``last_diagnostics``.
        Never raises: a failure (or a missing snapshot) becomes a run warning, which
        is also appended to ``report`` because that text was built before the warning
        existed. With no library attached nothing happens and ``report`` is returned
        unchanged."""
        self.library_autosave_id = None
        if self.library is None:
            return report
        try:
            if self.last_snapshot is None:
                msg = 'library autosave skipped: no snapshot'
            else:
                self.library_autosave_id = self.library.autosave(
                    self, parent=self.library_parent,
                    sources=getattr(self, 'library_sources', None))
                return report
        except Exception as e:                  # noqa: BLE001 -- degrade, report
            msg = 'library autosave failed: %s' % e
        self._add_run_warning(msg)
        return report + '\n\nLibrary:\n  - %s\n' % msg

    def _rescale_loop(self, ls_round, cov_on, mode, fit_scale):
        """Spec 6.3: fit -> snapshot -> factors s -> refit warm-started from
        ``result.params`` under the rescaled errors (the whole model-based outer
        iteration again when C depends on the model) -> repeat until every s_i moves
        by < 1 % or 5 refits. Leaves ``rescale_s`` (the factors the last fit used) and
        ``rescale_info``; a failure of the snapshot stops the loop and is reported."""
        import joint_fit_stats as jfs
        cur, rnd, conv, nu = None, 0, False, []
        stop = None                     # None | 'failed' | 'user'
        while True:
            if self.fit_abort:
                stop = 'user'
                break
            try:
                if cov_on:      # the snapshot reads cov_info; no warnings are recorded here
                    self._finish_cov(mode, fit_scale, self._last_ls[0], self._last_ls[1],
                                     notes=False)
                snap = jfs.snapshot(self)
                notes = []
                s_new, nu = jfs.rescale_factors(snap, self.rescale_inflate_only, notes)
            except Exception as e:                       # noqa: BLE001 -- degrade, report
                self._add_run_warning('error rescaling stopped: %s' % e)
                stop = 'failed'
                break
            if rnd == 0:
                for nt in notes:
                    self._add_run_warning(nt)
            if cur is not None and max(abs(a / b - 1.0) for a, b in zip(s_new, cur)) < 0.01:
                conv = True
                break
            if rnd >= 5:
                break
            cur = list(s_new)
            self.rescale_s = list(s_new)
            rnd += 1
            self.rescale_info = {'rounds': rnd, 'converged': False, 'nu': list(nu)}
            self._last_ls = ls_round(self.result.params)
        self.rescale_info = {'rounds': rnd, 'converged': conv, 'nu': list(nu)}
        if stop == 'user':
            self._add_run_warning("error rescaling stopped by the user after %d refit%s; the "
                                  "last fit is kept" % (rnd, '' if rnd == 1 else 's'))
        elif stop is None and not conv:
            self._add_run_warning("error rescaling did not converge in %d rounds (a factor "
                                  "still moved >= 1%%); the last fit is kept" % rnd)

    def _take_snapshot(self):
        """Record ``last_snapshot`` (WS2 reporting) at the end of ``perform_fit``. A
        failure never touches the fit: the snapshot stays ``None`` and a run warning
        says why (error policy: degrade and report)."""
        self.last_snapshot = None
        self.last_diagnostics = None
        try:
            import joint_fit_stats
            self.last_snapshot = joint_fit_stats.snapshot(self)
        except Exception as e:                       # noqa: BLE001 -- degrade, report
            self._add_run_warning('diagnostics unavailable: snapshot failed: %s' % e)

    def restore_from_record(self, record, snapshot, complete):
        """WS3 spec 6.4 steps 2-6 for a fit compiled from a library entry (step 1 is
        ``FitLibrary.live``): push the stored values, restore the fit-time state
        (scale, method, ``_fit_args``, covariance mode and factor, error rescaling),
        check that the residual reproduces the stored ``z_fit`` to 1e-10 relative, and,
        when ``complete`` (every dataset, covariance and model file located) and the
        check passes, attach a stand-in ``MinimizerResult`` (``_library_result``), so
        MCMC and the WS2 functions work as after a fresh fit. Otherwise ``result`` stays
        None and a warning says why. ``last_snapshot`` and ``library_record`` are always
        set. Returns the warnings (also added to ``warnings`` as run warnings); never
        raises (error policy: degrade and report)."""
        self.result = None
        reasons, out = [], []
        try:
            if not self._restore_state(record, snapshot):
                reasons.append('the stored parameters do not match this fit')
            bad = self._reproduction_check(snapshot)
            if bad:
                reasons.append(bad)
        except Exception as e:                       # noqa: BLE001 -- degrade, report
            reasons.append('restoring the fit state failed (%s: %s)' % (type(e).__name__, e))
        if not complete:
            reasons.insert(0, 'not every dataset, covariance or model file of the entry '
                              'was located')
        if not reasons:
            try:
                self.result = _library_result(self, record)
            except Exception as e:                   # noqa: BLE001 -- degrade, report
                self.result = None
                reasons.append('the stand-in result could not be built (%s: %s)'
                               % (type(e).__name__, e))
        if reasons:
            msg = 'restored without a fit result (%s); refit before MCMC' % '; '.join(reasons)
            if any(r.startswith('reproduction check failed') for r in reasons):
                msg += self._optional_reload_hint()
            out.append(msg)
        self.last_snapshot = snapshot
        self.last_diagnostics = None
        self.library_record = record
        for w in out:
            self._add_run_warning(w)
        return out

    def _optional_reload_hint(self):
        """For a reproduction failure (spec 27 3.4, final review): when the entry was
        stored without a policy line and a producer-applied optional term is now included
        (its 3.4 note is on ``warnings``), a sentence saying so; else ''."""
        have = {str(w) for w in self.warnings}
        names = []
        for o in self.objectives:
            cov = o.get("cov")
            ents = [e for e in getattr(cov, 'optional_offered', None) or []
                    if e.get('applied_by_producer') and e.get('included')]
            notes = cc.optional_reload_notes(cov, cc.dataset_label(o["name"]))
            for e, note in zip(ents, notes):           # same filter, same order
                if note in have and e['name'] not in names:
                    names.append(e['name'])
        if not names:
            return ''
        return ('. The entry was saved before XModFit read optional covariance terms, and '
                '%s %s now included (applied by the producer), which explains the mismatch'
                % (', '.join(names), 'is' if len(names) == 1 else 'are'))

    def _restore_state(self, record, snapshot):
        """Steps 2-3 of ``restore_from_record``. Returns False when the stored values
        could not be pushed (the datasets or master parameters differ)."""
        res = record.result or {}
        scale = res.get('scale') or snapshot.fit_scale
        method = res.get('method') or snapshot.method
        st = record.settings
        mode = snapshot.cov_mode if snapshot.cov_in_use else getattr(st, 'cov_mode', None)
        if mode in ('model', 'data'):
            self.covariance_mode = mode
        mode = self.covariance_mode
        # step 2: the stored values, exact
        rp = record.params or {}
        pushed = (len(self.objectives) == len(record.datasets)
                  and set(rp) == set(self.master_params.keys()))
        if pushed:
            for k, d in rp.items():
                p = self.master_params[k]
                if p.expr:
                    continue
                p.set(vary=bool(d.get('vary')),
                      min=-np.inf if d.get('min') is None else float(d['min']),
                      max=np.inf if d.get('max') is None else float(d['max']))
                p.set(value=float(d['value']))
            self.push_params(self.master_params)
        # step 3: the fit-time state the fit ended with
        self._fit_scale, self._fit_method = scale, method
        rs = snapshot.rescale
        if rs:
            self.rescale_errors = rs.get('mode') or self.rescale_errors
            self.rescale_inflate_only = bool(rs.get('inflate_only'))
            self.rescale_s = [float(v) for v in rs['s']]
            self.rescale_info = {'rounds': int(rs.get('rounds', 0)),
                                 'converged': bool(rs.get('converged', False)),
                                 'nu': [float(v) for v in rs.get('nu', ())]}
        else:
            self.rescale_s, self.rescale_info = None, {}
        from joint_fit_io import parse_fitrange
        xmin, xmax = parse_fitrange(getattr(st, 'fit_range', '') or '')
        it = str(getattr(st, 'fit_iterations', '') or '').strip()
        self._fit_args = {'xmin': xmin, 'xmax': xmax, 'fit_scale': scale,
                          'fit_method': method, 'maxiter': int(it) if it.isdigit() else 1000,
                          'covariance_mode': mode, 'fit_kws': {},
                          'windows': {o["name"]: (int(o["imin"]), int(o["imax"]))
                                      for o in self.objectives}}
        self._L, self._last_blocks, self._cov_mask = None, None, None
        self._lik = None
        self._cov_ready, self._cov_warnings, self._cov_info_notes = False, [], []
        self.cov_info = {}
        cov_on = bool(self._use_cov and scale in ('Linear', 'Log'))
        if cov_on != bool(snapshot.cov_in_use):
            raise RuntimeError('the stored fit %s a covariance, this one %s'
                               % ('used' if snapshot.cov_in_use else 'did not use',
                                  'does' if cov_on else 'does not'))
        if cov_on:
            self._build_chol(scale)                  # data-based; freezes the mask
            if mode == 'model':
                self._build_chol(scale, model=True)  # at the stored point
                self._refactor_as_fitted(snapshot, scale)
            self.cov_info = {'mode': mode, 'scale': scale, 'rounds': 0, 'converged': True,
                             'factor_warnings': list(self._cov_factor_warnings),
                             'jitter': float(self._jitter), 'restored': record.id}
        return pushed

    def _refactor_as_fitted(self, snapshot, scale):
        """Model mode: a fit ends with C from its previous outer round (the stored
        ``fit_intensity``), not C at the stored point. Rebuild that one, so the residual
        is the one the fit minimised (the stored ``z_fit``). Without stored intensities
        of the right length, C at the stored point is kept."""
        blocks = self._last_blocks
        if not cc.needs_intensity(blocks, 'Log' if scale == 'Log' else 'Linear'):
            return
        stored = [d.fit_intensity for d in snapshot.datasets]
        if len(stored) != len(blocks) or any(
                s is None or len(s) != len(b.y) for s, b in zip(stored, blocks)):
            return
        self._factor_blocks([cc.Block(b.cov, b.y, b.yerr, np.asarray(s, float), name=b.name)
                             for b, s in zip(blocks, stored)], scale)

    def _reproduction_check(self, snapshot):
        """Step 4: '' when the data rows of the residual at ``master_params`` equal the
        stored ``z_fit`` to 1e-10 relative, else the reason (naming the dataset with the
        largest discrepancy)."""
        p = self.master_params
        with self.quiet():
            self.push_params(p)
            full = np.asarray(self._assemble_residual(p, self._fit_scale, self.evaluate()),
                              float)
        z = full[:len(full) - len(self.prior_rows(p))]
        ref = np.asarray(snapshot.z_fit, float)
        if z.shape != ref.shape:
            return ('reproduction check failed: the residual has %d rows, the stored fit %d'
                    % (len(z), len(ref)))
        if not ref.size:
            return ''
        top = float(np.max(np.abs(ref)))
        err = float(np.max(np.abs(z - ref)))
        if err <= 1e-10 * top:
            return ''
        worst, wname = -1.0, '?'
        for k, (a, b) in enumerate(self.row_ranges()):
            if b > a:
                e = float(np.max(np.abs(z[a:b] - ref[a:b])))
                if e > worst:
                    worst, wname = e, self.objectives[k]["name"]
        return ('reproduction check failed: the residual differs from the stored fit by '
                '%.3g relative, most in %s' % (err / top if top else err, wname))

    def _finish_cov(self, mode, fit_scale, rounds, converged, mcmc_frozen=None, aborted=False,
                    notes=True):
        """Record ``cov_info`` and turn this fit's assembly/factorisation warnings
        into run warnings (downgrades) and its point-exclusion notes into plain
        run warnings. Stamps the result with the identity of the data it fitted
        (model-mode MCMC freezes C only at such a result, as Fit does)."""
        self.cov_info = {'mode': mode, 'scale': fit_scale, 'rounds': int(rounds),
                         'converged': bool(converged) and not aborted,
                         'factor_warnings': list(self._cov_factor_warnings),
                         'jitter': float(self._jitter)}
        if aborted:
            self.cov_info['aborted'] = True
        if mcmc_frozen:
            self.cov_info['mcmc_frozen'] = mcmc_frozen
        self.result._cov_stamp = self._cov_data_stamp()
        if not notes:
            return
        for w in self._cov_warnings:
            self.warnings.append(_Downgrade(w))
        for w in self._cov_info_notes:
            self.warnings.append(_RunWarning(w))

    def _cov_fingerprint(self):
        """Identity of what C is built from besides the data rows (final review I1): every
        objective's errors over its active rows and its covariance's sigma_meas and terms
        (name, kind, scope, labels, cov, weights). A resumed run reuses its frozen C only
        when this, the data stamp, the scale and the mode all match."""
        import hashlib
        h = hashlib.sha1()
        for k, obj in enumerate(self.objectives):
            idx = self.active_index(k)
            h.update(np.ascontiguousarray(np.asarray(obj["yerr"], float)[idx]).tobytes())
            cov = obj.get("cov")
            if cov is None:
                h.update(b'no-cov')
                continue
            h.update(np.ascontiguousarray(np.asarray(cov.sigma_meas, float)).tobytes())
            for t in cov.terms:
                h.update(repr((t.name, t.kind, t.scope, t.labels)).encode())
                h.update(np.ascontiguousarray(np.asarray(t.cov, float)).tobytes())
                if t.weights is not None:
                    h.update(np.ascontiguousarray(np.asarray(t.weights, float)).tobytes())
        return h.hexdigest()

    def _cov_data_stamp(self):
        """Identity of the active rows of every objective (x and y after the current
        ranges and masks), for the model-mode MCMC freeze."""
        parts = []
        for k, obj in enumerate(self.objectives):
            idx = self.active_index(k)
            parts += [obj["name"], np.asarray(obj["x"], float)[idx].tobytes(),
                      np.asarray(obj["y"], float)[idx].tobytes()]
        return hash(tuple(parts))

    def _report(self):
        """lmfit's fit_report plus each objective's derived quantities.

        A model may expose ``derived_report(result, keymap, label)``, reporting a
        FUNCTION of its fitted parameters with the error propagated through
        ``result.covar`` -- XLayersPDB_XPR's top-referenced insertion, whose
        relation to the fitted (centroid-referenced) one depends on theta and phi.
        The keymap is what makes it work here: master parameters are namespaced
        per dataset unless shared, so the model cannot find 'protins' by name.
        It is read off ``param_map`` (which master key drives each dataset's local
        key), so share-groups -- bare, named or ``g{n}_`` subset groups from
        ``JointFitSpec.compile`` -- resolve as well as the legacy ``shared`` list.

        One block per objective, but a SHARED insertion+orientation gives every
        dataset the same three master parameters and hence the same block, so
        duplicates are collapsed.

        Any ``self.warnings`` (build-time and run-time) are appended as a
        ``Joint-fit warnings:`` block. With a covariance in use (``cov_info``
        set) ``covariance_core.report_block`` adds the ``Covariance:`` block,
        and any covariance downgrade puts ``DEGRADED FIT: <reasons>`` on the
        first line. With no covariance attached the text is unchanged.
        """
        rep = fit_report(self.result)
        downgrades = [w for w in self.warnings if isinstance(w, _Downgrade)]
        for obj in self.objectives:          # add_dataset notes are always reported
            for w in obj.get("cov_notes") or []:
                if w not in downgrades:
                    downgrades.append(w)
        blocks, seen = [], set()
        keymaps = self._derived_keymaps()
        for idx, obj in enumerate(self.objectives):
            func = obj.get('func')
            derive = getattr(func, 'derived_report', None)
            if derive is None:
                continue
            keymap = keymaps[idx]
            key = tuple(sorted(keymap.values()))
            if key in seen:
                continue
            try:
                txt = derive(self.result, keymap=keymap,
                             label='(%s)' % self.objective_names[idx]) or ''
            except Exception:
                txt = ''
            if txt:
                seen.add(key)
                blocks.append(txt)
        if blocks:
            rep = rep + '\n\n' + '\n\n'.join(blocks)
        if self.cov_info:
            rep = rep + '\n\n' + cc.report_block(
                [(o["name"], o["cov"]) for o in self.objectives], self.cov_info,
                downgrades, self.result)
        if self.rescale_s is not None:
            rep = rep + '\n\n' + self._rescale_block()
        if self.mcmc_summary:
            rep = rep + '\n\n' + self._mcmc_block()
        warns = list(self.warnings) + [w for w in downgrades if w not in self.warnings]
        if warns:
            rep = rep + '\n\nJoint-fit warnings:\n' + ''.join(
                '  - %s\n' % w for w in warns)
        if downgrades:
            rep = 'DEGRADED FIT: %s\n\n' % '; '.join(downgrades) + rep
        try:                                    # WS2 diagnostics: appended last, failure-safe
            import joint_fit_stats as jfs
            snap = self.last_snapshot
            if snap is None:
                raise RuntimeError('no snapshot of this fit (it failed or no fit has run)')
            diag = jfs.diagnostics(self, snap)
            self.last_diagnostics = diag
            txt = jfs.format_diagnostics(diag)
        except Exception as e:                  # noqa: BLE001 -- degrade, report
            txt = 'Joint-fit diagnostics:\n  diagnostics unavailable: %s' % e
        return rep + '\n\n' + txt

    def _rescale_block(self):
        """The report lines of an error-rescaled fit (spec 6.3): the factors, the dof, how
        the loop ended, and the UNRESCALED per-dataset chi2/n beside them."""
        info = self.rescale_info or {}
        s = ['%.4g' % v for v in self.rescale_s]
        nu = ['%.4g' % v for v in info.get('nu', [])]
        lines = ['Errors rescaled per dataset by sqrt(chi2_red) (opt-in): s = [%s], '
                 'nu = [%s], %d rounds, %s' % (', '.join(s), ', '.join(nu),
                                                    int(info.get('rounds', 0)),
                                                    'converged' if info.get('converged')
                                                    else 'not converged')]
        try:
            import joint_fit_stats as jfs
            snap = self.last_snapshot
            if snap is None or snap.rescale is None:
                snap = jfs.snapshot(self)
            m = jfs.marginal_terms(snap, scaled=False)
            parts = []
            for d, mi in zip(snap.datasets, m):
                n = int(d.rows[1] - d.rows[0])
                parts.append('%s %s' % (d.name, ('%.4g' % (mi / n)) if n else 'no points'))
            lines.append('  unrescaled chi2/n per dataset: ' + ', '.join(parts))
        except Exception as e:                           # noqa: BLE001 -- degrade, report
            lines.append('  unrescaled chi2/n unavailable: %s' % e)
        return '\n'.join(lines)

    def _derived_keymaps(self, keys=('protins', 'theta', 'phi')):
        """Per objective, {local key: master key driving it} for ``keys``.

        A reverse lookup of ``param_map``, so a key tied through a share-group
        maps to that group's master key (audit N2: ``_master_key`` alone knows
        only the legacy ``shared`` list, and sent a spec-shared pose to
        non-existent ``d{i}_theta`` names). Keys absent from ``param_map`` fall
        back to ``_master_key``."""
        loc2master = {}
        for mkey, targets in self.param_map.items():
            for (i, lk) in targets:
                loc2master[(i, lk)] = mkey
        return [{k: loc2master.get((idx, k), self._master_key(idx, k)) for k in keys}
                for idx in range(len(self.objectives))]

    # ----------------------------------------------------------------- #
    #  viewer / GUI duck-typing contract
    # ----------------------------------------------------------------- #
    @property
    def func(self):
        """Currently-selected objective's model instance (for NGLViewerDialog
        duck-typing: it reads ``parent.fit.func``)."""
        if not self.objectives:
            return None
        return self.objectives[self._current]["func"]

    @property
    def fit_params(self):
        """The CURRENT objective's local lmfit ``Parameters`` (master/detail view).

        The stock param tables (``update_sfit_parameters`` /
        ``update_mfit_parameters_new`` / ``update_fixed_parameters``) read
        ``parent.fit.fit_params`` and ``parent.fit.params['__mpar__']`` with bare
        local keys (``qoff``, ``__Model_d_001``).  Returning the current
        objective's own ``params`` lets those tables render / edit ONE dataset of
        a joint fit with no change -- the "detail" pane of the master/detail GUI.
        Edits land in that objective's model; ``build_master_params`` reads the
        edited values as the joint-fit starting point (hold persistent per-dataset
        model instances so edits survive a re-``compile``)."""
        f = self.func
        return f.params if f is not None else Parameters()

    @property
    def params(self):
        """The CURRENT objective model's ``__dict__`` — matches stock
        ``Fit.params = self.func.__dict__``. Holds scalar attributes plus the
        ``'__mpar__'`` and ``'choices'`` entries that the stock parameter tables
        AND ``update_plot`` read as ``self.fit.params[...]``. (``fit_params``,
        above, is the lmfit ``Parameters`` object — a different thing.) Returning
        the lmfit object here instead caused ``self.fit.params['choices']`` to
        ``KeyError`` under a joint fit."""
        f = self.func
        return f.__dict__ if f is not None else {}

    @property
    def objective_names(self):
        return [o["name"] for o in self.objectives]

    def set_current(self, index_or_name):
        if isinstance(index_or_name, str):
            index_or_name = self.objective_names.index(index_or_name)
        self._current = int(index_or_name)

    # convenience for regression tests
    def chisqr(self):
        return None if self.result is None else self.result.chisqr
