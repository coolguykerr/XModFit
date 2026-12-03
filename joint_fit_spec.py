"""
joint_fit_spec.py -- the editable JointFit *specification* layer (Axis-1 GUI).

This sits ABOVE the ``JointFit`` engine (``Joint_Fit_Routines.py``) and the
one-shot ``build_jointfit_from_selection`` orchestrator.  Its job is the thing
the engine deliberately does NOT hold: a *persistent, editable* description of a
joint fit that the GUI binds to and that survives dataset add/remove --

    * an ORDERED list of datasets (each with an optional per-dataset model class
      / covariance sidecar / raw file), keyed by dataset NAME, not index;
    * a declarative sharing specification (which local parameter is shared, over
      which subset of datasets), stored BY NAME so it is robust to add/remove;

plus the operations the plan (section 7) and the user asked for: add a dataset,
remove a dataset (pruning any sharing that referenced it), and flag a parameter
as shared / per-dataset.

Design constraints honoured (from XModFit_joint_fitting_plan.md):
  * section 5a composability: this layer only decides the parameter MAP (Axis 1);
    it never touches the residual/covariance branch (Axis 2).  A spec may carry a
    covariance sidecar per dataset AND share parameters -- the two are orthogonal.
  * why NAME-keyed: the engine namespaces per-dataset master keys by POSITION
    (``d{i}_qoff`` / ``__d{i}_Model_d_002``).  Removing a middle dataset renumbers
    every later dataset's keys, so a spec that stored sharing by index would
    silently re-target after an edit.  Storing endpoints as (name, local_key) and
    only resolving to indices at ``compile()`` time keeps edits safe; the ORDERED
    name list is the stable contract (plan section 7: "ordered filenames").

``compile()`` produces a FRESH ``JointFit`` each call (mirroring
``build_master_params``, which already rebuilds from scratch), so this layer needs
NO change to the validated engine.  Engine-level ``remove_dataset`` is therefore
optional; edit the spec and recompile instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple

import numpy as np

from Joint_Fit_Routines import JointFit, _Downgrade
import covariance_core as cc


# --------------------------------------------------------------------------- #
#  per-dataset entry
# --------------------------------------------------------------------------- #
@dataclass
class DatasetEntry:
    """One dataset in a joint fit.

    name       : unique dataset key (the GUI list item text / file name).
    model_class: model class for this dataset (e.g. XLayers).  May differ per
                 dataset -- a wafer_A_buffer.txt run and a wafer_B_bilayer.txt
                 run legitimately carry different layer counts.  Ignored if
                 ``model`` is given.
    model      : a pre-built model INSTANCE (overrides model_class).  Use this
                 to carry a per-dataset starting structure / .par into the fit.
    cov_path   : optional covariance sidecar, any format ``covariance_core``
                 loads (*.cov.json v1, a legacy *.npz, or a *_c_factors.txt
                 needing ``raw_path``).  Attaching one on ANY dataset turns on
                 Axis-2 GLS whitening for the whole fit.
    raw_path   : original 4-column data file, required only for *_c_factors.txt.
    cov        : the in-memory ``DatasetCovariance`` behind ``cov_path`` when it
                 was inherited from the host's attached covariance (compile uses
                 it instead of re-reading the file); None otherwise.
    cov_inherited : True when cov_path/raw_path/cov were pre-filled from the
                 host's attached covariance (``inherit_covariances``); an explicit
                 cov_path (panel picker, .jpar) clears it and always wins.
    cov_mode   : the host's single-fit covariance mode for an inherited covariance
                 ('model' | 'data'), or None; compile warns when it differs from the
                 joint fit's one mode (final review M3).
    fit_xmin   : optional per-dataset lower fit bound (q). ``None`` -> fall back
                 to the joint fit's scalar Xrange. Independent of ``model.x``
                 (the model's evaluation grid); this is the [imin,imax] window.
    fit_xmax   : optional per-dataset upper fit bound (q). ``None`` -> scalar.
    limits     : optional {column_name: (lo, hi)} fit limits on data columns OTHER
                 than x. The x window stays in fit_xmin/fit_xmax -- those ARE the
                 'x' entry, and not migrating them keeps every existing caller and
                 the .jpar round-trip untouched. A column limit is not an interval
                 in index space, so the engine applies it as a boolean mask; the
                 mask itself is built by the HOST (which owns the DataFrames) and
                 passed to compile(), because this module is deliberately free of
                 XModFit data structures.
    columns    : optional {'x','y','yerr'} data-file column names the dataset was
                 read with (the .jpar '#Columns=' line); None -> reader default.
    embedded   : True when the dataset has no file (its arrays live in a library
                 entry; '#Embedded:').
    embedded_cov / embedded_mask : the covariance / full-length mask live in a
                 library entry ('#EmbeddedCov:' / '#EmbeddedMask:').
    mask       : optional full-length boolean fit mask, used by compile() when no
                 ``masks`` dict is passed (built by joint_fit_io.spec_from_jpar from
                 the column limits, or from an embedded mask).
    """
    name: str
    model_class: Optional[type] = None
    model: Optional[object] = None
    cov_path: Optional[str] = None
    raw_path: Optional[str] = None
    fit_xmin: Optional[float] = None
    fit_xmax: Optional[float] = None
    limits: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None
    cov: Optional[object] = None
    cov_inherited: bool = False
    cov_mode: Optional[str] = None
    columns: Optional[Dict[str, Optional[str]]] = None
    embedded: bool = False
    embedded_cov: bool = False
    embedded_mask: bool = False
    mask: Optional[np.ndarray] = None


# --------------------------------------------------------------------------- #
#  share-group (declarative, name-keyed)
# --------------------------------------------------------------------------- #
@dataclass
class ShareGroup:
    """A set of (dataset_name, local_key) endpoints tied to ONE master param.

    * endpoints stored BY NAME, resolved to engine (idx, local_key) at compile.
    * ``bare`` keeps an un-namespaced master name (share-across-ALL), which
      preserves the emcee angle gate for ``theta``/``phi`` (Axis-1 MCMC).
    * heterogeneous local keys are allowed (same physical layer at a different
      row in different datasets) -- the engine's ``share_endpoints`` handles it.
    """
    endpoints: List[Tuple[str, str]]              # [(dataset_name, local_key), ...]
    bare: bool = False
    name: Optional[str] = None                    # explicit master key (optional)

    def prune_dataset(self, dataset_name: str) -> "ShareGroup":
        self.endpoints = [(d, k) for (d, k) in self.endpoints if d != dataset_name]
        return self

    @property
    def n_members(self) -> int:
        return len(self.endpoints)


# --------------------------------------------------------------------------- #
#  the spec
# --------------------------------------------------------------------------- #
class JointFitSpec:
    """Editable specification of a joint fit; compiles to a ``JointFit``."""

    def __init__(self, default_model_class: Optional[type] = None):
        self.datasets: List[DatasetEntry] = []      # ordered
        self.groups: List[ShareGroup] = []
        self.default_model_class = default_model_class
        # When True (current default), every dataset uses one model (the GUI does
        # not expose a per-dataset model picker).  The per-dataset model_class /
        # model fields on DatasetEntry and the heterogeneous-model handling in
        # compile() are already in place, so allowing per-dataset models later is
        # exactly: set this False + expose a picker in the panel.  Nothing in
        # compile() reads this flag -- it is a GUI-affordance switch only.
        self.constrain_model: bool = True
        # one covariance mode for the whole joint fit ('model' | 'data', spec 17
        # 4.4/6.6), persisted as the .jpar '#CovMode:' line, and notes for the next
        # fit's report (e.g. a .jpar saved before modes existed); the host clears
        # the notes after the fit that reported them.
        self.covariance_mode: str = 'model'
        self.covariance_notes: List[str] = []
        # opt-in per-dataset error rescaling (WS2 6.3): None | 'per_dataset', persisted as
        # the .jpar '#RescaleErrors:' line; copied onto the JointFit by compile()
        self.rescale_errors: Optional[str] = None
        self.rescale_inflate_only: bool = False
        # Gaussian priors {master_key: (mu, sigma)} and master-level expressions
        # {master_key: expr}, applied by compile() after build_master_params
        # (JointFit.set_priors / set_shared_expr); persisted as the .jpar
        # '#Priors:' / '#SharedExpr:' sections (WS3).
        self.priors: Dict[str, Tuple[float, float]] = {}
        self.shared_exprs: Dict[str, str] = {}

    # ---- dataset selection / add / remove --------------------------------- #
    def add_dataset(self, name, model_class=None, model=None,
                    cov_path=None, raw_path=None, fit_xmin=None, fit_xmax=None,
                    limits=None):
        """Add a dataset (idempotent on name: re-adding UPDATES the entry)."""
        for e in self.datasets:
            if e.name == name:
                if model_class is not None: e.model_class = model_class
                if model is not None:       e.model = model
                if cov_path is not None:    # explicit: wins over an inherited one
                    if e.cov_inherited and raw_path is None:
                        e.raw_path = None
                    e.cov_path, e.cov, e.cov_inherited, e.cov_mode = cov_path, None, False, None
                if raw_path is not None:
                    e.raw_path = raw_path
                    e.cov, e.cov_inherited, e.cov_mode = None, False, None
                if fit_xmin is not None:    e.fit_xmin = fit_xmin
                if fit_xmax is not None:    e.fit_xmax = fit_xmax
                if limits is not None:      e.limits = limits
                return e
        e = DatasetEntry(name=name,
                         model_class=model_class or self.default_model_class,
                         model=model, cov_path=cov_path, raw_path=raw_path,
                         fit_xmin=fit_xmin, fit_xmax=fit_xmax, limits=limits)
        self.datasets.append(e)
        return e

    def remove_dataset(self, name):
        """Remove a dataset AND prune it from every share-group.

        A share-group that drops below 2 members is deleted (a "shared" param
        with one endpoint is just a per-dataset param, so it falls back to the
        default per-dataset treatment automatically at compile time)."""
        self.datasets = [e for e in self.datasets if e.name != name]
        for g in self.groups:
            g.prune_dataset(name)
        self.groups = [g for g in self.groups if g.n_members >= 2]

    def inherit_covariances(self, attached, modes=None):
        """Pre-fill each entry without an explicit covariance from the host's
        attached ones (spec 17 6.6: a joint fit uses each dataset's attached
        covariance unless the panel overrides it).

        ``attached`` is ``{dataset_name: (DatasetCovariance, path, raw_path)}``;
        ``modes`` the host's single-fit mode per dataset (``{name: 'model'|'data'}``),
        kept on the entry so compile can say when the joint mode differs.
        An entry with an explicit cov_path is left alone; an inherited entry
        follows the host (re-filled, or cleared when the covariance was removed)."""
        attached = attached or {}
        modes = modes or {}
        for e in self.datasets:
            if e.cov_path and not e.cov_inherited:
                continue
            got = attached.get(e.name)
            if got is None:
                if e.cov_inherited:
                    e.cov_path = e.raw_path = e.cov = e.cov_mode = None
                    e.cov_inherited = False
                continue
            e.cov, e.cov_path, e.raw_path = got
            e.cov_inherited = True
            e.cov_mode = modes.get(e.name)

    @property
    def dataset_names(self) -> List[str]:
        return [e.name for e in self.datasets]

    def reorder(self, names: List[str]):
        """Set the dataset order explicitly (the stable per-dataset key contract)."""
        by_name = {e.name: e for e in self.datasets}
        missing = [n for n in names if n not in by_name]
        if missing:
            raise KeyError(f"reorder: unknown datasets {missing}")
        self.datasets = [by_name[n] for n in names]

    def prune_missing(self, available_names) -> List[str]:
        """Drop any spec dataset no longer present in the host's master data list.

        Called when the user deletes a dataset from XModFit's Data list: without
        this the spec keeps a stale name and ``compile()`` would ``KeyError`` on
        ``data[name]``.  Reuses ``remove_dataset`` so sharing groups referencing a
        gone dataset are pruned and under-2-member groups demote to per-dataset.
        Returns the names that were removed (for a GUI notice)."""
        available = set(available_names)
        gone = [e.name for e in self.datasets if e.name not in available]
        for nm in gone:
            self.remove_dataset(nm)
        return gone

    # ---- shared / per-dataset flagging ------------------------------------ #
    def set_shared(self, local_key, dataset_names=None, bare=None, master_name=None):
        """Flag ``local_key`` as SHARED across all datasets (default) or a subset.

        dataset_names=None  -> share across every dataset that exposes the key
                               (``bare`` defaults True: keep un-namespaced master).
        dataset_names=[...] -> share across just that subset (``bare`` False).
        Replaces any existing group that already shares this key over an
        overlapping set (so toggling in the GUI is idempotent)."""
        names = list(dataset_names) if dataset_names is not None else list(self.dataset_names)
        if bare is None:
            bare = dataset_names is None
        endpoints = [(n, local_key) for n in names]
        # drop any prior group covering this exact key (simple GUI semantics)
        self.groups = [g for g in self.groups
                       if not all(k == local_key for (_, k) in g.endpoints)]
        self.groups.append(ShareGroup(endpoints=endpoints, bare=bare, name=master_name))

    def set_shared_endpoints(self, endpoints, bare=False, master_name=None):
        """Flag a set of heterogeneous ``(dataset_name, local_key)`` endpoints as
        one shared parameter (same physical layer, different row per dataset)."""
        self.groups.append(ShareGroup(endpoints=list(endpoints), bare=bare,
                                       name=master_name))

    def unset_shared(self, local_key):
        """Make ``local_key`` per-dataset again (remove groups sharing only it)."""
        self.groups = [g for g in self.groups
                       if not all(k == local_key for (_, k) in g.endpoints)]

    def scope_of(self, dataset_name, local_key) -> str:
        """'shared-all' / 'shared-subset' / 'per-dataset' for a (dataset, param).

        Used by the GUI to badge a parameter row.  A parameter is 'shared-all'
        only if its group covers every dataset that exposes the key."""
        for g in self.groups:
            if (dataset_name, local_key) in g.endpoints:
                covered = {d for (d, _) in g.endpoints}
                have = {e.name for e in self.datasets}   # (key-existence checked at compile)
                return "shared-all" if covered >= have else "shared-subset"
        return "per-dataset"

    def fit_ranges(self):
        """``{dataset_name: (fit_xmin, fit_xmax)}`` -- the per-dataset fit windows
        for ``JointFit._set_ranges(xmin, xmax, ranges=...)``. A ``None`` side
        falls back to the scalar Xrange there."""
        return {e.name: (e.fit_xmin, e.fit_xmax) for e in self.datasets}

    # ---- compile to a JointFit -------------------------------------------- #
    def compile(self, data, masks=None, on_mismatch='raise') -> JointFit:
        """Build a fresh ``JointFit`` from this spec + XModFit's ``self.data``.

        ``data`` is XModFit's ``data[fname][curve] -> {'x','y','yerr',...}``.
        Datasets are registered in the spec's order (the stable key contract);
        covariance sidecars are loaded through ``covariance_core.load_covariance``
        and attached (a file that cannot be loaded fits that dataset without it,
        with a downgrade warning: spec 17 6.5, fit-time row; an x/y mismatch is
        decided by ``JointFit.add_dataset``); ``covariance_mode`` and
        ``covariance_notes`` are handed to the JointFit; share-groups are translated
        into the engine's ``share_endpoints`` and applied via
        ``build_master_params(groups=...)``. ``on_mismatch`` ('raise' | 'first')
        is passed through: a share-group whose endpoints disagree on
        min/max/vary raises ``ShareMismatchError`` unless it is 'first'.
        ``masks`` None -> each entry's own ``mask`` (when it has one). ``priors`` and
        ``shared_exprs`` are applied after ``build_master_params``; a key that is not
        a master parameter is dropped with a warning.
        """
        if len(self.datasets) < 2:
            raise ValueError("a joint fit needs at least 2 datasets")

        missing = [e.name for e in self.datasets if e.name not in data]
        if missing:
            raise ValueError(
                "joint-fit datasets no longer loaded: %s. "
                "They were removed from the Data list; call prune_missing() "
                "(the GUI does this on data removal) or re-add them." % missing)

        if masks is None:
            masks = {e.name: e.mask for e in self.datasets if e.mask is not None}
        jf = JointFit()
        jf.covariance_mode = self.covariance_mode
        jf.rescale_errors = self.rescale_errors
        jf.rescale_inflate_only = self.rescale_inflate_only
        name_to_idx = {}
        multi_curve = []
        for idx, e in enumerate(self.datasets):
            x, y, yerr, n_curves = _primary_curve(data[e.name])
            if n_curves > 1:
                multi_curve.append((e.name, n_curves, next(iter(data[e.name]))))
            cov, note = e.cov, None
            if cov is None and e.cov_path:
                cov, note = load_or_note(e.name, e.cov_path, e.raw_path)
            if e.model is not None:
                obj = jf.add_dataset(e.name, func=e.model, x=x, y=y, yerr=yerr, cov=cov,
                                     mask=(masks or {}).get(e.name))
            else:
                mc = e.model_class or self.default_model_class
                if mc is None:
                    raise ValueError(f"dataset '{e.name}' has no model class")
                obj = jf.add_dataset(e.name, funcClass=mc, x=x, y=y, yerr=yerr, cov=cov,
                                     mask=(masks or {}).get(e.name))
            if note is not None:            # re-added to every fit's warnings
                obj["cov_notes"].append(note)
            name_to_idx[e.name] = idx

        # translate name-keyed groups -> engine (idx, local_key) endpoint groups,
        # dropping endpoints whose dataset no longer exists or lacks the key.
        engine_groups = []
        for g in self.groups:
            members = []
            for (dname, lkey) in g.endpoints:
                if dname not in name_to_idx:
                    continue
                fidx = name_to_idx[dname]
                if lkey in jf.objectives[fidx]["func"].params:
                    members.append((fidx, lkey))
            if len(members) >= 2:
                engine_groups.append({"members": members,
                                      "bare": g.bare, "name": g.name})

        jf.build_master_params(groups=engine_groups or None, on_mismatch=on_mismatch)
        expr_notes = []
        for k, ex in (self.shared_exprs or {}).items():
            if k in jf.master_params:
                bad = _apply_shared_expr(jf, k, ex)
                if bad:
                    expr_notes.append("expression on %r dropped (%s): %s" % (k, ex, bad))
        priors = {k: v for k, v in (self.priors or {}).items() if k in jf.master_params}
        if priors:
            jf.set_priors(priors)
        # 01 6.14: only the first curve of a dataset enters the fit. Appended
        # after build_master_params, which resets the build-time warnings.
        for (nm, n, ck) in multi_curve:
            jf.warnings.append("dataset %s has %d curves; only the first (%s) "
                               "enters the joint fit" % (nm, n, ck))
        jf.warnings.extend(self.covariance_notes)
        # build-time entries (plain str, like the notes above): a _RunWarning would
        # be dropped by the next perform_fit, and these hold for every fit
        jf.warnings.extend(expr_notes)
        for what, d in (('expression', self.shared_exprs), ('prior', self.priors)):
            for k in (d or {}):
                if k not in jf.master_params:
                    jf.warnings.append("%s on %r dropped: no such master parameter"
                                       % (what, k))
        for e in self.datasets:             # one mode per joint fit (T8 ruling; M3)
            if e.cov_inherited and e.cov_mode and e.cov_mode != self.covariance_mode:
                jf.warnings.append(
                    "dataset %s: its covariance's single-fit mode is %r; the joint fit "
                    "uses one mode for all datasets, %r"
                    % (e.name, e.cov_mode, self.covariance_mode))
        return jf


_EXPR_NAMES = None


def _expr_names_ok():
    """Names an lmfit expression may use besides parameter names: asteval exposes
    numpy's functions and constants and the Python builtins."""
    global _EXPR_NAMES
    if _EXPR_NAMES is None:
        import builtins
        _EXPR_NAMES = set(dir(np)) | set(dir(builtins))
    return _EXPR_NAMES


def _apply_shared_expr(jf, key, expr):
    """Tie master ``key`` to ``expr``; ``None`` on success, else the reason, with the
    parameter left free (``expr=None``). The expression is checked first (syntax,
    and every name a master parameter or an asteval builtin) so that lmfit is never
    handed a bad one: lmfit raises on some and prints asteval errors straight to the
    console on others, from a writer captured at import time."""
    import ast
    try:
        tree = ast.parse(str(expr), mode='eval')
    except SyntaxError as ex:
        return 'syntax error: %s' % (ex.msg,)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    unknown = sorted(n for n in names
                     if n not in jf.master_params and n not in _expr_names_ok())
    if unknown:
        return 'unknown name%s %s' % ('s' if len(unknown) > 1 else '', ', '.join(unknown))
    try:
        jf.set_shared_expr(key, expr)
        float(jf.master_params[key].value)          # evaluate it once, now
    except Exception as ex:
        try:
            jf.master_params[key].set(expr=None)
        except Exception:
            pass
        return '%s: %s' % (type(ex).__name__, ex)
    return None


def load_or_note(name, path, raw_path=None):
    """``(DatasetCovariance, None)``, or ``(None, downgrade)`` when the sidecar
    cannot be loaded at compile/launch time (spec 17 6.5, fit-time row: the
    dataset is fitted without it, and the warning names dataset, file and reason)."""
    try:
        return cc.load_covariance(path, raw_path=raw_path), None
    except (cc.CovarianceError, OSError) as ex:
        return None, _Downgrade("%s: covariance %s could not be loaded (%s); fitted "
                                "without it" % (name, path, ex))


# --------------------------------------------------------------------------- #
#  helper (same convention as joint_fit_orchestration._primary_curve)
# --------------------------------------------------------------------------- #
def _primary_curve(dataset):
    """-> (x, y, yerr, n_curves); only the first curve is used."""
    keys = list(dataset.keys())
    key = keys[0]
    d = dataset[key]
    return (np.asarray(d["x"], dtype=float),
            np.asarray(d["y"], dtype=float),
            np.asarray(d["yerr"], dtype=float),
            len(keys))