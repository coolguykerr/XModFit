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

import copy
import re
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple

import numpy as np

from Joint_Fit_Routines import JointFit, _Downgrade
import covariance_core as cc

# per-dataset master keys (JointFit._master_key): 'd{i}_<key>' / '__d{i}_<m>_<p>_<n>'
_DKEY = re.compile(r'^(__)?d(\d+)_(?=.)')
# the same prefix at the start of an identifier inside an expression
_DREF = re.compile(r'(?<![A-Za-z0-9_.])(__)?d(\d+)_(?=[A-Za-z0-9_])')
_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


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
    cov_optional : the optional-terms policy ``cov_path`` is loaded with ('applied' |
                 'all' | 'none' | tuple of names; spec 27 3.3), the '#CovOptional:' line
                 (written only when not 'applied'). An inherited covariance carries its
                 own (``inherit_covariances`` copies it here).
    cov_offers_optional : whether ``cov_path`` offers optional terms (so ``jpar_text``
                 writes '#CovOptional: applied' too); None = not known yet (set by
                 ``compile`` and ``spec_from_jpar``, else probed once by ``jpar_text``).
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
    cov_optional: object = 'applied'
    cov_offers_optional: Optional[bool] = None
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
        # index windows {dataset_name: (imin, imax)} for datasets whose x window cannot
        # be stated as x values (unsorted or duplicate x; spec_from_jointfit); compile
        # hands them to the JointFit as ``_window_override``
        self.window_override: Dict[str, Tuple[int, int]] = {}
        # build-time notes about edits to the spec (e.g. priors dropped by
        # remove_dataset); compile copies them into jf.warnings, like covariance_notes
        self.notes: List[str] = []

    # ---- dataset selection / add / remove --------------------------------- #
    def add_dataset(self, name, model_class=None, model=None,
                    cov_path=None, raw_path=None, fit_xmin=None, fit_xmax=None,
                    limits=None, cov_optional=None):
        """Add a dataset (idempotent on name: re-adding UPDATES the entry).
        ``cov_optional`` None keeps the entry's policy ('applied' for a new entry, and
        for an entry given another ``cov_path``)."""
        if cov_optional is not None:
            cov_optional = cc.normalize_optional(cov_optional)
        for e in self.datasets:
            if e.name == name:
                if model_class is not None: e.model_class = model_class
                if model is not None:       e.model = model
                if cov_path is not None:    # explicit: wins over an inherited one
                    if e.cov_inherited and raw_path is None:
                        e.raw_path = None
                    if cov_path != e.cov_path:
                        e.cov_optional, e.cov_offers_optional = 'applied', None
                    e.cov_path, e.cov, e.cov_inherited, e.cov_mode = cov_path, None, False, None
                if raw_path is not None:
                    e.raw_path = raw_path
                    e.cov, e.cov_inherited, e.cov_mode = None, False, None
                if fit_xmin is not None:    e.fit_xmin = fit_xmin
                if fit_xmax is not None:    e.fit_xmax = fit_xmax
                if limits is not None:      e.limits = limits
                if cov_optional is not None: e.cov_optional = cov_optional
                return e
        e = DatasetEntry(name=name,
                         model_class=model_class or self.default_model_class,
                         model=model, cov_path=cov_path, raw_path=raw_path,
                         fit_xmin=fit_xmin, fit_xmax=fit_xmax, limits=limits,
                         cov_optional='applied' if cov_optional is None else cov_optional)
        self.datasets.append(e)
        return e

    def remove_dataset(self, name):
        """Remove a dataset AND prune it from every share-group.

        A share-group that drops below 2 members is deleted (a "shared" param
        with one endpoint is just a per-dataset param, so it falls back to the
        default per-dataset treatment automatically at compile time).

        ``priors`` and ``shared_exprs`` are keyed by master keys, and per-dataset
        master keys carry the dataset's POSITION (``d{i}_`` / ``__d{i}_``). So a prior
        or expression on the removed dataset's keys, or an expression that names one,
        is dropped; the keys of later datasets are renumbered (``d{j}_`` ->
        ``d{j-1}_``, in keys and in expression text) so they keep their dataset; and a
        prior or expression on the explicit ``name`` of a group that is deleted here is
        dropped. What was dropped goes to ``self.notes``. An UNNAMED group's master key
        (``a`` / ``g{gid}_a``) is derived at compile time from the group order, so it
        is left alone."""
        pos = next((i for i, e in enumerate(self.datasets) if e.name == name), None)
        self.datasets = [e for e in self.datasets if e.name != name]
        self.window_override.pop(name, None)
        for g in self.groups:
            g.prune_dataset(name)
        lost_groups = {g.name for g in self.groups if g.n_members < 2 and g.name}
        self.groups = [g for g in self.groups if g.n_members >= 2]
        if pos is not None:
            self._drop_dataset_keys(name, pos, lost_groups)

    def _drop_dataset_keys(self, name, pos, lost_groups):
        """Drop / renumber the priors and shared expressions of a dataset removed from
        position ``pos`` (see ``remove_dataset``)."""
        def owner(key):
            m = _DKEY.match(key)
            return int(m.group(2)) if m else None

        def gone(key):
            return owner(key) == pos or key in lost_groups

        def renum_key(key):
            m = _DKEY.match(key)
            if m and int(m.group(2)) > pos:
                return '%sd%d_%s' % (m.group(1) or '', int(m.group(2)) - 1, key[m.end():])
            return key

        def renum_expr(expr):
            return _DREF.sub(lambda m: '%sd%d_' % (m.group(1) or '', int(m.group(2)) - 1)
                             if int(m.group(2)) > pos else m.group(0), str(expr))

        dropped = []
        priors = {}
        for k, v in (self.priors or {}).items():
            if gone(k):
                dropped.append('prior on %r' % (k,))
            else:
                priors[renum_key(k)] = v
        exprs = {}
        for k, ex in (self.shared_exprs or {}).items():
            refs = {r for r in _NAME.findall(str(ex)) if gone(r)}
            if gone(k) or refs:
                dropped.append('expression on %r (%s)' % (k, ex))
            else:
                exprs[renum_key(k)] = renum_expr(ex)
        self.priors, self.shared_exprs = priors, exprs
        if dropped:
            self.notes.append('dataset %s removed: dropped %s, which referred to its '
                              'parameters or to a share group it ended'
                              % (name, ', '.join(dropped)))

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
                    e.cov_optional = 'applied'
                continue
            e.cov, e.cov_path, e.raw_path = got
            e.cov_inherited = True
            e.cov_mode = modes.get(e.name)
            e.cov_optional = getattr(e.cov, 'optional_policy', 'applied')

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
        a master parameter is dropped with a warning. ``window_override`` becomes the
        JointFit's ``_window_override`` (index windows, taken as they are by
        ``_set_ranges``); ``notes`` are copied into ``jf.warnings``.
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
        jf.library_parent = getattr(self, 'library_parent', None)   # WS3 lineage
        name_to_idx = {}
        multi_curve = []
        for idx, e in enumerate(self.datasets):
            x, y, yerr, n_curves = _primary_curve(data[e.name])
            if n_curves > 1:
                multi_curve.append((e.name, n_curves, next(iter(data[e.name]))))
            cov, note = e.cov, None
            if cov is None and e.cov_path:
                cov, note = load_or_note(e.name, e.cov_path, e.raw_path,
                                         optional=e.cov_optional)
                if cov is not None:         # cached for jpar_text (spec 27 3.3)
                    e.cov_offers_optional = bool(cov.optional_offered)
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
        jf.warnings.extend(self.notes)
        override = {n: (int(a), int(b)) for n, (a, b) in (self.window_override or {}).items()
                    if n in name_to_idx}
        if override:                        # honoured by JointFit._set_ranges
            jf._window_override = override
            for n, (a, b) in override.items():
                jf.warnings.append(
                    "dataset %s: the fit window is fixed by index to points %d:%d (its x "
                    "is unsorted or has duplicates); the Xrange and FitRange do not move "
                    "it" % (n, a, b))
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


def load_or_note(name, path, raw_path=None, optional='applied'):
    """``(DatasetCovariance, None)``, or ``(None, downgrade)`` when the sidecar
    cannot be loaded at compile/launch time (spec 17 6.5, fit-time row: the
    dataset is fitted without it, and the warning names dataset, file and reason).
    ``optional`` is the optional-terms policy (spec 27 3.3); a name the file lacks is
    such a load failure."""
    try:
        return cc.load_covariance(path, raw_path=raw_path, optional=optional), None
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


# --------------------------------------------------------------------------- #
#  a spec from a live JointFit (script-built fits; WS3 spec 24 3.1)
# --------------------------------------------------------------------------- #
def _arrays_equal(a, b):
    if a is None or b is None:
        return a is None and b is None
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(a, b)


def _cov_equal(a, b):
    """Same arrays and terms, exactly (a reloaded sidecar vs the attached object), and
    the same optional terms offered (spec 27 3.3: a sidecar edited to drop its
    ``optional_terms`` no longer holds a covariance that left them out)."""
    if not (_arrays_equal(a.x, b.x) and _arrays_equal(a.sigma_meas, b.sigma_meas)
            and _arrays_equal(a.y, b.y) and _arrays_equal(a.replaces_y, b.replaces_y)
            and len(a.terms) == len(b.terms)
            and (getattr(a, 'optional_offered', None) or [])
            == (getattr(b, 'optional_offered', None) or [])):
        return False
    return all(s.name == t.name and s.kind == t.kind and s.scope == t.scope
               and _arrays_equal(s.cov, t.cov) and _arrays_equal(s.weights, t.weights)
               and (s.labels or None) == (t.labels or None)
               for s, t in zip(a.terms, b.terms))


def _norm_path(path):
    import os
    return os.path.normpath(os.path.abspath(path))


def _cov_file(cov, data_path):
    """``(cov_path, raw_path, None)`` when ``cov`` reloads, equal, from its ``source``
    file (a ``*_c_factors.txt`` takes ``cov.data_file``, else the dataset's own file,
    as raw); else ``(None, None, reason)``, the reason None for an in-memory one. The
    file is reloaded with ``cov``'s own optional-terms policy (spec 27 3.3)."""
    import os
    src = getattr(cov, 'source', '') or ''
    if not src or src.startswith('<'):
        return None, None, None
    if not os.path.isfile(src):
        return None, None, 'covariance file %s not found' % src
    raw = None
    if src.lower().endswith('_c_factors.txt'):
        raw = cov.data_file or data_path
    try:
        got = cc.load_covariance(src, raw_path=raw,
                                 optional=getattr(cov, 'optional_policy', 'applied'))
    except (cc.CovarianceError, OSError) as ex:
        return None, None, 'covariance file %s could not be loaded (%s)' % (src, ex)
    if not _cov_equal(got, cov):
        return None, None, 'covariance file %s no longer holds the attached covariance' % src
    return src, raw, None


def _file_curves(path, columns=None):
    """``(x, y, yerr, frame)`` of ``path``'s first curve (from ``columns`` when given),
    or None when unreadable."""
    import joint_data_io as jdio
    try:
        curves, frame, _meta = jdio.read_data_file(path, columns=columns)
    except (OSError, ValueError, KeyError):
        return None
    d = next(iter(curves.values()))
    return d['x'], d['y'], d['yerr'], frame


def _copy_value(v):
    """A copy of one model attribute: lmfit ``Parameters`` deep-copied, dicts / lists /
    sets copied level by level, everything else (arrays, tuples, numbers, caches held
    as other objects) shared. Models write into dicts such as ``output_params`` but
    replace, rather than modify, their arrays, so this keeps a copy independent
    without duplicating heavy data (a PDB model's coordinate tuples, ...)."""
    from lmfit import Parameters
    if isinstance(v, Parameters):
        return copy.deepcopy(v)
    if isinstance(v, dict):
        d = copy.copy(v)
        for k in list(d.keys()):
            d[k] = _copy_value(v[k])
        return d
    if isinstance(v, list):
        return [_copy_value(i) for i in v]
    if isinstance(v, set):
        return set(v)
    return v


def _model_copy(model):
    """A copy of a model instance that shares no mutable state ``dump_model``,
    ``compile`` or a fit writes (``params``, ``__mpar__``, scalars, output dicts)."""
    m = copy.copy(model)
    for k, v in list(model.__dict__.items()):
        m.__dict__[k] = _copy_value(v)
    return m


def _fitted_models(jf, notes):
    """Copies of ``jf``'s models carrying the fitted values (``jf.result.params`` when
    it matches the masters, else ``master_params``) and the masters' vary / min / max
    / brute_step, local expressions cleared (as ``push_params`` does). A master under
    an expression is not varied by lmfit; its endpoints are written fixed. ``jf`` and
    its models are not changed."""
    rp = getattr(getattr(jf, 'result', None), 'params', None)
    if rp is not None and set(rp.keys()) != set(jf.master_params.keys()):
        notes.append('the last fit result does not match the current master parameters; '
                     'their starting values are stored instead')
        rp = None
    models = [_model_copy(o['func']) for o in jf.objectives]
    for mkey, targets in jf.param_map.items():
        p = jf.master_params[mkey]
        value = rp[mkey].value if rp is not None else p.value
        for (idx, lkey) in targets:
            m = models[idx]
            m.__dict__[lkey] = value
            lp = m.params[lkey]
            if lp.expr:
                lp.expr = None
            lp.set(min=p.min, max=p.max)
            lp.set(value=value, vary=bool(p.vary) and not p.expr, brute_step=p.brute_step)
    return models


def spec_from_jointfit(jf, sources=None, settings=None):
    """Reconstruct a ``JointFitSpec`` from a live ``JointFit`` (one a script built
    without a spec), so that it can be saved and reopened.

    Returns ``(spec, settings, embedded, notes)``:

    * ``spec`` -- one ``DatasetEntry`` per objective, holding a COPY of the
      objective's model (``_model_copy``: params, ``__mpar__``, scalars and dicts
      copied, arrays shared), so neither this call nor a fit of the compiled spec
      moves ``jf``'s models. The copies carry the fitted values (``jf.result.params``,
      else ``master_params``) with the masters' vary / min / max / brute_step, local
      expressions cleared, because ``compile`` and ``jpar_text`` read the local
      Parameters; ``model.x`` is the full data x. ``jf`` is not changed.
    * ``settings`` -- the ``settings`` passed, else a ``JointSettings`` from
      ``jf._fit_args`` (the last ``perform_fit``) and ``jf.rescale_errors``.
    * ``embedded`` -- ``{label: {...}}`` in the form ``joint_fit_io.spec_from_jpar``
      takes: ``'x'``, ``'y'``, ``'yerr'`` for a dataset with no file (label = its entry
      name), ``'cov'`` (the ``DatasetCovariance``) and ``'mask'`` (full length)
      where those are embedded. A file-backed entry's label is the path part of its
      name, i.e. the ``#Dataset:`` text ``jpar_text`` writes with ``base_dir=None``;
      re-key it with ``joint_fit_io._portable(path, base_dir)`` for another base.
      Embedded covariances and masks are also set on the entries (``e.cov``,
      ``e.mask``), so ``spec.compile`` needs only the data.
    * ``notes`` -- what could not be kept as it was (a file that no longer holds
      the data, a stale limit text, an index window, ...).

    ``sources`` is ``{objective name: path}``, ``{name: (path, limit_text)}`` or
    ``{name: {'path': str, 'limits': str | None, 'columns': dict | None, 'xrange':
    str | None}}`` (WS3 T13, the GUI's form; every key optional). ``columns`` (the
    ``{'x', 'y', 'yerr'}`` column names the data was read from) is used to read the file
    back and becomes the entry's ``columns`` (``#Columns=``); ``xrange`` (the model
    x-grid expression) is set as ``_xmod_xexpr`` on the copied model (``#Xrange=``).
    The data source is ``sources[name]``, else the path part of the name (a GUI
    ``'<n><>'`` prefix stripped), accepted only when ``read_data_file`` reproduces the
    objective's ``x``, ``y`` and ``yerr`` exactly; otherwise the data is embedded. A
    legacy covariance (``legacy_y``: the fitted ``y`` is its corrected one) is reopened
    from the file pair when its sidecar reloads, and the data file need only reproduce
    ``x``. A file-backed entry whose name does not name its file is renamed
    ``'<i><>' + path``. A second dataset on a file an earlier entry already uses is
    embedded under a unique name (``'<file> [<i>]'``), with a note, so that no two
    entries share a ``#Dataset:`` label or an ``embedded`` key. The window is ``x[imin]``, ``x[imax]``; when that does not give
    the same indices back (unsorted or duplicate x), the indices go to
    ``spec.window_override``. A mask is stored as limits when ``limit_text`` rebuilds
    it exactly from the file, else embedded. A covariance whose ``source`` reloads
    equal becomes ``cov_path`` (with ``raw_path`` for ``*_c_factors.txt``), else it
    is embedded. Every master key with more than one endpoint becomes a
    ``ShareGroup`` named by that key. Priors and master-level expressions are copied."""
    import contextlib
    import io
    import os
    import joint_data_io as jdio
    import joint_fit_io as jio
    from Fit_Routines import _window_indices

    sources = dict(sources or {})
    notes, embedded = [], {}
    fa = jf._fit_args or {}
    spec = JointFitSpec()
    spec.covariance_mode = fa.get('covariance_mode') or jf.covariance_mode
    spec.rescale_errors = jf.rescale_errors
    spec.rescale_inflate_only = bool(jf.rescale_inflate_only)
    models = _fitted_models(jf, notes)
    taken = {o['name'] for o in jf.objectives}
    used_files, used_labels = set(), set()
    entry_names = []
    for idx, o in enumerate(jf.objectives):
        name = o['name']
        x = np.asarray(o['x'], float)
        y, yerr = np.asarray(o['y'], float), np.asarray(o['yerr'], float)
        cov, mask = o.get('cov'), o.get('mask')
        legacy = bool(o.get('legacy_y'))
        src, limit_text = sources.get(name), None
        columns = xrange_expr = None
        if isinstance(src, dict):
            src, limit_text, columns, xrange_expr = (
                src.get('path'), src.get('limits'), src.get('columns'), src.get('xrange'))
            columns = dict(columns) if columns else None
        elif isinstance(src, (tuple, list)):
            src, limit_text = (tuple(src) + (None,))[:2]
        cand = src if src is not None else jio._path_part(name)
        path = _norm_path(cand) if cand and os.path.isfile(cand) else None
        if src is not None and path is None:
            notes.append('%s: source %s is not a file; its data is embedded' % (name, src))

        cov_path = raw_path = None
        if cov is not None:
            cov_path, raw_path, why = _cov_file(cov, path)
            if why:
                notes.append('%s: %s; the covariance is embedded' % (name, why))
        frame = None
        if path is not None:
            got = _file_curves(path, columns)
            if legacy:
                ok = got is not None and cov_path is not None and _arrays_equal(got[0], x)
            else:
                ok = (got is not None and _arrays_equal(got[0], x)
                      and _arrays_equal(got[1], y) and _arrays_equal(got[2], yerr))
            if ok:
                frame = got[3]
            else:
                if src is not None or legacy:
                    notes.append('%s: %s does not reproduce the fitted data%s; its data '
                                 'is embedded' % (name, os.path.basename(path),
                                                  ' (a legacy covariance needs its sidecar)'
                                                  if legacy and cov_path is None else ''))
                path = None
        elif legacy:
            notes.append('%s: the corrected y of a legacy covariance is embedded (no '
                         'data file)' % name)
        unique_from = None
        if path is not None and os.path.normcase(path) in used_files:
            unique_from = path          # one file, two entries: embed the later one
            path = frame = None

        if path is not None:
            ename = (name if _norm_path(jio._path_part(name)) == path
                     else '%d<>%s' % (idx, path))
            n = len(jf.objectives) + idx
            while ename != name and ename in taken:
                ename = '%d<>%s' % (n, path)
                n += 1
            label = jio._path_part(ename)
            used_files.add(os.path.normcase(path))
        else:
            ename = name
            if unique_from is not None or ename in used_labels or (
                    os.path.normcase(_norm_path(ename)) in used_files):
                base = os.path.basename(unique_from or jio._path_part(name)) or name
                ename, n = '%s [%d]' % (base, idx), 1
                while ename in taken or ename in used_labels:
                    ename = '%s [%d.%d]' % (base, idx, n)
                    n += 1
                notes.append('%s: %s; its data is embedded as %r' % (
                    name, 'file %s is already used by another dataset' % unique_from
                    if unique_from else 'its name is already a dataset label', ename))
            label = ename
        taken.add(ename)
        used_labels.add(label)
        entry_names.append(ename)

        model = models[idx]
        model.x = x
        if xrange_expr:
            model._xmod_xexpr = str(xrange_expr)     # on the copy only (jpar_text's #Xrange=)
        e = spec.add_dataset(ename, model=model, cov_path=cov_path, raw_path=raw_path,
                             cov_optional=(getattr(cov, 'optional_policy', 'applied')
                                           if cov_path is not None else None))
        if cov_path is not None:
            e.cov_offers_optional = bool(getattr(cov, 'optional_offered', None))
        e.model_class = type(model)
        if path is not None and columns:
            e.columns = columns
        imin, imax = int(o['imin']), int(o['imax'])
        e.fit_xmin, e.fit_xmax = float(x[imin]), float(x[imax])
        with contextlib.redirect_stdout(io.StringIO()):     # it prints when clamped
            back = _window_indices(x, x[imin], x[imax])
        if tuple(int(v) for v in back) != (imin, imax):
            spec.window_override[ename] = (imin, imax)
            notes.append('%s: x is not sorted or has duplicates, so the window %r:%r '
                         'does not give points %d:%d back; the window is kept by index'
                         % (name, e.fit_xmin, e.fit_xmax, imin, imax))
        emb = {}
        if path is None:
            e.embedded = True
            emb.update(x=x, y=y, yerr=yerr)
        if cov is not None and cov_path is None:
            e.embedded_cov = True
            e.cov = cov
            emb['cov'] = cov
        if mask is not None:
            mask = np.asarray(mask, bool)
            limits = jio.parse_column_limits(limit_text) if limit_text else {}
            rebuilt = jdio.column_mask(frame, limits) if (limits and frame is not None) \
                else None
            if rebuilt is not None and np.array_equal(np.asarray(rebuilt, bool), mask):
                e.limits = limits
                e.mask = np.asarray(rebuilt, bool)
            else:
                if limit_text:
                    notes.append('%s: limit text %r does not rebuild the fit mask; the '
                                 'mask is embedded' % (name, limit_text))
                e.embedded_mask = True
                e.mask = mask.copy()
                emb['mask'] = e.mask
        elif limit_text:
            notes.append('%s: limit text %r ignored, the fit has no mask'
                         % (name, limit_text))
        if emb:
            embedded[label] = emb

    for mkey, eps in jf.param_map.items():
        if len(eps) > 1:
            # bare <=> the master key is the local key (JointFit._group_master_key)
            spec.groups.append(ShareGroup(
                endpoints=[(entry_names[i], lk) for (i, lk) in eps],
                bare=all(mkey == lk for (_, lk) in eps), name=mkey))
        elif eps:
            i, lk = eps[0]
            own = '__d%d_%s' % (i, lk[2:]) if lk.startswith('__') else 'd%d_%s' % (i, lk)
            if mkey != own:
                notes.append('%s: master %r has one endpoint (%s); a reopened fit names '
                             'it %r' % (jf.objectives[i]['name'], mkey, lk, own))
    spec.priors = dict(jf._priors)
    spec.shared_exprs = {k: p.expr for k, p in jf.master_params.items() if p.expr}

    extra = sorted(k for k, v in (fa.get('fit_kws') or {}).items()
                   if not (k == 'x_scale' and v == 'jac'))
    if extra:
        notes.append('fit keywords %s are not recorded' % ', '.join(extra))
    if settings is None:
        rescale = None
        if jf.rescale_errors:
            rescale = jf.rescale_errors + (' inflate_only' if jf.rescale_inflate_only
                                           else '')
        has_cov = any(o.get('cov') is not None for o in jf.objectives)
        cov_mode = spec.covariance_mode if has_cov else None

        def num(v):
            return '' if v is None else repr(float(v))
        if fa:
            settings = jio.JointSettings(
                fit_range='%s:%s' % (num(fa.get('xmin')), num(fa.get('xmax'))),
                fit_method=str(fa.get('fit_method') or ''),
                fit_scale=str(fa.get('fit_scale') or ''),
                fit_iterations=('' if fa.get('maxiter') is None
                                else str(int(fa['maxiter']))),
                cov_mode=cov_mode, rescale_errors=rescale)
        else:
            settings = jio.JointSettings(cov_mode=cov_mode, rescale_errors=rescale)
    return spec, settings, embedded, notes