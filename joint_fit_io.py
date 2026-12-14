"""
joint_fit_io.py -- serialization for XModJointFit joint fits (``.jpar``) and the
model-instance param dump/apply used by both ``.jpar`` and "load .par into joint".

Pure logic (no Qt, no host imports) so it is unit-testable head-less. The host
(xmodfit.py) does the file dialogs, dataset<->path matching, and model-class
construction; this module only knows the grammar and how to read/write a model
instance's parameters.

A ``.jpar`` is a superset of the stock ``.par`` grammar: global fit settings, then
one ``.par``-style block per dataset (keyed by the dataset's FILE PATH, since the
in-session ``"<num><>path"`` key's number prefix is volatile), then a shared-
parameter section.

Grammar
-------
    #XModFit Joint Fit v1
    #Fit Range=<xmin:xmax>
    #Fit Method=<method>
    #Fit Scale=<scale>
    #Fit Iterations=<n>
    #CovMode: <model|data>      (only when some dataset has a #Cov:; absent with a
                                 #Cov: = saved before modes existed -> 'data')
    #Dataset: <path>
    #Category: <category>
    #Function: <funcname>
    #Xrange=<x expression>
    #Cov: <cov_path>            (optional)
    #Raw: <raw_path>            (optional)
    #Fixed Parameters:
    #param\tvalue
    <key>\t<value>
    ...
    #Single fitting parameters:
    #param\tvalue\tfit\tmin\tmax\texpr\tbrute_step
    <parname>\t<value>\t<fit>\t<min>\t<max>\t<expr>\t<brute_step>
    ...
    #Multiple fitting parameters:
    #param\tvalue\tfit\tmin\tmax\texpr\tbrute_step
    <__mkey_pkey_NNN>\t...              (7 fields = numeric, 2 fields = label)
    ...
    #Dataset: <path2>
    ...
    #Shared:
    #Priors:                    (optional, WS3)
    <master_key>\t<mu>\t<sigma>
    #SharedExpr:                (optional, WS3)
    <master_key>\t<expr>
    #group\tbare=<0|1>\tname=<master_name or ->
    <path>\t<local_key>
    <path>\t<local_key>
    #group\t...

WS3 additions (spec 24 3.2), all backward compatible in both directions:
    * ``#FitRange=`` is written with ``repr(float)`` (full precision); '%g' still reads.
    * per dataset, after ``#Raw:``: ``#Columns=x:<c>;y:<c>;yerr:<c|None>`` (the data
      columns used; absent -> the reader's default), ``#WindowIndex=<imin>:<imax>``
      (the fit window by point index, only for a dataset whose x is unsorted or has
      duplicates, so ``#FitRange=`` cannot state it; -> ``spec.window_override``),
      ``#Embedded: <label>``,
      ``#EmbeddedCov: <label>``, ``#EmbeddedMask: <label>`` (the dataset's data /
      full covariance / full-length mask live in a library entry's .npz). ``<label>``
      is the block's own ``#Dataset:`` string: the path as written (relative to the
      .jpar folder when possible) or, for a dataset with no file, its name. The .npz
      and ``spec_from_jpar(embedded=...)`` are keyed by that label, never by the
      volatile ``'<n><>path'`` key.
    * ``#Dataset:``, ``#Cov:``, ``#Raw:`` and a ``fname`` fixed parameter may be
      relative: a relative path resolves against the folder containing the .jpar.
    * ``#Priors:`` and ``#SharedExpr:`` come right after ``#Shared:`` and BEFORE the
      first ``#group``. That order is load-bearing: a pre-WS3 parser treats a data
      line after ``#Shared:`` as a share endpoint only once a ``#group`` has started,
      so it drops these lines instead of misreading them as endpoints.

``jpar_text`` / ``spec_from_jpar`` (WS3) write and read a whole joint fit from a
``JointFitSpec`` without the GUI; ``build_model`` builds a model instance from a
parsed block. No widgets, no dialogs.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from importlib import import_module

import numpy as np

# keys on a model's __dict__ that are NOT user "fixed parameters"
_SPECIAL_KEYS = ('x', 'params', 'choices', 'output_params', '__mpar__', 'filepaths')

_MAGIC = '#XModFit Joint Fit v1'

# the report note of a .jpar with a covariance but no '#CovMode:' (same wording as
# the single-fit .xpar reload, xmodfit._apply_loaded_covariance)
PRE_MODE_NOTE = 'saved before covariance modes existed; reloaded in data mode'


# --------------------------------------------------------------------------- #
#  read a model instance -> .par section lines
# --------------------------------------------------------------------------- #
def dump_model(model):
    """Return ``(fixed_lines, sfit_lines, mfit_lines)`` for a model INSTANCE.

    Mirrors xmodfit.saveParameters but reads the model directly (``model.params``
    = lmfit fit params, ``model.__dict__`` = scalars + ``__mpar__``) instead of the
    GUI tables, so it works head-less and per dataset."""
    d = model.__dict__
    fit_params = getattr(model, 'params', None)
    fp_keys = set(fit_params.keys()) if fit_params is not None else set()

    fixed = []
    for key in d.keys():
        if key in fp_keys or key in _SPECIAL_KEYS or key.startswith('_'):
            continue
        fixed.append('%s\t%s' % (key, d[key]))

    sfit = []
    if fit_params is not None:
        for key in fit_params.keys():
            if key.startswith('__'):
                continue
            p = fit_params[key]
            sfit.append('%s\t%s\t%s\t%s\t%s\t%s\t%s' % (
                key, p.value, int(bool(p.vary)), p.min, p.max, p.expr, p.brute_step))

    mfit = []
    mpar = d.get('__mpar__', {}) or {}
    for mkey in mpar.keys():
        for pkey in mpar[mkey].keys():
            for i in range(len(mpar[mkey][pkey])):
                parname = '__%s_%s_%03d' % (mkey, pkey, i)
                if fit_params is not None and parname in fit_params:
                    p = fit_params[parname]
                    mfit.append('%s\t%s\t%s\t%s\t%s\t%s\t%s' % (
                        parname, p.value, int(bool(p.vary)), p.min, p.max, p.expr, p.brute_step))
                else:
                    mfit.append('%s\t%s' % (parname, mpar[mkey][pkey][i]))
    return fixed, sfit, mfit


# --------------------------------------------------------------------------- #
#  apply parsed section lines -> a model instance
# --------------------------------------------------------------------------- #
def apply_block(model, fixed_lines, sfit_lines, mfit_lines):
    """Apply parsed ``.par`` section lines into a model INSTANCE.

    Mirrors xmodfit.loadParameters (lines applied to ``self.fit``), but targets the
    given ``model`` (``model.__dict__`` for scalars/``__mpar__``, ``model.params``
    for lmfit fit params). Tolerates namespaced mkeys via ``rsplit('_', 2)`` and
    grows ``__mpar__`` arrays via ``insert`` when the saved model had more layers."""
    d = model.__dict__
    fit_params = model.params

    # fixed
    for line in fixed_lines:
        key, val = line.split('\t', 1)
        try:
            d[key] = eval(val)
        except Exception:
            d[key] = val

    # single fitting params
    for line in sfit_lines:
        parname, parval, parfit, parmin, parmax, parexpr, parbrute = line.split('\t')
        d[parname] = float(parval)
        fit_params[parname].set(value=float(parval), vary=int(parfit),
                                min=float(parmin), max=float(parmax))
        try:
            fit_params[parname].set(expr=eval(parexpr))
        except Exception:
            fit_params[parname].set(expr=None if parexpr in ('None', 'none', '') else str(parexpr))
        try:
            fit_params[parname].set(brute_step=eval(parbrute))
        except Exception:
            pass

    # multiple fitting params (numeric rows first with expr=None, then re-apply expr).
    # Edit a private copy: a model built with its class defaults (build_model: cls())
    # holds the constructor's DEFAULT mpar dict, one object shared by every such
    # instance and by the class itself, so editing it in place gave every dataset of a
    # joint fit the last block's layer stack (bilayer joint fit, 2026-12-10).
    mpar = copy.deepcopy(d.get('__mpar__', {}))
    if '__mpar__' in d:
        d['__mpar__'] = mpar
    exprs = {}
    for line in mfit_lines:
        tlist = line.split('\t')
        if len(tlist) > 2:
            parname, parval, parfit, parmin, parmax, parexpr, parbrute = tlist
            try:
                fit_params[parname].set(value=float(parval), vary=int(parfit),
                                        min=float(parmin), max=float(parmax),
                                        expr=None)
            except Exception:
                fit_params.add(parname, value=float(parval), vary=int(parfit),
                               min=float(parmin), max=float(parmax), expr=None)
            try:
                fit_params[parname].set(brute_step=eval(parbrute))
            except Exception:
                pass
            try:
                exprs[parname] = eval(parexpr)
            except Exception:
                exprs[parname] = None if parexpr in ('None', 'none', '') else str(parexpr)
            mkey, pkey, num = parname[2:].rsplit('_', 2)
            num = int(num)
            try:
                mpar[mkey][pkey][num] = float(parval)
            except Exception:
                mpar[mkey][pkey].insert(num, float(parval))
        else:
            parname, parval = tlist
            mkey, pkey, num = parname[2:].rsplit('_', 2)
            num = int(num)
            try:
                mpar[mkey][pkey][num] = parval
            except Exception:
                mpar[mkey][pkey].insert(num, parval)
    for parname, e in exprs.items():
        try:
            fit_params[parname].set(expr=e)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
#  format a .jpar
# --------------------------------------------------------------------------- #
def format_jpar(settings, blocks, shares, priors=None, shared_exprs=None):
    """Assemble a ``.jpar`` string.

    settings : dict with 'fit_range','fit_method','fit_scale','fit_iterations'
    blocks   : list of dicts, each:
        {'path','category','func','xrange','fitrange'(opt),'cov'(opt),'raw'(opt),
         'fixed':[..],'sfit':[..],'mfit':[..]}
        'xrange' is the model x-grid (a linspace expr); 'fitrange' is the
        per-dataset '<xmin>:<xmax>' fit window (blank => scalar Xrange).
        'collimits' is the per-dataset 'name:lo:hi;...' limits on NON-x columns
        (blank => none). Unknown '#' lines are skipped by the parser, so old and
        new files load in either direction.
        WS3, optional per block: 'columns' ({'x','y','yerr'} names), and
        'embedded' / 'embedded_cov' / 'embedded_mask' (the entry name, or falsy),
        and 'window_index' ((imin, imax) -> '#WindowIndex=<imin>:<imax>', the fit
        window by point index, for x that is unsorted or has duplicates).
        'cov_optional' (optional): the optional-terms policy text of 'cov' (spec 27
        3.3) -> '#CovOptional: <policy>'; None writes no line (``jpar_text`` passes
        None only for the default on a sidecar that offers no optional terms).
    shares   : list of dicts {'bare':bool,'name':str|None,
                              'endpoints':[(path, local_key), ...]}
    priors   : optional {master_key: (mu, sigma)} -> a '#Priors:' section
    shared_exprs : optional {master_key: expr} -> a '#SharedExpr:' section
    """
    out = [_MAGIC,
           '#Fit Range=%s' % settings.get('fit_range', ''),
           '#Column Limits=%s' % settings.get('column_limits', ''),
           '#Fit Method=%s' % settings.get('fit_method', ''),
           '#Fit Scale=%s' % settings.get('fit_scale', ''),
           '#Fit Iterations=%s' % settings.get('fit_iterations', '')]
    if any(b.get('cov') or b.get('embedded_cov') for b in blocks):
        # files without a covariance stay unchanged
        out.append('#CovMode: %s' % (settings.get('cov_mode') or 'model'))
    if settings.get('rescale_errors'):        # opt-in error rescaling (WS2 6.3); off = no line
        out.append('#RescaleErrors: %s' % settings['rescale_errors'])
    for b in blocks:
        out.append('#Dataset: %s' % b['path'])
        out.append('#Category: %s' % b.get('category', ''))
        out.append('#Function: %s' % b.get('func', ''))
        out.append('#Xrange=%s' % b.get('xrange', ''))
        out.append('#FitRange=%s' % b.get('fitrange', ''))
        if b.get('collimits'):     # per-dataset limits on non-x data columns
            out.append('#ColumnLimits=%s' % b['collimits'])
        if b.get('cov'):
            out.append('#Cov: %s' % b['cov'])
        if b.get('raw'):
            out.append('#Raw: %s' % b['raw'])
        if b.get('cov_optional') is not None:
            out.append('#CovOptional: %s' % b['cov_optional'])
        if b.get('columns'):
            out.append('#Columns=%s' % format_columns(b['columns']))
        if b.get('window_index') is not None:
            out.append('#WindowIndex=%d:%d' % tuple(int(v) for v in b['window_index']))
        for key, tag in (('embedded', '#Embedded: '), ('embedded_cov', '#EmbeddedCov: '),
                         ('embedded_mask', '#EmbeddedMask: ')):
            if b.get(key):
                out.append(tag + str(b[key]))
        out.append('#Fixed Parameters:')
        out.append('#param\tvalue')
        out.extend(b.get('fixed', []))
        out.append('#Single fitting parameters:')
        out.append('#param\tvalue\tfit\tmin\tmax\texpr\tbrute_step')
        out.extend(b.get('sfit', []))
        out.append('#Multiple fitting parameters:')
        out.append('#param\tvalue\tfit\tmin\tmax\texpr\tbrute_step')
        out.extend(b.get('mfit', []))
    out.append('#Shared:')
    # before the first #group: see the module docstring (old parsers drop these)
    if priors:
        out.append('#Priors:')
        for k, (mu, sig) in priors.items():
            out.append('%s\t%r\t%r' % (k, float(mu), float(sig)))
    if shared_exprs:
        out.append('#SharedExpr:')
        for k, ex in shared_exprs.items():
            out.append('%s\t%s' % (k, ex))
    for g in shares:
        out.append('#group\tbare=%d\tname=%s' % (1 if g.get('bare') else 0,
                                                  g.get('name') or '-'))
        for (path, lkey) in g.get('endpoints', []):
            out.append('%s\t%s' % (path, lkey))
    return '\n'.join(out) + '\n'


# --------------------------------------------------------------------------- #
#  parse a .jpar
# --------------------------------------------------------------------------- #
def parse_jpar(text):
    """Parse a ``.jpar`` string into
    ``{'settings':{...}, 'blocks':[{...}], 'shares':[{...}]}``.

    Each block: path, category, func, xrange, cov, raw, and the three parsed
    section line-lists 'fixed'/'sfit'/'mfit' (data lines only, comments stripped).
    Each share: {'bare':bool,'name':str|None,'endpoints':[(path,local_key),...]}.

    WS3: each block also has 'columns' (dict or None), 'embedded', 'embedded_cov',
    'embedded_mask' (bool) and 'embedded_name' (the label on those lines, or None;
    written equal to the block's 'path', which is the .npz key), and 'window_index'
    ((imin, imax) from '#WindowIndex=', or None), and 'cov_optional' (the policy of
    '#CovOptional:', as ``covariance_core.parse_optional`` gives it, or None without the
    line);
    the result also has 'priors' {master: (mu, sigma)} and 'shared_exprs'
    {master: expr}. ``splitlines`` makes CRLF and LF files parse identically."""
    import covariance_core as cc
    lines = text.splitlines()
    if not lines or not lines[0].startswith('#XModFit Joint Fit'):
        raise ValueError('not a .jpar file (missing magic header)')

    settings = {}
    blocks = []
    shares = []
    priors = {}
    shared_exprs = {}
    cur = None            # current block dict
    section = None        # 'fixed'|'sfit'|'mfit' within a block
    in_shares = False
    cur_group = None
    tail = None           # 'priors'|'exprs' after '#Shared:', until the next '#group'

    def _finish_group():
        nonlocal cur_group
        if cur_group is not None:
            shares.append(cur_group)
            cur_group = None

    for raw in lines[1:]:
        line = raw.rstrip('\n')
        if line == '':
            continue
        if line.startswith('#Fit Range='):
            settings['fit_range'] = line.split('=', 1)[1]; continue
        if line.startswith('#Column Limits='):
            settings['column_limits'] = line.split('=', 1)[1]; continue
        if line.startswith('#Fit Method='):
            settings['fit_method'] = line.split('=', 1)[1]; continue
        if line.startswith('#Fit Scale='):
            settings['fit_scale'] = line.split('=', 1)[1]; continue
        if line.startswith('#Fit Iterations='):
            settings['fit_iterations'] = line.split('=', 1)[1]; continue
        if line.startswith('#CovMode:'):
            settings['cov_mode'] = line.split(':', 1)[1].strip(); continue
        if line.startswith('#RescaleErrors:'):
            settings['rescale_errors'] = line.split(':', 1)[1].strip() or None; continue
        if line.startswith('#Dataset:'):
            cur = {'path': line.split(':', 1)[1].strip(), 'category': '', 'func': '',
                   'xrange': '', 'fitrange': '', 'collimits': '',
                   'cov': None, 'raw': None,
                   'columns': None, 'embedded': False, 'embedded_cov': False,
                   'embedded_mask': False, 'embedded_name': None, 'window_index': None,
                   'cov_optional': None,
                   'fixed': [], 'sfit': [], 'mfit': []}
            blocks.append(cur); section = None; in_shares = False; tail = None
            continue
        if line.startswith('#Columns='):
            if cur is not None: cur['columns'] = parse_columns(line.split('=', 1)[1])
            continue
        if line.startswith('#WindowIndex='):
            if cur is not None:
                a, _, b = line.split('=', 1)[1].partition(':')
                try:
                    cur['window_index'] = (int(a), int(b))
                except ValueError:
                    pass
            continue
        if line.startswith(('#EmbeddedCov:', '#EmbeddedMask:', '#Embedded:')):
            tag, _, nm = line.partition(':')
            if cur is not None:
                cur[{'#EmbeddedCov': 'embedded_cov', '#EmbeddedMask': 'embedded_mask',
                     '#Embedded': 'embedded'}[tag]] = True
                cur['embedded_name'] = nm.strip() or cur['embedded_name']
            continue
        if line.startswith('#Priors:'):
            tail = 'priors'; section = None; continue
        if line.startswith('#SharedExpr:'):
            tail = 'exprs'; section = None; continue
        if line.startswith('#Category:'):
            if cur is not None: cur['category'] = line.split(':', 1)[1].strip()
            continue
        if line.startswith('#Function:'):
            if cur is not None: cur['func'] = line.split(':', 1)[1].strip()
            continue
        if line.startswith('#Xrange='):
            if cur is not None: cur['xrange'] = line.split('=', 1)[1]
            continue
        if line.startswith('#FitRange='):    # per-dataset [xmin:xmax] fit window
            if cur is not None: cur['fitrange'] = line.split('=', 1)[1]
            continue
        if line.startswith('#ColumnLimits='):   # per-dataset non-x column limits
            if cur is not None: cur['collimits'] = line.split('=', 1)[1]
            continue
        if line.startswith('#Cov:'):
            if cur is not None: cur['cov'] = line.split(':', 1)[1].strip()
            continue
        if line.startswith('#Raw:'):
            if cur is not None: cur['raw'] = line.split(':', 1)[1].strip()
            continue
        if line.startswith('#CovOptional:'):    # spec 27 3.3; old parsers skip it
            if cur is not None:
                cur['cov_optional'] = cc.parse_optional(line.split(':', 1)[1])
            continue
        if line.startswith('#Fixed Parameters:'):
            section = 'fixed'; continue
        if line.startswith('#Single fitting parameters:'):
            section = 'sfit'; continue
        if line.startswith('#Multiple fitting parameters:'):
            section = 'mfit'; continue
        if line.startswith('#Shared:'):
            in_shares = True; section = None; continue
        if in_shares and line.startswith('#group'):
            _finish_group()
            tail = None
            bare = 'bare=1' in line
            name = None
            for tok in line.split('\t'):
                if tok.startswith('name='):
                    nm = tok.split('=', 1)[1]
                    name = None if nm in ('-', '', 'None') else nm
            cur_group = {'bare': bare, 'name': name, 'endpoints': []}
            continue
        if line.startswith('#'):
            continue  # a column-header comment (#param ...) or unknown comment
        # data line
        if tail == 'priors':
            toks = line.split('\t')
            if len(toks) >= 3:
                try:
                    priors[toks[0]] = (float(toks[1]), float(toks[2]))
                except ValueError:
                    pass
            continue
        if tail == 'exprs':
            if '\t' in line:
                k, ex = line.split('\t', 1)
                shared_exprs[k] = ex
            continue
        if in_shares:
            if cur_group is not None and '\t' in line:
                path, lkey = line.split('\t', 1)
                cur_group['endpoints'].append((path, lkey))
        elif cur is not None and section is not None:
            cur[section].append(line)
    _finish_group()
    return {'settings': settings, 'blocks': blocks, 'shares': shares,
            'priors': priors, 'shared_exprs': shared_exprs}


def jpar_cov_mode(parsed):
    """``(mode, note)`` for a parsed ``.jpar`` (spec 17 6.6).

    '#CovMode: model|data' -> that mode, no note. A '#Cov:' with no '#CovMode:' was
    written by the engine before covariance modes existed -> 'data' plus
    ``PRE_MODE_NOTE`` for the next fit's report (an unknown mode value -> 'data' with
    a note naming it). No covariance at all -> the default 'model', no note."""
    mode = parsed.get('settings', {}).get('cov_mode')
    if mode in ('model', 'data'):
        return mode, None
    if mode:
        return 'data', ('unknown covariance mode %r in the joint-fit file; reloaded in '
                        'data mode' % mode)
    if any(b.get('cov') for b in parsed.get('blocks', [])):
        return 'data', PRE_MODE_NOTE
    return 'model', None


def jpar_rescale(parsed):
    """``(rescale_errors, inflate_only)`` of a parsed ``.jpar``: ``(None, False)`` without
    a ``#RescaleErrors:`` line (or with an unknown mode), else ``('per_dataset', flag)``."""
    toks = (parsed.get('settings', {}).get('rescale_errors') or '').split()
    if toks and toks[0] == 'per_dataset':
        return 'per_dataset', 'inflate_only' in toks[1:]
    return None, False


# --------------------------------------------------------------------------- #
#  WS3: GUI-independent .jpar writing and reading (spec 24 3.1-3.3)
# --------------------------------------------------------------------------- #
@dataclass
class JointSettings:
    """The global fit settings a ``.jpar`` records (all strings, as in the file).

    ``cov_mode`` is 'model' | 'data' | None; ``rescale_errors`` is the
    ``#RescaleErrors:`` value (e.g. ``'per_dataset inflate_only'``) or None. On read,
    ``cov_mode`` is the mode the file resolves to (``jpar_cov_mode``) when the file
    has a covariance or a ``#CovMode:`` line, else None."""
    fit_range: str = ''
    column_limits: str = ''
    fit_method: str = ''
    fit_scale: str = ''
    fit_iterations: str = ''
    cov_mode: str | None = None
    rescale_errors: str | None = None


# the LoadReport.skipped reason of spec_from_jpar(read_unmatched=False)
NOT_IN_HOST = 'not loaded in the Data list'


@dataclass
class LoadReport:
    """What ``spec_from_jpar`` did with each dataset block (paths as resolved)."""
    loaded_from_disk: list = field(default_factory=list)   # [path]
    not_found: list = field(default_factory=list)          # [path]
    skipped: list = field(default_factory=list)            # [(path or name, reason)]
    notes: list = field(default_factory=list)              # [str]


class ModelBuildError(Exception):
    """A model instance could not be built from a ``.jpar`` block."""

    def __init__(self, func, reason):
        self.func, self.reason = func, reason
        Exception.__init__(self, 'model %s could not be built: %s' % (func, reason))


def category_of_func(funcname):
    """Find which Functions/<category>/ folder defines <funcname>.py.

    Moved from ``xmodfit._category_of_func``: the current directory's Functions/
    first (as before), then the one next to this module."""
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Functions')
    for base in (os.path.join(os.curdir, 'Functions'), here):
        try:
            for cat in os.listdir(base):
                d = os.path.join(base, cat)
                if os.path.isdir(d) and os.path.exists(os.path.join(d, funcname + '.py')):
                    return cat
        except Exception:
            pass
    return None


def parse_fitrange(text):
    """Parse a per-dataset '#FitRange=<xmin>:<xmax>' value into (xmin, xmax).

    Either side may be blank (-> None -> global-Xrange fallback). Returns
    (None, None) for a missing/blank/malformed value. (Moved from
    ``xmodfit._parse_fitrange``.)"""
    if not text or ':' not in text:
        return None, None
    lo, _, hi = text.partition(':')

    def _f(s):
        s = s.strip()
        if s == '':
            return None
        try:
            return float(s)
        except ValueError:
            return None
    return _f(lo), _f(hi)


def parse_column_limits(text):
    """'qxy:0.9:1.7;qz::0.8' -> {name: (lo, hi)} (as ``xmodfit._parse_column_limits``)."""
    out = {}
    for rec in str(text or '').strip().split(';'):
        if not rec.strip():
            continue
        parts = rec.split(':')
        if len(parts) < 3:
            continue
        name = parts[0].strip()

        def _f(t):
            t = t.strip()
            if t == '':
                return None
            try:
                return float(t)
            except ValueError:
                return None
        lo, hi = _f(parts[1]), _f(parts[2])
        if name and name != 'x' and not (lo is None and hi is None):
            out[name] = (lo, hi)
    return out


def format_column_limits(limits):
    """{name: (lo, hi)} -> 'name:lo:hi;...' (sorted, 'x' dropped, repr precision)."""
    recs = []
    for c in sorted(k for k in (limits or {}) if k != 'x'):
        v = limits[c]
        if v is None:
            continue
        lo, hi = v
        recs.append('%s:%s:%s' % (c, '' if lo is None else repr(float(lo)),
                                  '' if hi is None else repr(float(hi))))
    return ';'.join(recs)


def format_columns(columns):
    """{'x': c, 'y': c, 'yerr': c | None} -> 'x:<c>;y:<c>;yerr:<c|None>'."""
    keys = [k for k in ('x', 'y', 'yerr') if k in columns] + \
           [k for k in columns if k not in ('x', 'y', 'yerr')]
    return ';'.join('%s:%s' % (k, columns[k]) for k in keys)


def parse_columns(text):
    """Inverse of ``format_columns``; 'None' -> None. Blank -> None."""
    out = {}
    for rec in str(text or '').split(';'):
        if ':' not in rec:
            continue
        k, _, v = rec.partition(':')
        v = v.strip()
        out[k.strip()] = None if v in ('None', '') else v
    return out or None


def same_columns(a, b):
    """Two ``{'x','y','yerr'}`` column choices name the same columns ('None' and None
    both mean no yerr column)."""
    def key(c):
        return tuple(None if c.get(k) in (None, 'None') else str(c.get(k))
                     for k in ('x', 'y', 'yerr'))
    return key(a or {}) == key(b or {})


def _host_key(data, path, columns, host_columns):
    """``(key, why)``: the host key ``spec_from_jpar`` binds a block to, or None with
    the reason. Without ``host_columns``, or when the block or the host key has no
    known columns, this is ``loaded_key_for_path``. Otherwise a key read on other
    columns than the block's is not bound silently (WS3 final review C1): another key
    loaded from the same file on the block's columns is used, else None and ``why``."""
    key = loaded_key_for_path(data, path) if data else None
    if key is None or not host_columns or not columns:
        return key, None
    hc = host_columns.get(key)
    if hc is None or same_columns(hc, columns):
        return key, None
    target = os.path.normcase(_norm(_path_part(key)))
    for k in data:
        if (os.path.normcase(_norm(_path_part(k))) == target
                and host_columns.get(k) is not None
                and same_columns(host_columns[k], columns)):
            return k, None
    return None, ('loaded in the Data list on other columns (%s) than the fit (%s)'
                  % (format_columns(hc), format_columns(columns)))


def _path_part(name):
    """The path part of a GUI dataset key '<n><>path' (the name itself otherwise)."""
    return name.split('<>', 1)[1] if '<>' in name else name


def _portable(path, base_dir):
    """``path`` relative to ``base_dir`` with '/' separators when possible; as given
    when ``base_dir`` is None or the two are on different drives."""
    if not path or base_dir is None or path.startswith('<'):   # '<in memory>', '<dict>'
        return path
    try:
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(base_dir))
    except ValueError:                      # another drive (Windows)
        return path
    return rel.replace(os.sep, '/')


def _resolve(path, base_dir):
    """A ``.jpar`` path as a normalised absolute file path: relative paths resolve
    against ``base_dir`` (the folder containing the .jpar)."""
    if not path:
        return path
    if not os.path.isabs(path):
        path = os.path.join(base_dir or os.curdir, path)
    return _norm(path)


def _norm(path):
    return os.path.normpath(os.path.abspath(path))


def loaded_key_for_path(data, path):
    """Map a file PATH to a key of a host ``data`` dict ("<num><>path"), matching on
    the path portion (the <num> prefix is volatile). Full resolved path first; then,
    only when ``path`` does not exist on disk, a unique-basename fallback (so an
    existing file is never bound to a loaded namesake in another folder); None if
    not loaded. (``xmodfit._loaded_key_for_path`` falls back unconditionally.)"""
    target = os.path.normcase(os.path.abspath(path))
    keys = list((data or {}).keys())
    for k in keys:
        if os.path.normcase(os.path.abspath(_path_part(k))) == target:
            return k
    if os.path.exists(path):
        return None
    base = os.path.basename(path)
    cand = [k for k in keys if os.path.basename(_path_part(k)) == base]
    return cand[0] if len(cand) == 1 else None


def _xrange_of(model):
    """The model x-grid expression: the GUI's ``_xmod_xexpr`` when the model carries
    one, else an exact ``np.linspace`` of ``model.x``, else ''."""
    ex = getattr(model, '_xmod_xexpr', None)
    if ex:
        return ex
    x = getattr(model, 'x', None)
    try:
        x = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return ''
    if x.ndim != 1 or x.size < 2:
        return ''
    expr = 'np.linspace(%r, %r, %d)' % (float(x[0]), float(x[-1]), x.size)
    if np.array_equal(np.linspace(float(x[0]), float(x[-1]), x.size), x):
        return expr
    return ''


def _category_of_model(model):
    func = type(model).__name__
    cat = category_of_func(func)
    if cat:
        return cat
    parts = type(model).__module__.split('.')
    if len(parts) == 3 and parts[0] == 'Functions':
        return parts[1]
    return ''


def _fmt_window(lo, hi):
    if lo is None and hi is None:
        return ''
    return '%s:%s' % ('' if lo is None else repr(float(lo)),
                      '' if hi is None else repr(float(hi)))


def jpar_text(spec, settings, base_dir=None, embedded_names=()):
    """The full ``.jpar`` text for a ``JointFitSpec`` (what ``xmodfit.saveJointFit``
    writes, built from the spec alone).

    Dataset, covariance and raw paths are written relative to ``base_dir`` when it is
    given and possible (else as stored). Windows are written at full precision.
    ``embedded_names`` (or ``entry.embedded``) marks datasets whose data is not in a
    file: their block is ``#Dataset: <name>`` plus ``#Embedded: <name>``. Every
    ``#Embedded*`` line carries the block's ``#Dataset:`` label (the .npz key). When
    ``settings.cov_mode`` / ``settings.rescale_errors`` are None the spec's own
    ``covariance_mode`` / ``rescale_errors`` are written. An entry without a model
    instance is not written (as the GUI)."""
    st = settings if settings is not None else JointSettings()
    rescale = st.rescale_errors
    if rescale is None and getattr(spec, 'rescale_errors', None):
        rescale = spec.rescale_errors + (' inflate_only'
                                         if getattr(spec, 'rescale_inflate_only', False)
                                         else '')
    sdict = {'fit_range': st.fit_range, 'column_limits': st.column_limits,
             'fit_method': st.fit_method, 'fit_scale': st.fit_scale,
             'fit_iterations': st.fit_iterations,
             'cov_mode': st.cov_mode or getattr(spec, 'covariance_mode', None),
             'rescale_errors': rescale}
    import covariance_core as cc
    embedded_names = set(embedded_names or ())
    label = {}                                   # entry name -> '#Dataset:' string
    blocks = []
    for e in spec.datasets:
        emb = bool(getattr(e, 'embedded', False)) or e.name in embedded_names
        label[e.name] = e.name if emb else _portable(_path_part(e.name), base_dir)
        if e.model is None:
            continue
        fixed, sfit, mfit = dump_model(e.model)
        # an attached covariance carries its policy; else the entry's own (spec 27 3.3).
        # The line is written off the default, and also for 'applied' when the sidecar
        # offers optional terms, so that a missing line marks a pre-change save (3.4).
        pol = getattr(e, 'cov_optional', 'applied')
        if getattr(e, 'cov', None) is not None:
            pol = getattr(e.cov, 'optional_policy', pol)
        write_pol = bool(e.cov_path) and (pol != 'applied' or _entry_offers(e))
        blocks.append({
            'path': label[e.name], 'category': _category_of_model(e.model),
            'func': type(e.model).__name__, 'xrange': _xrange_of(e.model),
            'fitrange': _fmt_window(e.fit_xmin, e.fit_xmax),
            'collimits': format_column_limits(e.limits) if e.limits else '',
            'cov': _portable(e.cov_path, base_dir) if e.cov_path else None,
            'raw': _portable(e.raw_path, base_dir) if e.raw_path else None,
            'cov_optional': cc.format_optional(pol) if write_pol else None,
            'columns': getattr(e, 'columns', None),
            'window_index': (getattr(spec, 'window_override', None) or {}).get(e.name),
            'embedded': label[e.name] if emb else None,
            'embedded_cov': label[e.name] if getattr(e, 'embedded_cov', False) else None,
            'embedded_mask': label[e.name] if getattr(e, 'embedded_mask', False) else None,
            'fixed': fixed, 'sfit': sfit, 'mfit': mfit})
    shares = []
    for g in spec.groups:
        eps = [(label.get(nm, _portable(_path_part(nm), base_dir)), lk)
               for (nm, lk) in g.endpoints]
        shares.append({'bare': g.bare, 'name': g.name, 'endpoints': eps})
    return format_jpar(sdict, blocks, shares, priors=getattr(spec, 'priors', None),
                       shared_exprs=getattr(spec, 'shared_exprs', None))


def build_model(block, classes=None, base_dir=None, notes=None):
    """A fresh model INSTANCE from a parsed ``.jpar`` block, with its saved parameter
    values applied (the body of ``xmodfit._build_joint_model``).

    The class is ``classes[func]`` when given, else ``Functions.<category>.<func>``
    (category from the block, or ``category_of_func`` when blank). A relative
    ``fname`` fixed parameter resolves against ``base_dir``. Raises
    ``ModelBuildError(func, reason)`` when the class cannot be found, imported or
    constructed (the cases ``_build_joint_model`` returned None for). When the saved
    values cannot be applied the model is kept, as ``_build_joint_model`` kept it,
    and a message naming the failure is appended to ``notes`` (a list) if given."""
    func = block.get('func') or ''
    if not func:
        raise ModelBuildError('<none>', 'the block names no #Function:')
    if classes and func in classes:
        cls = classes[func]
    else:
        category = block.get('category') or category_of_func(func)
        if not category:
            raise ModelBuildError(func, 'no Functions/<category>/%s.py found' % func)
        module = 'Functions.%s.%s' % (category, func)
        try:
            cls = getattr(import_module(module), func)
        except Exception as ex:
            raise ModelBuildError(func, 'cannot import %s (%s: %s)'
                                  % (module, type(ex).__name__, ex))
    # a PDB model must construct against a real file: pull fname from the block
    fixed = list(block.get('fixed', []))
    fname = None
    for i, line in enumerate(fixed):
        k, _, v = line.partition('\t')
        if k == 'fname':
            if (base_dir is not None and v and v not in ('None', 'none')
                    and not os.path.isabs(v)):
                v = os.path.abspath(os.path.join(base_dir, v))
                fixed[i] = 'fname\t' + v
            fname = v
    try:
        m = cls(fname=fname) if fname else cls()
    except Exception:
        try:
            m = cls()
        except Exception as ex:
            raise ModelBuildError(func, 'the constructor failed (%s: %s)'
                                  % (type(ex).__name__, ex))
    try:
        m.x = eval(block.get('xrange') or 'np.linspace(0.0,1.0,100)',
                   {'np': np, 'numpy': np})
    except Exception:
        pass
    if getattr(m, 'params', None) is None:
        m.init_params()
    try:
        apply_block(m, fixed, block.get('sfit', []), block.get('mfit', []))
    except Exception as ex:
        if notes is not None:
            what = ('parameter %s' % ex.args[0]) if isinstance(ex, KeyError) and ex.args \
                else '%s: %s' % (type(ex).__name__, ex)
            notes.append('%s (%s): saved values not fully applied (%s); the model keeps '
                         'its defaults from there on' % (block.get('path') or func, func, what))
    return m


def _next_number(data):
    nums = []
    for k in (data or {}):
        head = k.split('<>', 1)[0] if '<>' in k else ''
        if head.isdigit():
            nums.append(int(head))
    return (max(nums) + 1) if nums else 0


def _probe_cov(cov_path, raw_path):
    """The sidecar loaded with the default policy, or None when it cannot be (the
    caller reports nothing; ``compile`` reports a load failure)."""
    import covariance_core as cc
    if not cov_path or not os.path.isfile(cov_path):
        return None
    try:
        return cc.load_covariance(cov_path, raw_path=raw_path)
    except Exception:                        # noqa: BLE001 -- compile notes the failure
        return None


def _entry_offers(e):
    """Whether entry ``e``'s covariance offers optional terms: from its attached
    object, else the entry's cached ``cov_offers_optional``, else one probe load of
    ``cov_path`` (cached on the entry)."""
    if getattr(e, 'cov', None) is not None:
        return bool(getattr(e.cov, 'optional_offered', None))
    if getattr(e, 'cov_offers_optional', None) is None:
        got = _probe_cov(e.cov_path, e.raw_path)
        e.cov_offers_optional = bool(got is not None and got.optional_offered)
    return bool(e.cov_offers_optional)


def spec_from_jpar(text, base_dir, data=None, resolve=None, classes=None, embedded=None,
                   read_unmatched=True, host_columns=None):
    """Rebuild a ``JointFitSpec`` from ``.jpar`` text, without the GUI (what
    ``xmodfit.loadJointFit`` does, minus the dialogs).

    Returns ``(spec, settings, data_out, report)``:
      * ``spec`` -- one entry per block that could be loaded, named by the host key
        it matched, else ``'<n><>' + abspath`` (n continuing past the host's keys),
        or, for an embedded dataset, its name; share groups, priors, master-level
        expressions, covariance mode and error rescaling restored.
      * ``settings`` -- a ``JointSettings``.
      * ``data_out`` -- ``{entry name: {curve: {'x','y','yerr'}}}`` for every entry:
        the host's own dict objects for matched keys, freshly read curves otherwise.
      * ``report`` -- a ``LoadReport``.

    ``data`` is the host's loaded ``data`` dict, matched first (full resolved path,
    then a unique basename). Other files are read with ``joint_data_io.read_data_file``
    using the block's ``#Columns=``. A missing file calls ``resolve(path) -> str |
    None``. ``classes`` is passed to ``build_model``. ``embedded`` is
    ``{label: {'x','y','yerr','cov','mask'}}`` for ``#Embedded*`` blocks, keyed by
    the block's ``#Dataset:`` label (``block['path']``). Notes from ``build_model``
    (saved values that could not be applied) go to ``report.notes``.

    ``read_unmatched=False`` is for a host that loads files itself (the GUI): a
    block whose file is not in ``data`` (after ``resolve`` for a missing one) is
    put in ``report.skipped`` as 'not loaded in the Data list' before its model is
    built, and nothing is read from disk for it.

    ``host_columns`` (``{host key: {'x','y','yerr'}}``, the columns each loaded dataset
    was read on) stops a block from binding a host dataset read on other columns than
    its ``#Columns=`` (WS3 final review C1): another key loaded from the same file on
    the block's columns is bound instead; failing that, the block is skipped with the
    reason under ``read_unmatched=False``, and otherwise read from disk on its own
    columns with a note."""
    import joint_data_io as jdio
    from joint_fit_spec import JointFitSpec

    parsed = parse_jpar(text)
    s = parsed.get('settings', {})
    report = LoadReport()
    spec = JointFitSpec()
    data = data if data is not None else {}
    embedded = embedded or {}
    data_out = {}
    nxt = _next_number(data)
    label_to_name = {}
    opt_notes = []          # spec 27 3.4: blocks without '#CovOptional:' (next fit, once)

    def _find(path, what):
        """A resolved path that exists, via ``resolve`` when needed, else None."""
        if os.path.exists(path):
            return path
        if resolve is not None:
            try:
                q = resolve(path)
            except Exception as ex:          # a callback failure must not stop the load
                report.notes.append('resolve(%s) failed (%s: %s)'
                                    % (path, type(ex).__name__, ex))
                q = None
            if q and os.path.exists(q):
                q = _norm(q)
                report.notes.append('%s %s not found at %s; using %s'
                                    % (what, os.path.basename(path), path, q))
                return q
        return None

    for b in parsed['blocks']:
        label = b['path']
        emb = embedded.get(label)
        if emb is None and b.get('embedded_name'):
            emb = embedded.get(b['embedded_name'])
        frame = None
        if b.get('embedded'):
            if emb is None:
                report.skipped.append((label, 'embedded dataset: its data is stored in '
                                              'a library entry, not in this file'))
                continue
            path, host_key = None, None
        else:
            path = _resolve(label, base_dir)
            cols = b.get('columns')
            host_key, why = _host_key(data, path, cols, host_columns)
            if host_key is None and why is None:
                found = _find(path, 'data file')
                if found is None:
                    report.not_found.append(path)
                    continue
                path = found
                # a file the host has already loaded from its new place keeps the
                # host's key (the GUI loads a moved file before calling this)
                host_key, why = _host_key(data, path, cols, host_columns)
            if host_key is None and why is not None:
                if not read_unmatched:
                    report.skipped.append((path, why))
                    continue
                report.notes.append('%s: %s; read from the file on the stored columns'
                                    % (os.path.basename(path), why))
            elif host_key is None and not read_unmatched:
                report.skipped.append((path, NOT_IN_HOST))
                continue
        try:
            model = build_model(b, classes=classes, base_dir=base_dir,
                                notes=report.notes)
        except ModelBuildError as ex:
            report.skipped.append((path or label, str(ex)))
            continue
        if b.get('embedded'):
            name = label
            curves = {'embedded': {'x': np.asarray(emb['x'], float),
                                   'y': np.asarray(emb['y'], float),
                                   'yerr': (np.ones(len(emb['x'])) if emb.get('yerr') is None
                                            else np.asarray(emb['yerr'], float))}}
        elif host_key is not None:
            name, curves = host_key, data[host_key]
        else:
            try:
                curves, frame, _meta = jdio.read_data_file(path, columns=b.get('columns'))
            except (OSError, ValueError, KeyError) as ex:
                report.skipped.append((path, 'could not read the data file (%s)'
                                       % (ex.args[0] if isinstance(ex, KeyError) and ex.args
                                          else ex)))
                continue
            name = '%d<>%s' % (nxt, path)
            nxt += 1
            report.loaded_from_disk.append(path)
        lo, hi = parse_fitrange(b.get('fitrange'))
        limits = parse_column_limits(b.get('collimits') or '') or None
        cov_path = _resolve(b.get('cov'), base_dir) if b.get('cov') else None
        raw_path = _resolve(b.get('raw'), base_dir) if b.get('raw') else None
        if cov_path and not os.path.exists(cov_path):
            cov_path = _find(cov_path, 'covariance file') or cov_path  # compile notes it
        if raw_path and not os.path.exists(raw_path):
            raw_path = _find(raw_path, 'raw file') or raw_path
        e = spec.add_dataset(name, model=model, cov_path=cov_path, raw_path=raw_path,
                             fit_xmin=lo, fit_xmax=hi, limits=limits,
                             cov_optional=b.get('cov_optional') if cov_path else None)
        if cov_path and b.get('cov_optional') is None:
            # no line: saved before the policy existed (a newer save writes 'applied'
            # for a sidecar with optional terms), so 3.4's one-time note
            import covariance_core as cc
            got = _probe_cov(cov_path, raw_path)
            e.cov_offers_optional = bool(got is not None and got.optional_offered)
            if got is not None:
                opt_notes.extend(cc.optional_reload_notes(got, cc.dataset_label(name)))
        e.columns = b.get('columns')
        if b.get('window_index') is not None:
            spec.window_override[name] = tuple(b['window_index'])
        e.embedded = bool(b.get('embedded'))
        e.embedded_cov = bool(b.get('embedded_cov'))
        e.embedded_mask = bool(b.get('embedded_mask'))
        if e.embedded_cov:
            if emb is not None and emb.get('cov') is not None:
                e.cov = emb['cov']
            else:
                report.notes.append('%s: its covariance is stored in a library entry, '
                                    'not in this file; fitted without it' % name)
        if e.embedded_mask:
            if emb is not None and emb.get('mask') is not None:
                e.mask = np.asarray(emb['mask'], dtype=bool)
            else:
                report.notes.append('%s: its fit mask is stored in a library entry, '
                                    'not in this file; fitted without it' % name)
        elif limits:
            if frame is None and path is not None:
                try:
                    _c, frame, _m = jdio.read_data_file(path, columns=b.get('columns'))
                except (OSError, ValueError, KeyError) as ex:
                    report.notes.append('%s: column limits not applied (%s)' % (name, ex))
            if frame is not None:
                e.mask = jdio.column_mask(frame, limits)
        data_out[name] = curves
        label_to_name[label] = name

    for g in parsed['shares']:
        eps = [(label_to_name[p], lk) for (p, lk) in g['endpoints'] if p in label_to_name]
        if len(eps) >= 2:
            spec.set_shared_endpoints(eps, bare=g.get('bare', False),
                                      master_name=g.get('name'))
    mode, note = jpar_cov_mode(parsed)
    spec.covariance_mode = mode
    spec.covariance_notes = ([note] if note else []) + opt_notes
    spec.rescale_errors, spec.rescale_inflate_only = jpar_rescale(parsed)
    spec.priors = dict(parsed.get('priors', {}))
    spec.shared_exprs = dict(parsed.get('shared_exprs', {}))
    has_cov = bool(s.get('cov_mode')) or any(b.get('cov') or b.get('embedded_cov')
                                             for b in parsed['blocks'])
    settings = JointSettings(fit_range=s.get('fit_range', ''),
                             column_limits=s.get('column_limits', ''),
                             fit_method=s.get('fit_method', ''),
                             fit_scale=s.get('fit_scale', ''),
                             fit_iterations=s.get('fit_iterations', ''),
                             cov_mode=mode if has_cov else None,
                             rescale_errors=s.get('rescale_errors'))
    return spec, settings, data_out, report


def parse_par(text):
    """Parse a STOCK XModFit ``.par`` into
    ``{category, func, xrange, settings, fixed, sfit, mfit}`` (data lines only).

    Used by the host's "load .par into joint" to apply one file's values to every
    dataset already in the joint fit."""
    out = {'category': '', 'func': '', 'xrange': '', 'settings': {},
           'fixed': [], 'sfit': [], 'mfit': []}
    section = None
    for raw in text.splitlines():
        line = raw.rstrip('\n')
        if line.startswith('#Category:'):
            out['category'] = line.split(':', 1)[1].strip(); continue
        if line.startswith('#Function:'):
            out['func'] = line.split(':', 1)[1].strip(); continue
        if line.startswith('#Xrange='):
            out['xrange'] = line.split('=', 1)[1]; continue
        if line.startswith('#Fit Range='):
            out['settings']['fit_range'] = line.split('=', 1)[1]; continue
        if line.startswith('#Fit Method='):
            out['settings']['fit_method'] = line.split('=', 1)[1]; continue
        if line.startswith('#Fit Scale='):
            out['settings']['fit_scale'] = line.split('=', 1)[1]; continue
        if line.startswith('#Fit Iterations='):
            out['settings']['fit_iterations'] = line.split('=', 1)[1]; continue
        if line.startswith('#Fixed Parameters:'):
            section = 'fixed'; continue
        if line.startswith('#Single fitting parameters:'):
            section = 'sfit'; continue
        if line.startswith('#Multiple fitting parameters:'):
            section = 'mfit'; continue
        if line.startswith('#') or line == '':
            continue
        if section:
            out[section].append(line)
    return out
