"""
joint_fit_values.py -- starting values from another fit (WS3 spec 6.5).

Initialising a fit from another fit's parameters, with any stored fit as the source:
a library entry, a ``.jpar`` or a stock ``.par``. This is not reopening (spec 6.4):
the target keeps its datasets and its sharing/expression structure, and only
parameter values are copied onto it -- or, with ``settings=True``, values plus
``vary``/``min``/``max``/``expr``, as today's Load Parameters does.

    values_from_entry(lib, id) / values_from_jpar(path) / values_from_par(path)
        -> ValueSource
    apply_values(source, target, *, settings=False, dataset_map=None) -> ApplyReport
    format_apply_report(report) -> str          (ASCII)
    export_par(lib, id, dataset, path)          one dataset of an entry as a stock .par

Matching, per target dataset: the same dataset in the source (identity: normalised
resolved path plus ``file_hash``; an embedded side by ``file_hash`` only, as
``FitLibrary.containing``), else the source dataset ``dataset_map`` names, else
unmatched (left untouched). Within a dataset parameters match by local key. A target
master shared over several endpoints takes the first matched endpoint's state, in
target dataset order.

Qt-free (no widgets, no dialogs); no model is evaluated.
"""
from __future__ import annotations

import ast
import dataclasses
import os
import time
import types

import numpy as np


# ------------------------------------------------------------------ sources --
@dataclasses.dataclass
class ParState:
    """One parameter's state in a source fit."""
    value: float
    vary: bool
    min: float
    max: float
    expr: str | None


@dataclasses.dataclass
class ValueSource:
    """``datasets``: ``[(identity, display, model_class, {local_key: ParState})]`` in the
    source's order, identity ``(normcased absolute path | None, file_hash | None)``;
    ``shared``: ``{local_key: ParState}`` of the masters with more than one endpoint
    (keyed by the first endpoint's local key; informational, the per-dataset dicts
    already carry each endpoint's value).

    Expressions: ``masters`` maps each source master name to its endpoints
    ``[(source dataset position, local key)]`` (an entry's expressions are in that
    master namespace); with ``local_exprs`` True (a ``.par`` or ``.jpar`` block line)
    a name in a dataset's expression is that dataset's own local key. ``apply_values``
    translates every name through these to the target's own names.

    ``columns``: per source dataset, the ``{'x', 'y', 'yerr'}`` column names its
    ``file_hash`` was taken with (None: the reader's default), so that a target file is
    hashed the same way when it is matched by identity (WS3 T13)."""
    datasets: list
    shared: dict
    masters: dict = dataclasses.field(default_factory=dict)
    local_exprs: bool = False
    columns: list = dataclasses.field(default_factory=list)


def _num(v):
    """A value as the report prints it."""
    try:
        return '%.6g' % float(v)
    except (TypeError, ValueError):
        return str(v)


def _f(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _state(d):
    """A ``ParState`` from a record's ``params[master]`` dict."""
    ex = d.get('expr')
    return ParState(value=float(d['value']), vary=bool(d.get('vary', True)),
                    min=_f(d.get('min'), -np.inf), max=_f(d.get('max'), np.inf),
                    expr=(str(ex) if ex not in (None, '', 'None', 'none') else None))


def _line_states(lines):
    """``{name: ParState}`` from ``.par`` parameter lines (name, value, fit, min, max,
    expr, brute_step); a two-field ``__mpar__`` line carries no fit parameter."""
    out = {}
    for line in lines:
        t = line.split('\t')
        if len(t) < 6:
            continue
        try:
            out[t[0]] = ParState(value=float(t[1]), vary=bool(int(float(t[2]))),
                                 min=_f(t[3], -np.inf), max=_f(t[4], np.inf),
                                 expr=(t[5] if t[5] not in ('None', 'none', '') else None))
        except ValueError:
            continue
    return out


def values_from_entry(lib, eid) -> ValueSource:
    """The values of library entry ``eid``, from its record's ``params`` and
    ``local_map`` (no model is built). Each dataset's ``ParState`` is its master's
    (so an ``expr`` is in the source's master namespace)."""
    rec = lib.get(eid)
    datasets, first, masters = [], {}, {}
    for k, ref in enumerate(rec.datasets):
        lmap = rec.local_map[k] if k < len(rec.local_map) else {}
        vals = {lk: _state(rec.params[mk]) for lk, mk in lmap.items() if mk in rec.params}
        datasets.append(((lib._ref_path(ref), ref.file_hash), ref.display, ref.model_class,
                         vals))
        for lk, mk in lmap.items():
            first.setdefault(mk, []).append(lk)
            masters.setdefault(mk, []).append((k, lk))
    shared = {}
    for mk, lks in first.items():
        if len(lks) > 1 and mk in rec.params:
            shared.setdefault(lks[0], _state(rec.params[mk]))
    return ValueSource(datasets=datasets, shared=shared, masters=masters,
                       columns=[ref.columns for ref in rec.datasets])


def values_from_jpar(path) -> ValueSource:
    """The values of a ``.jpar``, from its blocks' parameter lines. A block's identity
    is its resolved path (relative paths against the ``.jpar``'s folder) plus the
    file's ``file_hash`` when the file exists; an embedded block has ``(None, None)``.
    Master-level ``#SharedExpr:`` expressions are not carried (they are keyed by
    master, not by local key); each block line's own ``expr`` is."""
    import joint_fit_io as jio
    import joint_fit_library as jlib
    import joint_fit_stats as jfst
    with open(path) as fh:
        parsed = jio.parse_jpar(fh.read())
    base = os.path.dirname(os.path.abspath(path))
    blocks = parsed['blocks']
    names = []
    for k, b in enumerate(blocks):
        names.append('%d<>%s' % (k, b['path']))
    short = jfst.short_names(names)
    datasets, by_path = [], {}
    for k, b in enumerate(blocks):
        ident = (None, None)
        if not b.get('embedded'):
            full = jio._resolve(b['path'], base)
            h = None
            if os.path.isfile(full):
                try:
                    h = jlib.dataset_file_hash(full, b.get('columns'))
                except Exception:                    # noqa: BLE001 -- match by path
                    h = None
            ident = (os.path.normcase(full), h)
        vals = _line_states(b.get('sfit', []) + b.get('mfit', []))
        datasets.append((ident, short[names[k]], b.get('func') or '', vals))
        by_path.setdefault(b['path'], k)
    shared = {}
    for g in parsed['shares']:
        eps = [(by_path.get(p), lk) for (p, lk) in g['endpoints']]
        eps = [(k, lk) for (k, lk) in eps if k is not None and lk in datasets[k][3]]
        if len(eps) > 1:
            k, lk = eps[0]
            shared.setdefault(lk, datasets[k][3][lk])
    return ValueSource(datasets=datasets, shared=shared, local_exprs=True,
                       columns=[b.get('columns') for b in blocks])


def values_from_par(path) -> ValueSource:
    """The values of a stock ``.par``: one dataset, identity ``(None, None)``."""
    import joint_fit_io as jio
    with open(path) as fh:
        par = jio.parse_par(fh.read())
    vals = _line_states(par['sfit'] + par['mfit'])
    return ValueSource(datasets=[((None, None), os.path.basename(path), par['func'], vals)],
                       shared={}, local_exprs=True)


# ------------------------------------------------------------------- report --
@dataclasses.dataclass
class ApplyReport:
    """``copied``: ``[(target, key, old, new)]`` -- target is the dataset name, or
    ``'shared'`` with the master key for a parameter over several endpoints;
    ``skipped``: ``[(target, key, reason)]``; ``unmatched``: target dataset names left
    untouched; ``clipped``: ``[(target, key, requested, stored, min, max)]``;
    ``notes``: free text. ``settings``: True for values plus settings."""
    copied: list = dataclasses.field(default_factory=list)
    skipped: list = dataclasses.field(default_factory=list)
    unmatched: list = dataclasses.field(default_factory=list)
    clipped: list = dataclasses.field(default_factory=list)
    notes: list = dataclasses.field(default_factory=list)
    settings: bool = False


def _ascii(text):
    return text.encode('ascii', 'backslashreplace').decode('ascii')


def format_apply_report(r) -> str:
    """The report as ASCII text: a summary line, then the copied, clipped, skipped and
    unmatched lists and the notes (each section only when it has lines)."""
    import joint_fit_stats as jfst
    names = [t for (t, *_r) in r.copied + r.skipped + r.clipped] + list(r.unmatched)
    sn = jfst.short_names([n for n in dict.fromkeys(names)])

    def nm(t):
        return sn.get(t, t)

    def table(rows):
        w = [max(len(row[j]) for row in rows) for j in range(len(rows[0]) - 1)]
        return ['  ' + '  '.join(c.ljust(w[j]) for j, c in enumerate(row[:-1])) + '  ' + row[-1]
                for row in rows]

    L = ['%s: %d copied, %d clipped, %d skipped, %d dataset%s unmatched' % (
        'values plus settings' if r.settings else 'values only', len(r.copied),
        len(r.clipped), len(r.skipped), len(r.unmatched), '' if len(r.unmatched) == 1 else 's')]
    if r.copied:
        L.append('copied:')
        L += table([(nm(t), k, '%s -> %s' % (_num(o), _num(n))) for (t, k, o, n) in r.copied])
    if r.clipped:
        L.append('clipped:')
        L += table([(nm(t), k, 'requested %s, stored %s (bounds %s .. %s)'
                     % (_num(q), _num(s), _num(lo), _num(hi)))
                    for (t, k, q, s, lo, hi) in r.clipped])
    if r.skipped:
        L.append('skipped:')
        L += table([(nm(t), k, why) for (t, k, why) in r.skipped])
    if r.unmatched:
        L.append('unmatched (left untouched):')
        L += ['  ' + nm(t) for t in r.unmatched]
    if r.notes:
        L.append('notes:')
        L += ['  ' + n for n in r.notes]
    return _ascii('\n'.join(L))


# ------------------------------------------------------------------- target --
class _Slot:
    """One target parameter as the copy sees it: a master (JointFit) or a group of
    local Parameters written together (spec share group, or one key)."""

    def __init__(self, label, endpoints, params, models, joint=None, mkey=None):
        self.label = label              # report key
        self.endpoints = endpoints      # [(dataset position, local key)], target order
        self.params = params            # the Parameter(s) written; params[0] reports
        self.models = models            # [(model, local key)] whose __dict__ follows
        self.joint = joint              # the JointFit when the slot is a master
        self.mkey = mkey


def _target_view(target):
    """``(kind, names, models, slots)`` of a JointFit, a JointFitSpec or a model."""
    from Joint_Fit_Routines import JointFit
    from joint_fit_spec import JointFitSpec
    if isinstance(target, JointFit):
        names = [o['name'] for o in target.objectives]
        models = [o['func'] for o in target.objectives]
        slots = []
        for mk, eps in target.param_map.items():
            eps = sorted(eps, key=lambda e: e[0])
            slots.append(_Slot(mk, eps, [target.master_params[mk]],
                               [(models[k], lk) for (k, lk) in eps], joint=target, mkey=mk))
        return 'joint', names, models, slots
    if isinstance(target, JointFitSpec):
        names = [e.name for e in target.datasets]
        models = [e.model for e in target.datasets]
        pos = {n: k for k, n in enumerate(names)}
        claimed, slots = set(), []
        for g in target.groups:
            eps = sorted({(pos[d], lk) for (d, lk) in g.endpoints
                          if d in pos and models[pos[d]] is not None
                          and lk in models[pos[d]].params}, key=lambda e: e[0])
            eps = [e for e in eps if e not in claimed]
            if len(eps) < 2:
                continue
            claimed.update(eps)
            slots.append(_Slot(g.name or eps[0][1], eps,
                               [models[k].params[lk] for (k, lk) in eps],
                               [(models[k], lk) for (k, lk) in eps]))
        for k, m in enumerate(models):
            if m is None:
                continue
            for lk in m.params.keys():
                if (k, lk) not in claimed:
                    slots.append(_Slot(lk, [(k, lk)], [m.params[lk]], [(m, lk)]))
        return 'spec', names, models, slots
    names = [type(target).__name__]
    models = [target]
    slots = [_Slot(lk, [(0, lk)], [target.params[lk]], [(target, lk)])
             for lk in target.params.keys()]
    return 'model', names, models, slots


def _identity_of(kind, target, k, name):
    """``(qpath, qhash)`` of target dataset ``k`` in ``FitLibrary._query``'s form."""
    import joint_data_io as jdio
    import joint_fit_io as jio
    import joint_fit_library as jlib
    path = name.split('<>', 1)[1] if '<>' in name else name
    if os.path.isfile(path):
        full = jio._norm(path)
        memo = {}

        def hash_of(cols):
            key = repr(cols)
            if key not in memo:
                try:
                    memo[key] = jlib.dataset_file_hash(full, cols)
                except Exception:                    # noqa: BLE001 -- match by path
                    memo[key] = None
            return memo[key]
        return os.path.normcase(full), hash_of
    if kind == 'joint':
        o = target.objectives[k]
        h = jdio.file_hash(o['x'], o['y'], o['yerr'])
        return None, (lambda cols: h)
    return None, (lambda cols: None)                 # a spec entry with no file: no data


def _choices(source):
    return ', '.join('%d = %s' % (j, d[1]) for j, d in enumerate(source.datasets))


def _pick(source, want, what):
    """The source dataset position that ``want`` (an index or an identity) names."""
    if isinstance(want, (int, np.integer)) and not isinstance(want, bool):
        if 0 <= int(want) < len(source.datasets):
            return int(want)
    else:
        for j, d in enumerate(source.datasets):
            if tuple(d[0]) == tuple(want or ()):
                return j
    raise ValueError('%s: %r names no source dataset; the choices are %s'
                     % (what, want, _choices(source)))


def _match(kind, target, names, source, dataset_map, notes):
    """``{target position: source position}``, and the unmatched target names; a
    ``dataset_map`` entry overridden by an identity match is noted in ``notes``."""
    import joint_fit_library as jlib
    import joint_fit_stats as jfst
    if kind == 'model':
        if dataset_map is None:
            if len(source.datasets) != 1:
                raise ValueError('the source has %d datasets; choose the one to copy from '
                                 'with dataset_map=<index>: %s'
                                 % (len(source.datasets), _choices(source)))
            return {0: 0}, []
        return {0: _pick(source, dataset_map, 'dataset_map')}, []
    dmap = dict(dataset_map or {})
    bad = [n for n in dmap if n not in names]
    if bad:
        sn = jfst.short_names(names)
        raise ValueError('dataset_map names %s, not a target dataset; the target datasets '
                         'are %s' % (', '.join(repr(b) for b in bad),
                                     ', '.join(sn[n] for n in names)))
    out, used, unmatched = {}, set(), []
    for k, name in enumerate(names):
        qpath, qhash = _identity_of(kind, target, k, name)
        cols = list(source.columns or [])
        hits = [j for j, d in enumerate(source.datasets)
                if jlib._same_dataset(qpath, qhash, d[0][0], types.SimpleNamespace(
                    columns=cols[j] if j < len(cols) else None, file_hash=d[0][1]))]
        if hits:
            j = next((j for j in hits if j not in used), hits[0])
            if dmap.get(name) is not None:
                notes.append('%s: dataset_map entry %r ignored; it is the same dataset as '
                             'source %s, which is used' % (
                                 jfst.short_names(names)[name], dmap[name],
                                 source.datasets[j][1]))
        elif dmap.get(name) is not None:
            j = _pick(source, dmap[name], 'dataset_map[%r]' % name)
        else:
            unmatched.append(name)
            continue
        used.add(j)
        out[k] = j
    return out, unmatched


def _unknown_names(expr, namespace):
    """``None`` when ``expr`` parses and every name is in ``namespace`` (or an asteval
    builtin), else the reason."""
    import joint_fit_spec as jfspec
    try:
        tree = ast.parse(str(expr), mode='eval')
    except SyntaxError as ex:
        return 'syntax error: %s' % (ex.msg,)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    unknown = sorted(n for n in names
                     if n not in namespace and n not in jfspec._expr_names_ok())
    if unknown:
        return 'unknown name%s %s' % ('s' if len(unknown) > 1 else '', ', '.join(unknown))
    return None


def _set_dict(model, lk, v):
    """Mirror a value onto a model's ``__dict__`` the way ``apply_block`` does."""
    d = model.__dict__
    if lk.startswith('__'):
        try:
            mkey, pkey, num = lk[2:].rsplit('_', 2)
            d['__mpar__'][mkey][pkey][int(num)] = v
        except Exception:                            # noqa: BLE001 -- not an __mpar__ row
            pass
    else:
        d[lk] = v


class _Ctx:
    """What translating an expression needs: the source, the match and the target."""

    def __init__(self, kind, target, names, models, source, match):
        self.kind, self.target, self.names, self.models = kind, target, names, models
        self.source, self.match = source, match
        self.inv = {}
        for k, j in sorted(match.items()):
            self.inv.setdefault(j, []).append(k)
        self.master_of = {}
        if kind == 'joint':
            for mk, eps in target.param_map.items():
                for ep in eps:
                    self.master_of[tuple(ep)] = mk


def _translate(expr, j, writer, ctx):
    """``(expr in the target's names, None)``, or ``(None, reason)``.

    Each name the source expression references is mapped to the source endpoints it
    stands for (``source.masters``, or dataset ``j``'s own local key for a .par/.jpar
    line), then to the matched target datasets, then to the target's name: the
    master holding that endpoint (JointFit), or the local key when the endpoint is on
    the model being written (``writer``; a spec entry or a model cannot name another
    dataset's parameter). A name that maps to nothing, or to several target masters,
    is a reason to skip. Names are rewritten at their ``ast`` positions."""
    import joint_fit_spec as jfspec
    text = str(expr)
    try:
        tree = ast.parse(text, mode='eval')
    except SyntaxError as ex:
        return None, 'syntax error: %s' % (ex.msg,)
    src = ctx.source
    nodes = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Name)),
                   key=lambda n: n.col_offset)
    new_of = {}
    for n in nodes:
        name = n.id
        if name in new_of:
            continue
        if name in src.masters:
            eps = src.masters[name]
        elif src.local_exprs and j is not None and name in src.datasets[j][3]:
            eps = [(j, name)]
        elif name in jfspec._expr_names_ok():
            new_of[name] = name
            continue
        else:
            return None, 'unknown name %s' % name
        found, other = set(), False
        for (sj, slk) in eps:
            for k in ctx.inv.get(sj, []):
                if ctx.kind == 'joint':
                    mk = ctx.master_of.get((k, slk))
                    if mk is not None:
                        found.add(mk)
                elif k == writer and ctx.models[k] is not None and slk in ctx.models[k].params:
                    found.add(slk)
                else:
                    other = True
        if len(found) > 1:
            return None, ('%s maps to several target parameters (%s)'
                          % (name, ', '.join(sorted(found))))
        if not found:
            if other:
                return None, ("%s names another dataset's parameter, which this target "
                              "cannot reference" % name)
            return None, '%s names no parameter of a matched target dataset' % name
        new_of[name] = found.pop()
    raw = text.encode('utf-8')                       # ast offsets are utf-8 byte offsets
    out, pos = [], 0
    for n in nodes:
        out.append(raw[pos:n.col_offset])
        out.append(new_of[n.id].encode('utf-8'))
        pos = n.end_col_offset
    out.append(raw[pos:])
    return b''.join(out).decode('utf-8'), None


def _expr_skip(r, where, expr, why):
    r.skipped.append(where + ('expression %s not copied: %s' % (expr, why),))


def _apply_joint(slot, st, j, k0, settings, where, r, ctx):
    """Write ``st`` onto a JointFit master; True when the value was written."""
    import joint_fit_spec as jfspec
    p = slot.params[0]
    if not settings and p.expr:
        r.skipped.append(where + ('the target sets it by the expression %s (values only '
                                  'keeps it)' % p.expr,))
        return False
    old = p.value
    if settings:
        p.set(vary=bool(st.vary), min=st.min, max=st.max)
        for (m, lk) in slot.models:                  # the local Parameters follow, so
            m.params[lk].set(vary=bool(st.vary), min=st.min, max=st.max)   # no clipping
        if p.expr:
            p.set(expr=None)
    p.set(value=st.value)
    if p.value != st.value:
        r.clipped.append(where + (st.value, p.value, p.min, p.max))
    if settings and st.expr:
        new, why = _translate(st.expr, j, k0, ctx)
        if why is None:
            why = jfspec._apply_shared_expr(slot.joint, slot.mkey, new)
        if why:
            _expr_skip(r, where, st.expr, why)
    r.copied.append(where + (old, p.value))
    return True


def _apply_local(slot, st, j0, settings, where, r, ctx):
    """Write ``st`` onto each endpoint of a spec/model slot, checking each endpoint's
    own expression and bounds; True when any value was written."""
    multi = len(slot.endpoints) > 1
    first = None
    for (k, lk), (m, _lk) in zip(slot.endpoints, slot.models):
        p = m.params[lk]
        ew = (ctx.names[k], lk) if multi else where
        if not settings and p.expr:
            r.skipped.append(ew + ('the target sets it by the expression %s (values only '
                                   'keeps it)' % p.expr,))
            continue
        old = p.value
        if settings:
            p.set(vary=bool(st.vary), min=st.min, max=st.max)
            if p.expr:
                p.set(expr=None)
        p.set(value=st.value)
        if p.value != st.value:
            r.clipped.append(ew + (st.value, p.value, p.min, p.max))
        if settings and st.expr:
            new, why = _translate(st.expr, ctx.match.get(k, j0), k, ctx)
            if why is None:
                why = _unknown_names(new, set(m.params.keys()))
            if why is None:
                try:
                    p.set(expr=new)
                    float(p.value)
                except Exception as ex:              # noqa: BLE001 -- degrade, report
                    p.set(expr=None)
                    why = '%s: %s' % (type(ex).__name__, ex)
            if why:
                _expr_skip(r, ew, st.expr, why)
        _set_dict(m, lk, p.value)
        if first is None:
            first = (old, p.value)
    if first is None:
        return False
    r.copied.append(where + first)
    return True


def apply_values(source, target, *, settings=False, dataset_map=None) -> ApplyReport:
    """Copy ``source``'s values onto ``target`` (a ``JointFit``, a ``JointFitSpec`` or
    one model instance), per spec 6.5. ``settings=False`` copies values only; True also
    copies ``vary``/``min``/``max`` and ``expr``. An expression is translated name by
    name to the target's own parameters (through the matched datasets) and is skipped,
    with the reason, when a name maps to nothing or to several target parameters.

    ``dataset_map``: ``{target name: source index | identity | None}`` for the target
    datasets with no identical source dataset (an entry for an identity-matched dataset
    is ignored, with a note); for a model target, one source index (or identity),
    required unless the source has one dataset. A bad entry raises ``ValueError``
    naming the choices. A JointFit is written through ``master_params`` and
    ``push_params``; when any value was copied it is left with no result
    (``result``, ``last_snapshot`` and ``last_diagnostics`` None): the values are a
    starting point."""
    kind, names, models, slots = _target_view(target)
    notes = []
    match, unmatched = _match(kind, target, names, source, dataset_map, notes)
    r = ApplyReport(unmatched=unmatched, settings=bool(settings), notes=notes)
    ctx = _Ctx(kind, target, names, models, source, match)
    for k, j in sorted(match.items()):
        sd = source.datasets[j]
        m = models[k]
        tkeys = set(m.params.keys()) if m is not None else set()
        tcls = type(m).__name__ if m is not None else '?'
        if sd[2] and sd[2] != tcls:
            r.notes.append('%s: the model classes differ (source %s, target %s); matched '
                           'key by key' % (_disp(names, k), sd[2], tcls))
        for lk in sd[3]:
            if lk not in tkeys:
                r.skipped.append((names[k], lk, 'not in the target model (%s)' % tcls))
        for lk in (m.params.keys() if m is not None else ()):
            if lk not in sd[3]:
                r.skipped.append((names[k], lk, 'not in the source dataset %s' % sd[1]))
    wrote = False
    for slot in slots:
        cands = [(k, lk, source.datasets[match[k]][3][lk]) for (k, lk) in slot.endpoints
                 if k in match and lk in source.datasets[match[k]][3]]
        if not cands:
            continue
        k0, lk0, st = cands[0]
        if len(slot.endpoints) > 1:
            where = ('shared', slot.label)
            vals = [c[2].value for c in cands]
            if any(v != vals[0] for v in vals[1:]):
                r.notes.append('shared %s: the matched source values differ (%s); the first '
                               'is used' % (slot.label, ', '.join(
                                   '%s %s' % (_disp(names, k), _num(c.value))
                                   for (k, _lk, c) in cands)))
        else:
            where = (names[k0], lk0)
        if slot.joint is not None:
            wrote |= _apply_joint(slot, st, match[k0], k0, settings, where, r, ctx)
        else:
            wrote |= _apply_local(slot, st, match[k0], settings, where, r, ctx)
    if kind == 'joint' and wrote:
        target.push_params(target.master_params)
        target.result = None
        target.last_snapshot = None
        target.last_diagnostics = None
    return r


def _disp(names, k):
    import joint_fit_stats as jfst
    return jfst.short_names(names)[names[k]]


# ------------------------------------------------------------------- export --
def export_par(lib, eid, dataset, path, *, classes=None):
    """Write dataset ``dataset`` of entry ``eid`` (a position, a data-file path or a
    ``DatasetRef``) as a stock ``.par`` that ``xmodfit.loadParameters`` reads: the
    header lines it expects, then the three sections ``dump_model`` gives for the model
    ``build_model`` makes from the entry's ``.jpar`` block (``classes`` as in
    ``build_model``). Returns notes: when the model cannot be built, the block's stored
    lines are written instead (they are what ``dump_model`` gave when the fit was
    stored) and a note names the class. Raises ``ValueError`` when the entry does not
    include the dataset or has no ``.jpar`` blocks."""
    import joint_fit_io as jio
    rec = lib.get(eid)
    disp = ', '.join('%d = %s' % (k, r.display) for k, r in enumerate(rec.datasets))
    if isinstance(dataset, (int, np.integer)) and not isinstance(dataset, bool):
        pos = int(dataset)
        if not 0 <= pos < len(rec.datasets):
            raise ValueError('entry %r has no dataset %d; its datasets are %s'
                             % (rec.name, pos, disp))
    else:
        hits = lib._positions(dataset).get(eid)
        if not hits:
            raise ValueError('entry %r does not include %s; its datasets are %s'
                             % (rec.name, dataset, disp))
        pos = hits[0]
    blocks = jio.parse_jpar(lib._jpar(eid))['blocks']
    if pos >= len(blocks):
        raise ValueError('entry %r has no stored parameters for dataset %s (%s)'
                         % (rec.name, rec.datasets[pos].display,
                            rec.reopenable[1] or 'no .jpar block'))
    b = blocks[pos]
    notes = []
    try:
        model = jio.build_model(b, classes=classes, base_dir=lib.path, notes=notes)
        fixed, sfit, mfit = jio.dump_model(model)
    except jio.ModelBuildError as ex:
        notes.append('%s; the stored parameter lines are written as they are' % ex)
        fixed, sfit, mfit = list(b['fixed']), list(b['sfit']), list(b['mfit'])
        for i, line in enumerate(fixed):             # an absolute fname, as build_model
            k, _, v = line.partition('\t')
            if (k == 'fname' and lib.path is not None and v not in ('', 'None', 'none')
                    and not os.path.isabs(v)):
                fixed[i] = 'fname\t' + os.path.abspath(os.path.join(lib.path, v))
    s = rec.settings
    category = b.get('category') or jio.category_of_func(b.get('func') or '') or ''
    L = ['#File saved on %s' % time.asctime(),
         '#Category: %s' % category,
         '#Function: %s' % (b.get('func') or ''),
         '#Xrange=%s' % (b.get('xrange') or ''),
         '#Fit Range=%s' % (b.get('fitrange') or getattr(s, 'fit_range', '') or ''),
         '#Fit Method=%s' % (getattr(s, 'fit_method', '') or ''),
         '#Fit Scale=%s' % (getattr(s, 'fit_scale', '') or ''),
         '#Fit Iterations=%s' % (getattr(s, 'fit_iterations', '') or ''),
         '#Fixed Parameters:', '#param\tvalue'] + fixed
    L += ['#Single fitting parameters:', '#param\tvalue\tfit\tmin\tmax\texpr\tbrute_step'] + sfit
    if mfit:
        L += ['#Multiple fitting parameters:',
              '#param\tvalue\tfit\tmin\tmax\texpr\tbrute_step'] + mfit
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    os.replace(tmp, path)
    return notes
